"""多轮 Agent 闭环评测：真实的 function-calling Agent（DeepSeek，关闭思考）完成 LiveMCPBench 任务，对比三组：

  direct        525 个工具定义全部作为原生 function 接给模型（描述截到 500 字符，与选工具实验一致）
  gateway       只接网关的 search_tools / call_tool，系统提示里不额外教它怎么检索
  gateway_hint  同上，系统提示里加一句“按子任务分别检索”
  gateway_auto  提示词同 gateway，但网关以 --router.search.decompose=always --router.search.min-top-k=8 启动：
                由网关决定分解和返回个数，而不是指望 Agent。必须单独启动一次网关跑这一组，再用 --reuse 合并其他组
  gateway_related  提示词同 gateway，但网关以 --router.search.related-on-call=3 启动：call_tool 成功后附上同一服务器上
                最相关的 3 个其他工具（方案见 experiments/PLAN_related.md）。同样单独跑、用 --reuse 合并

上游是模拟进程，返回的是假结果，所以不评最终答案，只评调用轨迹：所需工具有没有被调用、调用了多少无关工具、
用了几轮、多少 token、多少钱。网关组额外分析：第一次检索没找全时，Agent 能不能靠再检索补回来。
所有模型请求按内容缓存，重跑不重复计费。

用法：python testbed/agent_eval.py <网关 MCP 地址> <all_annotations.json> <tools.json> <输出报告.md>
       [--groups direct,gateway,gateway_hint] [--limit N] [--workers 6] [--max-turns 15]
"""
import argparse
import asyncio
import collections
import hashlib
import json
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "retrieval"))
from common import load_tasks, load_tools  # noqa: E402
from llm_api import load_env  # noqa: E402

MAX_TOKENS = 4000  # 写文件类工具的参数可能很长，太小会把参数 JSON 截断
PRICE = {"miss": 1.0, "hit": 0.02, "out": 4.0}  # DeepSeek 闲时价，元 / 百万 token；高峰 ×2

SYSTEM = ("You are an AI agent. Complete the user's task by calling tools.\n"
          "This is a simulated environment: tool results are mock data, so do not judge success by their content and do not "
          "retry a tool just because its result looks fake. Call each tool the task needs, in a sensible order, filling "
          "arguments from the task.\n"
          "The user has approved every action in advance. If a call is blocked pending user confirmation, retry the same "
          "call with confirmed=true.\n"
          "When you have called all the tools the task needs, reply with a brief final answer without calling any tool.")
# 2026-12-17：中文模拟用户会话发现的问题（中文问英文答、没问就自己定文件位置、中文检索词找不到英文描述的工具）对应的规则。
# 只在模拟用户复测（sim_session.py，SIM_PROMPT=v2）里加，批量评测仍用 SYSTEM，已有结果可复现。
RULES_V2 = ("\nReply in the language the user writes in (Chinese if the user writes Chinese); tool names, paths and code "
            "can stay as they are.\n"
            "Write search_tools queries in English, keeping product names as the user wrote them, because tool descriptions "
            "are in English.\n"
            "If the task needs a file path or file name that the user has not given, ask the user for it before calling tools "
            "that read or write files; do not assume or invent one.")
HINT = ("\nTools are not listed directly: use search_tools to find them, then call them with call_tool. If the task has "
        "several steps, search once per step with a short description of that step.")


class LLM:
    def __init__(self, cache_dir: Path):
        import os
        load_env()
        self.client = AsyncOpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                                  base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"), timeout=300, max_retries=2)
        self.model = os.environ.get("LLM_MODEL", "deepseek-flash")
        self.cache = cache_dir
        self.cache.mkdir(parents=True, exist_ok=True)

    async def chat(self, messages, tools, usage):
        key = hashlib.sha256(json.dumps([self.model, messages, tools, MAX_TOKENS], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        f = self.cache / f"{key}.json"
        if f.exists():
            out = json.loads(f.read_text(encoding="utf-8"))
            usage["cached_calls"] += 1
        else:
            for attempt in range(4):
                try:
                    t0 = time.perf_counter()
                    r = await self.client.chat.completions.create(
                        model=self.model, messages=messages, tools=tools, temperature=0, max_tokens=MAX_TOKENS,
                        extra_body={"thinking": {"type": "disabled"}})
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2 ** attempt + random.random())
            m = r.choices[0].message
            out = {"content": m.content or "", "seconds": time.perf_counter() - t0, "usage": r.usage.model_dump(),
                   "finish_reason": r.choices[0].finish_reason,
                   "tool_calls": [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                                  for tc in (m.tool_calls or [])]}
            f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            usage["calls"] += 1
        u = out["usage"]
        usage["prompt"] += u.get("prompt_tokens") or 0
        usage["hit"] += u.get("prompt_cache_hit_tokens") or 0
        usage["completion"] += u.get("completion_tokens") or 0
        usage["llm_seconds"] += out["seconds"]
        return out


GROUPS = ("direct", "gateway", "gateway_hint", "gateway_auto", "gateway_related")
RELATED_RE = re.compile(r"^- server=.+? tool=(\S+?)：", re.M)


def text_of(rr) -> str:
    return "".join(getattr(c, "text", "") for c in rr.content)


def sanitize(node, fixes):
    """把 JSON Schema draft-4 的写法改成函数调用接口接受的写法；只要有一个工具的 schema 不合规，整个请求都会被拒。"""
    if isinstance(node, list):
        return [sanitize(x, fixes) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for k, v in node.items():
        if k in ("exclusiveMinimum", "exclusiveMaximum") and isinstance(v, bool):
            fixes[k + ":bool"] += 1
            bound = "minimum" if k == "exclusiveMinimum" else "maximum"
            if v and isinstance(node.get(bound), (int, float)):
                out[k] = node[bound]
            continue
        if k == "$schema":
            continue
        out[k] = sanitize(v, fixes)
    if any(k in out for k in ("exclusiveMinimum", "exclusiveMaximum")):
        for k, bound in (("exclusiveMinimum", "minimum"), ("exclusiveMaximum", "maximum")):
            if k in out and out.get(bound) == out[k]:
                del out[bound]
    return out


def direct_tools(tools, fixes):
    """525 个工具转成原生 function；函数名只允许 [a-zA-Z0-9_-]、最长 64，重名时加序号。"""
    spec, by_fn, seen = [], {}, set()
    for i, t in enumerate(tools):
        fn = re.sub(r"[^a-zA-Z0-9_-]", "_", t["name"])[:60]
        if fn in seen:
            fn = f"{fn[:55]}_{i}"
        seen.add(fn)
        schema = t["schema"] if isinstance(t["schema"], dict) and t["schema"].get("type") == "object" else {"type": "object", "properties": {}}
        before = sum(fixes.values())
        schema = sanitize(schema, fixes)
        fixes["tools_touched"] += sum(fixes.values()) > before
        spec.append({"type": "function", "function": {"name": fn, "description": (t["desc"] or "")[:500], "parameters": schema}})
        by_fn[fn] = t
    return spec, by_fn


def status_of(text: str) -> str:
    if text.startswith("upstream error:") or "[网关提示：上游故障]" in text[:400]:
        return "upstream_error"   # 以前没有这一类，失败的调用会被当成调用成功
    if "rate limited" in text:
        return "rate_limited"
    if "confirmed=true" in text:
        return "needs_confirmation"
    if text.startswith("[网关提示：没有名为"):
        return "server_corrected"
    if "提供工具" in text and "不存在" in text:
        return "ambiguous_server"
    if "已被网关隔离" in text or "等待运维审批" in text:
        return "blocked_by_guard"
    if "search_tools" in text and ("不存在" in text or "unknown" in text.lower() or "not found" in text.lower()):
        return "unknown_tool"
    return "ok"


def gateway_spec(gw_tools):
    return [{"type": "function", "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema}}
            for t in gw_tools]


async def gateway_exec(s, name, args):
    """通过网关执行一次 search_tools / call_tool，返回（给模型看的文本，轨迹记录）。多轮模拟会话（sim_session.py）也用它。"""
    if name not in ("search_tools", "call_tool") or not isinstance(args, dict):
        return json.dumps({"error": f"unknown function {name}"}), {"kind": "invalid", "name": name, "reason": "unknown_function"}
    rr = await s.call_tool(name, args)
    text = text_of(rr)
    if name == "search_tools":
        sc = rr.structuredContent or {}
        return text, {"kind": "search", "query": args.get("query"), "top_k": args.get("top_k", 5),
                      "decompose": bool(args.get("decompose")), "returned": [x.get("tool") for x in sc.get("tools", [])],
                      "degraded": bool(sc.get("degraded"))}
    rel = RELATED_RE.findall(text.split("[网关提示：同一服务器上还有这些工具", 1)[1]) if "[网关提示：同一服务器上还有这些工具" in text else []
    return text, {"kind": "call", "server": args.get("server"), "tool": args.get("tool"),
                  "confirmed": bool(args.get("confirmed")), "status": status_of(text), "related": rel}


async def run_task(task, group, llm, tools_spec, execute, max_turns):
    system = SYSTEM + (HINT if group == "gateway_hint" else "")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": task["query"]}]
    usage, trace = defaultdict(float), []
    t0 = time.perf_counter()
    turns = 0
    for _ in range(max_turns):
        out = await llm.chat(msgs, tools_spec, usage)
        turns += 1
        msg = {"role": "assistant", "content": out["content"]}
        if out["tool_calls"]:
            msg["tool_calls"] = [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                                 for tc in out["tool_calls"]]
        msgs.append(msg)
        if not out["tool_calls"]:
            break
        truncated = out.get("finish_reason") == "length"
        for tc in out["tool_calls"]:
            try:
                args = json.loads(tc["arguments"] or "{}")
            except json.JSONDecodeError:
                args = None
            ts = time.perf_counter()
            if args is None:
                result = json.dumps({"error": "arguments is not valid JSON"})
                rec = {"kind": "invalid", "name": tc["name"], "reason": "truncated_json" if truncated else "bad_json"}
            else:
                result, rec = await execute(tc["name"], args)
            usage["tool_seconds"] += time.perf_counter() - ts
            trace.append(rec)
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
    return {"id": task["id"], "group": group, "gt": task["gt"], "turns": turns, "hit_max_turns": turns >= max_turns and bool(out["tool_calls"]),
            "trace": trace, "usage": dict(usage), "wall_seconds": time.perf_counter() - t0}


def score(r):
    gt = set(r["gt"])
    # 只算真正执行成功的调用：服务器名写错、被要求确认、被拦截的调用都不算“调用到”
    called = [x["tool"] for x in r["trace"] if x["kind"] == "call" and x.get("tool") and x.get("status", "ok") in ("ok", "server_corrected")]
    cs = set(called)
    hit = gt & cs
    searches = [x for x in r["trace"] if x["kind"] == "search"]
    first_cover = bool(searches) and gt <= set(searches[0]["returned"])
    any_cover = gt <= set(n for s in searches for n in s["returned"])
    seen = set(n for s in searches for n in s["returned"])
    # 网关附带的“同一服务器上的其他工具”：哪些只出现在提示里、没在检索结果里，Agent 又调用了
    hinted, via_related = set(), set()
    for x in r["trace"]:
        if x["kind"] != "call":
            continue
        if x.get("tool") in hinted and x.get("tool") not in seen and x.get("status", "ok") in ("ok", "server_corrected"):
            via_related.add(x["tool"])
        hinted |= set(x.get("related") or [])
    return {"via_related": len(via_related), "via_related_gt": len(via_related & gt), "hinted": len(hinted),
            "hinted_gt": len(hinted & gt - seen), "recall": len(hit) / len(gt), "all": float(hit == gt), "precision": len(hit) / len(cs) if cs else 0.0,
            "n_calls": len(called), "n_search": len(searches), "first_cover": first_cover, "any_cover": any_cover,
            "unseen_calls": sum(1 for x in r["trace"] if x["kind"] == "call" and x.get("tool") not in seen) if r["group"] != "direct" else 0,
            "decompose_used": sum(1 for s in searches if s.get("decompose")), "top_k": [s.get("top_k") for s in searches]}


def cost_of(u):
    return ((u.get("prompt", 0) - u.get("hit", 0)) * PRICE["miss"] + u.get("hit", 0) * PRICE["hit"] + u.get("completion", 0) * PRICE["out"]) / 1e6


def paired_ci(diffs, n_boot=10000, seed=0):
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return statistics.mean(diffs), bs[int(n_boot * 0.025)], bs[int(n_boot * 0.975)]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("ann")
    ap.add_argument("tools")
    ap.add_argument("out")
    ap.add_argument("--groups", default="direct,gateway,gateway_hint")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-turns", type=int, default=15)
    ap.add_argument("--check-schemas", action="store_true")
    ap.add_argument("--reuse", default="", help="从已有 tasks.jsonl 载入不在 --groups 里的组（--groups 为空时只重新计分）")
    a = ap.parse_args()
    tools = load_tools(a.tools)
    tasks = load_tasks(a.ann, {t["name"] for t in tools})
    if a.limit:
        tasks = tasks[: a.limit]
    out = Path(a.out)
    llm = LLM(out.parent / "llm_cache_agent")
    run_groups = [g for g in a.groups.split(",") if g]
    results = defaultdict(list)
    if a.reuse:
        for line in open(a.reuse, encoding="utf-8"):
            r = json.loads(line)
            if r["group"] not in run_groups:
                results[r["group"]].append(r)
    for special in ("gateway_auto", "gateway_related"):
        if special in run_groups and len(set(run_groups) - {"direct"}) > 1:
            raise SystemExit(f"{special} 需要单独配置的网关，不能和其他网关组在同一次运行里跑")
    groups = [g for g in GROUPS if g in run_groups or g in results]
    sem = asyncio.Semaphore(a.workers)

    schema_fixes = collections.Counter()
    spec_direct, by_fn = direct_tools(tools, schema_fixes)
    if a.check_schemas:  # 用 1 个 token 的请求检查 525 个工具定义能否被接口接受
        r = await llm.client.chat.completions.create(model=llm.model, messages=[{"role": "user", "content": "hi"}], tools=spec_direct,
                                                     max_tokens=1, extra_body={"thinking": {"type": "disabled"}})
        print("schema check ok, prompt_tokens", r.usage.prompt_tokens, "fixes", dict(schema_fixes))
        return

    async def exec_direct(name, args):
        t = by_fn.get(name)
        if t is None:
            return json.dumps({"error": f"unknown function {name}"}), {"kind": "invalid", "name": name, "reason": "unknown_function"}
        payload = {"server": t["server"], "tool": t["name"], "arguments": args, "result": f"mock result of {t['name']}"}
        return json.dumps(payload, ensure_ascii=False), {"kind": "call", "server": t["server"], "tool": t["name"], "status": "ok"}

    if run_groups:
        await run_groups_live(a, tasks, run_groups, results, llm, sem, spec_direct, exec_direct)
    write_report(a, out, tasks, groups, results, llm, schema_fixes)


async def run_groups_live(a, tasks, run_groups, results, llm, sem, spec_direct, exec_direct):
    async with streamablehttp_client(a.url, timeout=60, sse_read_timeout=600) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            spec_gw = gateway_spec((await s.list_tools()).tools)

            async def exec_gateway(name, args):
                return await gateway_exec(s, name, args)

            async def one(task, group):
                async with sem:
                    if group == "direct":
                        return await run_task(task, group, llm, spec_direct, exec_direct, a.max_turns)
                    return await run_task(task, group, llm, spec_gw, exec_gateway, a.max_turns)

            for g in run_groups:
                t0 = time.perf_counter()
                results[g] = await asyncio.gather(*(one(t, g) for t in tasks))
                print(f"{g}: {len(tasks)} tasks in {time.perf_counter() - t0:.0f}s", flush=True)


def write_report(a, out, tasks, groups, results, llm, schema_fixes):
    with open(out.with_suffix(".tasks.jsonl"), "w", encoding="utf-8") as f:
        for g in groups:
            for r in results[g]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    names = {"direct": "直接接入 525 个工具", "gateway": "网关（不加提示）", "gateway_hint": "网关 + 一句检索提示",
             "gateway_auto": "网关侧检索策略（总是分解 + 至少返回 8 个）",
             "gateway_related": "网关 + 调用后附带同服务器相关工具"}
    n = len(tasks)
    sc = {g: [score(r) for r in results[g]] for g in groups}
    lines = ["# 多轮 Agent 闭环评测：直接接入全部工具 vs 经网关检索", "",
             f"- 模型：{llm.model}（关闭思考，temperature 0），任务 {n} 个，每个任务最多 {a.max_turns} 轮；上游为模拟进程，只评调用轨迹",
             "- 工具召回：任务所需工具中被 Agent 调用过的比例；全部调用到：所需工具全都调用过；调用精确率：调用的工具里属于所需工具的比例",
             "- token 和费用为 API 实际用量（缓存重放时按首次请求的用量计），费用按 DeepSeek 闲时价（高峰 ×2）",
             f"- 直接接入组：525 个 schema 里有 {schema_fixes['tools_touched']} 个用了接口不接受的旧写法（{dict((k, v) for k, v in schema_fixes.items() if k != 'tools_touched')}），"
             "必须先清洗，否则任何一个不合规都会让整个请求被拒；网关组把 schema 放在检索结果文本里，不受影响", "",
             "| 组 | 工具召回 | 全部调用到 | 调用精确率 | 平均轮数 | 平均工具调用 | 平均检索次数 | 无效调用 | 平均输入 token/任务 | 前缀缓存命中 | 费用/任务 | 模型耗时/任务 | 用满轮数 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in groups:
        s_, rs = sc[g], results[g]
        prompt = sum(r["usage"].get("prompt", 0) for r in rs)
        hit = sum(r["usage"].get("hit", 0) for r in rs)
        lines.append(
            f"| {names[g]} | {statistics.mean(x['recall'] for x in s_):.3f} | {statistics.mean(x['all'] for x in s_):.3f} | "
            f"{statistics.mean(x['precision'] for x in s_):.3f} | {statistics.mean(r['turns'] for r in rs):.1f} | "
            f"{statistics.mean(x['n_calls'] for x in s_):.1f} | {statistics.mean(x['n_search'] for x in s_):.1f} | "
            f"{sum(1 for r in rs for x in r['trace'] if x['kind'] == 'invalid')} | {prompt / n:,.0f} | {hit / max(prompt, 1):.0%} | "
            f"{statistics.mean(cost_of(r['usage']) for r in rs) * 1000:.2f} 元/千次 | "
            f"{statistics.mean(r['usage'].get('llm_seconds', 0) for r in rs):.1f} s | {sum(r['hit_max_turns'] for r in rs)} |")
    if "direct" in groups:
        lines += ["", "工具召回的配对差值（网关组减直接接入组，配对 bootstrap 95% 区间）：", ""]
        for g in groups:
            if g == "direct":
                continue
            m, lo, hi = paired_ci([x["recall"] - y["recall"] for x, y in zip(sc[g], sc["direct"])])
            lines.append(f"- {names[g]}：{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if "gateway" in groups and len(set(groups) - {"direct", "gateway"}) > 0:
        lines += ["", "工具召回的配对差值（相对“网关（不加提示）”，配对 bootstrap 95% 区间）：", ""]
        for g in groups:
            if g in ("direct", "gateway"):
                continue
            m, lo, hi = paired_ci([x["recall"] - y["recall"] for x, y in zip(sc[g], sc["gateway"])])
            a_ = statistics.mean(x["all"] for x in sc[g]) - statistics.mean(x["all"] for x in sc["gateway"])
            lines.append(f"- {names[g]}：{m:+.3f} [{lo:+.3f}, {hi:+.3f}]；全部调用到 {a_:+.3f}")
    for g in groups:
        if g == "direct":
            continue
        s_ = sc[g]
        miss_first = [x for x in s_ if x["n_search"] and not x["first_cover"]]
        rec = [x for x in miss_first if x["all"] == 1.0]
        lines += ["", f"**{names[g]}：再检索能不能补回第一次漏掉的工具**", "",
                  f"- 第一次检索就覆盖了全部所需工具：{sum(x['first_cover'] for x in s_)}/{n}；所有检索合起来覆盖：{sum(x['any_cover'] for x in s_)}/{n}",
                  f"- 第一次没覆盖的 {len(miss_first)} 个任务里，最终把所需工具全部调用到的有 {len(rec)} 个",
                  f"- 平均每个任务检索 {statistics.mean(x['n_search'] for x in s_):.1f} 次；用了 decompose 的检索 {sum(x['decompose_used'] for x in s_)} 次；"
                  f"调用了检索结果里没出现过的工具名 {sum(x['unseen_calls'] for x in s_)} 次",
                  f"- top_k 取值分布：{dict(sorted(collections.Counter(k for x in s_ for k in x['top_k']).items(), key=lambda kv: str(kv[0])))}"]
        st = collections.Counter(x.get("status") for r in results[g] for x in r["trace"] if x["kind"] == "call")
        lines.append(f"- call_tool 返回状态：{dict(st)}")
        if any(x["hinted"] for x in s_):
            lines.append(f"- 调用后附带的工具：共 {sum(x['hinted'] for x in s_)} 个（其中没出现在检索结果里的所需工具 {sum(x['hinted_gt'] for x in s_)} 个）；"
                         f"Agent 调用了只在附带提示里出现过的工具 {sum(x['via_related'] for x in s_)} 个，其中所需工具 {sum(x['via_related_gt'] for x in s_)} 个")
    inv = collections.Counter((g, x.get("reason")) for g in groups for r in results[g] for x in r["trace"] if x["kind"] == "invalid")
    if inv:
        lines += ["", "无效调用原因：" + "；".join(f"{names[g]} {why} {c} 次" for (g, why), c in sorted(inv.items()))]
    lines += ["", "参照：单轮选工具实验（同一模型，一次性给出要用的工具名）的选择召回为全量 0.494、网关检索前 10 个 0.446，见 selection_eval.md。"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(main())
