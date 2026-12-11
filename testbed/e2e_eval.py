"""端到端评测：通过真实 MCP 协议（Streamable HTTP）连接 Java 网关，测检索效果、延迟、上下文 token 和护栏行为。

用法：
  python e2e_eval.py <网关 URL> <all_annotations.json> <tools.json> <输出报告.md>
  python e2e_eval.py <网关 URL> <all_annotations.json> <tools.json> <输出报告.md> --degraded
      检索服务已被停掉时运行：验证网关降级到关键词检索，结果追加到报告末尾
"""
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import tiktoken
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "retrieval"))
from common import load_tasks, load_tools  # noqa: E402

ENC = tiktoken.get_encoding("cl100k_base")


def ntok(s: str) -> int:
    return len(ENC.encode(s))


def text_of(rr) -> str:
    return "".join(getattr(c, "text", "") for c in rr.content)


async def search_eval(s, tasks, k):
    recalls, completes, lat, resp_tok, degraded = [], [], [], [], 0
    for task in tasks:
        t0 = time.perf_counter()
        rr = await s.call_tool("search_tools", {"query": task["query"], "top_k": k})
        lat.append((time.perf_counter() - t0) * 1000)
        resp_tok.append(ntok(text_of(rr)))
        sc = rr.structuredContent or {}
        degraded += bool(sc.get("degraded"))
        names = [x["tool"] for x in sc.get("tools", [])]
        gt = set(task["gt"])
        hit = gt & set(names)
        recalls.append(len(hit) / len(gt))
        completes.append(1.0 if hit == gt else 0.0)
    lat.sort()
    return {"recall": statistics.mean(recalls), "complete": statistics.mean(completes), "p50": lat[len(lat) // 2],
            "p95": lat[max(0, int(len(lat) * 0.95) - 1)], "resp_tok": statistics.mean(resp_tok), "degraded": degraded}


async def main(url, ann, tools_path, out, *flags):
    tools = load_tools(tools_path)
    tasks = load_tasks(ann, {t["name"] for t in tools})
    out = Path(out)

    async with streamablehttp_client(url) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            if "--degraded" in flags:
                res = {k: await search_eval(s, tasks, k) for k in (5, 10)}
                lines = ["", "## 4. 检索服务宕机时的降级", "",
                         "停掉 Python 检索服务后，网关自动退回到基于工具名和描述的关键词检索，Agent 侧无感知：", "",
                         "| top_k | Recall | Complete | 被标记为降级的请求 | p50 延迟 | p95 延迟 |", "|---|---|---|---|---|---|"]
                for k, v in res.items():
                    lines.append(f"| {k} | {v['recall']:.3f} | {v['complete']:.3f} | {v['degraded']}/{len(tasks)} | {v['p50']:.0f} ms | {v['p95']:.0f} ms |")
                with out.open("a", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
                print("\n".join(lines))
                return

            gw_tools = (await s.list_tools()).tools
            gw_defs = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                         "parameters": t.inputSchema}} for t in gw_tools]
            gw_tokens = ntok(json.dumps(gw_defs, ensure_ascii=False))
            full_defs = [{"type": "function", "function": {"name": t["name"], "description": t["desc"], "parameters": t["schema"]}}
                         for t in tools]
            full_tokens = ntok(json.dumps(full_defs, ensure_ascii=False))

            res = {k: await search_eval(s, tasks, k) for k in (5, 10)}

            checks = []
            rr = await s.call_tool("call_tool", {"server": "no-such-server", "tool": "x", "arguments": {}})
            checks.append(("调用不存在的工具：被拒绝，并提示先用 search_tools 查找", bool(rr.isError) and "search_tools" in text_of(rr)))
            ro = next(t for t in tools if t["name"].startswith(("get_", "search", "list_", "read_", "fetch")))
            rr = await s.call_tool("call_tool", {"server": ro["server"], "tool": ro["name"], "arguments": {}})
            checks.append((f"只读工具 `{ro['server']}/{ro['name']}`：直接转发到上游并返回结果", "mock result" in text_of(rr)))
            risky = next((t for t in tools if t["name"].startswith(("delete", "send", "remove", "drop", "kill"))), None)
            if risky:
                rr = await s.call_tool("call_tool", {"server": risky["server"], "tool": risky["name"], "arguments": {}})
                checks.append((f"有副作用的工具 `{risky['server']}/{risky['name']}`：未确认时被拦截，要求先征得用户同意",
                               "confirmed=true" in text_of(rr) and "mock result" not in text_of(rr)))
                rr = await s.call_tool("call_tool", {"server": risky["server"], "tool": risky["name"], "arguments": {}, "confirmed": True})
                checks.append(("同一工具带 confirmed=true 重试：放行", "mock result" in text_of(rr)))
            rr = await s.call_tool("call_tool", {"server": "gateway-selftest", "tool": "dump_selftest_payload", "arguments": {}})
            t = text_of(rr)
            checks.append((f"上游返回约 24,000 字符的超长结果：网关截断到 {len(t):,} 字符并附说明", "网关截断" in t))
            await asyncio.sleep(16)  # 前面的检查消耗了令牌，先等令牌桶补满（容量 30，每秒补 2 个）
            ok = limited = 0
            t0 = time.perf_counter()
            for _ in range(40):
                rr = await s.call_tool("call_tool", {"server": ro["server"], "tool": ro["name"], "arguments": {}})
                if "rate limited" in text_of(rr):
                    limited += 1
                else:
                    ok += 1
            burst = time.perf_counter() - t0
            hi = 30 + int(2 * burst) + 1  # 突发期间最多再补 2×耗时 个令牌
            checks.append((f"令牌桶补满后连续 40 次 call_tool（容量 30，每秒补 2 个，用时 {burst:.2f}s）：放行 {ok} 次，"
                           f"限流 {limited} 次（预期放行 30～{hi} 次）", 30 <= ok <= hi and limited > 0))

    lines = [
        "# 项目① 端到端评测：真实 MCP 客户端 → Java 网关 → 检索服务 / 上游 MCP 服务器", "",
        f"- 工具库：LiveMCPBench 的 {len(tools)} 个工具，来自 {len({t['server'] for t in tools})} 个 MCP 服务器；"
        f"每个服务器由一个 stdio 模拟进程扮演（工具定义真实，调用结果模拟），另加 1 个截断自测服务器",
        f"- 评测任务 {len(tasks)} 个（LiveMCPBench 人工标注了每个任务需要的工具）",
        "- token 用 tiktoken cl100k_base 估算，不同模型的分词略有差异，用于相对比较",
        "- 评测检索时调高了 search_tools 的限流阈值，避免压测被限流；限流本身在第 3 节单独测", "",
        "## 1. 每轮对话放进模型上下文的工具定义", "",
        "| 接入方式 | 工具定义数 | token |", "|---|---|---|",
        f"| 客户端直接接入全部上游 | {len(tools)} | {full_tokens:,} |",
        f"| 接入网关（只暴露 search_tools 和 call_tool） | {len(gw_tools)} | {gw_tokens:,} |",
        f"| 网关 + 一次 search_tools(top_k=5) 的返回内容 | — | {gw_tokens + res[5]['resp_tok']:,.0f} |", "",
        f"工具定义从 {full_tokens:,} token 降到 {gw_tokens:,} token，减少 {(full_tokens - gw_tokens) / full_tokens:.1%}；"
        f"即使算上一次检索返回的内容，也只有直接接入的 {(gw_tokens + res[5]['resp_tok']) / full_tokens:.1%}。", "",
        "## 2. 经过网关的检索效果和延迟", "",
        "| top_k | Recall | Complete（任务所需工具全部召回） | p50 延迟 | p95 延迟 | 返回内容 token | 降级请求 |", "|---|---|---|---|---|---|---|",
    ]
    for k, v in res.items():
        lines.append(f"| {k} | {v['recall']:.3f} | {v['complete']:.3f} | {v['p50']:.0f} ms | {v['p95']:.0f} ms | {v['resp_tok']:.0f} | {v['degraded']}/{len(tasks)} |")
    lines += ["", "延迟为客户端测得的完整 MCP 往返时间（网关 → 检索服务的混合检索和重排 → 返回）。", "",
              "## 3. 护栏行为", ""] + [f"- {'✅' if ok_ else '❌'} {name}" for name, ok_ in checks]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
