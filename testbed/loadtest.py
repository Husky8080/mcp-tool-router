"""网关压测：N 个并发 MCP 会话（真实 Streamable HTTP 客户端）在固定时长内闭环循环调用，统计吞吐、延迟分位和错误。

用法：
  python loadtest.py <网关 URL> <all_annotations.json> <tools.json> <输出.json> --scenario <场景> --conc 1,4,8 --secs 30 [--key K]
场景：
  search       search_tools（检索服务正常时走向量召回 + 重排；检索服务停掉时走网关内的关键词降级）
  call_spread  call_tool，每个会话固定调用一个不同上游的只读工具（上游各自独立）
  call_same    call_tool，所有会话都调用同一个上游的同一个只读工具（看单个上游的瓶颈）
结果追加写到输出 JSON（一个场景 × 并发数一条）。每条记录前 2 秒算预热，不计入统计。
"""
import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "retrieval"))
from common import load_tasks, load_tools  # noqa: E402

WARMUP = 2.0
# 和网关 ToolHandlers.RISKY_VERBS 一致：压测只调用只读工具，不触发写操作确认
RISKY = re.compile(r"(^|[_\-.])(delete|remove|drop|destroy|send|post|publish|execute|exec|run|kill|transfer|pay|purchase|"
                   r"book|cancel|push|merge|overwrite|truncate|shutdown|reboot)([_\-.]|$)", re.I)


def pct(a, q):
    a = sorted(a)
    return a[min(len(a) - 1, int(q * len(a)))] if a else float("nan")


def readonly_tools(tools):
    """每个上游挑一个名字里没有写操作动词的工具。gateway-selftest 返回超长结果，不参与。"""
    out = {}
    for t in tools:
        if t["server"] not in out and t["server"] != "gateway-selftest" and not RISKY.search(t["name"]):
            out[t["server"]] = t["name"]
    return sorted(out.items())


async def user(url, headers, uid, conc, state, make_call, samples):
    async with streamablehttp_client(url, headers=headers) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            state["ready"] += 1
            await state["go"].wait()
            i = uid
            while time.perf_counter() < state["deadline"]:
                tool, args, gt = make_call(uid, i)
                i += conc
                t0 = time.perf_counter()
                rec, rer = None, None
                try:
                    rr = await s.call_tool(tool, args)
                    ok = not rr.isError
                    sc = rr.structuredContent or {}
                    deg = bool(sc.get("degraded"))
                    rer = sc.get("reranked")
                    if gt:
                        rec = len(gt & {x["tool"] for x in sc.get("tools", [])}) / len(gt)
                    err = None if ok else "".join(getattr(c, "text", "") for c in rr.content)[:120]
                except Exception as e:  # noqa: BLE001
                    ok, deg, err = False, False, f"{type(e).__name__}: {e}"[:120]
                samples.append((t0, (time.perf_counter() - t0) * 1000, ok, deg, err, rec, rer))


async def run_one(url, headers, conc, secs, make_call):
    state = {"ready": 0, "go": asyncio.Event(), "deadline": 0.0}
    samples = []
    tasks = [asyncio.create_task(user(url, headers, u, conc, state, make_call, samples)) for u in range(conc)]
    while state["ready"] < conc:
        await asyncio.sleep(0.05)
        bad = [t for t in tasks if t.done() and t.exception()]
        if bad:
            raise bad[0].exception()
    t_start = time.perf_counter()
    state["deadline"] = t_start + WARMUP + secs
    state["go"].set()
    await asyncio.gather(*tasks)
    kept = [x for x in samples if x[0] >= t_start + WARMUP]
    lat = [x[1] for x in kept]
    errs = [x[4] for x in kept if not x[2]]
    return {"conc": conc, "secs": secs, "requests": len(kept), "qps": round(len(kept) / secs, 1),
            "ok": len(kept) - len(errs), "errors": len(errs), "error_examples": sorted(set(errs))[:3],
            "degraded": sum(x[3] for x in kept), "no_rerank": sum(1 for x in kept if x[6] is False and not x[3]),
            "recall5": round(statistics.mean(x[5] for x in kept if x[5] is not None), 3) if any(x[5] is not None for x in kept) else None,
            "p50": round(pct(lat, 0.5), 1), "p95": round(pct(lat, 0.95), 1), "p99": round(pct(lat, 0.99), 1),
            "mean": round(statistics.mean(lat), 1) if lat else None}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("ann")
    ap.add_argument("tools")
    ap.add_argument("out")
    ap.add_argument("--scenario", required=True, choices=["search", "call_spread", "call_same"])
    ap.add_argument("--conc", default="1,4,8,16")
    ap.add_argument("--secs", type=float, default=30)
    ap.add_argument("--key", default="")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    headers = {"Authorization": f"Bearer {a.key}"} if a.key else None
    tools = load_tools(a.tools)
    tasks = load_tasks(a.ann, {t["name"] for t in tools})
    ro = readonly_tools(tools)
    if a.scenario != "search":  # 先逐个试调一次，去掉被准入隔离或调用失败的工具
        async with streamablehttp_client(a.url, headers=headers) as (r, w, _):
            async with ClientSession(r, w) as s:
                await s.initialize()
                good = []
                for server, tool in ro:
                    rr = await s.call_tool("call_tool", {"server": server, "tool": tool, "arguments": {}})
                    if not rr.isError:
                        good.append((server, tool))
        print(f"可用的只读调用目标 {len(good)}/{len(ro)}", flush=True)
        ro = good

    def make_call(uid, i):
        if a.scenario == "search":
            t = tasks[i % len(tasks)]
            return "search_tools", {"query": t["query"], "top_k": 5}, set(t["gt"])
        server, tool = ro[0] if a.scenario == "call_same" else ro[uid % len(ro)]
        return "call_tool", {"server": server, "tool": tool, "arguments": {"q": f"load {i}"}}, None

    out = Path(a.out)
    rows = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    for c in map(int, a.conc.split(",")):
        r = await run_one(a.url, headers, c, a.secs, make_call)
        r.update({"scenario": a.scenario, "label": a.label})
        print(json.dumps(r, ensure_ascii=False), flush=True)
        rows.append(r)
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
