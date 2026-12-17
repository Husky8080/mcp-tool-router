"""上游混沌演练（方案见 PROTOCOL.md）。需要 scripts/serve_sim.sh start 已经把网关拉起来。

  python testbed/chaos/run_chaos.py tool <输出.json>            工具层：不调用模型
  python testbed/chaos/run_chaos.py agent <输出前缀>            Agent 闭环：6 张卡 × hang / crash（调用 DeepSeek，只在闲时跑）
"""
import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "testbed"))
from mcp import ClientSession  # noqa: E402
from mcp.client.streamable_http import streamablehttp_client  # noqa: E402

import agent_eval as ae  # noqa: E402

URL = "http://127.0.0.1:8080/mcp"
FAULTS = ROOT / "run" / "faults.json"
TOOL = ("mcp-simple-arxiv", "get_paper_data", {"paper_id": "2203.12277"})


def set_faults(d):
    if d:
        FAULTS.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    else:
        FAULTS.unlink(missing_ok=True)


def breaker(server):
    for x in json.load(urllib.request.urlopen("http://127.0.0.1:8080/stats", timeout=5))["upstreams"]["detail"]:
        if x["name"] == server:
            return {"status": x["status"], "breaker": x["breaker"]}
    return {}


async def session(fn):
    async with streamablehttp_client(URL, timeout=60, sse_read_timeout=600) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            return await fn(s)


async def one_call(s, server, tool, args):
    t = time.perf_counter()
    r = await s.call_tool("call_tool", {"server": server, "tool": tool, "arguments": args})
    txt = ae.text_of(r)
    return {"seconds": round(time.perf_counter() - t, 2), "is_error": bool(r.isError), "chars": len(txt), "text": txt[:300]}


async def until_ok(s, limit=150):
    t = time.perf_counter()
    while time.perf_counter() - t < limit:
        c = await one_call(s, *TOOL)
        if not c["is_error"]:
            return round(time.perf_counter() - t, 1)
        await asyncio.sleep(1)
    return None


async def tool_level(out):
    res = {}

    async def run(s):
        for mode in ("slow", "error", "big", "hang", "crash"):
            set_faults({TOOL[0]: {"mode": mode}})
            calls = []
            for _ in range(7):
                c = await one_call(s, *TOOL)
                c["after"] = breaker(TOOL[0])
                calls.append(c)
                await asyncio.sleep(0.6)
            set_faults(None)
            res[mode] = {"calls": calls, "recover_seconds": await until_ok(s)}
            print(mode, [(c["seconds"], "E" if c["is_error"] else "ok", c["after"].get("breaker"), c["after"].get("status")) for c in calls],
                  "恢复", res[mode]["recover_seconds"], "s", flush=True)
            print("   最后一次返回：", calls[-1]["text"][:200].replace("\n", " "), flush=True)
            await asyncio.sleep(2)
    try:
        await session(run)
    finally:
        set_faults(None)
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def waited(turn):
    """用户等了多久 = 工具耗时 + 模型耗时。命中缓存的模型调用按当时实测的耗时算，否则重复的请求会显得不花时间。"""
    u = turn["usage"]
    return round(u.get("tool_seconds", 0) + u.get("llm_seconds", 0), 2)


def off_peak():
    """DeepSeek 高峰（工作日 9–12、14–18 点，北京时间）价格翻倍，不跑；留 2 分钟余量。"""
    from datetime import datetime, timedelta, timezone
    t = datetime.now(timezone(timedelta(hours=8)))
    m = t.hour * 60 + t.minute
    return t.weekday() >= 5 or not (9 * 60 - 2 <= m < 12 * 60 or 14 * 60 - 2 <= m < 18 * 60)


async def agent_level(prefix):
    import os
    os.environ["SIM_PROMPT"] = "v2"
    import sim_session as ss
    cards = [1, 3, 5, 7, 10, 11]
    owners = {}
    for t in ae.load_tools(str(ss.ANN / "tools.json")):
        owners.setdefault(t["name"], set()).add(t["server"])
    out_file = ss.STATE / f"{prefix}.json"
    rows = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else []
    try:
        for mode in ("hang", "crash"):
            for c in cards:
                if any(r["mode"] == mode and r["card"] == c for r in rows):
                    continue   # 断点续跑
                if not off_peak():
                    print("到高峰时段，停；闲时重跑会接着做", flush=True)
                    return
                base = json.loads((ss.STATE / f"r{c:02d}.json").read_text(encoding="utf-8"))
                first = {x["server"] for x in base["trace"] if x["kind"] == "call" and x["turn"] == 0}
                down = sorted({o for g in base["gt"] for o in owners.get(g, ()) if o in first or len(owners[g]) == 1} - {"Filesystem MCP Server"})
                st = {"name": f"{prefix}_{mode}_{c:02d}", "card": c, "gt": base["gt"], "msgs": [base["msgs"][0]], "trace": [], "turns": []}
                set_faults({d: {"mode": mode} for d in down})
                await ss.agent_turn(st, base["turns"][0]["user"])
                set_faults(None)
                t = st["turns"][0]
                # Agent 写的服务器名可能是缩写，按归一化后互相包含来认
                norm = lambda n: "".join(ch for ch in (n or "").lower() if ch.isalnum())  # noqa: E731
                bad = sum(x["kind"] == "call" and any(norm(x.get("server")) and (norm(x.get("server")) in norm(d) or norm(d) in norm(x.get("server")))
                                                      for d in down) for x in st["trace"])
                row = {"mode": mode, "card": c, "down": down, "wall": waited(t), "wall_base": waited(base["turns"][0]), "wall_raw": t["wall_seconds"],
                       "usage": t["usage"],
                       "steps": t["steps"], "calls_to_down": bad,
                       "calls_other": sum(x["kind"] == "call" for x in st["trace"]) - bad,
                       "cost": ae.cost_of(t["usage"]), "reply": t["reply"], "trace": st["trace"],
                       "tool_texts": [m["content"][:600] for m in st["msgs"] if m["role"] == "tool"]}
                rows.append(row)
                out_file.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
                print(mode, "卡", c, "故障", down, f"等待 {row['wall']}s（无故障 {row['wall_base']}s）", "步数", row["steps"],
                      "调故障服务器", bad, "次，其他", row["calls_other"], "次", f"¥{row['cost']:.4f}", flush=True)
                # 等上游重连，再用下面的 warm 把熔断器试探到关闭，避免影响下一张卡（熔断器要有请求进来才会半开，干等不会关）
                for _ in range(60):
                    if all(breaker(d).get("status") == "up" for d in down):
                        break
                    await asyncio.sleep(2)

                async def warm(s):
                    for d in down:
                        for _ in range(40):
                            tools = [t["name"] for t in ae.load_tools(str(ss.ANN / "tools.json")) if t["server"] == d]
                            r = await one_call(s, d, tools[0], {})
                            if not r["is_error"]:
                                break
                            await asyncio.sleep(1.5)
                await session(warm)
    finally:
        set_faults(None)
    print(f"合计 ¥{sum(r['cost'] for r in rows):.3f}；等待中位数 {sorted(r['wall'] for r in rows)[len(rows) // 2]}s")


if __name__ == "__main__":
    asyncio.run({"tool": tool_level, "agent": agent_level}[sys.argv[1]](sys.argv[2]))
