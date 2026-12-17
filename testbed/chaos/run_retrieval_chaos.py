"""检索服务故障与网关重启演练（方案见 PROTOCOL.md 的 B3）。需要 scripts/serve_sim.sh start 已经拉起服务。

  python testbed/chaos/run_retrieval_chaos.py tool <输出.json>   工具层：不调用模型；结束时检索服务和网关都恢复正常
  python testbed/chaos/run_retrieval_chaos.py agent <输出前缀>   Agent 闭环：6 张卡，检索服务卡住（调用 DeepSeek，只在闲时跑）

环境变量 JAR：重启网关时用哪个 jar。
"""
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "testbed"))
sys.path.insert(0, str(ROOT / "testbed" / "chaos"))
import agent_eval as ae  # noqa: E402
from run_chaos import TOOL, off_peak, one_call, session, waited  # noqa: E402

RUN = ROOT / "run" / "sim"
MODELS = "/root/autodl-tmp/models"
JAR = os.environ.get("JAR", "gateway/target/mcp-tool-router-gateway-0.1.0.jar")
QUERIES = ["search arxiv papers", "read a local file", "get weather forecast", "take a screenshot of a web page", "query stock price"]


def pid(name):
    return int((RUN / f"{name}.pid").read_text())


def get(url, timeout=2):
    try:
        return json.load(urllib.request.urlopen(url, timeout=timeout))
    except Exception:
        return None


async def search(s, q, decompose=False):
    t = time.perf_counter()
    r = await s.call_tool("search_tools", {"query": q, "top_k": 5, "decompose": decompose})
    sc = r.structuredContent or {}
    return {"seconds": round(time.perf_counter() - t, 2), "n": len(sc.get("tools", [])), "degraded": bool(sc.get("degraded")),
            "note": "暂不可用" in ae.text_of(r) or "降级" in ae.text_of(r), "tools": [x.get("tool") for x in sc.get("tools", [])]}


async def probe(s, decompose=0):
    out = {"search": [await search(s, q) for q in QUERIES],
           "search_decompose": [await search(s, q, True) for q in QUERIES[:decompose]],
           "call": []}
    for _ in range(3):
        c = await one_call(s, *TOOL)
        out["call"].append({k: c[k] for k in ("seconds", "is_error")})
    return out


def show(name, d):
    f = lambda xs: " ".join(f"{x['seconds']}{'降' if x.get('degraded') else ''}" for x in xs)  # noqa: E731
    print(f"{name}：检索 {f(d['search'])} | 分解 {f(d['search_decompose'])} | 调用 {f(d['call'])}", flush=True)


def start_router():
    env = dict(os.environ, DECOMPOSE="1", EMBED_MODEL=f"{MODELS}/Qwen__Qwen3-Embedding-0.6B", RERANK_MODEL=f"{MODELS}/BAAI__bge-reranker-v2-m3",
               DEVICE="cuda", CACHE_DIR=str(ROOT / "run" / "vec_cache"))
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8090"], cwd=ROOT / "router-service",
                         env=env, stdout=open(RUN / "router.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    (RUN / "router.pid").write_text(str(p.pid))


def start_gateway():
    env = dict(os.environ, UPSTREAMS_FILE=str(ROOT / "run" / "upstreams.json"), GUARD_PIN_FILE=str(RUN / "guard-pins.json"),
               AUDIT_FILE=str(RUN / "audit.jsonl"), LANG="C.UTF-8", LC_ALL="C.UTF-8")
    p = subprocess.Popen(["java", "-jar", JAR, "--router.search.related-on-call=3"], cwd=ROOT, env=env, stdout=open(RUN / "gateway.log", "a"),
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    (RUN / "gateway.pid").write_text(str(p.pid))


async def wait(cond, limit=240, step=0.5):
    t = time.perf_counter()
    while time.perf_counter() - t < limit:
        if cond():
            return round(time.perf_counter() - t, 1)
        await asyncio.sleep(step)
    return None


async def tool_level(out):
    res = {}

    def save():
        Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    total = get("http://127.0.0.1:8080/healthz")["tools"]

    async def run(s):
        await asyncio.sleep(20)   # 上一组刚解除“卡住”，等检索服务处理完积压再测基线（修复前那次没等，基线前 3 次偏慢）
        res["base"] = await probe(s, 2)
        show("正常", res["base"])
        want = {q: x["tools"] for q, x in zip(QUERIES, res["base"]["search"])}
        os.kill(pid("router"), signal.SIGSTOP)
        try:
            res["R2_stuck"] = await probe(s, 2)
        finally:
            os.kill(pid("router"), signal.SIGCONT)
        show("R2 卡住", res["R2_stuck"])
        await asyncio.sleep(20)
        os.kill(pid("router"), signal.SIGKILL)
        await asyncio.sleep(1)
        res["R1_down"] = await probe(s, 0)
        show("R1 宕机", res["R1_down"])
        save()
        start_router()
        up = await wait(lambda: get("http://127.0.0.1:8090/health"))
        t0, rows = time.perf_counter(), []
        while time.perf_counter() - t0 < 120:
            q = QUERIES[len(rows) % len(QUERIES)]
            x = await search(s, q)
            n = (get("http://127.0.0.1:8090/v1/stats") or {}).get("tools", 0)
            x.update(at=round(time.perf_counter() - t0, 1), indexed=n, same_as_base=x["tools"] == want[q])
            rows.append(x)
            if n >= total and len(rows) > 3 and not x["degraded"]:
                break
            await asyncio.sleep(2)
        silent = [x for x in rows if not x["degraded"] and x["indexed"] < total]
        res["R3_restart"] = {"router_start_seconds": up, "rows": rows, "silent_incomplete": len(silent), "silent_empty": sum(x["n"] == 0 for x in silent)}
        print(f"R3 重启：服务 {up}s 后可用，索引在可用后 {rows[-1]['at']}s 补齐；期间 {len(rows)} 次检索，{len(silent)} 次索引不全却没标降级"
              f"（其中 {res['R3_restart']['silent_empty']} 次返回空）", flush=True)
        save()
        # 网关重启，客户端会话不断开
        pins = (RUN / "guard-pins.json").read_bytes()
        lines = sum(1 for _ in open(RUN / "audit.jsonl", encoding="utf-8"))
        os.kill(pid("gateway"), signal.SIGKILL)
        await asyncio.sleep(1)
        start_gateway()
        back = await wait(lambda: ((get("http://127.0.0.1:8080/stats") or {}).get("upstreams") or {}).get("up") == 70)
        same_pins = json.loads(pins) == json.loads((RUN / "guard-pins.json").read_bytes())
        bad = 0
        for ln in open(RUN / "audit.jsonl", encoding="utf-8"):
            try:
                json.loads(ln)
            except ValueError:
                bad += 1
        res["G1"] = {"back_seconds": back, "pins_same": same_pins, "audit_lines_before": lines, "audit_bad_lines": bad}
        t = time.perf_counter()
        try:
            r = await asyncio.wait_for(one_call(s, *TOOL), 45)
            res["G1"]["old_session"] = {"seconds": r["seconds"], "is_error": r["is_error"], "text": r["text"]}
        except BaseException as e:  # 会话失效时客户端可能抛异常，也可能一直等
            res["G1"]["old_session"] = {"seconds": round(time.perf_counter() - t, 1), "exception": repr(e)[:300]}
        print("G1 网关重启：", json.dumps(res["G1"], ensure_ascii=False)[:600], flush=True)
        save()

    try:
        await session(run)
    except BaseException as e:
        print("会话关闭时的异常（网关重启后属正常）：", repr(e)[:200], flush=True)
    save()
    res["G1"]["new_session"] = await session(lambda s: one_call(s, *TOOL))
    print("G1 新会话：", res["G1"]["new_session"]["is_error"], res["G1"]["new_session"]["seconds"], flush=True)
    save()


async def agent_level(prefix):
    os.environ["SIM_PROMPT"] = "v2"
    import sim_session as ss
    out, rows = ss.STATE / f"{prefix}.json", []
    if out.exists():
        rows = json.loads(out.read_text(encoding="utf-8"))
    os.kill(pid("router"), signal.SIGSTOP)
    try:
        for c in (1, 3, 5, 7, 10, 11):
            if any(r["card"] == c for r in rows):
                continue
            if not off_peak():
                print("到高峰时段，停", flush=True)
                return
            base = json.loads((ss.STATE / f"r{c:02d}.json").read_text(encoding="utf-8"))
            st = {"name": f"{prefix}_{c:02d}", "card": c, "gt": base["gt"], "msgs": [base["msgs"][0]], "trace": [], "turns": []}
            await ss.agent_turn(st, base["turns"][0]["user"])
            t = st["turns"][0]
            gt = set(base["gt"])
            first = [x for x in base["trace"] if x["turn"] == 0]
            hit = lambda tr: len(gt & {x["tool"] for x in tr if x["kind"] == "call" and x.get("status") in ("ok", "server_corrected")})  # noqa: E731
            row = {"card": c, "wall": waited(t), "wall_base": waited(base["turns"][0]), "wall_raw": t["wall_seconds"], "usage": t["usage"], "steps": t["steps"],
                   "searches": sum(x["kind"] == "search" for x in st["trace"]), "calls": sum(x["kind"] == "call" for x in st["trace"]),
                   "degraded": sum(bool(x.get("degraded")) for x in st["trace"]), "gt_hit": hit(st["trace"]), "gt_hit_base": hit(first), "gt": len(gt),
                   "cost": ae.cost_of(t["usage"]), "reply": t["reply"], "trace": st["trace"]}
            rows.append(row)
            out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            print("卡", c, f"等待 {row['wall']}s（正常 {row['wall_base']}s）步数 {row['steps']} 检索 {row['searches']}（降级 {row['degraded']}）调用 {row['calls']}",
                  f"标准工具 {row['gt_hit']}/{row['gt']}（正常 {row['gt_hit_base']}）¥{row['cost']:.4f}", flush=True)
    finally:
        os.kill(pid("router"), signal.SIGCONT)
    print(f"合计 ¥{sum(r['cost'] for r in rows):.3f}")


if __name__ == "__main__":
    asyncio.run({"tool": tool_level, "agent": agent_level}[sys.argv[1]](sys.argv[2]))
