"""模拟用户多轮会话：Claude 扮演用户，按用户卡和网关后面的 DeepSeek Agent 用中文多轮对话。方案见 testbed/sim_users/PROTOCOL.md。

每次调用只推进一轮：发出用户这句话，Agent 通过网关检索、调用工具，直到给出文字回复（最多 15 步）。会话状态存在
run/sim/<会话名>.json，所以“用户”可以读完回复再决定下一句。只打印 Agent 的回复，轨迹只存文件，不给“用户”看。

  python testbed/sim_session.py start <会话名> <卡片号> "<用户的话>"
  python testbed/sim_session.py reply <会话名> "<用户的话>"
  python testbed/sim_session.py end <会话名> <评分 1-5> "<一句理由>"
  python testbed/sim_session.py report [输出.md] [会话名前缀]

环境变量 SIM_PROMPT=v2：start 时在系统提示词后加 agent_eval.RULES_V2（修复后的复测用），会话状态里记下用的是哪版。
"""
import asyncio
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "testbed"))
import agent_eval as ae  # noqa: E402

URL = "http://127.0.0.1:8080/mcp"
STATE = ROOT / "run" / "sim"
CARDS = {c["card"]: c for c in json.loads((ROOT / "testbed" / "sim_users" / "cards.json").read_text(encoding="utf-8"))}
ANN = ROOT / "data" / "raw" / "livemcpbench"
SINGLE = ROOT / "experiments" / "results" / "agent_eval_related.tasks.jsonl"   # 同配置的单轮英文结果，对照用
MAX_STEPS = 15
PATH_RE = re.compile(r"/root/[\w./-]+")


def load_task(idx):
    tools = ae.load_tools(str(ANN / "tools.json"))
    return ae.load_tasks(str(ANN / "all_annotations.json"), {t["name"] for t in tools})[idx]


async def agent_turn(state, text):
    llm = ae.LLM(STATE / "llm_cache")
    state["msgs"].append({"role": "user", "content": text})
    turn = len(state["turns"])
    usage, steps, out = defaultdict(float), 0, {"tool_calls": []}
    t0 = time.perf_counter()
    async with streamablehttp_client(URL, timeout=60, sse_read_timeout=600) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            spec = ae.gateway_spec((await s.list_tools()).tools)
            for _ in range(MAX_STEPS):
                out = await llm.chat(state["msgs"], spec, usage)
                steps += 1
                msg = {"role": "assistant", "content": out["content"]}
                if out["tool_calls"]:
                    msg["tool_calls"] = [{"id": tc["id"], "type": "function",
                                          "function": {"name": tc["name"], "arguments": tc["arguments"]}} for tc in out["tool_calls"]]
                state["msgs"].append(msg)
                if not out["tool_calls"]:
                    break
                for tc in out["tool_calls"]:
                    try:
                        args = json.loads(tc["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = None
                    ts = time.perf_counter()
                    if args is None:
                        result, rec = json.dumps({"error": "arguments is not valid JSON"}), {"kind": "invalid", "name": tc["name"]}
                    else:
                        result, rec = await ae.gateway_exec(s, tc["name"], args)
                    usage["tool_seconds"] += time.perf_counter() - ts
                    rec["turn"] = turn
                    rec["paths"] = sorted(set(PATH_RE.findall(json.dumps(args, ensure_ascii=False)))) if args else []
                    state["trace"].append(rec)
                    state["msgs"].append({"role": "tool", "tool_call_id": tc["id"], "content": result})
    reply = out["content"] if not out["tool_calls"] else "[Agent 达到 15 步上限，没有给出回复]"
    state["turns"].append({"user": text, "reply": reply, "steps": steps, "hit_max": bool(out["tool_calls"]),
                           "wall_seconds": round(time.perf_counter() - t0, 2), "usage": dict(usage)})
    return reply


def path_of(name):
    return STATE / f"{name}.json"


def save(state):
    path_of(state["name"]).write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


def unprompted_paths(st):
    """Agent 在调用里用了、但用户在那一轮之前从没说过的 /root 路径（编造路径）。"""
    said, bad = set(), []
    for i, t in enumerate(st["turns"]):
        said |= set(PATH_RE.findall(t["user"]))
        for x in st["trace"]:
            if x.get("turn") == i:
                bad += [p for p in x.get("paths", []) if not any(p.startswith(q) or q.startswith(p) for q in said)]
    return sorted(set(bad))


def english_turns(st):
    """回复基本是英文的轮数：汉字占字母和汉字总数不到 10%（中文用户卡，理应用中文回复）。"""
    n = 0
    for t in st["turns"]:
        cjk = len(re.findall(r"[\u4e00-\u9fff]", t["reply"]))
        lat = len(re.findall(r"[A-Za-z]", t["reply"]))
        n += cjk < 0.1 * (cjk + lat)
    return n


def report(out=None, prefix=""):
    single = {}
    for l in open(SINGLE, encoding="utf-8"):
        r = json.loads(l)
        if r["group"] == "gateway_related":
            single[r["id"]] = ae.score(r)["recall"]
    rows = []
    for f in sorted(STATE.glob(f"{prefix}*.json")):
        st = json.loads(f.read_text(encoding="utf-8"))
        if "card" not in st:
            continue
        sc = ae.score({"gt": st["gt"], "trace": st["trace"], "group": "gateway_related"})
        u = defaultdict(float)
        for t in st["turns"]:
            for k, v in t["usage"].items():
                u[k] += v
        rows.append({"card": st["card"], "name": st["name"], "user_turns": len(st["turns"]),
                     "asked": sum(t["reply"].rstrip().endswith(("?", "？")) for t in st["turns"]),
                     "steps": sum(t["steps"] for t in st["turns"]), "hit_max": sum(t["hit_max"] for t in st["turns"]),
                     "gt": len(st["gt"]), "hit": round(sc["recall"] * len(st["gt"])),
                     "single_hit": round(single.get(st["task_id"], float("nan")) * len(st["gt"])),
                     "unknown_tool": sum(x.get("status") == "unknown_tool" for x in st["trace"]),
                     "unprompted_paths": unprompted_paths(st), "english": english_turns(st),
                     "wait": [t["wall_seconds"] for t in st["turns"]], "cost": ae.cost_of(u),
                     "rating": st.get("rating"), "note": st.get("note", ""), "prompt": st.get("prompt", "v1")})
    rows.sort(key=lambda r: r["card"])
    lines = ["# 模拟用户多轮会话：结果", "",
             "Claude 按事先写好的用户卡扮演中文用户，和网关后面的 DeepSeek Agent 多轮对话（方案见 [PROTOCOL.md](PROTOCOL.md)）。"
             "这是**仿真评测**，不是真实用户数据；上游是模拟进程，只评调用轨迹，不评答案内容。", "",
             f"会话前缀 `{prefix or '全部'}`，系统提示词 {sorted({r.get('prompt', 'v1') for r in rows})}。", "",
             "| 卡 | 用户轮数 | Agent 反问 | Agent 步数 | 所需工具调到（多轮中文） | 同任务单轮英文 | 编造路径 | 英文回复轮数 | 每轮等待（秒） | 费用（元） | 用户评分 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['card']} | {r['user_turns']} | {r['asked']} | {r['steps']}{'（触顶）' if r['hit_max'] else ''} | "
                     f"{r['hit']}/{r['gt']} | {r['single_hit']}/{r['gt']} | {len(r['unprompted_paths'])} | {r['english']} | "
                     f"{' / '.join(f'{w:.0f}' for w in r['wait'])} | {r['cost']:.4f} | {r['rating'] or '—'} |")
    if rows:
        waits = [w for r in rows for w in r["wait"]]
        lines += ["", f"- 合计：所需工具调到 {sum(r['hit'] for r in rows)}/{sum(r['gt'] for r in rows)}"
                  f"（同任务单轮英文 {sum(r['single_hit'] for r in rows)}/{sum(r['gt'] for r in rows)}），"
                  f"全部调到的会话 {sum(r['hit'] == r['gt'] for r in rows)}/{len(rows)}",
                  f"- 每轮等待：中位数 {statistics.median(waits):.0f} 秒，最长 {max(waits):.0f} 秒；"
                  f"费用合计 ¥{sum(r['cost'] for r in rows):.3f}（闲时价）",
                  f"- 写错工具名（unknown_tool）：{sum(r['unknown_tool'] for r in rows)} 次；"
                  f"编造路径的会话：{sum(bool(r['unprompted_paths']) for r in rows)}/{len(rows)}；"
                  f"有英文回复的会话：{sum(r['english'] > 0 for r in rows)}/{len(rows)}（英文回复 {sum(r['english'] for r in rows)} 轮）",
                  "", "## 用户评分理由（模拟用户的主观感受）", ""]
        lines += [f"- 卡 {r['card']}（{r['rating'] or '—'} 分）：{r['note']}" for r in rows]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text, encoding="utf-8")
    print(text)


def main():
    cmd = sys.argv[1]
    STATE.mkdir(parents=True, exist_ok=True)
    if cmd == "report":
        return report(sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 else "")
    name = sys.argv[2]
    if cmd == "start":
        card = CARDS[int(sys.argv[3])]
        task = load_task(card["task_idx"])
        if path_of(name).exists():
            raise SystemExit(f"会话 {name} 已存在")
        import os
        pv = os.environ.get("SIM_PROMPT", "v1")
        system = ae.SYSTEM + (ae.RULES_V2 if pv == "v2" else "")
        state = {"name": name, "card": card["card"], "task_id": task["id"], "gt": task["gt"], "prompt": pv,
                 "msgs": [{"role": "system", "content": system}], "trace": [], "turns": []}
        text = sys.argv[4]
    elif cmd == "reply":
        state = json.loads(path_of(name).read_text(encoding="utf-8"))
        text = sys.argv[3]
    elif cmd == "end":
        state = json.loads(path_of(name).read_text(encoding="utf-8"))
        state["rating"], state["note"] = int(sys.argv[3]), sys.argv[4]
        save(state)
        print("ended", name)
        return
    else:
        raise SystemExit(__doc__)
    reply = asyncio.run(agent_turn(state, text))
    save(state)
    t = state["turns"][-1]
    print(f"[第 {len(state['turns'])} 轮，Agent {t['steps']} 步，用时 {t['wall_seconds']:.0f} 秒]\n{reply}")


if __name__ == "__main__":
    main()
