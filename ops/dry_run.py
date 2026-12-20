"""不花钱的预演：用固定步骤的假模型跑一遍评测的全部组合，检查流程能走通，并估算真模型要花多少钱。

python ops/dry_run.py <现场目录> [--conditions ...] [--arms ...] [--repeats 2]
"""
import argparse
import asyncio
import json
from pathlib import Path

import tiktoken

from evaluate import CONDITIONS, ROOT, conclusion_tool, prepare, run_one
from agent_eval import PRICE          # evaluate 已经把 testbed 加进搜索路径

STEPS = [("platform", "list_tasks", {"limit": 10}), ("logs", "read_log", {"name": "platform-8270", "lines": 40}), ("logs", "read_log", {"name": "worker-node-a", "lines": 40}),
         ("code", "search_code", {"text": "WAITING"}), ("code", "read_code", {"file": "WorkerService.java", "start": 60})]
OLD_STEPS = [("platform", "get_overview", {}), ("infra", "check_services", {}), ("platform", "get_changes", {}), ("code", "list_commits", {})]        # 旧版没有启动时的统一查询
ENC = tiktoken.get_encoding("cl100k_base")
OUTPUT_PER_TURN, OUTPUT_FINAL = 120, 500         # 每一步和最后结论大约输出多少 token


def fake_model(arm, usage):
    plan = [(f"{g}_{t}", a) for g, t, a in STEPS]
    if arm == "old":
        plan = [("search_tools", {"query": "查看平台状态"}), *(("call_tool", {"server": g, "tool": t, "arguments": a}) for g, t, a in OLD_STEPS + STEPS)]
    plan.append(("submit_conclusion", {"verdict": "uncertain", "code": "OTHER", "target": "", "root_cause": "[OTHER] 预演", "claims": [], "fix": "", "verify": "", "suggestion": "",
                                       "symptom": {"statement": "预演", "cite": "E1:1"}, "impact": ""}))
    last = [0]

    async def chat(messages, tools):
        if tools[0]["function"]["name"] == "answer":
            usage["miss"] += len(ENC.encode(json.dumps(messages, ensure_ascii=False)))
            usage["out"] += 30
            return {"content": "", "tool_calls": [{"id": "r", "name": "answer", "arguments": '{"relation": "证实", "why": ""}'}]}
        n = len(ENC.encode(json.dumps([tools, messages], ensure_ascii=False)))
        usage["hit"] += last[0]
        usage["miss"] += n - last[0]
        usage["out"] += OUTPUT_FINAL if len(plan) == 1 else OUTPUT_PER_TURN
        last[0] = n
        name, args = plan.pop(0)
        return {"content": "", "tool_calls": [{"id": "c", "name": name, "arguments": json.dumps(args)}]}
    return chat


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("cases", type=Path)
    p.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    p.add_argument("--arms", nargs="*", default=["direct", "gateway"])
    p.add_argument("--repeats", type=int, default=2)
    a = p.parse_args()
    work = ROOT / "run" / "ops-dry"
    names = sorted(x.name for x in a.cases.iterdir())
    tool = await conclusion_tool(prepare(a.cases / names[0], "normal", work / "tool"), work / "tool", 8390)
    jobs = [(c, cond, arm) for c in names for cond in a.conditions for arm in a.arms]
    total, failed = {arm: 0.0 for arm in a.arms}, 0

    async def worker(n):
        nonlocal failed
        while jobs:
            case, condition, arm = jobs.pop()
            usage = {"hit": 0, "miss": 0, "out": 0}
            r = await run_one(fake_model(arm, usage), a.cases / case, condition, arm, work / f"w{n}", 8400 + n, tool)
            total[arm] += sum(usage[k] * PRICE[k] for k in usage) / 1e6
            failed += r["final"] is None
    async with asyncio.TaskGroup() as group:        # 有一个出错就全部取消，网关会跟着退出，不留在后台
        for n in range(4):
            group.create_task(worker(n))
    runs = len(names) * len(a.conditions)
    for arm in a.arms:
        print(f"{arm}：每次约 {total[arm] / runs:.4f} 元")
    print(f"{runs * len(a.arms)} 种组合，没走完的 {failed} 个；真模型每种跑 {a.repeats} 次约 {sum(total.values()) * a.repeats:.2f} 元（闲时价）")


if __name__ == "__main__":
    asyncio.run(main())
