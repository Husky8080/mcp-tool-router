"""LLM 选工具实验：同一个模型，A 组把全部工具定义放进上下文，B 组只放检索出的前 K 个，
比较“选对所需工具”的比例、输入 token 和费用，并区分检索漏召回和模型选错。

用法：python selection_eval.py <all_annotations.json> <tools.json> <检索结果.json> <输出报告.md> [K=10]
检索结果.json：{任务 id: [按名次排列的工具序号]}，由 dump_rankings.py 生成（与网关使用同一套检索配置）。
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import clean_query, load_tasks, load_tools  # noqa: E402
from llm_api import APILLM  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402

SYSTEM = ("You are an AI agent that must pick tools. Given the available tools and a user task, output ONLY a JSON array "
          "of the exact tool names you would call to complete the task, in order. Use only names from the tool list.")


PRICE = {"miss": 1.0, "hit": 0.02, "out": 4.0}  # DeepSeek 闲时价，元 / 百万 token


NAME_FIELD = re.compile(r"""["']name["']\s*:\s*["']([^"']+)["']""")


def parse_tool_picks(s: str) -> tuple[set[str], bool]:
    """解析模型选出的工具名。模型有时不按要求只输出名字，而是输出 {"name": ..., "parameters": ...} 这样的调用对象，
    这里统一取出 name；返回 (工具名集合, 是否偏离了“只输出名字数组”的格式)。"""
    m = re.search(r"\[.*\]", s, re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            if isinstance(v, list):
                names, odd = set(), False
                for x in v:
                    if isinstance(x, dict):
                        odd = True
                        x = x.get("name") or x.get("tool") or ""
                    if isinstance(x, str) and x.strip():
                        names.add(x.strip())
                return names, odd
        except json.JSONDecodeError:
            pass
    found = NAME_FIELD.findall(s)
    if found:
        return set(found), True
    return {l.strip(" -*0123456789.\"") for l in s.splitlines() if len(l.strip()) > 3}, True


def score(tasks, picked_sets):
    rec, prec, comp = [], [], []
    for t, picked in zip(tasks, picked_sets):
        gt = set(t["gt"])
        hit = gt & picked
        rec.append(len(hit) / len(gt))
        prec.append(len(hit) / len(picked) if picked else 0.0)
        comp.append(1.0 if hit == gt else 0.0)
    return statistics.mean(rec), statistics.mean(prec), statistics.mean(comp)


def paired_ci(diffs, n_boot=10000, seed=0):
    """配对 bootstrap：每个任务上 B 减 A 的差值，返回 (均值, 95% 区间下界, 上界)。"""
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return statistics.mean(diffs), bs[int(n_boot * 0.025)], bs[int(n_boot * 0.975)]


def recall_of(t, picked):
    gt = set(t["gt"])
    return len(gt & picked) / len(gt)


def catalog(tools, idxs):
    return "\n".join(json.dumps({"name": tools[i]["name"], "description": tools[i]["desc"][:500],
                                 "parameters": tools[i]["schema"]}, ensure_ascii=False) for i in idxs)


def main(ann, tools_path, rankings_path, out, k="10"):
    k = int(k)
    tools = load_tools(tools_path)
    tasks = load_tasks(ann, {t["name"] for t in tools})
    rankings = json.loads(Path(rankings_path).read_text(encoding="utf-8"))
    cache = Path(out).parent / "llm_cache_selection"
    llm = APILLM(cache, workers=6)

    full = catalog(tools, range(len(tools)))
    groups = {
        "A 全量工具定义": lambda t: f"Available tools (one JSON per line):\n{full}\n\nTask: {clean_query(t['query'])}",
        f"B 网关检索前 {k} 个": lambda t: f"Available tools (one JSON per line):\n{catalog(tools, rankings[t['id']][:k])}\n\nTask: {clean_query(t['query'])}",
    }
    rows, picks, odd = [], {}, {}
    for name, make in groups.items():
        before = dict(llm.usage)
        outs = llm.chat([make(t) for t in tasks], max_new_tokens=300, system=SYSTEM)
        parsed = [parse_tool_picks(o) for o in outs]
        picks[name] = [x[0] for x in parsed]
        odd[name] = sum(x[1] for x in parsed)
        u = {kk: llm.usage[kk] - before.get(kk, 0) for kk in llm.usage}
        rows.append((name, score(tasks, picks[name]), u))

    # 检索前 K 个是否已经包含任务所需的全部工具：区分“检索漏召回”和“模型没选对”
    covered = [set(t["gt"]) <= {tools[i]["name"] for i in rankings[t["id"]][:k]} for t in tasks]
    ret_recall = statistics.mean(len(set(t["gt"]) & {tools[i]["name"] for i in rankings[t["id"]][:k]}) / len(t["gt"])
                                 for t in tasks)
    n = len(tasks)
    lines = ["# LLM 选工具：全量工具定义 vs 网关检索", "",
             f"- 模型：{llm.model}（关闭思考模式），任务 {n} 个；工具 {len(tools)} 个；B 组 K={k}",
             "- 选择召回 = 所需工具被模型选中的比例；选择精确率 = 模型选的工具里正确的比例；全对 = 所需工具全部选中",
             "- token 为 API 返回的实际用量（缓存重放时按首次请求记录的用量统计）；费用按 DeepSeek 闲时价估算"
             f"（未命中 {PRICE['miss']} 元/M，命中前缀缓存 {PRICE['hit']} 元/M，输出 {PRICE['out']} 元/M；高峰 ×2）",
             "", "| 组 | 选择召回 | 选择精确率 | 全对 | 平均输入 token/次 | 其中命中前缀缓存 | 估算费用/千次 |",
             "|---|---|---|---|---|---|---|"]
    for name, (r, p_, c), u in rows:
        cost = ((u["prompt"] - u["cached"]) * PRICE["miss"] + u["cached"] * PRICE["hit"] + u["completion"] * PRICE["out"]) / 1e6
        lines.append(f"| {name} | {r:.3f} | {p_:.3f} | {c:.3f} | {u['prompt'] / n:,.0f} | "
                     f"{u['cached'] / max(u['prompt'], 1):.0%} | {cost / n * 1000:.2f} 元 |")
    lines += ["", f"B 组的选择召回上限是检索本身的 Recall@{k} = {ret_recall:.3f}。按“检索前 {k} 个是否已包含全部所需工具”拆开看：", "",
              "| 任务子集 | 任务数 | A 选择召回 | B 选择召回 | A 全对 | B 全对 |", "|---|---|---|---|---|---|"]
    (na, pa), (nb, pb) = picks.items()
    for label, mask in ((f"检索已覆盖全部所需工具", True), ("检索漏掉了至少一个所需工具", False)):
        sub = [i for i in range(n) if covered[i] == mask]
        if not sub:
            continue
        ra, _, ca = score([tasks[i] for i in sub], [pa[i] for i in sub])
        rb, _, cb = score([tasks[i] for i in sub], [pb[i] for i in sub])
        lines.append(f"| {label} | {len(sub)} | {ra:.3f} | {rb:.3f} | {ca:.3f} | {cb:.3f} |")
    diffs = [recall_of(t, pb[i]) - recall_of(t, pa[i]) for i, t in enumerate(tasks)]
    m, lo, hi = paired_ci(diffs)
    mc, loc, hic = paired_ci([d for d, c in zip(diffs, covered) if c]) if any(covered) else (0, 0, 0)
    lines += ["", f"选择召回 B 减 A（配对 bootstrap，95% 区间）：全部任务 {m:+.3f} [{lo:+.3f}, {hi:+.3f}]；"
                  f"检索已覆盖的子集 {mc:+.3f} [{loc:+.3f}, {hic:+.3f}]。区间包含 0 说明在这个样本量下差异不显著。"]
    lines += ["", f"模型没按要求只输出工具名、而是输出了带参数的调用对象（已取出其中的工具名再计分）：A 组 {odd[na]} 次，B 组 {odd[nb]} 次。"]
    lines += ["", f"注：实际 API 请求数 A {rows[0][2]['calls']} 次、B {rows[1][2]['calls']} 次（0 表示全部来自本地缓存，重跑不重复计费）。"]
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(Path(out).with_suffix(".tasks.jsonl"), "w", encoding="utf-8") as f:
        for i, t in enumerate(tasks):
            f.write(json.dumps({"id": t["id"], "gt": t["gt"], "retrieval_covers_gt": covered[i],
                                "A": sorted(pa[i]), "B": sorted(pb[i])}, ensure_ascii=False) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:6])
