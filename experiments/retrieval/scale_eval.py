"""工具规模曲线：往 LiveMCPBench 的 525 个工具里加入 MCP-Zero 的干扰工具，看“全部放进上下文”和“网关检索前 20 个”
在 N = 525 / 1000 / 2000 / 全部 时的选择召回、token 和费用，以及检索本身的 R@K。方案见 experiments/PLAN_scale.md。

用法：python scale_eval.py <all_annotations.json> <tools.json> <干扰工具.json> <模型目录> <subqueries.json> <输出.md>
       [--sizes 525,1000,2000,all] [--seed 20261211]
干扰工具.json：convert_mcpzero.py 的输出（字段与 common.load_tools 一致）。
"""
import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "router-service"))
from common import clean_query, load_tasks, load_tools  # noqa: E402
from llm_api import APILLM  # noqa: E402
from selection_eval import PRICE, SYSTEM, catalog, paired_ci, parse_tool_picks, recall_of, score  # noqa: E402


class FixedDecomposer:
    """用已缓存的子查询（experiments/assets/subqueries.json），保证各规模下的分解结果完全相同、不重复花钱。"""

    def __init__(self, by_query):
        self.by_query = by_query

    def decompose(self, q):
        return self.by_query.get(q, [])


def filter_distractors(base, extra):
    names = {t["name"] for t in base}
    base_servers = {t["server"].strip().lower() for t in base}
    seen, out = set(), []
    stats = {"total": len(extra), "same_name_as_base": 0, "same_server_as_base": 0, "duplicate": 0, "empty_description": 0}
    for t in extra:
        key = (t["server"], t["name"])
        if t["name"] in names:
            stats["same_name_as_base"] += 1
        elif t["server"].strip().lower() in base_servers:
            stats["same_server_as_base"] += 1
        elif key in seen:
            stats["duplicate"] += 1
        elif not t["desc"].strip():
            stats["empty_description"] += 1
        else:
            seen.add(key)
            out.append(t)
    stats["kept"] = len(out)
    return out, stats


def order_key(t, seed):
    return hashlib.sha1(f"{seed}|{t['server']}|{t['name']}".encode()).hexdigest()


class CachedReranker:
    """同一个（查询，工具文本）在不同规模下会被重复打分，分数只算一次。"""

    def __init__(self, inner):
        self.inner, self.memo = inner, {}

    def score(self, q, docs):
        todo = [d for d in dict.fromkeys(docs) if (q, d) not in self.memo]
        if todo:
            for d, s in zip(todo, self.inner.score(q, todo)):
                self.memo[(q, d)] = float(s)
        return [self.memo[(q, d)] for d in docs]


_MODELS = {}


def models_of(models):
    import os
    from app.retriever import LocalEmbedder, LocalReranker
    if not _MODELS:
        import torch
        dev = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")  # 重排在 CPU 上每个查询要几十秒
        _MODELS["emb"] = LocalEmbedder(f"{models}/Qwen__Qwen3-Embedding-0.6B", dev)
        _MODELS["rr"] = CachedReranker(LocalReranker(f"{models}/BAAI__bge-reranker-v2-m3", dev))
    return _MODELS["emb"], _MODELS["rr"]


def retrieve(pool, tasks, subs, models, vec_cache):
    from app.retriever import Retriever, Tool
    emb, rr = models_of(models)
    r = Retriever(emb, rr, FixedDecomposer({t["query"]: subs.get(t["id"], []) for t in tasks}), cache_dir=vec_cache)
    r.upsert([Tool(server=t["server"], name=t["name"], description=t["desc"], input_schema=t["schema"],
                   server_description=t["server_desc"]) for t in pool])
    pos = {(t["server"], t["name"]): i for i, t in enumerate(pool)}
    return {t["id"]: [pos[(h["server"], h["name"])] for h in r.search(t["query"], top_k=50, rerank=True, decompose=True)["tools"]]
            for t in tasks}


def cost_of(u):
    return ((u["prompt"] - u["cached"]) * PRICE["miss"] + u["cached"] * PRICE["hit"] + u["completion"] * PRICE["out"]) / 1e6


def run_group(llm, prompts):
    """先单独发第一个请求，让后面的请求能命中同一段工具列表的前缀缓存；接口拒绝（如超出上下文）时返回错误信息。"""
    before = dict(llm.usage)
    try:
        outs = llm.chat(prompts[:1], max_new_tokens=300, system=SYSTEM) + llm.chat(prompts[1:], max_new_tokens=300, system=SYSTEM)
    except Exception as e:  # noqa: BLE001
        return None, {k: llm.usage[k] - before.get(k, 0) for k in llm.usage}, f"{type(e).__name__}: {str(e)[:300]}"
    return outs, {k: llm.usage[k] - before.get(k, 0) for k in llm.usage}, None


def main():
    ap = argparse.ArgumentParser()
    for x in ("ann", "tools", "distractors", "models", "subqueries", "out"):
        ap.add_argument(x)
    ap.add_argument("--sizes", default="525,1000,2000,all")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--k", type=int, default=20)
    a = ap.parse_args()
    base = load_tools(a.tools)
    tasks = load_tasks(a.ann, {t["name"] for t in base})
    extra, fstats = filter_distractors(base, json.loads(Path(a.distractors).read_text(encoding="utf-8")))
    random.Random(a.seed).shuffle(extra)
    subs = json.loads(Path(a.subqueries).read_text(encoding="utf-8"))
    out = Path(a.out)
    llm = APILLM(out.parent / "llm_cache_selection", workers=6)
    n = len(tasks)
    sizes = [len(base) + len(extra) if s == "all" else int(s) for s in a.sizes.split(",")]

    rows, per_task = [], {}
    for N in sizes:
        pool = base + extra[: N - len(base)]
        pool = sorted(pool, key=lambda t: order_key(t, a.seed))
        rk = retrieve(pool, tasks, subs, a.models, str(out.parent / "scale_vec_cache"))
        names = [t["name"] for t in pool]
        ret = {k: statistics.mean(len(set(t["gt"]) & {names[i] for i in rk[t["id"]][:k]}) / len(t["gt"]) for t in tasks)
               for k in (10, 20)}
        c20 = statistics.mean(float(set(t["gt"]) <= {names[i] for i in rk[t["id"]][:20]}) for t in tasks)
        full = catalog(pool, range(len(pool)))
        pa = [f"Available tools (one JSON per line):\n{full}\n\nTask: {clean_query(t['query'])}" for t in tasks]
        pb = [f"Available tools (one JSON per line):\n{catalog(pool, rk[t['id']][: a.k])}\n\nTask: {clean_query(t['query'])}" for t in tasks]
        res = {}
        for g, prompts in (("A", pa), ("B", pb)):
            outs, u, err = run_group(llm, prompts)
            picks = [parse_tool_picks(o)[0] for o in outs] if outs else None
            res[g] = {"picks": picks, "usage": u, "error": err,
                      "score": score(tasks, picks) if picks else None}
            print(f"N={N} {g}: {'ERROR ' + err if err else res[g]['score']}", flush=True)
        ci = None
        if res["A"]["picks"] and res["B"]["picks"]:
            ci = paired_ci([recall_of(t, res["B"]["picks"][i]) - recall_of(t, res["A"]["picks"][i]) for i, t in enumerate(tasks)])
        rows.append({"N": N, "distractors": N - len(base), "R@10": ret[10], "R@20": ret[20], "C@20": c20, "A": res["A"], "B": res["B"], "ci": ci})
        per_task[N] = {t["id"]: {"A": sorted(res["A"]["picks"][i]) if res["A"]["picks"] else None,
                                 "B": sorted(res["B"]["picks"][i]) if res["B"]["picks"] else None} for i, t in enumerate(tasks)}

    L = ["# 工具规模曲线：全部放进上下文 vs 网关检索前 20 个", "",
         f"- 模型：{llm.model}（关闭思考），任务 {n} 个；基础工具 {len(base)} 个（LiveMCPBench），干扰工具来自 MCP-Zero（MIT）",
         f"- 干扰工具过滤：原始 {fstats['total']} 个，与基础工具同名 {fstats['same_name_as_base']} 个、属于同名服务器 {fstats['same_server_as_base']} 个、重复 {fstats['duplicate']} 个、"
         f"描述为空 {fstats['empty_description']} 个，保留 {fstats['kept']} 个",
         "- B 组：网关同一套检索（混合 + 重排 + 查询分解，分解用已缓存的子查询）的前 20 个；费用按 DeepSeek 闲时价",
         "", "| 工具数 N | 检索 R@20 | 检索 C@20 | A 选择召回 | A 全对 | A 输入 token/次 | A 费用/千次 | B 选择召回 | B 全对 | B 输入 token/次 | B 费用/千次 | B − A |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        def cell(g):
            x = r[g]
            if x["error"]:
                return ["无法运行", "—", "—", "—"]
            rec, _, comp = x["score"]
            u = x["usage"]
            return [f"{rec:.3f}", f"{comp:.3f}", f"{u['prompt'] / n:,.0f}", f"{cost_of(u) / n * 1000:.2f} 元"]
        ci = f"{r['ci'][0]:+.3f} [{r['ci'][1]:+.3f}, {r['ci'][2]:+.3f}]" if r["ci"] else "—"
        L.append(f"| {r['N']:,} | {r['R@20']:.3f} | {r['C@20']:.3f} | " + " | ".join(cell("A")) + " | " + " | ".join(cell("B")) + f" | {ci} |")
    errs = [f"- N={r['N']:,} {g} 组：{r[g]['error']}" for r in rows for g in ("A", "B") if r[g]["error"]]
    if errs:
        L += ["", "接口报错："] + errs
    cache_rate = {r["N"]: r["A"]["usage"]["cached"] / max(r["A"]["usage"]["prompt"], 1) for r in rows if not r["A"]["error"]}
    L += ["", f"A 组前缀缓存命中率：{', '.join(f'N={k:,} {v:.0%}' for k, v in cache_rate.items())}",
          f"实际 API 请求数：{llm.usage['calls']}（其余来自本地缓存）"]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    out.with_suffix(".tasks.json").write_text(json.dumps(per_task, ensure_ascii=False), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
