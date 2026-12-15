"""大规模下的分层检索：先选服务器，再选工具（方案见 experiments/PLAN_hier.md）。只测检索，不调大模型。
数据、干扰工具过滤、规模和顺序都和 scale_eval.py 相同。

用法：python hier_eval.py <all_annotations.json> <tools.json> <干扰工具.json> <模型目录> <subqueries.json> <输出.md>
       [--sizes 525,1000,2000,all] [--seed 20261211] [--limit N] [--fake]
--fake：用按哈希生成的假向量和假重排分数（不加载模型，只用来检查流程），配合 --limit 做冒烟。
"""
import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "router-service"))
from common import load_tasks, load_tools  # noqa: E402
from scale_eval import filter_distractors, models_of, order_key  # noqa: E402
from selection_eval import paired_ci  # noqa: E402

from app.retriever import BM25, Retriever, Tool, clean_query, interleave, rrf, tokenize  # noqa: E402

METHODS = ["base", "deep60", "srv-hard-5", "srv-hard-10", "srv-soft"]


class FakeEmbedder:
    def encode(self, texts, is_query):
        out = []
        for t in texts:
            rng = np.random.default_rng(int(hashlib.sha1(t.encode()).hexdigest()[:8], 16))
            v = rng.standard_normal(64)
            out.append(v / np.linalg.norm(v))
        return np.stack(out)


class FakeReranker:
    def score(self, q, docs):
        return [int(hashlib.sha1((q + d).encode()).hexdigest()[:6], 16) / 2 ** 24 for d in docs]


class ServerIndex:
    """服务器卡片（服务器名、描述、全部工具名）的 BM25 + 向量索引；卡片向量按内容缓存。"""

    def __init__(self, tools, emb, cache):
        by = defaultdict(list)
        desc = {}
        for t in tools:
            by[t.server].append(t.name)
            desc.setdefault(t.server, t.server_description)
        self.servers = list(by)
        cards = [f"{s}: {desc[s][:300]} | tools: {', '.join(by[s])}"[:1200] for s in self.servers]
        keys = [hashlib.sha1(c.encode()).hexdigest() for c in cards]
        todo = [i for i, k in enumerate(keys) if k not in cache]
        if todo:
            for i, v in zip(todo, emb.encode([cards[i] for i in todo], is_query=False)):
                cache[keys[i]] = v
        self.mat = np.stack([cache[k] for k in keys])
        self.bm = BM25([tokenize(c) for c in cards])
        self.emb = emb

    def card_rank(self, q):
        cq = clean_query(q)
        bs = self.bm.scores(tokenize(cq))
        ds = self.mat @ self.emb.encode([cq], is_query=True)[0]
        n = len(self.servers)
        return rrf([sorted(range(n), key=lambda i: -bs[i]), sorted(range(n), key=lambda i: -ds[i])])


def server_order(si, tl, hybrid, q):
    """服务器排名：卡片排名和“按工具聚合”（服务器在工具混合排名里第一次出现的名次）再做 RRF。返回服务器名列表。"""
    pos = {s: i for i, s in enumerate(si.servers)}
    agg = list(dict.fromkeys(pos[tl[i].server] for i in hybrid))
    return [si.servers[i] for i in rrf([si.card_rank(q), agg])]


def run_query(r, si, q, method):
    """返回（排序后的工具下标列表，重排条数，服务器排名）。"""
    snap = r._snapshot
    tl = snap[0]
    h = r._hybrid(snap, q, None)
    if method == "base":
        return r._rerank(snap, q, h, 30), min(30, len(h)), None
    if method == "deep60":
        return r._rerank(snap, q, h, 60), min(60, len(h)), None
    so = server_order(si, tl, h, q)
    if method.startswith("srv-hard-"):
        S = int(method.rsplit("-", 1)[1])
        hs = r._hybrid(snap, q, set(so[:S]))
        return r._rerank(snap, q, hs, 30), min(30, len(hs)), so
    # srv-soft：工具的混合排名 + 按服务器排名诱导出的工具排名，再做一次 RRF
    srank = {s: i for i, s in enumerate(so)}
    induced = sorted(h, key=lambda i: srank[tl[i].server])          # 稳定排序：同一服务器内保持混合排名的顺序
    fused = rrf([h, induced])
    return r._rerank(snap, q, fused, 30), min(30, len(fused)), so


def main():
    ap = argparse.ArgumentParser()
    for x in ("ann", "tools", "distractors", "models", "subqueries", "out"):
        ap.add_argument(x)
    ap.add_argument("--sizes", default="525,1000,2000,all")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 个任务（冒烟）")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    t_all = time.time()
    base = load_tools(a.tools)
    tasks = load_tasks(a.ann, {t["name"] for t in base})
    if a.limit:
        tasks = tasks[: a.limit]
    extra, _ = filter_distractors(base, json.loads(Path(a.distractors).read_text(encoding="utf-8")))
    random.Random(a.seed).shuffle(extra)
    subs = json.loads(Path(a.subqueries).read_text(encoding="utf-8"))
    out = Path(a.out)
    if a.fake:
        emb, rr = FakeEmbedder(), FakeReranker()
        vec_cache = None
    else:
        emb, rr = models_of(a.models)
        vec_cache = str(out.parent / "scale_vec_cache")
    scache_f = out.parent / "hier_server_vec.npz"
    scache = {} if a.fake or not scache_f.exists() else dict(np.load(scache_f))
    gt_servers = defaultdict(set)
    for t in base:
        gt_servers[t["name"]].add(t["server"])
    sizes = [len(base) + len(extra) if s == "all" else int(s) for s in a.sizes.split(",")]
    res, per_task = {}, {}
    for N in sizes:
        pool = sorted(base + extra[: N - len(base)], key=lambda t: order_key(t, a.seed))
        r = Retriever(emb, rr, None, cache_dir=vec_cache)
        r.upsert([Tool(server=t["server"], name=t["name"], description=t["desc"], input_schema=t["schema"],
                       server_description=t["server_desc"]) for t in pool])
        tl = r._snapshot[0]
        si = ServerIndex(tl, emb, scache)
        for m in METHODS:
            t0 = time.time()
            rec10, rec20, c20, nrr, cov = [], [], [], [], []
            for t in tasks:
                qs = [t["query"]] + subs.get(t["id"], [])
                lists, n_rr, top_srv = [], 0, set()
                for q in qs:
                    order, k, so = run_query(r, si, q, m)
                    lists.append(order)
                    n_rr += k
                    if so is not None and m.startswith("srv-hard-"):
                        top_srv |= set(so[: int(m.rsplit("-", 1)[1])])
                ranked = interleave(lists) if len(lists) > 1 else lists[0]
                names = [tl[i].name for i in ranked[:50]]
                gt = set(t["gt"])
                rec10.append(len(gt & set(names[:10])) / len(gt))
                rec20.append(len(gt & set(names[:20])) / len(gt))
                c20.append(float(gt <= set(names[:20])))
                nrr.append(n_rr)
                if m.startswith("srv-hard-"):
                    cov.append(float(all(gt_servers[g] & top_srv for g in gt)))
                per_task.setdefault(N, {}).setdefault(m, {})[t["id"]] = names[:20]
            res[(N, m)] = {"R@10": statistics.mean(rec10), "R@20": statistics.mean(rec20), "C@20": statistics.mean(c20),
                           "rerank": statistics.mean(nrr), "srv_cover": statistics.mean(cov) if cov else None,
                           "rec20": rec20, "secs": time.time() - t0}
            x = res[(N, m)]
            print(f"N={N} {m:12s} R@10 {x['R@10']:.3f} R@20 {x['R@20']:.3f} C@20 {x['C@20']:.3f} 重排 {x['rerank']:.0f} 条/任务"
                  + (f" 所需服务器全进前 S {x['srv_cover']:.3f}" if cov else "") + f"（{x['secs']:.0f}s）", flush=True)
    if not a.fake:
        np.savez(scache_f, **scache)
    nt = len(tasks)
    L = ["# 大规模下的分层检索：先选服务器，再选工具", "", "方案见 [../PLAN_hier.md](../PLAN_hier.md)。只测检索，不调大模型。"
         f"任务 {nt} 个；规模、干扰工具和顺序与 [scale_eval.md](scale_eval.md) 相同。", "",
         "| 工具数 N | 方法 | R@10 | R@20 | C@20 | 每个任务重排条数 | 所需服务器全进前 S 个 |", "|---|---|---|---|---|---|---|"]
    for N in sizes:
        for m in METHODS:
            x = res[(N, m)]
            L.append(f"| {N:,} | {m} | {x['R@10']:.3f} | {x['R@20']:.3f} | {x['C@20']:.3f} | {x['rerank']:.0f} | "
                     + (f"{x['srv_cover']:.3f}" if x["srv_cover"] is not None else "—") + " |")
    big, small = sizes[-1], sizes[0]
    L += ["", f"## 主比较：N = {big:,} 时相对 base 的 R@20（配对 bootstrap，按任务）", "", "| 方法 | 差 | 95% 区间 | N = " + f"{small:,} 时相对 base |", "|---|---|---|---|"]
    best, best_d = None, -9.0
    for m in METHODS[1:]:
        d, lo, hi = paired_ci([b - a_ for a_, b in zip(res[(big, "base")]["rec20"], res[(big, m)]["rec20"])])
        ds = res[(small, m)]["R@20"] - res[(small, "base")]["R@20"]
        L.append(f"| {m} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {ds:+.3f} |")
        if ds >= -0.01 and d > best_d:
            best, best_d = (m, lo), d
    if best:
        L += ["", f"按方案的选择规则（N = {small:,} 时不低于 base 0.01 以上、N = {big:,} 时 R@20 最高）：**{best[0]}**，"
              + ("区间下界大于 0，改善显著。" if best[1] > 0 else "区间包含 0，没有显著改善。")]
    L += ["", f"用时 {(time.time() - t_all) / 60:.1f} 分钟。"]
    if not a.fake:
        out.write_text("\n".join(L) + "\n", encoding="utf-8")
        out.with_suffix(".tasks.json").write_text(json.dumps({str(k): v for k, v in per_task.items()}, ensure_ascii=False),
                                                  encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
