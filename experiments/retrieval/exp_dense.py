"""向量检索、混合检索、重排，以及两种 LLM 增强（查询分解、工具侧示例问法）。

用法：python exp_dense.py <all_annotations.json> <tools.json> <模型目录> <LLM 资产目录> <输出报告.md>

约定（防止在 94 个任务上过拟合）：所有超参数用通用默认值，不在评测集上调。
    RRF k=60；重排候选 top-50；向量模型的查询指令固定为一句通用描述。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import (BM25, clean_query, evaluate, load_tasks, load_tools, names_from_indices, rank_indices, rrf,  # noqa
                    table, tokenize)

QUERY_INSTRUCT = "Instruct: Given a user task, retrieve the tools needed to complete it\nQuery:"
TOPN_RERANK = 50


def tool_doc(t, limit=1200):
    s = f"{t['name']}: {t['desc']} | server: {t['server']}. {t['server_desc'][:200]} | params: {t['params']}"
    return s[:limit]


def main(ann, tools_path, models_dir, assets_dir, out):
    from sentence_transformers import CrossEncoder, SentenceTransformer

    tools = load_tools(tools_path)
    tasks = load_tasks(ann, {t["name"] for t in tools})
    models = Path(models_dir)
    assets = Path(assets_dir)
    subq = json.loads((assets / "subqueries.json").read_text(encoding="utf-8")) if (assets / "subqueries.json").exists() else None
    tq = json.loads((assets / "tool_queries.json").read_text(encoding="utf-8")) if (assets / "tool_queries.json").exists() else None
    timing = {}

    # ---------- BM25（沿用第 1 周最好的配置：查询清洗 + 工具名加权）
    def bm_doc(t):
        return f"{t['name']} {t['name']} {t['name']} {t['desc']} {t['server']} {t['server_desc']} {t['params']}"
    bm = BM25([tokenize(bm_doc(t), drop_stop=True) for t in tools])

    def bm_rank(q):
        return rank_indices(bm.scores(tokenize(clean_query(q), drop_stop=True)))

    # ---------- 向量
    t0 = time.time()
    emb = SentenceTransformer(str(models / "Qwen__Qwen3-Embedding-0.6B"), device="cuda",
                              model_kwargs={"torch_dtype": torch.float32})
    # 默认 32K 上限；Pascal 卡上 fp32 注意力的显存随长度平方增长，个别超长任务会 OOM。与线上服务统一截断到 1024 token
    emb.max_seq_length = 1024
    D = emb.encode([tool_doc(t) for t in tools], batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    timing["向量化 525 个工具(s)"] = round(time.time() - t0, 1)
    qcache = {}

    def qvec(q):
        if q not in qcache:
            qcache[q] = emb.encode([q], prompt=QUERY_INSTRUCT, normalize_embeddings=True, convert_to_numpy=True)[0]
        return qcache[q]

    # 工具侧示例问法：每个工具 3 条，工具得分 = max(与工具文档相似度, 与示例问法相似度)
    if tq:
        owners, texts = [], []
        for i, qs in tq.items():
            for s in qs:
                owners.append(int(i))
                texts.append(s)
        Q = emb.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        owners = np.array(owners)

    def dense_scores(q, expand=False):
        v = qvec(clean_query(q))
        s = D @ v
        if expand and tq:
            e = Q @ v
            best = np.full(len(tools), -1.0)
            np.maximum.at(best, owners, e)
            s = np.maximum(s, best)
        return s

    def dense_rank(q, expand=False):
        return list(np.argsort(-dense_scores(q, expand)))

    def hybrid_rank(q, expand=False):
        return rrf([bm_rank(q), dense_rank(q, expand)])

    # ---------- 重排
    t0 = time.time()
    ce = CrossEncoder(str(models / "BAAI__bge-reranker-v2-m3"), device="cuda", max_length=512,
                      model_kwargs={"torch_dtype": torch.float32})
    timing["加载重排模型(s)"] = round(time.time() - t0, 1)
    rr_cache = {}

    def rerank(q, cand):
        q = clean_query(q)
        key = (q, tuple(cand))
        if key not in rr_cache:
            sc = ce.predict([(q, tool_doc(tools[i], 600)) for i in cand], batch_size=25, show_progress_bar=False)
            rr_cache[key] = [cand[j] for j in np.argsort(-np.asarray(sc))]
        return rr_cache[key]

    def with_tail(head, full):
        seen = set(head)
        return head + [i for i in full if i not in seen]

    # ---------- 查询分解：每个子意图单独检索（+重排），再按名次交替合并，保证每个子意图都有工具进前列
    def interleave(lists):
        out, seen = [], set()
        for r in range(max(len(l) for l in lists)):
            for l in lists:
                if r < len(l) and l[r] not in seen:
                    seen.add(l[r])
                    out.append(l[r])
        return out

    def decomposed(task, use_rerank, expand=False):
        q = task["query"]
        subs = (subq or {}).get(task["id"]) or []
        per = []
        for s in [q] + subs:
            h = hybrid_rank(s, expand)
            per.append(with_tail(rerank(s, h[:TOPN_RERANK]), h) if use_rerank else h)
        return interleave(per)

    def as_names(fn):
        return lambda task: names_from_indices(tools, fn(task))

    variants = [
        ("B  BM25（清洗+工具名加权，第 1 周最好）", lambda t: bm_rank(t["query"])),
        ("D1 向量 Qwen3-Embedding-0.6B", lambda t: dense_rank(t["query"])),
        ("H1 混合：BM25 + 向量（RRF）", lambda t: hybrid_rank(t["query"])),
        ("R1 H1 + 重排 bge-reranker-v2-m3（top-50）", lambda t: with_tail(rerank(t["query"], hybrid_rank(t["query"])[:TOPN_RERANK]), hybrid_rank(t["query"]))),
    ]
    if tq:
        variants += [
            ("E1 向量 + 工具侧示例问法", lambda t: dense_rank(t["query"], True)),
            ("E2 混合 + 工具侧示例问法", lambda t: hybrid_rank(t["query"], True)),
        ]
    if subq:
        variants += [
            ("S1 查询分解 + 混合（交替合并）", lambda t: decomposed(t, False)),
            ("S2 查询分解 + 混合 + 重排", lambda t: decomposed(t, True)),
        ]
    if subq and tq:
        variants += [("S3 查询分解 + 混合 + 示例问法 + 重排", lambda t: decomposed(t, True, True))]

    rows = []
    for label, fn in variants:
        t0 = time.time()
        r = evaluate(tasks, as_names(fn))
        rows.append((label, r))
        timing[label[:2] + " 评测用时(s)"] = round(time.time() - t0, 1)
        print(label, {k: round(v, 3) for k, v in r.items() if k in ("Recall@5", "Complete@5", "Recall@10")}, flush=True)

    avg_sub = (sum(len(subq.get(t["id"], [])) for t in tasks) / len(tasks)) if subq else 0
    notes = [f"LiveMCPBench：{len(tools)} 个工具、{len(tasks)} 个任务；GPU：{torch.cuda.get_device_name(0)}（fp32）",
             "超参数全部用默认值（RRF k=60、重排 top-50），未在评测集上调参",
             f"查询分解平均 {avg_sub:.2f} 个子意图" if subq else "未提供查询分解结果（subqueries.json）",
             "工具侧示例问法：每个工具 3 条" if tq else "未提供工具侧示例问法（tool_queries.json）",
             "用时：" + "，".join(f"{k} {v}" for k, v in timing.items())]
    Path(out).write_text(table(rows, "向量、混合、重排与 LLM 增强", notes), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:6])
