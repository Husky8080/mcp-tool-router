"""线上检索服务（router-service 的 Retriever）的效果-延迟权衡：重排候选数 0 / 10 / 20 / 30。

用法：python latency_sweep.py <all_annotations.json> <tools.json> <模型目录> <输出报告.md>
延迟为单条查询在检索服务内部的耗时（查询向量化 + BM25 + RRF + 重排），GPU 为 NVIDIA TITAN Xp（fp32）。
"""
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "router-service"))
from common import load_tasks, load_tools  # noqa: E402
from app.retriever import LocalEmbedder, LocalReranker, Retriever, Tool  # noqa: E402


def main(ann, tools_path, models, out):
    tools = load_tools(tools_path)
    tasks = load_tasks(ann, {t["name"] for t in tools})
    r = Retriever(LocalEmbedder(f"{models}/Qwen__Qwen3-Embedding-0.6B"), LocalReranker(f"{models}/BAAI__bge-reranker-v2-m3"),
                  None, cache_dir=str(ROOT / "run" / "vec_cache_sweep"))
    r.upsert([Tool(server=t["server"], name=t["name"], description=t["desc"], input_schema=t["schema"],
                   server_description=t["server_desc"]) for t in tools])
    for _ in range(3):  # 预热 CUDA
        r.search("warm up query", top_k=10)
    rows = []
    for n in (0, 10, 20, 30):
        r.rerank_top_n = max(n, 1)
        lat, rec5, rec10, comp5 = [], [], [], []
        for task in tasks:
            t0 = time.perf_counter()
            hits = r.search(task["query"], top_k=10, rerank=n > 0)["tools"]
            lat.append((time.perf_counter() - t0) * 1000)
            names = [h["name"] for h in hits]
            gt = set(task["gt"])
            rec5.append(len(gt & set(names[:5])) / len(gt))
            rec10.append(len(gt & set(names)) / len(gt))
            comp5.append(1.0 if gt <= set(names[:5]) else 0.0)
        lat.sort()
        rows.append((n, statistics.mean(rec5), statistics.mean(comp5), statistics.mean(rec10),
                     lat[len(lat) // 2], lat[max(0, int(len(lat) * 0.95) - 1)]))
        print(rows[-1], flush=True)
    lines = ["# 检索服务的效果-延迟权衡（重排候选数）", "",
             f"- {len(tools)} 个工具、{len(tasks)} 个任务；混合检索（BM25 + Qwen3-Embedding-0.6B，RRF）后，用 bge-reranker-v2-m3 重排前 N 个",
             "- 延迟为检索服务内部单条查询耗时；GPU：NVIDIA TITAN Xp（Pascal 架构，只能用 fp32）", "",
             "| 重排候选数 N | Recall@5 | Complete@5 | Recall@10 | p50 延迟 | p95 延迟 |", "|---|---|---|---|---|---|"]
    for n, a, b, c, p50, p95 in rows:
        lines.append(f"| {n if n else '不重排'} | {a:.3f} | {b:.3f} | {c:.3f} | {p50:.0f} ms | {p95:.0f} ms |")
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:5])
