"""给“替代工具”的相关度门槛找依据：抽一批工具当作故障工具，列出其他服务器上的前 3 个候选和重排分数，供逐条判断能不能替代。

用法：python testbed/chaos/alt_threshold.py <工具 JSON> <模型目录> <输出.tsv> [抽样数=40]
抽样：B2 演练里出故障的 8 个工具全取，其余随机（种子 0）。输出带标注列（空），标完由 --eval 汇总：
  python testbed/chaos/alt_threshold.py --eval <标注.tsv>
"""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRILL = {"get-daily-challenge", "get_paper_data", "resolve-library-id", "git_status", "git_log", "get-current-date", "get-tickets", "get-zhihu-trending"}


def build(tools_json, models, out, n):
    sys.path.insert(0, str(ROOT / "router-service"))
    sys.path.insert(0, str(ROOT / "testbed"))
    from agent_eval import load_tools
    from app.retriever import LocalEmbedder, LocalReranker, Retriever, Tool
    tools = load_tools(tools_json)
    r = Retriever(LocalEmbedder(f"{models}/Qwen__Qwen3-Embedding-0.6B"), LocalReranker(f"{models}/BAAI__bge-reranker-v2-m3"), None,
                  cache_dir=str(ROOT / "run" / "chaos" / "vec_cache"))
    by = {}
    for t in tools:
        by.setdefault(t["server"], []).append(Tool(server=t["server"], name=t["name"], description=t["desc"] or "", input_schema=t["schema"],
                                                  server_description=t["server_desc"]))
    for s, ts in by.items():
        r.replace_server(s, ts)
    pick = [t for t in tools if t["name"] in DRILL]
    rest = [t for t in tools if t["name"] not in DRILL]
    pick += random.Random(0).sample(rest, max(0, n - len(pick)))
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["label", "score", "server", "tool", "desc", "alt_server", "alt_tool", "alt_desc"])
        for t in pick:
            q = f"{t['name']}: {t['desc'] or ''}"[:500]
            hits = [h for h in r.search(q, top_k=10, rerank_top_n=20)["tools"] if h["server"] != t["server"]][:3]
            for h in hits:
                w.writerow(["", h["score"], t["server"], t["name"], " ".join((t["desc"] or "").split())[:160], h["server"], h["name"],
                            " ".join(h["description"].split())[:160]])


def evaluate(path):
    rows = [x for x in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t")]
    ys = [(float(x["score"]), x["label"] == "1") for x in rows if x["label"] in ("0", "1")]
    pos = sum(y for _, y in ys)
    print(f"{len(ys)} 对，能替代 {pos} 对\n\n| 门槛 | 推荐数 | 其中能替代 | 精确率 | 保留了多少能替代的 |\n|---|---|---|---|---|")
    for th in (0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        k = [y for s, y in ys if s >= th]
        print(f"| {th} | {len(k)} | {sum(k)} | {sum(k) / max(1, len(k)):.0%} | {sum(k) / max(1, pos):.0%} |")


if __name__ == "__main__":
    if sys.argv[1] == "--eval":
        evaluate(sys.argv[2])
    else:
        build(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 40)
