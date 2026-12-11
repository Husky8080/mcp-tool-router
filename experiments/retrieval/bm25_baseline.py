"""第 1 周离线实验：在 LiveMCPBench 上评测工具检索的 BM25 基线（只用标准库）。

用法：
    python -I bm25_baseline.py <all_annotations.json> <tools.json> <输出报告.md>

数据：LiveMCPBench（icip-cas/LiveMCPBench，Apache-2.0）
    - tools.json：69 个 MCP 服务器、525 个工具
    - all_annotations.json：95 个任务，每个任务标注了完成它需要的工具名（作为检索的标准答案）

评测口径：
    - 查询 = 任务描述（Question）
    - 标准答案 = 标注的工具名集合；工具名在库里重名时，命中任意一个同名工具即算命中
    - 指标：Recall@k（标准工具被召回的比例，按任务平均）、Complete@k（全部标准工具都在前 k 个里的任务占比）、nDCG@k
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict

TOKEN_RE = re.compile(r"[a-z0-9]+")


def split_identifier(s: str) -> str:
    """把 get_stock_price / getStockPrice / get-stock-price 拆成单词。"""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return re.sub(r"[_\-./]", " ", s)


def tokenize(s: str) -> list[str]:
    return TOKEN_RE.findall(split_identifier(s).lower())


def load_tools(path):
    servers = json.load(open(path, encoding="utf-8"))
    tools = []
    for s in servers:
        for key, v in (s.get("tools") or {}).items():
            for t in v.get("tools", []):
                props = (t.get("inputSchema") or {}).get("properties") or {}
                params = " ".join(f"{k} {(p or {}).get('description', '')}" for k, p in props.items())
                tools.append({
                    "name": t["name"],
                    "server": s.get("name", key),
                    "server_desc": s.get("description", ""),
                    "desc": t.get("description") or "",
                    "params": params,
                })
    return tools


def load_tasks(path, valid_names):
    tasks = []
    for a in json.load(open(path, encoding="utf-8")):
        raw = a["Annotator Metadata"].get("Tools", "")
        gt = [re.sub(r"^\s*\d+[\.\)]\s*", "", l).strip().strip("`") for l in raw.splitlines() if l.strip()]
        gt = [g for g in gt if g in valid_names]  # 去掉库里不存在的工具名（约 2%）
        if gt:
            tasks.append({"id": a["task_id"], "query": a["Question"], "gt": list(dict.fromkeys(gt)), "category": a["category"]})
    return tasks


class BM25:
    def __init__(self, docs: list[list[str]], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avgdl = sum(self.lens) / len(docs)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, q: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.docs, self.lens):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


def evaluate(tasks, tools, ranked_names_fn, ks=(5, 10, 20)):
    res = defaultdict(list)
    for task in tasks:
        names = ranked_names_fn(task["query"])
        gt = set(task["gt"])
        for k in ks:
            top = names[:k]
            hit = gt & set(top)
            res[f"Recall@{k}"].append(len(hit) / len(gt))
            res[f"Complete@{k}"].append(1.0 if hit == gt else 0.0)
            dcg = sum(1 / math.log2(i + 2) for i, n in enumerate(dict.fromkeys(top)) if n in gt)
            idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gt), k)))
            res[f"nDCG@{k}"].append(dcg / idcg)
    return {m: sum(v) / len(v) for m, v in res.items()}


def main(ann_path, tools_path, out_path):
    tools = load_tools(tools_path)
    tasks = load_tasks(ann_path, {t["name"] for t in tools})

    variants = {
        "A 只用工具名+工具描述": lambda t: f"{t['name']} {t['desc']}",
        "B A+服务器名和描述": lambda t: f"{t['name']} {t['desc']} {t['server']} {t['server_desc']}",
        "C B+参数名和参数描述": lambda t: f"{t['name']} {t['desc']} {t['server']} {t['server_desc']} {t['params']}",
    }
    rows = []
    for label, doc_fn in variants.items():
        bm25 = BM25([tokenize(doc_fn(t)) for t in tools])

        def ranked(q, bm25=bm25):
            sc = bm25.scores(tokenize(q))
            order = sorted(range(len(tools)), key=lambda i: -sc[i])
            return list(dict.fromkeys(tools[i]["name"] for i in order))  # 同名工具去重后的名次

        rows.append((label, evaluate(tasks, tools, ranked)))

    metrics = ["Recall@5", "nDCG@5", "Complete@5", "Recall@10", "Complete@10", "Recall@20", "Complete@20"]
    lines = [
        "# 第 1 周实验：LiveMCPBench 工具检索 BM25 基线",
        "",
        f"- 工具库：{len(tools)} 个工具；评测任务：{len(tasks)} 个（标注工具名能在库里找到的任务）",
        f"- 每个任务平均需要 {sum(len(t['gt']) for t in tasks) / len(tasks):.2f} 个工具",
        "",
        "| 文档字段 | " + " | ".join(metrics) + " |",
        "|---|" + "---|" * len(metrics),
    ]
    for label, r in rows:
        lines.append(f"| {label} | " + " | ".join(f"{r[m]:.3f}" for m in metrics) + " |")
    open(out_path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
