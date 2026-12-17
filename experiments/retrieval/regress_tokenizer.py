"""检索分词修复的回归门禁：同一套生产检索代码（router-service 的 Retriever），旧分词 vs 新分词。

1) LiveMCPBench 94 个任务（英文原题，README 第 1 节的同一批）：所需工具在前 5 / 10 / 20 名的比例、全部所需工具都在前 10 的任务数。
   修复不能让这里变差，这是上线前的回归门禁。
2) 模拟用户会话里 Agent 实际发出的检索词（run/sim/<前缀>*.json，大多是中文）：每个会话所需工具里，
   有多少出现在该会话任意一次检索的前 10 名里。看修复有没有解决发现的问题。

用法：python regress_tokenizer.py <all_annotations.json> <tools.json> <模型目录> <输出.md> [会话前缀，默认 s]
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "router-service"))
import app.retriever as RT  # noqa: E402
from common import load_tasks, load_tools  # noqa: E402


def tokenize_old(s: str) -> list[str]:
    """修复前的分词（只拆驼峰，不保留连写）。"""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"[_\-./:]", " ", s).lower()
    return [t for t in RT.TOKEN_RE.findall(s) if t not in RT.STOPWORDS]


def build(tools, emb, rr, tok):
    RT.tokenize = tok                                                   # Retriever 运行时按模块名查 tokenize
    r = RT.Retriever(emb, rr, None, cache_dir=str(ROOT / "run" / "vec_cache"))
    r.upsert([RT.Tool(server=t["server"], name=t["name"], description=t["desc"], input_schema=t["schema"],
                      server_description=t["server_desc"]) for t in tools])
    return r


def task_metrics(r, tasks):
    rec = {5: 0.0, 10: 0.0, 20: 0.0}
    full10 = 0
    for task in tasks:
        names = [h["name"] for h in r.search(task["query"], top_k=20, rerank=True)["tools"]]
        gt = set(task["gt"])
        for k in rec:
            rec[k] += len(gt & set(names[:k])) / len(gt)
        full10 += gt <= set(names[:10])
    n = len(tasks)
    return {f"R@{k}": v / n for k, v in rec.items()} | {"全部在前 10": full10}


def session_metrics(r, sessions):
    out = {}
    for s in sessions:
        got = set()
        for t in s["trace"]:
            if t.get("kind") == "search":
                got |= {h["name"] for h in r.search(t["query"], top_k=10, rerank=True)["tools"]}
        out[s["name"]] = (len(set(s["gt"]) & got), len(s["gt"]))
    return out


def main(ann, tools_path, models, out_md, prefix="s"):
    tools = load_tools(tools_path)
    tasks = load_tasks(ann, {t["name"] for t in tools})
    sessions = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "run" / "sim").glob(f"{prefix}[0-9]*.json"))]
    res = {}
    new_tok = RT.tokenize
    emb = RT.LocalEmbedder(f"{models}/Qwen__Qwen3-Embedding-0.6B")      # 两种分词共用一套模型（显存只够一套）
    rr = RT.LocalReranker(f"{models}/BAAI__bge-reranker-v2-m3")
    for label, tok in (("修复前", tokenize_old), ("修复后", new_tok)):
        r = build(tools, emb, rr, tok)
        res[label] = (task_metrics(r, tasks), session_metrics(r, sessions))
    keys = list(res["修复前"][0])
    L = ["# 检索分词修复的回归门禁", "",
         f"同一套生产检索代码（BM25 + 向量 RRF + 重排），只换分词。由 `experiments/retrieval/regress_tokenizer.py` 生成。", "",
         f"## 1. LiveMCPBench {len(tasks)} 个任务（英文原题）", "",
         "| 分词 | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for label, (tm, _) in res.items():
        L.append(f"| {label} | " + " | ".join(f"{tm[k]:.3f}" if isinstance(tm[k], float) else str(tm[k]) for k in keys) + " |")
    L += ["", f"## 2. 模拟用户会话里 Agent 实际发出的检索词（{len(sessions)} 个会话，多为中文）", "",
          "所需工具出现在该会话任意一次检索前 10 名里的个数。", "",
          "| 会话 | 修复前 | 修复后 |", "|---|---|---|"]
    tot = {"修复前": [0, 0], "修复后": [0, 0]}
    for s in sessions:
        row = []
        for label in ("修复前", "修复后"):
            a, b = res[label][1][s["name"]]
            tot[label][0] += a
            tot[label][1] += b
            row.append(f"{a}/{b}")
        L.append(f"| {s['name']}（卡 {s['card']}） | " + " | ".join(row) + " |")
    L.append("| 合计 | " + " | ".join(f"{tot[k][0]}/{tot[k][1]}" for k in ("修复前", "修复后")) + " |")
    text = "\n".join(L) + "\n"
    Path(out_md).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
