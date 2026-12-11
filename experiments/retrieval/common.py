"""工具检索实验的公共代码：数据加载、分词、BM25、RRF 融合、评测指标。只用标准库。"""
import json
import math
import re
from collections import Counter, defaultdict

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the and or of to in on for with by from at as is are be this that these those it its into
about over under then than also please using use via your you my me i we our can could would should will do does
make create get find give show tell provide based all any some each every which what when where who how""".split())


def split_identifier(s: str) -> str:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return re.sub(r"[_\-./:]", " ", s)


def tokenize(s: str, drop_stop: bool = False) -> list[str]:
    toks = TOKEN_RE.findall(split_identifier(s).lower())
    return [t for t in toks if t not in STOPWORDS] if drop_stop else toks


def clean_query(q: str) -> str:
    """去掉对检索无用的路径和文件名，比如 /root/pdf/report.pdf。"""
    q = re.sub(r"(/[\w.\-]+)+/?", " ", q)
    q = re.sub(r"\b[\w\-]+\.(pdf|docx?|xlsx?|csv|png|jpe?g|txt|md|json|pptx?)\b", " ", q, flags=re.I)
    return q


def load_tools(path):
    servers = json.load(open(path, encoding="utf-8"))
    tools = []
    for s in servers:
        for key, v in (s.get("tools") or {}).items():
            for t in v.get("tools", []):
                props = (t.get("inputSchema") or {}).get("properties") or {}
                tools.append({
                    "name": t["name"],
                    "server": s.get("name", key),
                    "server_desc": s.get("description", "") or "",
                    "category": s.get("category", ""),
                    "desc": t.get("description") or "",
                    "params": " ".join(f"{k} {(p or {}).get('description', '')}" for k, p in props.items()),
                    "schema": t.get("inputSchema") or {},
                })
    return tools


def load_tasks(path, valid_names):
    tasks = []
    for a in json.load(open(path, encoding="utf-8")):
        raw = a["Annotator Metadata"].get("Tools", "")
        gt = [re.sub(r"^\s*\d+[\.\)]\s*", "", l).strip().strip("`") for l in raw.splitlines() if l.strip()]
        gt = [g for g in gt if g in valid_names]
        if gt:
            tasks.append({"id": a["task_id"], "query": a["Question"], "gt": list(dict.fromkeys(gt)), "category": a["category"]})
    return tasks


def tool_text(t, fields=("name", "desc", "server", "server_desc", "params")) -> str:
    return " ".join(t[f] for f in fields)


class BM25:
    def __init__(self, docs: list[list[str]], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avgdl = sum(self.lens) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, q: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.docs, self.lens):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


def rank_indices(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def rrf(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[int]:
    """倒数排名融合（手册 4.2.2）：每路按名次给 w/(k+rank) 分，跨路累加。"""
    weights = weights or [1.0] * len(rankings)
    score = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        seen = set()
        r = 0
        for idx in ranking:
            if idx in seen:
                continue
            seen.add(idx)
            r += 1
            score[idx] += w / (k + r)
    return sorted(score, key=lambda i: -score[i])


def names_from_indices(tools, order: list[int]) -> list[str]:
    return list(dict.fromkeys(tools[i]["name"] for i in order))


def evaluate(tasks, ranked_names_fn, ks=(5, 10, 20)):
    res = defaultdict(list)
    for task in tasks:
        names = ranked_names_fn(task)
        gt = set(task["gt"])
        for k in ks:
            top = names[:k]
            hit = gt & set(top)
            res[f"Recall@{k}"].append(len(hit) / len(gt))
            res[f"Complete@{k}"].append(1.0 if hit == gt else 0.0)
            dcg = sum(1 / math.log2(i + 2) for i, n in enumerate(top) if n in gt)
            idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gt), k)))
            res[f"nDCG@{k}"].append(dcg / idcg)
    return {m: sum(v) / len(v) for m, v in res.items()}


METRICS = ["Recall@5", "nDCG@5", "Complete@5", "Recall@10", "Complete@10", "Recall@20", "Complete@20"]


def table(rows, title, notes=()):
    lines = [f"## {title}", ""] + [f"- {n}" for n in notes] + ([""] if notes else [])
    lines += ["| 方法 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for label, r in rows:
        lines.append(f"| {label} | " + " | ".join(f"{r[m]:.3f}" for m in METRICS) + " |")
    return "\n".join(lines) + "\n"
