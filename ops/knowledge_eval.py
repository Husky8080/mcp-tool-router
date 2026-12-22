"""经验库检索评测：只用关键词、只用向量、两者用 RRF 合并、合并后再用交叉编码器重排，哪种更容易找到同一个故障以前的记录。

python ops/knowledge_eval.py <现场目录> <结果.json> --library-from <以前的结果目录>... --queries-from <这次的结果目录> \
    --embed-model <Qwen3-Embedding 目录> --rerank-model <bge-reranker 目录>

题目都不是手写的：
  成员原话      每个现场成员说的那句话（现场作者写的）。建索引时去掉记录里的“成员原话”，否则就是原样匹配
  Agent 的现象  这一轮评测里，模型自己写的“查到的现象”
库是以前几轮里答对的结论，每个故障有好几条，比只放一条更像真的积累下来的经验库。
同一个故障的记录都算查对；另外数一下第一条是不是别的故障：经验库被当成线索，第一条错了最容易带偏。
不调用大模型，不花钱。
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import score                                # noqa: E402
from knowledge import BM25, INSTRUCT, case_text, rrf, tokens   # noqa: E402

DEPTH = 20          # 每种检索取前 20 个，和 knowledge.py 一样


def records(cases, folders):
    """以前几轮里答对的结论，写成和网关确认时一样的字段。"""
    out = []
    for folder in folders:
        for path in sorted(folder.glob("*__gateway__*.json")):
            case = path.stem.split("__")[0]
            truth = cases / case / "case.json"
            if not truth.exists():
                continue
            run = json.loads(path.read_text(encoding="utf-8"))
            c = run.get("final")
            if not c or not score(run, json.loads(truth.read_text(encoding="utf-8")))["right"]:
                continue
            loc = c.get("location") or {}
            out.append({"scene": case, "from": f"{folder.name}/{path.name}",
                        "report": json.loads(truth.read_text(encoding="utf-8"))["alert"],
                        "symptom": (c.get("symptom") or {}).get("statement"),
                        **{k: c.get(k) for k in ("code", "target", "root_cause")},
                        "location": {k: loc[k] for k in ("code",) if loc.get(k)}})
    return out


def queries(cases, folder):
    alerts = [{"kind": "成员原话", "scene": d.name, "text": json.loads((d / "case.json").read_text(encoding="utf-8"))["alert"]}
              for d in sorted(cases.iterdir()) if (d / "case.json").exists()]
    seen, observed = set(), []
    for path in sorted(folder.glob("*__gateway__*.json")):
        c = json.loads(path.read_text(encoding="utf-8")).get("final") or {}
        text = (c.get("symptom") or {}).get("statement")
        case = path.stem.split("__")[0]
        if text and (case, text) not in seen and (cases / case / "case.json").exists():
            seen.add((case, text))
            observed.append({"kind": "Agent 的现象", "scene": case, "text": text})
    return alerts, observed


class Searcher:
    def __init__(self, items, text, embedder, reranker):
        self.items, self.texts = items, [text(i) for i in items]
        self.bm25 = BM25([tokens(t) for t in self.texts])
        self.embedder, self.reranker = embedder, reranker
        self.vectors = embedder.encode(self.texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)

    def rank(self, query, method):
        s = self.bm25.scores(tokens(query))
        keyword = [int(i) for i in s.argsort()[::-1] if s[i] > 0][:DEPTH]
        if method == "关键词":
            return keyword
        q = self.embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True, prompt=INSTRUCT)[0]
        vector = [int(i) for i in (self.vectors @ q).argsort()[::-1][:DEPTH]]
        if method == "向量":
            return vector
        merged = rrf([keyword, vector])[:DEPTH]
        if method == "合并":
            return merged
        scores = self.reranker.predict([(query, self.texts[i]) for i in merged], batch_size=32, show_progress_bar=False)
        return [merged[i] for i in np.argsort(-np.asarray(scores))]


def measure(searcher, qs, method, drop_scene=False):
    rows = []
    for q in qs:
        order = searcher.rank(q["text"], method)
        scenes = [searcher.items[i]["scene"] for i in order]
        codes = [searcher.items[i]["code"] for i in order]
        if drop_scene:          # 第一次出现的故障：库里没有它，看第一条是不是同一种原因
            keep = [k for k, s in enumerate(scenes) if s != q["scene"]]
            scenes, codes = [scenes[k] for k in keep], [codes[k] for k in keep]
            rows.append({"scene": q["scene"], "same_cause_top1": bool(codes) and codes[0] == q["code"], "empty": not codes})
            continue
        first = next((k for k, s in enumerate(scenes) if s == q["scene"]), None)
        rows.append({"scene": q["scene"], "hit1": first == 0, "hit3": first is not None and first < 3,
                     "rr": 0 if first is None else 1 / (first + 1), "other_top1": bool(scenes) and scenes[0] != q["scene"]})
    return rows


def interval(rows, key, base=None, n=2000, seed=0):
    """按故障整组重抽，算平均值的 95% 区间；给了 base 就算和 base 的差。同一个故障的几道题不是独立的。"""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["scene"], []).append(i)
    names, rng, out = sorted(groups), random.Random(seed), []
    value = lambda idx: np.mean([rows[i][key] - (base[i][key] if base else 0) for i in idx])
    for _ in range(n):
        out.append(value([i for g in (rng.choice(names) for _ in names) for i in groups[g]]))
    return round(float(value(range(len(rows)))), 3), [round(float(np.percentile(out, 2.5)), 3), round(float(np.percentile(out, 97.5)), 3)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cases", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--library-from", type=Path, nargs="+", required=True)
    p.add_argument("--queries-from", type=Path, required=True)
    p.add_argument("--embed-model", required=True)
    p.add_argument("--rerank-model", required=True)
    a = p.parse_args()
    from sentence_transformers import CrossEncoder, SentenceTransformer
    embedder, reranker = SentenceTransformer(a.embed_model), CrossEncoder(a.rerank_model, max_length=512)
    library = records(a.cases, a.library_from)
    alerts, observed = queries(a.cases, a.queries_from)
    codes = {d.name: json.loads((d / "case.json").read_text(encoding="utf-8"))["cause"] for d in a.cases.iterdir() if (d / "case.json").exists()}
    for q in alerts:
        q["code"] = codes[q["scene"]]
    without_report = lambda c: case_text({**c, "report": None})
    searchers = {"成员原话": Searcher(library, without_report, embedder, reranker), "Agent 的现象": Searcher(library, case_text, embedder, reranker)}
    sets = {"成员原话": alerts, "Agent 的现象": observed}
    methods = ["关键词", "向量", "合并", "合并后重排"]
    result = {"library": {"records": len(library), "scenes": len({r["scene"] for r in library})},
              "queries": {k: len(v) for k, v in sets.items()}, "sets": {}}
    for name, qs in sets.items():
        rows = {m: measure(searchers[name], qs, m) for m in methods}
        result["sets"][name] = {m: {k: interval(rows[m], k) for k in ("hit1", "hit3", "rr", "other_top1")} for m in methods}
        result["sets"][name]["比合并"] = {m: {k: interval(rows[m], k, rows["合并"]) for k in ("hit1", "hit3", "rr")} for m in methods if m != "合并"}
    novel = {m: measure(searchers["成员原话"], alerts, m, drop_scene=True) for m in methods}
    shared = sum(any(r["code"] == q["code"] and r["scene"] != q["scene"] for r in library) for q in alerts)
    result["第一次出现"] = {"库里有同一种原因的别的故障": f"{shared} / {len(alerts)}",
                         **{m: {"第一条原因相同": interval(novel[m], "same_cause_top1")} for m in methods}}
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
