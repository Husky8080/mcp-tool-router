"""工具检索核心：字段级文档、BM25 + 向量 RRF 混合、可选重排和查询分解。线程安全，支持增量更新。"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the and or of to in on for with by from at as is are be this that these those it its into
about over under then than also please using use via your you my me i we our can could would should will do does
make create get find give show tell provide based all any some each every which what when where who how""".split())
QUERY_INSTRUCT = "Instruct: Given a user task, retrieve the tools needed to complete it\nQuery:"


CAMEL_RE = re.compile(r"[A-Za-z0-9]*[a-z][A-Z][A-Za-z0-9]*")


def tokenize(s: str) -> list[str]:
    """驼峰拆开（getTrending -> get trending），同时保留驼峰词原样连写的形式（DeepWiki -> deep wiki deepwiki）。
    只拆不留的话，用户写的品牌名 DeepWiki、GitHub 和工具文本里的 deepwiki、github 永远对不上
    （2026-12-17 中文模拟用户会话里发现：查“DeepWiki”前 10 名里没有 deepwiki_fetch）。"""
    joined = [w.lower() for w in CAMEL_RE.findall(s)]
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"[_\-./:]", " ", s).lower()
    return [t for t in TOKEN_RE.findall(s) + joined if t not in STOPWORDS]


def clean_query(q: str) -> str:
    q = re.sub(r"(/[\w.\-]+)+/?", " ", q)
    return re.sub(r"\b[\w\-]+\.(pdf|docx?|xlsx?|csv|png|jpe?g|txt|md|json|pptx?)\b", " ", q, flags=re.I)


@dataclass
class Tool:
    server: str
    name: str
    description: str = ""
    input_schema: dict = field(default_factory=dict)
    server_description: str = ""
    annotations: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.server}/{self.name}"

    def params_text(self) -> str:
        props = (self.input_schema or {}).get("properties") or {}
        return " ".join(f"{k} {(v or {}).get('description', '')}" for k, v in props.items())

    def bm25_text(self) -> str:
        return " ".join([self.name] * 3 + [self.description, self.server, self.server_description, self.params_text()])

    def dense_text(self, limit=1200) -> str:
        s = f"{self.name}: {self.description} | server: {self.server}. {self.server_description[:200]} | params: {self.params_text()}"
        return s[:limit]

    def content_hash(self) -> str:
        return hashlib.sha1(self.dense_text().encode()).hexdigest()


class BM25:
    def __init__(self, docs: list[list[str]], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avgdl = (sum(self.lens) / len(docs)) if docs else 1.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, q: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for i, (tf, dl) in enumerate(zip(self.tf, self.lens)):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    score = defaultdict(float)
    for ranking in rankings:
        for r, idx in enumerate(dict.fromkeys(ranking), start=1):
            score[idx] += 1.0 / (k + r)
    return sorted(score, key=lambda i: -score[i])


def interleave(lists: list[list[int]]) -> list[int]:
    out, seen = [], set()
    for r in range(max((len(l) for l in lists), default=0)):
        for l in lists:
            if r < len(l) and l[r] not in seen:
                seen.add(l[r])
                out.append(l[r])
    return out


class Retriever:
    """embedder: 有 encode(texts, is_query) -> np.ndarray（已归一化）的对象；reranker、decomposer 可选。"""

    def __init__(self, embedder, reranker=None, decomposer=None, cache_dir: str | None = None, rerank_top_n: int = 30):
        self.embedder, self.reranker, self.decomposer = embedder, reranker, decomposer
        self.rerank_top_n = rerank_top_n
        self.tools: dict[str, Tool] = {}
        self._vec_cache: dict[str, np.ndarray] = {}
        self._lock = threading.RLock()
        self._snapshot = None  # (tool 列表, BM25, 向量矩阵)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            f = self.cache_dir / "vectors.npz"
            if f.exists():
                d = np.load(f)
                self._vec_cache = {k: d[k] for k in d.files}

    # ------------------------------------------------------------------ 索引维护
    def upsert(self, tools: list[Tool]) -> dict:
        with self._lock:
            new = [t for t in tools if t.content_hash() not in self._vec_cache]
            if new:
                vecs = self.embedder.encode([t.dense_text() for t in new], is_query=False)
                for t, v in zip(new, vecs):
                    self._vec_cache[t.content_hash()] = v
                self._persist()
            for t in tools:
                self.tools[t.id] = t
            self._rebuild()
            return {"upserted": len(tools), "embedded": len(new), "total": len(self.tools)}

    def remove_server(self, server: str) -> int:
        with self._lock:
            ids = [i for i, t in self.tools.items() if t.server == server]
            for i in ids:
                del self.tools[i]
            self._rebuild()
            return len(ids)

    def replace_server(self, server: str, tools: list[Tool]) -> dict:
        """上游发出 tools/list_changed 后，用新列表整体替换该服务器的工具。"""
        with self._lock:
            removed = self.remove_server(server)
            r = self.upsert(tools)
            r["removed"] = removed
            return r

    def _rebuild(self):
        tl = list(self.tools.values())
        if not tl:
            self._snapshot = None
            return
        bm = BM25([tokenize(t.bm25_text()) for t in tl])
        mat = np.stack([self._vec_cache[t.content_hash()] for t in tl])
        self._snapshot = (tl, bm, mat)

    def _persist(self):
        if self.cache_dir:
            np.savez(self.cache_dir / "vectors.npz", **self._vec_cache)

    # ------------------------------------------------------------------ 检索
    def _hybrid(self, snap, q: str, servers: set | None) -> list[int]:
        tl, bm, mat = snap
        cq = clean_query(q)
        bs = bm.scores(tokenize(cq))
        ds = mat @ self.embedder.encode([cq], is_query=True)[0]
        allow = [i for i, t in enumerate(tl) if servers is None or t.server in servers]
        r_bm = sorted(allow, key=lambda i: -bs[i])
        r_ds = sorted(allow, key=lambda i: -ds[i])
        return rrf([r_bm, r_ds])

    def _rerank(self, snap, q: str, cand: list[int], n: int, scores: dict | None = None) -> list[int]:
        """scores 不为 None 时，把重排过的候选的分数（0～1）记进去；多个子查询都命中时取最高分。"""
        if not self.reranker or not cand:
            return cand
        tl = snap[0]
        head = cand[:n]
        sc = self.reranker.score(clean_query(q), [tl[i].dense_text(600) for i in head])
        if scores is not None:
            for i, v in zip(head, sc):
                scores[i] = max(scores.get(i, 0.0), float(v))
        order = [head[j] for j in np.argsort(-np.asarray(sc))]
        return order + cand[len(head):]

    def search(self, query: str, top_k: int = 5, servers: list[str] | None = None, rerank: bool = True,
               decompose: bool = False, rerank_top_n: int | None = None) -> dict:
        """rerank_top_n：本次重排前多少个候选，不传则用构造时的默认值。"""
        snap = self._snapshot
        if snap is None:
            return {"tools": [], "subqueries": []}
        sv = set(servers) if servers else None
        subs = self.decomposer.decompose(query) if (decompose and self.decomposer) else []
        lists, scores = [], {}
        for q in [query] + subs:
            h = self._hybrid(snap, q, sv)
            lists.append(self._rerank(snap, q, h, rerank_top_n or self.rerank_top_n, scores) if rerank else h)
        order = interleave(lists) if len(lists) > 1 else lists[0]
        tl = snap[0]
        out = [{"server": tl[i].server, "name": tl[i].name, "description": tl[i].description,
                "input_schema": tl[i].input_schema, "annotations": tl[i].annotations, "rank": r + 1,
                "score": round(scores[i], 4) if i in scores else None}   # 没重排的没有分数
               for r, i in enumerate(order[:top_k])]
        return {"tools": out, "subqueries": subs}

    def stats(self) -> dict:
        snap = self._snapshot
        servers = Counter(t.server for t in self.tools.values())
        return {"tools": len(self.tools), "servers": len(servers), "vectors_cached": len(self._vec_cache),
                "indexed": snap is not None}


# ---------------------------------------------------------------------- 可插拔的模型后端
class LocalEmbedder:
    def __init__(self, path: str, device: str = "cuda"):
        import torch
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(path, device=device, model_kwargs={"torch_dtype": torch.float32})
        self.m.max_seq_length = 1024  # 防止超长查询/工具描述在 fp32 注意力下显存爆炸，与离线实验保持一致

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        kw = {"prompt": QUERY_INSTRUCT} if is_query else {}
        return self.m.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, **kw)


class LocalReranker:
    def __init__(self, path: str, device: str = "cuda"):
        import torch
        from sentence_transformers import CrossEncoder
        self.m = CrossEncoder(path, device=device, max_length=512, model_kwargs={"torch_dtype": torch.float32})

    def score(self, q: str, docs: list[str]) -> list[float]:
        return list(self.m.predict([(q, d) for d in docs], batch_size=32, show_progress_bar=False))


class LLMDecomposer:
    """用 OpenAI 兼容接口把任务拆成子意图；结果按查询缓存在内存里（LRU）。失败时降级为不分解。"""

    PROMPT = ("Split the user task into the minimal list of atomic tool actions needed to complete it. Each action is a "
              "short imperative phrase naming the operation and object. Do not include file paths or specific names. "
              "Output only a JSON array of strings.\n\nTask: {q}")

    def __init__(self, client, model: str, max_items: int = 6, cache_size: int = 2048):
        from functools import lru_cache
        self.client, self.model, self.max_items = client, model, max_items
        self.decompose = lru_cache(maxsize=cache_size)(self._decompose)

    def _decompose(self, q: str) -> list[str]:
        try:
            r = self.client.chat.completions.create(model=self.model, temperature=0, max_tokens=200, timeout=20,
                                                    messages=[{"role": "user", "content": self.PROMPT.format(q=clean_query(q))}])
            text = r.choices[0].message.content or ""
            m = re.search(r"\[.*\]", text, re.S)
            items = json.loads(m.group(0)) if m else []
            return [str(x) for x in items if str(x).strip()][: self.max_items]
        except Exception:
            return []
