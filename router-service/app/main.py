"""工具检索服务（FastAPI）。只监听本机，由 Java 网关调用。

环境变量：
    EMBED_MODEL   向量模型目录（必填）
    RERANK_MODEL  重排模型目录（可选，不填则不重排）
    DEVICE        cuda / cpu（默认 cuda）
    CACHE_DIR     工具向量缓存目录（默认 ./cache）
    DECOMPOSE     1 表示启用查询分解（需要 .env 里的 LLM Key）
    GUARD_REVIEW  1 表示启用工具定义的 LLM 复核接口 /v1/guard/review（网关对规则灰区的工具调用，需要 LLM Key）
    RERANK_TOP_N  重排窗口下限（默认 10）；实际重排 max(RERANK_TOP_N, 2*top_k) 个候选。
                  效果-延迟权衡见 experiments/results/latency_sweep.md
    BATCH         默认 1：把并发请求的查询向量化和重排动态合批（见 app/batcher.py；压测见 experiments/results/batching.md）；0 关闭
    BATCH_WAIT_MS 重排合批最多等多久（默认 4 ms；查询向量化固定最多等 2 ms）
    BATCH_MAX_PAIRS 一批最多多少个（查询, 工具）对（默认 64）
    OMP_NUM_THREADS / OPENBLAS_NUM_THREADS  CPU 线程数，默认值和原因见 app/__init__.py
启动：uvicorn app.main:app --host 127.0.0.1 --port 8090
"""
from __future__ import annotations

import os
import time
from collections import deque

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .retriever import LLMDecomposer, LocalEmbedder, LocalReranker, Retriever, Tool


class ToolIn(BaseModel):
    server: str | None = None
    name: str
    description: str = ""
    input_schema: dict = Field(default_factory=dict)
    annotations: dict | None = None
    server_description: str = ""


class ReplaceReq(BaseModel):
    server_description: str = ""
    tools: list[ToolIn]


class ReviewReq(BaseModel):
    server: str
    name: str
    description: str = ""
    input_schema: dict = Field(default_factory=dict)


class SearchReq(BaseModel):
    query: str
    top_k: int = Field(5, ge=1, le=50)
    servers: list[str] | None = None
    rerank: bool = True
    decompose: bool = False


class RerankReq(BaseModel):
    query: str
    texts: list[str] = Field(..., max_length=64)


class EmbedReq(BaseModel):
    texts: list[str] = Field(..., max_length=256)
    instruct: str | None = None       # 查询加说明，文档不加；排查经验库用，和工具检索的说明不同


def _build() -> Retriever:
    device = os.environ.get("DEVICE", "cuda")
    emb = LocalEmbedder(os.environ["EMBED_MODEL"], device)
    rr = LocalReranker(os.environ["RERANK_MODEL"], device) if os.environ.get("RERANK_MODEL") else None
    if os.environ.get("BATCH", "1") == "1":
        from .batcher import BatchedEmbedder, BatchedReranker
        emb = BatchedEmbedder(emb, max_wait_ms=2.0)
        if rr is not None:
            rr = BatchedReranker(rr, int(os.environ.get("BATCH_MAX_PAIRS", "64")), float(os.environ.get("BATCH_WAIT_MS", "4")))
    dec = None
    if os.environ.get("DECOMPOSE") == "1":
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "retrieval"))
        from llm_api import load_env
        from openai import OpenAI
        load_env()
        key = os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        client = OpenAI(api_key=key, base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"),
                        default_headers={}, max_retries=1)
        client_chat = client.with_options(timeout=20)
        dec = LLMDecomposer(_NoThinking(client_chat), os.environ.get("LLM_MODEL", "deepseek-flash"))
    return Retriever(emb, rr, dec, cache_dir=os.environ.get("CACHE_DIR", "cache"),
                     rerank_top_n=int(os.environ.get("RERANK_TOP_N", "10")))


class _NoThinking:
    """包一层，给 DeepSeek 请求统一关掉思考模式（简单任务不需要）。"""

    def __init__(self, client):
        self._c = client
        self.chat = self
        self.completions = self

    def create(self, **kw):
        kw.setdefault("extra_body", {"thinking": {"type": "disabled"}})
        kw.pop("timeout", None)
        return self._c.chat.completions.create(**kw)


app = FastAPI(title="MCP Tool Retrieval Service", version="0.1.0")
retriever: Retriever | None = None
reviewer = None
latencies: deque = deque(maxlen=2000)
counters = {"search": 0, "upsert": 0, "errors": 0}


@app.on_event("startup")
def _startup():
    global retriever, reviewer
    retriever = _build()
    if os.environ.get("GUARD_REVIEW") == "1":
        from .guard_review import ToolReviewer
        reviewer = ToolReviewer(os.path.join(os.environ.get("CACHE_DIR", "cache"), "guard_review"))


def _tool(t: ToolIn, server: str, server_desc: str) -> Tool:
    return Tool(server=server, name=t.name, description=t.description or "", input_schema=t.input_schema or {},
                server_description=t.server_description or server_desc, annotations=t.annotations or {})


@app.put("/v1/servers/{server}/tools")
def replace_server(server: str, req: ReplaceReq):
    counters["upsert"] += 1
    return retriever.replace_server(server, [_tool(t, server, req.server_description) for t in req.tools])


@app.delete("/v1/servers/{server}")
def delete_server(server: str):
    return {"removed": retriever.remove_server(server)}


@app.post("/v1/search")
def search(req: SearchReq):
    t0 = time.perf_counter()
    try:
        # 重排窗口取返回数的 2 倍、至少 RERANK_TOP_N：top_k=5 时只重排 10 个（TITAN Xp 上 p50 233 ms，重排 30 个要 712 ms）
        r = retriever.search(req.query, req.top_k, req.servers, req.rerank, req.decompose,
                             rerank_top_n=max(retriever.rerank_top_n, 2 * req.top_k))
    except Exception as e:  # noqa: BLE001
        counters["errors"] += 1
        raise HTTPException(500, str(e))
    ms = (time.perf_counter() - t0) * 1000
    latencies.append(ms)
    counters["search"] += 1
    r["latency_ms"] = round(ms, 1)
    r["indexed"] = len(retriever.tools)   # 刚重启时索引是空的；网关据此发现结果不全，改用关键词检索并重推索引
    return r


@app.post("/v1/embed")
def embed(req: EmbedReq):
    """给别的检索（排查经验库、平台文档）复用同一个向量模型，免得每个进程各加载一份。返回归一化后的向量。"""
    inner = getattr(retriever.embedder, "inner", retriever.embedder)     # 合批包装只管工具查询，这里直接用模型
    kw = {"prompt": req.instruct} if req.instruct else {}
    vecs = inner.m.encode(req.texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, **kw)
    return {"vectors": [[round(float(x), 6) for x in v] for v in vecs]}


@app.post("/v1/rerank")
def rerank(req: RerankReq):
    """给排查经验库复用重排模型（交叉编码器）：返回每段文字和查询的相关分数，越大越相关。没配重排模型时返回 503。"""
    if retriever.reranker is None:
        raise HTTPException(503, "reranker disabled (set RERANK_MODEL)")
    return {"scores": [round(float(x), 6) for x in retriever.reranker.score(req.query, req.texts)]}


@app.post("/v1/guard/review")
def guard_review(req: ReviewReq):
    if reviewer is None:
        raise HTTPException(503, "guard review disabled (set GUARD_REVIEW=1)")
    try:
        return reviewer.review(req.server, req.name, req.description, req.input_schema)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"review failed: {e}")


@app.get("/v1/stats")
def stats():
    lat = sorted(latencies)
    p = (lambda q: round(lat[min(len(lat) - 1, int(len(lat) * q))], 1)) if lat else (lambda q: None)
    out = {**retriever.stats(), **counters, "latency_ms": {"p50": p(0.5), "p95": p(0.95), "n": len(lat)}}
    for name, obj in (("embed_batch", retriever.embedder), ("rerank_batch", retriever.reranker)):
        st = getattr(getattr(obj, "batcher", None), "stats", None)
        if st and st["batches"]:
            out[name] = {**st, "jobs_per_batch": round(st["jobs"] / st["batches"], 2), "items_per_batch": round(st["items"] / st["batches"], 1)}
    if reviewer is not None:
        out["guard_review"] = reviewer.stats
    return out


@app.get("/health")
def health():
    return {"status": "ok"}
