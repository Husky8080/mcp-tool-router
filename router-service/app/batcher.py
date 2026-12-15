"""动态合批（方案见 experiments/PLAN_batching.md）。

检索服务的接口是同步函数，并发请求在各自的线程里，把小批量计算轮流送上 GPU。重排模型一次只算一个请求的 10～30 对，
GPU 利用率低、请求在 GPU 上串行排队（压测里约 4 请求/秒就饱和）。这里把**并发请求**的计算拼成一批再算：
后台线程取到第一个任务后，最多再等 max_wait_ms，期间到达的任务一起算，直到凑够 max_items 条为止。
线上模型服务（Triton 的 dynamic batching 等）都是这个做法。

- MicroBatcher：通用的合批器，fn(items) -> 等长的结果列表；
- BatchedReranker / BatchedEmbedder：分别包住重排模型和查询向量化（工具文档的向量化在建索引时整批做，不经过合批器）。
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np


class _Job:
    __slots__ = ("items", "done", "result", "error")

    def __init__(self, items):
        self.items, self.done, self.result, self.error = items, threading.Event(), None, None


class MicroBatcher:
    def __init__(self, fn, max_items: int = 64, max_wait_ms: float = 4.0, name: str = "batcher"):
        self.fn, self.max_items, self.max_wait = fn, max_items, max_wait_ms / 1000.0
        self.q: queue.Queue = queue.Queue()
        self.stats = {"batches": 0, "jobs": 0, "items": 0}
        threading.Thread(target=self._loop, name=name, daemon=True).start()

    def submit(self, items: list) -> list:
        if not items:
            return []
        job = _Job(list(items))
        self.q.put(job)
        job.done.wait()
        if job.error is not None:
            raise job.error
        return job.result

    def _loop(self):
        while True:
            jobs = [self.q.get()]
            n = len(jobs[0].items)
            deadline = time.perf_counter() + self.max_wait
            while n < self.max_items:
                left = deadline - time.perf_counter()
                if left <= 0:
                    break
                try:
                    j = self.q.get(timeout=left)
                except queue.Empty:
                    break
                jobs.append(j)
                n += len(j.items)
            flat = [x for j in jobs for x in j.items]
            try:
                out = list(self.fn(flat))
                if len(out) != len(flat):
                    raise RuntimeError(f"batched fn returned {len(out)} results for {len(flat)} items")
                k = 0
                for j in jobs:
                    j.result = out[k: k + len(j.items)]
                    k += len(j.items)
            except Exception as e:  # noqa: BLE001  一批失败时这批里的每个请求都收到同一个异常
                for j in jobs:
                    j.error = e
            self.stats["batches"] += 1
            self.stats["jobs"] += len(jobs)
            self.stats["items"] += len(flat)
            for j in jobs:
                j.done.set()


class BatchedReranker:
    """包住 LocalReranker：score(q, docs) 的 (查询, 文档) 对交给合批器，和其他请求的对拼成一批过交叉编码器。"""

    def __init__(self, inner, max_items: int = 64, max_wait_ms: float = 4.0):
        self.inner = inner
        self.batcher = MicroBatcher(lambda pairs: inner.m.predict(pairs, batch_size=max_items, show_progress_bar=False),
                                    max_items, max_wait_ms, "rerank-batcher")

    def score(self, q: str, docs: list[str]) -> list[float]:
        return [float(x) for x in self.batcher.submit([(q, d) for d in docs])]


class BatchedEmbedder:
    """包住 LocalEmbedder：查询向量化走合批器，工具文档（建索引时整批）直接调用原模型。"""

    def __init__(self, inner, max_items: int = 32, max_wait_ms: float = 2.0):
        self.inner = inner
        self.batcher = MicroBatcher(lambda qs: list(inner.encode(qs, is_query=True)), max_items, max_wait_ms, "embed-batcher")

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        if not is_query:
            return self.inner.encode(texts, is_query=False)
        return np.stack(self.batcher.submit(texts))
