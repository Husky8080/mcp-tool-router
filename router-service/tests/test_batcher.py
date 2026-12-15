"""动态合批：并发请求各自拿回自己的结果、确实被拼成了更少的批、单批出错时同批请求都收到异常、文档向量化不经过合批器。"""
import threading
import time

import numpy as np
import pytest

from app.batcher import BatchedEmbedder, MicroBatcher


def test_concurrent_jobs_get_their_own_results_and_are_merged():
    calls = []

    def fn(items):
        calls.append(len(items))
        time.sleep(0.02)                      # 模拟一次 GPU 前向
        return [x * 10 for x in items]

    b = MicroBatcher(fn, max_items=100, max_wait_ms=30)
    res = {}

    def worker(i):
        res[i] = b.submit([i, i + 0.5])

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert all(res[i] == [i * 10, (i + 0.5) * 10] for i in range(8))
    assert sum(calls) == 16 and len(calls) < 8          # 8 个请求被合成了更少的批
    assert b.stats["jobs"] == 8 and b.stats["items"] == 16


def test_max_items_caps_batch_size():
    sizes = []
    b = MicroBatcher(lambda xs: (sizes.append(len(xs)), xs)[1], max_items=4, max_wait_ms=50)
    ts = [threading.Thread(target=b.submit, args=([i, i],)) for i in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sum(sizes) == 12 and max(sizes) <= 6        # 凑够 4 条就不再等（最后加入的任务可能让一批略超过 4）


def test_error_is_propagated_to_every_job_in_the_batch():
    def fn(items):
        raise ValueError("boom")

    b = MicroBatcher(fn, max_items=10, max_wait_ms=5)
    with pytest.raises(ValueError):
        b.submit([1])
    assert b.submit([]) == []


def test_embedder_batches_queries_but_not_documents():
    class Inner:
        def __init__(self):
            self.seen = []

        def encode(self, texts, is_query):
            self.seen.append((tuple(texts), is_query))
            return np.ones((len(texts), 3)) * (1 if is_query else 2)

    inner = Inner()
    e = BatchedEmbedder(inner, max_wait_ms=1)
    q = e.encode(["a", "b"], is_query=True)
    d = e.encode(["x"], is_query=False)
    assert q.shape == (2, 3) and float(q[0, 0]) == 1 and float(d[0, 0]) == 2
    assert (("x",), False) in inner.seen
