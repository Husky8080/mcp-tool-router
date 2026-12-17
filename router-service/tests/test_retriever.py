"""检索核心逻辑的单测：用一个确定性的“假向量模型”替代真实模型，不需要 GPU，也不需要下载权重。"""
import hashlib

import numpy as np
import pytest

from app.retriever import BM25, Retriever, Tool, clean_query, interleave, rrf, tokenize


class FakeEmbedder:
    """词袋哈希向量（归一化）：共享词越多余弦越高。记录被编码过多少条文本，用来验证向量缓存。"""

    def __init__(self, dim=256):
        self.dim, self.encoded = dim, 0

    def encode(self, texts, is_query):
        out = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            for w in tokenize(t):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            out[i] = out[i] / n if n else out[i]
        if not is_query:
            self.encoded += len(texts)
        return out


class FakeDecomposer:
    def __init__(self, subs):
        self.subs = subs

    def decompose(self, q):
        return self.subs


TOOLS = [
    Tool("weather", "get_forecast", "Get the weather forecast for a city"),
    Tool("git", "git_commit", "Record changes to the git repository with a commit message"),
    Tool("fs", "read_file", "Read the contents of a file from disk"),
    Tool("mail", "send_email", "Send an email message to a recipient"),
]


def test_tokenize_splits_camel_and_snake_case_and_drops_stopwords():
    assert tokenize("getWeatherForecast") == ["weather", "forecast", "getweatherforecast"]
    assert tokenize("send_email to the user") == ["send", "email", "user"]


def test_tokenize_keeps_brand_names_joined():
    # 用户写 DeepWiki / GitHub，工具文本里是 deepwiki_fetch / github：两边都要有连写形式才对得上
    assert "deepwiki" in tokenize("查看 GitHub 仓库的 DeepWiki 文档")
    assert "github" in tokenize("查看 GitHub 仓库的 DeepWiki 文档")
    assert "deepwiki" in tokenize("deepwiki_fetch: Fetch a deepwiki.com repo")
    assert tokenize("MCP server") == ["mcp", "server"]                   # 全大写、不含驼峰的词不重复计数


def test_clean_query_removes_paths_and_file_names():
    q = clean_query("summarize /root/pdf/report_2024.pdf and data.xlsx please")
    assert "/root" not in q and "report_2024.pdf" not in q and "data.xlsx" not in q
    assert "summarize" in q


def test_rrf_prefers_items_ranked_high_in_both_lists():
    assert rrf([[1, 2, 3], [2, 3, 1]])[0] == 2
    # 同一列表里的重复项只按第一次出现计分
    assert rrf([[5, 5, 6], [6]])[0] == 6


def test_interleave_round_robin_without_duplicates():
    assert interleave([[1, 2, 3], [4, 1, 5]]) == [1, 4, 2, 3, 5]


def test_bm25_ranks_matching_document_first():
    docs = [tokenize(t.bm25_text()) for t in TOOLS]
    s = BM25(docs).scores(tokenize("commit my changes"))
    assert int(np.argmax(s)) == 1


@pytest.fixture
def retriever():
    r = Retriever(FakeEmbedder())
    r.upsert(TOOLS)
    return r


def test_search_returns_relevant_tool_first(retriever):
    out = retriever.search("send an email to my boss", top_k=2)["tools"]
    assert out[0]["server"] == "mail" and out[0]["name"] == "send_email"
    assert [t["rank"] for t in out] == [1, 2]


def test_server_filter(retriever):
    out = retriever.search("read a file", top_k=5, servers=["git", "mail"])["tools"]
    assert {t["server"] for t in out} <= {"git", "mail"}


def test_replace_server_drops_old_tools_and_reuses_cached_vectors(retriever):
    emb = retriever.embedder
    before = emb.encoded
    r = retriever.replace_server("mail", [Tool("mail", "send_email", "Send an email message to a recipient")])
    assert r["removed"] == 1 and r["embedded"] == 0 and emb.encoded == before   # 内容没变，不重新编码
    r = retriever.replace_server("weather", [])
    assert retriever.stats()["tools"] == 3
    assert all(t["server"] != "weather" for t in retriever.search("weather forecast", top_k=5)["tools"])


def test_decompose_interleaves_subquery_results():
    r = Retriever(FakeEmbedder(), decomposer=FakeDecomposer(["commit changes to git", "send an email"]))
    r.upsert(TOOLS)
    out = r.search("commit and notify", top_k=3, decompose=True)
    names = [t["name"] for t in out["tools"]]
    assert "git_commit" in names and "send_email" in names
    assert out["subqueries"] == ["commit changes to git", "send an email"]


def test_empty_index():
    assert Retriever(FakeEmbedder()).search("anything") == {"tools": [], "subqueries": []}


def test_vector_cache_persists(tmp_path):
    r = Retriever(FakeEmbedder(), cache_dir=str(tmp_path))
    r.upsert(TOOLS)
    emb2 = FakeEmbedder()
    r2 = Retriever(emb2, cache_dir=str(tmp_path))
    assert r2.upsert(TOOLS)["embedded"] == 0 and emb2.encoded == 0


class FakeReranker:
    """查询和文档共有的词越多分越高。"""

    def score(self, q, docs):
        w = set(tokenize(q))
        return [len(w & set(tokenize(d))) / max(1, len(w)) for d in docs]


def test_search_returns_rerank_score_only_for_reranked_tools():
    r = Retriever(FakeEmbedder(), FakeReranker(), None)
    for s in {t.server for t in TOOLS}:
        r.replace_server(s, [t for t in TOOLS if t.server == s])
    got = r.search("weather forecast city", top_k=4, rerank_top_n=2)["tools"]
    assert got[0]["name"] == "get_forecast" and got[0]["score"] == 1.0
    assert [x["score"] is None for x in got] == [False, False, True, True]
    assert all(x["score"] is None for x in r.search("weather forecast city", rerank=False)["tools"])
