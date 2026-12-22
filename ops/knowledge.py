"""排查经验库：以前排查过、由人确认过的结论，以及平台的文档。python ops/knowledge.py

只读。网关把它的结果标成“线索”：Agent 可以据此想到该查什么，但不能引用它当依据（见网关的 ConclusionChecker）。
同样的现象，上次的原因不一定是这次的原因，所以结论必须用这次重新查到的证据。

记忆只由人写入：在 /ops.html 上确认一次排查的结论，网关把它追加到经验库文件。
Agent 自己不能写，免得错的结论、日志里的投毒内容进到记忆里，以后一直被当成经验。

  KNOWLEDGE_CASES  经验库文件（JSON Lines，每行一次被确认的结论），默认 logs/cases.jsonl
  KNOWLEDGE_DOCS   文档目录，读其中的 *.md
  KNOWLEDGE_STALE_DAYS  确认了多少天以上的记录要提醒“平台之后可能改过”，默认 90
  KNOWLEDGE_EMBED  检索服务地址，比如 http://127.0.0.1:8090。不设或连不上时只用关键词检索，结果里会写明

检索：关键词和向量各取前 20，RRF 合并，再用交叉编码器重排。ops/knowledge_eval.py 的评测里，只合并不重排比只用关键词还差
（向量这一路弱，把关键词排对的挤下去了），重排后最好。所以重排不可用时，只用关键词。
"""
import datetime
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "router-service"))
from app.retriever import BM25, rrf     # noqa: E402  和工具检索用同一套 BM25 和 RRF

CHILD = 300         # 小块的字数：检索用小块，准
PARENT = 1200       # 返回给模型的整节最多这么多字：命中小块，交出它所在的那一节，意思完整
INSTRUCT = "Instruct: Given a fault symptom on a GPU training platform, retrieve past incidents or documentation that help diagnose it\nQuery:"
STALE_DAYS = int(os.environ.get("KNOWLEDGE_STALE_DAYS", "90"))
WORD = re.compile(r"[a-z0-9_.]+")
HAN = re.compile(r"[\u4e00-\u9fff]+")


def tokens(text):
    """中文按相邻两个字切，英文、代码名按词切。没有分词词典也能检索中文。"""
    text = text.lower()
    out = WORD.findall(text)
    for run in HAN.findall(text):
        out += [run[i:i + 2] for i in range(len(run) - 1)] or [run]
    return out


def sections(markdown, source):
    """按标题切成节，再把每节切成小块。按行切、相邻小块重叠一行，表格的一行不会被拦腰切断。"""
    out, path, lines = [], [], []

    def flush():
        body = [l for l in lines if l.strip()]
        if not body:
            return
        parent = {"source": source, "title": " > ".join(path) or source, "text": "\n".join(body)}
        chunk = []
        for line in body:
            if chunk and len("\n".join(chunk + [line])) > CHILD:
                out.append({**parent, "child": "\n".join(chunk)})
                chunk = chunk[-1:]      # 重叠一行：上一块的最后一行也放进下一块
            chunk.append(line)
        out.append({**parent, "child": "\n".join(chunk)})

    for line in markdown.splitlines():
        m = re.match(r"(#{1,4})\s+(.*)", line)
        if m:
            flush()
            lines = []
            path = path[:len(m.group(1)) - 1] + [m.group(2).strip()]
        else:
            lines.append(line)
    flush()
    return out


def case_text(c):
    """成员的原话最像下一次别人会怎么说，所以也拿来检索。"""
    loc = c.get("location") or {}
    return " ".join(str(x) for x in (c.get("report"), c.get("symptom"), c.get("code"), c.get("target"), c.get("root_cause"), loc.get("code")) if x)


class Index:
    def __init__(self, items, text, embed_url):
        self.items, self.text, self.embed_url = items, text, embed_url
        self.bm25 = BM25([tokens(text(i)) for i in items]) if items else None
        self.vectors, self.vector_error = None, None
        if items and embed_url:
            try:
                self.vectors = embed(embed_url, [text(i) for i in items])
            except OSError as e:
                self.vector_error = str(e)

    def search(self, query, limit):
        """关键词和向量各排一次名，RRF 合并，再重排。返回结果和一句说明（用了哪几种检索）。"""
        if not self.items:
            return [], ""
        scores = self.bm25.scores(tokens(query))
        keyword = [int(i) for i in scores.argsort()[::-1] if scores[i] > 0][:20]
        if self.vectors is None:
            return [self.items[i] for i in keyword][:limit * 4], "（向量检索不可用，只用了关键词）"
        try:
            q = embed(self.embed_url, [query], INSTRUCT)[0]
            sims = [sum(a * b for a, b in zip(q, v)) for v in self.vectors]
            merged = rrf([keyword, sorted(range(len(sims)), key=lambda i: -sims[i])[:20]])[:20]
            order = rerank(self.embed_url, query, [self.text(self.items[i]) for i in merged])
            return [self.items[merged[k]] for k in order][:limit * 4], ""
        except OSError:
            return [self.items[i] for i in keyword][:limit * 4], "（向量检索或重排这次没有返回，只用了关键词）"


def embed(url, texts, instruct=None):
    body = json.dumps({"texts": texts, "instruct": instruct}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/embed", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())["vectors"]


def rerank(url, query, texts):
    """交叉编码器把查询和每段文字放在一起打分，比两边各算向量再比准。返回按分数从高到低的下标。"""
    body = json.dumps({"query": query, "texts": texts}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/rerank", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        scores = json.loads(r.read())["scores"]
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def load_cases(path):
    """只返回还有效的记录。文件只追加：撤回写一行 {"retract": 编号}，替换是新记录里带 "replaces": 编号。
    以前没有编号的记录按它是第几条编成 #1、#2……，和网关的 Investigations.cases() 一样。"""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue        # 写到一半的行跳过，不影响其他记录
    retracted = {str(r["retract"]) for r in rows if r.get("retract")}
    records = [r for r in rows if not r.get("retract")]
    replaced = {str(r["replaces"]) for r in records if r.get("replaces")}
    numbered = [{**r, "id": r.get("id") or f"#{n}"} for n, r in enumerate(records, 1)]
    return [r for r in numbered if r["id"] not in retracted | replaced]


def age(at, today=None):
    """确认了多少天；太久的提醒一句：平台、代码之后可能改过，以前的原因不一定还成立。"""
    try:
        days = ((today or datetime.date.today()) - datetime.date.fromisoformat(str(at)[:10])).days
    except ValueError:
        return ""
    return f"，{days} 天前确认的，之后平台可能改过，先核对" if days > STALE_DAYS else ""


def format_cases(found, note, limit, today=None):
    if not found:
        return "经验库里没有相似的记录。"
    found = found[:limit]
    head = ["以下是以前排查过、由人确认过的结论，**不是这次查到的数据**。同样的现象，这次的原因可能不同：只用它想到该查什么，结论要用这次查到的证据。" + note]
    causes = {c.get("code") for c in found}
    if len(causes) > 1:
        head.append(f"这 {len(found)} 条现象相近，原因却有 {len(causes)} 种：{'、'.join(sorted(map(str, causes)))}。")
    for n, c in enumerate(found, 1):
        loc = c.get("location") or {}
        where = "；位置 " + loc["code"] + (f"（提交 {loc['commit']}）" if loc.get("commit") else "") if loc.get("code") else ""
        said = f"成员当时说：{c['report']}\n   " if c.get("report") else ""
        head.append(f"{n}. [{str(c.get('at', ''))[:10]} 由 {c.get('by', '?')} 确认{age(c.get('at', ''), today)}] {said}查到的现象：{c.get('symptom', '')}\n"
                    f"   原因 {c.get('code', '')} {c.get('target', '')}：{c.get('root_cause', '')}{where}\n"
                    f"   当时的修法：{c.get('fix', '')}")
    return "\n".join(head)


def format_docs(found, note, limit):
    if not found:
        return "文档里没有相关内容。"
    out, seen = ["以下是平台文档的片段，描述的是设计上应该怎样，不是这次的运行状态。" + note], set()
    for d in found:
        key = (d["source"], d["title"])
        if key in seen:         # 同一节的几个小块都命中时只给一次
            continue
        seen.add(key)
        out.append(f"[{d['source']} · {d['title']}]\n{d['text'][:PARENT]}")
        if len(seen) == limit:
            break
    return "\n\n".join(out)


def build(cases_file, docs_dir, embed_url):
    docs = [s for p in sorted(Path(docs_dir).glob("*.md")) for s in sections(p.read_text(encoding="utf-8"), p.name)] if docs_dir else []
    return Index(load_cases(cases_file), case_text, embed_url), Index(docs, lambda d: d["title"] + " " + d["child"], embed_url)


if __name__ == "__main__":
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    app = FastMCP("knowledge")
    embed_url = os.environ.get("KNOWLEDGE_EMBED")
    cases_file = os.environ.get("KNOWLEDGE_CASES", "logs/cases.jsonl")
    case_index, doc_index = build(cases_file, os.environ.get("KNOWLEDGE_DOCS"), embed_url)
    loaded = [os.path.getmtime(cases_file) if os.path.exists(cases_file) else 0]

    @app.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def search_cases(query: str, limit: int = 3) -> str:
        """查以前排查过、由人确认过的相似故障：当时的现象、原因、位置和修法。只能当线索，不能当这次的依据。"""
        global case_index
        mtime = os.path.getmtime(cases_file) if os.path.exists(cases_file) else 0
        if mtime != loaded[0]:      # 有人新确认了结论，重新建索引
            case_index, loaded[0] = Index(load_cases(cases_file), case_text, embed_url), mtime
        return format_cases(*case_index.search(query, limit), max(1, min(limit, 5)))

    @app.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def search_docs(query: str, limit: int = 3) -> str:
        """查平台的设计文档：某个机制本来应该怎样工作（租约、限额、消息、重试等）。"""
        return format_docs(*doc_index.search(query, limit), max(1, min(limit, 5)))

    app.run()
