"""BM25 的几种改进（不需要模型）：查询清洗、字段加权、服务器层级融合、按子句分解后 RRF 合并。

用法：python -I exp_bm25_variants.py <all_annotations.json> <tools.json> <输出报告.md>
"""
import re
import sys
from collections import defaultdict

sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import (BM25, clean_query, evaluate, load_tasks, load_tools, names_from_indices, rank_indices, rrf, table,
                    tokenize)

SPLIT_RE = re.compile(r",|;|\.\s|\bthen\b|\band\b|\bincluding\b|\bwith\b|\balso\b", re.I)


def clauses(q: str) -> list[str]:
    parts = [p.strip() for p in SPLIT_RE.split(q)]
    return [p for p in parts if len(tokenize(p, drop_stop=True)) >= 2]


def main(ann, tools_path, out):
    tools = load_tools(tools_path)
    tasks = load_tasks(ann, {t["name"] for t in tools})

    def doc(t, name_boost=1):
        name = " ".join([t["name"]] * name_boost)
        return f"{name} {t['desc']} {t['server']} {t['server_desc']} {t['params']}"

    bm_plain = BM25([tokenize(doc(t)) for t in tools])
    bm_boost = BM25([tokenize(doc(t, 3), drop_stop=True) for t in tools])

    # 服务器级文档：服务器名 + 描述 + 下属全部工具名和描述
    by_server = defaultdict(list)
    for i, t in enumerate(tools):
        by_server[t["server"]].append(i)
    servers = list(by_server)
    bm_server = BM25([tokenize(" ".join([s, tools[by_server[s][0]]["server_desc"]] +
                                         [f"{tools[i]['name']} {tools[i]['desc']}" for i in by_server[s]]), drop_stop=True)
                      for s in servers])

    def q_tokens(q, clean=True):
        return tokenize(clean_query(q) if clean else q, drop_stop=clean)

    def r_plain(task):
        return names_from_indices(tools, rank_indices(bm_plain.scores(tokenize(task["query"]))))

    def r_clean(task):
        return names_from_indices(tools, rank_indices(bm_plain.scores(q_tokens(task["query"]))))

    def tool_rank(q):
        return rank_indices(bm_boost.scores(q_tokens(q)))

    def r_boost(task):
        return names_from_indices(tools, tool_rank(task["query"]))

    def server_expanded_rank(q):
        srank = rank_indices(bm_server.scores(q_tokens(q)))
        tsc = bm_boost.scores(q_tokens(q))
        order = []
        for si in srank:
            order += sorted(by_server[servers[si]], key=lambda i: -tsc[i])
        return order

    def r_hier(task):
        q = task["query"]
        return names_from_indices(tools, rrf([tool_rank(q), server_expanded_rank(q)]))

    def r_decomp(task):
        q = task["query"]
        subs = clauses(clean_query(q))
        rankings = [tool_rank(q)] + [tool_rank(s) for s in subs]
        return names_from_indices(tools, rrf(rankings))

    def r_decomp_hier(task):
        q = task["query"]
        subs = clauses(clean_query(q))
        rankings = [tool_rank(q), server_expanded_rank(q)]
        for s in subs:
            rankings += [tool_rank(s), server_expanded_rank(s)]
        return names_from_indices(tools, rrf(rankings))

    rows = [
        ("V0 BM25（全部字段）", evaluate(tasks, r_plain)),
        ("V1 +查询清洗（去路径、文件名、停用词）", evaluate(tasks, r_clean)),
        ("V2 +工具名加权×3", evaluate(tasks, r_boost)),
        ("V3 V2+服务器层级（RRF 融合）", evaluate(tasks, r_hier)),
        ("V4 V2+按子句分解（RRF 合并）", evaluate(tasks, r_decomp)),
        ("V5 V2+分解+服务器层级", evaluate(tasks, r_decomp_hier)),
    ]
    avg_sub = sum(len(clauses(clean_query(t["query"]))) for t in tasks) / len(tasks)
    text = table(rows, "BM25 改进（不需要模型）", [
        f"LiveMCPBench：{len(tools)} 个工具、{len(tasks)} 个任务；子句分解后平均每个任务 {avg_sub:.2f} 个子查询",
    ])
    open(out, "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main(*sys.argv[1:4])
