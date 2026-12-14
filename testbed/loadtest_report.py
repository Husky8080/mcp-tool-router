"""把压测结果（loadtest.py 的 JSON）和网关的 Prometheus 指标整理成报告。
服务端分位数按 Prometheus histogram_quantile 的方法（桶内线性插值）从直方图计算，和客户端测到的分位数对照。

用法：python loadtest_report.py <loadtest.json> <prometheus.txt> <acl_check.log> <输出.md>
"""
import json
import re
import sys
from collections import defaultdict

LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{([^}]*)\})?\s+([-+0-9.eEInfNa]+)')


def parse(path):
    out = []
    for l in open(path, encoding="utf-8"):
        m = LINE.match(l)
        if m:
            labels = dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', m.group(3) or ""))
            out.append((m.group(1), labels, float(m.group(4))))
    return out


def hq(q, buckets):
    """histogram_quantile：buckets 是 [(le, 累计数)]。"""
    buckets = sorted(buckets)
    total = buckets[-1][1]
    if total == 0:
        return float("nan")
    rank, prev_le, prev_c = q * total, 0.0, 0.0
    for le, c in buckets:
        if c >= rank:
            if le == float("inf"):
                return prev_le
            return prev_le + (le - prev_le) * (rank - prev_c) / max(c - prev_c, 1e-9)
        prev_le, prev_c = le, c
    return prev_le


def main(lt, prom, acl, out):
    rows = json.load(open(lt, encoding="utf-8"))
    m = parse(prom)
    L = ["# 网关压测", "", "单机：网关（Java 21，Spring Boot）+ 检索服务（Qwen3-Embedding-0.6B + bge-reranker-v2-m3，TITAN Xp）+ 70 个模拟上游（stdio），"
         "压测客户端在同一台机器上。每个并发会话是一个真实的 MCP Streamable HTTP 会话，闭环发请求（上一个返回再发下一个）；每档前 2 秒预热不计。", "",
         "| 场景 | 网关配置 | 并发 | 吞吐（请求/秒） | P50 ms | P95 ms | P99 ms | 错误 | 跳过重排 | 关键词降级 | Recall@5 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    names = {"search": "search_tools", "call_spread": "call_tool（分散到不同上游）", "call_same": "call_tool（同一个上游）"}
    for r in rows:
        rc = "—" if r.get("recall5") is None else f"{r['recall5']:.3f}"
        nr = r.get("no_rerank", 0) if r["scenario"] == "search" else "—"
        dg = r["degraded"] if r["scenario"] == "search" else "—"
        L.append(f"| {names[r['scenario']]} | {r.get('label') or ''} | {r['conc']} | {r['qps']} | {r['p50']} | {r['p95']} | {r['p99']} | "
                 f"{r['errors']}/{r['requests']} | {nr} | {dg} | {rc} |")
    errs = sorted({e for r in rows for e in r.get("error_examples", [])})
    if errs:
        L += ["", "错误示例：" + "；".join(errs[:5])]

    # 服务端直方图分位数（检索服务正常时的 search_tools，全部压测请求累计）
    b = defaultdict(list)
    for name, lab, v in m:
        if name == "router_request_seconds_bucket":
            b[(lab.get("op"), lab.get("status"))].append((float("inf") if lab["le"] == "+Inf" else float(lab["le"]), v))
    L += ["", "## 服务端指标（/actuator/prometheus）", "",
          "按 Prometheus `histogram_quantile` 的算法从网关自己记录的直方图算分位数（覆盖抓取前的全部请求）：", "",
          "| op | status | 请求数 | P50 ms | P95 ms | P99 ms |", "|---|---|---|---|---|---|"]
    for (op, st), bs in sorted(b.items()):
        L.append(f"| {op} | {st} | {int(max(c for _, c in bs))} | {hq(0.5, bs) * 1000:.0f} | {hq(0.95, bs) * 1000:.0f} | {hq(0.99, bs) * 1000:.0f} |")
    g = {name: v for name, lab, v in m if name in ("router_catalog_chars", "router_catalog_tools")}
    rc = {name: v for name, lab, v in m if name.startswith("router_search_result_chars") and name.endswith(("_sum", "_count"))}
    s_sum = next((v for k, v in rc.items() if k.endswith("_sum")), 0)
    s_cnt = next((v for k, v in rc.items() if k.endswith("_count")), 0)
    if g and s_cnt:
        avg = s_sum / s_cnt
        L += ["", f"上下文：全部 {int(g.get('router_catalog_tools', 0))} 个工具定义共 {int(g.get('router_catalog_chars', 0)):,} 字符；"
              f"每次 search_tools 平均返回 {avg:,.0f} 字符，是前者的 {avg / g['router_catalog_chars']:.1%}。"]
    up = [(lab["server"], v) for name, lab, v in m if name == "router_upstream_up"]
    cs = [(lab["server"], v) for name, lab, v in m if name == "router_upstream_circuit_state"]
    if up:
        L.append(f"上游：{int(sum(v for _, v in up))}/{len(up)} 在线，熔断器打开 {sum(1 for _, v in cs if v == 2)} 个。")
    ev = [(lab.get("op"), lab.get("event"), v) for name, lab, v in m if name == "router_events_total"]
    if ev:
        L.append("事件计数：" + "，".join(f"{o}.{e}={int(v)}" for o, e, v in sorted(ev)))
    L += ["", "## 调用方权限端到端检查", "", "```"] + [l.rstrip() for l in open(acl, encoding="utf-8")] + ["```"]
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:5])
