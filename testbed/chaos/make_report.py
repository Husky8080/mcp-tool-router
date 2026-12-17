"""把修复前、第一版、第二版的演练结果汇总成表。用法：python testbed/chaos/make_report.py <结果目录> > testbed/chaos/tables.md

结果目录里要有（缺的列显示为 —）：
  tool_{pre,post,post2}.json、retrieval_{pre,post}.json（来自 run/chaos/）
  chaos_{pre,post,post2}.json、rstuck_{pre2,post2}.json（来自 run/sim/）

等待时间的口径：
- 上游故障：三个版本都用墙钟时间。前两轮没有存用量，而三轮的第一步都命中同一条缓存，少算的时间相同，可以互相比；少算多少在表下面给出。
- 检索卡住：用“工具耗时 + 模型耗时”，命中缓存的模型调用按当时实测的耗时算（rstuck_pre、rstuck_post 没有存用量，作废）。
"""
import json
import statistics
import sys
from pathlib import Path

D = Path(sys.argv[1])
VERSIONS = (("修复前", "pre"), ("第一版", "post"), ("第二版", "post2"))


def load(name):
    p = D / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def raw(r):
    return r.get("wall_raw", r["wall"])


def replied(r):
    """sim_session 在用满步数时会填一句占位文字，不算回复。"""
    return bool((r["reply"] or "").strip()) and "步上限，没有给出回复" not in r["reply"]


def tool_table():
    print("## 工具层：同一个工具连续调 7 次\n\n| 故障 | 版本 | 7 次的耗时（秒） | 合计等待 | 熔断 | 撤掉故障后恢复 |\n|---|---|---|---|---|---|")
    for m in ("slow", "error", "big", "hang", "crash"):
        for tag, v in VERSIONS:
            d = load(f"tool_{v}")
            if not d:
                continue
            cs = d[m]["calls"]
            op = next((i + 1 for i, c in enumerate(cs) if c["after"].get("breaker") == "OPEN"), None)
            print(f"| {m} | {tag} | {' / '.join(str(c['seconds']) for c in cs)} | {sum(c['seconds'] for c in cs):.1f} 秒 | "
                  f"{f'第 {op} 次后' if op else '没有'} | {d[m]['recover_seconds']} 秒 |")
    print()


def agent_table():
    key = lambda r: (r["mode"], r["card"])  # noqa: E731
    vs = [(tag, {key(r): r for r in load(f"chaos_{v}") or []}) for tag, v in VERSIONS]
    vs = [(tag, d) for tag, d in vs if d]
    names = " → ".join(tag for tag, _ in vs)
    print(f"## Agent 闭环：所需工具所在的服务器出故障\n\n等待是墙钟秒数；每格依次是 {names}。\n")
    print("| 故障 | 卡 | 无故障等待 | 等待 | 调故障服务器 | 调其他服务器 | 步数 | 最后回复了用户 |\n|---|---|---|---|---|---|---|---|")
    keys = sorted(vs[0][1], key=lambda k: (k[0] != "hang", k[1]))
    f = lambda k, fn: " → ".join(str(fn(d[k])) if k in d else "—" for _, d in vs)  # noqa: E731
    for k in keys:
        print(f"| {k[0]} | {k[1]} | {vs[0][1][k]['wall_base']:.1f} | {f(k, lambda r: f'{raw(r):.1f}')} | {f(k, lambda r: r['calls_to_down'])} | "
              f"{f(k, lambda r: r['calls_other'])} | {f(k, lambda r: r['steps'])} | {f(k, lambda r: '是' if replied(r) else '否')} |")
    print()
    for m in ("hang", "crash"):
        ks = [k for k in keys if k[0] == m and all(k in d for _, d in vs)]
        if ks:
            print(f"- {m}（{len(ks)} 张卡）：等待中位数 无故障 {med([vs[0][1][k]['wall_base'] for k in ks]):.1f} 秒，"
                  + "，".join(f"{tag} {med([raw(d[k]) for k in ks]):.1f} 秒（最长 {max(raw(d[k]) for k in ks):.1f}）" for tag, d in vs))
    print("- 费用：" + "，".join(f"{tag} ¥{sum(r['cost'] for r in d.values()):.3f}" for tag, d in vs))
    last = [r for r in (load("chaos_post2") or []) if "usage" in r]
    if last:
        gap = [r["wall"] - raw(r) for r in last]
        print(f"- 第二版里命中缓存、没有计入墙钟的模型耗时：每张卡 {min(gap):.1f}～{max(gap):.1f} 秒，中位数 {med(gap):.1f} 秒；"
              f"命中缓存的调用每张卡 {min(r['usage']['cached_calls'] for r in last)}～{max(r['usage']['cached_calls'] for r in last)} 次")
    print()


def retrieval_table():
    a, b = load("retrieval_pre"), load("retrieval_post")
    if not a and not b:
        return
    print("## 检索服务故障（工具层）\n\n| 场景 | 版本 | 5 次检索（秒，降 = 标了降级） | 2 次带分解的检索 | 3 次工具调用 |\n|---|---|---|---|---|")
    f = lambda xs: " / ".join(f"{x['seconds']}{'降' if x.get('degraded') else ''}" for x in xs) or "—"  # noqa: E731
    for k, n in (("base", "正常"), ("R2_stuck", "卡住"), ("R1_down", "宕机")):
        for tag, d in (("修复前", a), ("修复后", b)):
            if d and k in d:
                x = d[k]
                print(f"| {n} | {tag} | {f(x['search'])} | {f(x['search_decompose'])} | {f(x['call'])} |")
    print("\n| 重启检索服务 | 修复前 | 修复后 |\n|---|---|---|")
    g = lambda fn: " | ".join(str(fn(d)) if d and "R3_restart" in d else "—" for d in (a, b))  # noqa: E731
    print(f"| 服务可用后多久索引补齐（秒） | {g(lambda d: d['R3_restart']['rows'][-1]['at'])} |")
    print(f"| 期间检索次数 | {g(lambda d: len(d['R3_restart']['rows']))} |")
    print(f"| 索引不全却没标降级 | {g(lambda d: d['R3_restart']['silent_incomplete'])} |")
    print(f"| 其中返回空结果 | {g(lambda d: d['R3_restart']['silent_empty'])} |\n")
    for tag, d in (("修复前", a), ("修复后", b)):
        if d and "G1" in d:
            x = d["G1"]
            print(f"- 网关重启（{tag}）：{x['back_seconds']} 秒后 70 个上游全部恢复；锁定文件一致：{'是' if x['pins_same'] else '否'}；审计日志坏行 {x['audit_bad_lines']}；"
                  f"老会话报错：{str(x['old_session'].get('exception', '无'))[:80]}；新会话出错：{'是' if x.get('new_session', {}).get('is_error') else '否'}")
    print()


def stuck_table():
    a, bb = load("rstuck_pre2") or [], {r["card"]: r for r in load("rstuck_post2") or []}
    both = [(r, bb[r["card"]]) for r in a if r["card"] in bb]
    if not both:
        return
    print("## Agent 闭环：检索服务卡住\n\n等待 = 工具耗时 + 模型耗时。\n\n| 卡 | 正常等待 | 修复前 | 修复后 | 检索次数（前 → 后） | 标准工具调到（正常 / 前 / 后） |\n|---|---|---|---|---|---|")
    for r, q in both:
        print(f"| {r['card']} | {r['wall_base']:.1f} | {r['wall']:.1f} | {q['wall']:.1f} | {r['searches']} → {q['searches']} | "
              f"{r['gt_hit_base']} / {r['gt_hit']} / {q['gt_hit']}（共 {r['gt']}） |")
    print(f"\n- 等待中位数：正常 {med([r['wall_base'] for r, _ in both]):.1f} 秒，修复前 {med([r['wall'] for r, _ in both]):.1f} 秒，修复后 {med([q['wall'] for _, q in both]):.1f} 秒")


tool_table()
agent_table()
retrieval_table()
stuck_table()
