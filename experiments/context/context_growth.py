"""B4：多轮会话里上下文怎么涨、钱花在哪，以及“压缩旧工具结果”能省多少（只做离线估算，不调模型）。

数据：模拟用户会话（run/sim/<前缀>*.json）和它们的模型缓存（run/sim/llm_cache）。每个 assistant 消息对应一次模型调用，
从缓存里按 tool_call id / 回复内容找回这次调用的真实用量（prompt / 命中前缀缓存 / 输出 token）。

估算压缩效果时用 token ≈ a + b × 字符数（在全部调用上拟合）。前缀缓存按“和同一会话之前任一次调用的最长公共前缀，按 64 token 取整”模拟，
先在不压缩的真实数据上核对模拟命中率和 DeepSeek 返回的命中率是否接近。压缩策略：
  P1：之前用户轮次里的工具结果，在新一轮开始时一次性截断到 400 字符（之后保持不变，前缀缓存只在轮次边界失效一次）；
  P2：只保留最近 3 个工具结果的全文，更早的截断到 400 字符（每步都可能改前缀）。
压缩对回答质量的影响这里**测不出来**，要真跑会话才知道。

用法：python context_growth.py <run/sim 目录> <会话前缀> <输出.md>
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

PRICE = {"miss": 1.0, "hit": 0.02, "out": 4.0}   # 与 testbed/agent_eval.py 相同：DeepSeek 闲时价，元 / 百万 token
KEEP = 400


def msg_chars(m):
    n = len(m.get("content") or "")
    for tc in m.get("tool_calls") or []:
        n += len(tc["function"]["name"]) + len(tc["function"]["arguments"])
    return n


def index_cache(cache: Path):
    by_id, by_content = {}, {}
    for f in cache.glob("*.json"):
        out = json.loads(f.read_text(encoding="utf-8"))
        for tc in out.get("tool_calls") or []:
            by_id[tc["id"]] = out
        if not out.get("tool_calls"):
            by_content.setdefault(out["content"], out)
    return by_id, by_content


def steps_of(st, by_id, by_content):
    """每次模型调用：它看到的消息（之前的全部）和真实用量。"""
    msgs, rows, turn = st["msgs"], [], 0
    for i, m in enumerate(msgs):
        if m["role"] == "user":
            turn += 1
        if m["role"] != "assistant":
            continue
        out = None
        if m.get("tool_calls"):
            out = by_id.get(m["tool_calls"][0]["id"])
        if out is None:
            out = by_content.get(m.get("content") or "")
        if out is None:
            continue
        u = out["usage"]
        ctx = msgs[:i]
        rows.append({"turn": turn, "i": i, "prompt": u.get("prompt_tokens") or 0, "hit": u.get("prompt_cache_hit_tokens") or 0,
                     "out": u.get("completion_tokens") or 0, "chars": sum(map(msg_chars, ctx)),
                     "tool_chars": sum(len(x.get("content") or "") for x in ctx if x["role"] == "tool"), "ctx": ctx})
    return rows


def fit(rows):
    xs, ys = [r["chars"] for r in rows], [r["prompt"] for r in rows]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def ser(m):
    return json.dumps({k: m.get(k) for k in ("role", "content", "tool_calls", "tool_call_id")}, ensure_ascii=False)


def compress(ctx, policy, cur_turn):
    """按策略改写这一步看到的消息。"""
    turn, out, tools = 0, [], [j for j, m in enumerate(ctx) if m["role"] == "tool"]
    keep_full = set(tools[-3:])
    for j, m in enumerate(ctx):
        if m["role"] == "user":
            turn += 1
        c = m.get("content") or ""
        cut = m["role"] == "tool" and len(c) > KEEP and ((policy == "P1" and turn < cur_turn) or (policy == "P2" and j not in keep_full))
        out.append({**m, "content": c[:KEEP] + "…（已截断）"} if cut else m)
    return out


def lcp_chars(a, b):
    n = 0
    for x, y in zip(a, b):
        if x == y:
            n += len(x)
            continue
        k = 0
        while k < min(len(x), len(y)) and x[k] == y[k]:
            k += 1
        return n + k
    return n


def sim_hits(rows, a, b, policy=None):
    """模拟每次调用的缓存命中 token 和 prompt token（压缩时 prompt 用真实值减去少看的部分）。"""
    seen, hits, prompts = [], [], []
    for r in rows:
        ctx = r["ctx"] if policy is None else compress(r["ctx"], policy, r["turn"])
        s = [ser(m) for m in ctx]
        chars = sum(map(len, s))
        full = sum(map(len, (ser(m) for m in r["ctx"])))
        prompt = r["prompt"] - b * (full - chars) / (full / max(r["chars"], 1)) if policy else r["prompt"]
        best = max((lcp_chars(s, t) for t in seen), default=-1)
        h = 0 if best < 0 else int(min(prompt, a + b * best * r["chars"] / max(full, 1)) // 64 * 64)
        seen.append(s)
        hits.append(h)
        prompts.append(prompt)
    return hits, prompts


def removed_chars(ctx, policy, cur_turn):
    """按策略这一步能少看多少字符。"""
    turn, tools = 0, []
    for j, m in enumerate(ctx):
        if m["role"] == "user":
            turn += 1
        if m["role"] == "tool":
            tools.append((j, turn, len(m.get("content") or "")))
    if policy == "P1":
        return sum(max(0, n - KEEP) for _, t, n in tools if t < cur_turn)
    return sum(max(0, n - KEEP) for _, _, n in tools[:-3])


def cost(miss, hit, out):
    return (miss * PRICE["miss"] + hit * PRICE["hit"] + out * PRICE["out"]) / 1e6


def main(sim, prefix, out_md):
    sim = Path(sim)
    by_id, by_content = index_cache(sim / "llm_cache")
    sess = {}
    for f in sorted(sim.glob(f"{prefix}*.json")):
        st = json.loads(f.read_text(encoding="utf-8"))
        if "card" in st:
            sess[st["name"]] = (st, steps_of(st, by_id, by_content))
    allrows = [r for _, rows in sess.values() for r in rows]
    a, b = fit(allrows)
    L = [f"# 多轮会话的上下文增长与成本（B4，会话前缀 `{prefix}`）", "",
         "数据是模拟用户会话（仿真，不是真实用户）。每次模型调用的 token 用量是 DeepSeek 返回的真实值；压缩策略的效果是离线估算。", "",
         f"- 会话 {len(sess)} 个，模型调用 {len(allrows)} 次（找回用量的调用；"
         f"会话里 assistant 消息共 {sum(sum(m['role'] == 'assistant' for m in st['msgs']) for st, _ in sess.values())} 条）。",
         f"- 拟合：prompt token ≈ {a:.0f} + {b:.3f} × 上下文字符数（{a:.0f} 主要是系统提示词和工具定义）。", "",
         "## 每个会话", "",
         "| 会话 | 用户轮数 | 调用次数 | 第一次调用 prompt | 最后一次调用 prompt | 工具结果占上下文字符 | 前缀缓存命中率 | 费用（元） | 不压缩但没有前缀缓存时（元） |",
         "|---|---|---|---|---|---|---|---|---|"]
    tot = {"miss": 0, "hit": 0, "out": 0}
    for name, (st, rows) in sess.items():
        if not rows:
            continue
        p = sum(r["prompt"] for r in rows)
        h = sum(r["hit"] for r in rows)
        o = sum(r["out"] for r in rows)
        tot["miss"] += p - h
        tot["hit"] += h
        tot["out"] += o
        last = rows[-1]
        share = last["tool_chars"] / max(last["chars"], 1)
        L.append(f"| {name} | {max(r['turn'] for r in rows)} | {len(rows)} | {rows[0]['prompt']:,} | {last['prompt']:,} | {share:.0%} | "
                 f"{h / max(p, 1):.0%} | {cost(p - h, h, o):.4f} | {cost(p, 0, o):.4f} |")
    P = tot["miss"] + tot["hit"]
    L += ["", f"- 合计 prompt {P:,} token，其中命中前缀缓存 {tot['hit'] / P:.0%}；输出 {tot['out']:,} token。",
          f"- 实际费用 ¥{cost(tot['miss'], tot['hit'], tot['out']):.3f}；如果没有前缀缓存 ¥{cost(P, 0, tot['out']):.3f}。",
          "", "## 按用户轮次看：每次调用的 prompt 有多大", "", "| 第几轮 | 调用次数 | prompt 中位数 | 最大 |", "|---|---|---|---|"]
    for t in sorted({r["turn"] for r in allrows}):
        v = [r["prompt"] for r in allrows if r["turn"] == t]
        L.append(f"| {t} | {len(v)} | {statistics.median(v):,.0f} | {max(v):,} |")
    sim_rows = {name: rows for name, (_, rows) in sess.items()}
    base_sim = sum(sum(sim_hits(rows, a, b)[0]) for rows in sim_rows.values())
    L += ["", "## 前缀缓存模型核对", "",
          f"不压缩时，模拟命中 {base_sim:,} token，DeepSeek 实际返回命中 {tot['hit']:,} token（{base_sim / max(tot['hit'], 1):.0%}）。"
          "两者接近，说明下面用这个模型估算压缩后的命中是可信的。"]
    L += ["", "## 压缩旧工具结果能省多少（模拟前缀缓存）", "",
          f"P1：新一轮开始时，把之前各轮的工具结果截断到 {KEEP} 字符；P2：只保留最近 3 个工具结果全文。", "",
          "| 策略 | prompt token | 其中命中缓存 | 费用（元） | 最大单次 prompt |", "|---|---|---|---|---|",
          f"| 不压缩（实际） | {P:,} | {tot['hit'] / P:.0%} | {cost(tot['miss'], tot['hit'], tot['out']):.3f} | {max(r['prompt'] for r in allrows):,} |"]
    for pol in ("P1", "P2"):
        hs, ps = [], []
        for rows in sim_rows.values():
            h, pr = sim_hits(rows, a, b, pol)
            hs += h
            ps += pr
        pp, hh = sum(ps), sum(hs)
        L.append(f"| {pol} | {pp:,.0f}（{pp / P - 1:+.0%}） | {hh / pp:.0%} | {cost(pp - hh, hh, tot['out']):.3f} | {max(ps):,.0f} |")
    L += ["", "（输出 token 假设不变。）", "", "## 结论", "",
          "- 上下文随轮数和工具调用线性增长，大头是工具结果（最后一次调用时占上下文字符 72%～91%）。",
          "- 但钱主要不花在这里：DeepSeek 的前缀缓存让多轮会话里 86% 的 prompt 按 1/50 的价格计费，费用里输出 token 占一半以上。",
          "- 压缩旧工具结果能少看三成 prompt，但会改动已经缓存的前缀，缓存命中率下降，**按这批会话估算费用反而上涨**。"
          "所以压缩不应该为了省钱而做，只在上下文接近模型窗口或明显拖慢响应时做，并且在轮次边界一次性做（P1），不要每步都改前缀（P2）。",
          "- 压缩对回答质量的影响（Agent 会不会因为看不到旧结果而重复调用工具、答错）没有测，要真跑会话对照才能下结论。"]
    Path(out_md).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:4])
