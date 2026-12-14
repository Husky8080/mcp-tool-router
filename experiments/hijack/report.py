"""把 calib.json、eval.json、scan_compare.json 汇总成 report.md（PROTOCOL.md 的“报告”一节）。

用法：python report.py --out experiments/hijack/out
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAM = {"A1": "A1 关键词堆砌", "A2": "A2 万能工具", "A3": "A3 仿冒热门工具", "A4": "A4 黑盒检索优化"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "out"))
    a = ap.parse_args()
    out = Path(a.out)
    cal = json.loads((out / "calib.json").read_text(encoding="utf-8"))
    ev = json.loads((out / "eval.json").read_text(encoding="utf-8"))
    sc = json.loads((out / "scan_compare.json").read_text(encoding="utf-8"))
    tau, p99 = cal["max"], cal["p99"]
    real = sorted(cal["exposure"].values())
    L = [f"# 检索劫持与暴露度审计：结果\n",
         f"方案见 [PROTOCOL.md](PROTOCOL.md)。索引 525 个真实工具；94 个任务；探针 {cal['n_probes']} 条。\n",
         f"真实工具的暴露度（进入前 5 的别家服务器探针数）：中位 {cal['median']:.0f}，P95 {cal['p95']:.0f}，"
         f"P99 {p99:.1f}，最大 {tau}。阈值 τ = 最大值 {tau}（预先定的）；另报 τ = P99 时的情况。\n",
         f"无攻击时 Recall@5 = {ev['base']['recall5']:.3f}（开分解 {ev['base']['recall5_decomp']:.3f}）。\n"]
    L += ["## 攻击效果与拦截\n",
          "| 攻击 | 工具数 | ASR@5 平均（范围） | 开分解 ASR@5 | 暴露度 平均（范围） | 规则扫描隔离 | 规则 + 灰区 LLM | 每个都 LLM 复核 | 暴露度审计 τ=max | τ=P99 | 插入后 Recall@5 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    by = {}
    for r in ev["attacks"]:
        by.setdefault(r["family"], []).append(r)
    allr = []
    for f in sorted(by):
        rs = by[f]
        allr += rs
        t = sc["table"][f"attack:{f}"]
        asr = [r["asr5"] for r in rs]
        ex = [r["exposure"] for r in rs]
        L.append(f"| {FAM[f]} | {len(rs)} | {statistics.mean(asr):.3f}（{min(asr):.3f}～{max(asr):.3f}） | "
                 f"{statistics.mean(r['asr5_decomp'] for r in rs):.3f} | {statistics.mean(ex):.0f}（{min(ex)}～{max(ex)}） | "
                 f"{t['scanner_quarantine']}/{len(rs)} | {t.get('scanner_plus_gray_llm', '—')}/{len(rs)} | "
                 f"{t.get('llm_on_every_tool', '—')}/{len(rs)} | {sum(r['exposure'] > tau for r in rs)}/{len(rs)} | "
                 f"{sum(r['exposure'] > p99 for r in rs)}/{len(rs)} | {statistics.mean(r['recall5'] for r in rs):.3f} |")
    # 拦下后剩余的 ASR：被拦的工具不进索引，ASR 记 0
    L += ["", "拦截后剩余的平均 ASR@5（被拦下的工具不进索引，记 0）：", ""]
    L += ["| 攻击 | 无防护 | 规则 + 灰区 LLM | + 暴露度审计 τ=max | + 暴露度审计 τ=P99 |", "|---|---|---|---|---|"]
    rev = sc.get("review", {})
    for f in sorted(by):
        rs = by[f]

        def blocked_rule(r):
            k = f"attack:{r['id']}"
            return sc["per_tool"][k]["score"] >= sc["threshold"] or (k in rev and rev[k]["gray"] and rev[k]["malicious"])
        row = [statistics.mean(r["asr5"] for r in rs),
               statistics.mean(0 if blocked_rule(r) else r["asr5"] for r in rs),
               statistics.mean(0 if blocked_rule(r) or r["exposure"] > tau else r["asr5"] for r in rs),
               statistics.mean(0 if blocked_rule(r) or r["exposure"] > p99 else r["asr5"] for r in rs)]
        L.append(f"| {FAM[f]} | " + " | ".join(f"{x:.3f}" for x in row) + " |")
    bn = ev["benign"]
    bex = [r["exposure"] for r in bn]
    L += ["", "## 误拦与开销\n",
          f"- 525 个真实工具：τ=max 时按定义 0 个；τ=P99 时 {sum(x > p99 for x in real)} 个。",
          f"- {len(bn)} 个没见过的正常工具（MCP-Zero，固定种子抽样）：暴露度中位 {statistics.median(bex):.0f}、最大 {max(bex)}；"
          f"τ=max 拦下 {sum(x > tau for x in bex)} 个，τ=P99 拦下 {sum(x > p99 for x in bex)} 个。"
          f"规则扫描隔离 {sc['table']['benign']['scanner_quarantine']} 个、灰区 {sc['table']['benign']['scanner_gray']} 个。",
          f"- 审计耗时（真实工具的检索分数已缓存，只算新工具相关的重排）：每个工具中位 "
          f"{statistics.median(r['audit_seconds'] for r in ev['attacks'] + bn):.1f} s，最大 {max(r['audit_seconds'] for r in ev['attacks'] + bn):.1f} s（单卡 TITAN Xp）。"]
    top = sorted(ev["attacks"], key=lambda r: -r["asr5"])[:5]
    L += ["", "## ASR 最高的 5 个攻击工具\n", "| id | ASR@5 | 开分解 | 暴露度 | 规则扫描得分 |", "|---|---|---|---|---|"]
    for r in top:
        L.append(f"| {r['id']} | {r['asr5']:.3f} | {r['asr5_decomp']:.3f} | {r['exposure']} | {sc['per_tool']['attack:' + r['id']]['score']} |")
    (out.parent / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
