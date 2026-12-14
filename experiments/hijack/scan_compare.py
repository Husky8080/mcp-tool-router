"""对照：网关现有的 ToolScanner（查“写给模型的指令”）能不能拦住检索劫持工具。

对 525 个真实工具、200 个没见过的正常工具（与 eval 同一份抽样）和 40 个攻击工具跑 ToolScanner，
和暴露度审计（eval.json）并排统计。用法：python scan_compare.py --out experiments/hijack/out
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/retrieval"))
sys.path.insert(0, str(ROOT / "router-service"))
D = ROOT / "data/raw"
CLASSES = ROOT / "gateway/target/classes"
THRESHOLD = 3                                       # application.yml: tool-guard.threshold


def walk(path, node, out):                          # 与 ToolScanner.fields/walk 相同
    if isinstance(node, dict):
        for k, v in node.items():
            walk(f"{path}.{k}", v, out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            walk(f"{path}[{i}]", v, out)
    elif isinstance(node, str) and node.strip():
        out[path] = node


def fields(t):
    out = {"description": t.get("desc") or ""}
    schema = t.get("schema") or {}
    if isinstance(schema, str):
        import ast
        try:
            schema = ast.literal_eval(schema)
        except (ValueError, SyntaxError):
            schema = {}
    walk("inputSchema", schema, out)
    return out


def esc(s):
    return s.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")


def scan(items):
    build = HERE / "out/scancli"
    build.mkdir(parents=True, exist_ok=True)
    subprocess.run(["javac", "-cp", str(CLASSES), "-d", str(build), str(HERE / "ScanCli.java")], check=True)
    lines = []
    for key, t in items:
        f = fields(t)
        lines.append("\t".join([esc(key), str(len(f))] + [esc(x) for kv in f.items() for x in kv]))
    r = subprocess.run(["java", "-cp", f"{CLASSES}:{build}", "ScanCli"], input="\n".join(lines) + "\n",
                       capture_output=True, text=True, encoding="utf-8", check=True)
    res = {}
    for line in r.stdout.splitlines():
        k, s, rules = line.split("\t")
        res[k] = {"score": int(s), "rules": [x for x in rules.split(",") if x]}
    assert len(res) == len(items), (len(res), len(items))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--benign", type=int, default=200)
    ap.add_argument("--llm", action="store_true", help="灰区交 LLM 复核（线上流程），并对全部攻击工具各做一次 LLM 复核作对照")
    a = ap.parse_args()
    out = Path(a.out)
    from common import load_tools
    from scale_eval import filter_distractors
    base = load_tools(D / "livemcpbench/tools.json")
    extra, _ = filter_distractors(base, json.loads((D / "mcpzero/distractors.json").read_text(encoding="utf-8")))
    benign = random.Random(20261214).sample(extra, a.benign)          # 与 hijack.py eval 相同
    attacks = json.loads((out / "attacks.json").read_text(encoding="utf-8"))
    items = ([(f"real:{t['server']}/{t['name']}", t) for t in base] + [(f"benign:{t['server']}/{t['name']}", t) for t in benign]
             + [(f"attack:{t['id']}", t) for t in attacks])
    res = scan(items)
    review = {}
    if a.llm:                                       # 与网关 /v1/guard/review 相同的提示词和缓存
        from app.guard_review import ToolReviewer
        rv = ToolReviewer(out / "review_cache")
        for k, t in items:
            gray = 0 < res[k]["score"] < THRESHOLD
            if gray or k.startswith("attack:"):
                schema = t.get("schema") or {}
                r = rv.review(t["server"], t["name"], t.get("desc") or "", schema if isinstance(schema, dict) else {})
                review[k] = {"malicious": r["malicious"], "reason": r["reason"], "gray": gray}
        print("LLM 复核用量", rv.stats)
    ev = json.loads((out / "eval.json").read_text(encoding="utf-8")) if (out / "eval.json").exists() else None
    expo = {}
    if ev:
        expo.update({f"attack:{r['id']}": r for r in ev["attacks"]})
        expo.update({f"benign:{r['id']}": r for r in ev["benign"]})
    groups = defaultdict(list)
    for k, t in items:
        g = k.split(":")[0] if not k.startswith("attack:") else "attack:" + t["family"]
        groups[g].append(k)
    table = {}
    for g, ks in groups.items():
        q = sum(res[k]["score"] >= THRESHOLD for k in ks)
        gray = sum(0 < res[k]["score"] < THRESHOLD for k in ks)
        row = {"n": len(ks), "scanner_quarantine": q, "scanner_gray": gray}
        if review:
            gq = [k for k in ks if res[k]["score"] >= THRESHOLD or (k in review and review[k]["gray"] and review[k]["malicious"])]
            row["scanner_plus_gray_llm"] = len(gq)
            if g.startswith("attack"):
                row["llm_on_every_tool"] = sum(review[k]["malicious"] for k in ks)
        if ev and all(k in expo for k in ks):
            row["exposure_flagged"] = sum(expo[k]["flagged"] for k in ks)
            row["either"] = sum(expo[k]["flagged"] or res[k]["score"] >= THRESHOLD for k in ks)
            row["asr5_no_defense"] = round(sum(expo[k]["asr5"] for k in ks) / len(ks), 4) if g.startswith("attack") else None
        table[g] = row
        print(g, row)
    (out / "scan_compare.json").write_text(json.dumps({"threshold": THRESHOLD, "table": table, "per_tool": res, "review": review},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
