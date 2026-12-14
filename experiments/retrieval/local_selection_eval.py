"""本地小模型 + 网关的选工具实验（方案见 experiments/PLAN_small_model.md）。

和第 3 节的 selection_eval.py 用同样的提示词、工具目录格式、输出解析和检索排名，只把模型换成本地的 Qwen3。
A 全量 / A 截断只统计 token 和上限、不实际运行；B 组（网关检索前 K 个）实际运行。生成结果按内容缓存。

用法：python local_selection_eval.py <all_annotations.json> <tools.json> <模型目录> <输出.md>
       [--rankings run/rankings.json] [--rankings-decomp run/rankings_decomp.json] [--dtype float16] [--limit N]
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import clean_query, load_tasks, load_tools  # noqa: E402
from selection_eval import SYSTEM, catalog, paired_ci, parse_tool_picks, recall_of, score  # noqa: E402

NATIVE_CONTEXT = 32768  # Qwen3-4B / 1.7B 模型卡上的原生上下文长度
GEN_TOKENS = 300
R = Path(__file__).resolve().parents[2] / "experiments" / "results"
DEEPSEEK = {  # 第 3 节对应配置的逐任务结果（A 组在每个文件里都一样）
    ("plain", 10): "selection_eval.tasks.jsonl", ("plain", 20): "selection_eval_k20.tasks.jsonl",
    ("decomp", 10): "selection_eval_decomp_k10.tasks.jsonl", ("decomp", 20): "selection_eval_decomp_k20.tasks.jsonl",
}


def prompt_of(tools, idxs, t):
    return f"Available tools (one JSON per line):\n{catalog(tools, idxs)}\n\nTask: {clean_query(t['query'])}"


class Local:
    def __init__(self, path, dtype, cache_dir):
        import torch
        import transformers.integrations.sdpa_attention as sa
        from transformers import AutoModelForCausalLM, AutoTokenizer
        # Pascal（sm_61）上 enable_gqa 只能走 math 内核，注意力矩阵占 O(n²) 显存，4B 模型在 4K token 时就会爆显存。
        # 改成先把 KV 头复制成和 Q 头一样多（数值等价），再用省显存的 efficient 内核。
        sa.use_gqa_in_sdpa = lambda attention_mask, key: False
        from torch.nn.attention import SDPBackend, sdpa_kernel
        # Pascal 的 fp16 算力只有 fp32 的 1/64；矩阵乘法有 cuBLAS 兜底不受影响，但注意力内核会直接用 fp16 运算，
        # 3.8K token 的预填充要 20 s。注意力这一步改用 fp32 计算，其余层仍是 fp16。
        F = torch.nn.functional
        orig_sdpa = F.scaled_dot_product_attention

        def sdpa_fp32(q, k, v, *args, **kw):
            if q.dtype != torch.float16:
                return orig_sdpa(q, k, v, *args, **kw)
            m = kw.get("attn_mask")
            if m is not None and m.is_floating_point():
                kw["attn_mask"] = m.float()
            return orig_sdpa(q.float(), k.float(), v.float(), *args, **kw).to(q.dtype)

        F.scaled_dot_product_attention = sdpa_fp32
        self.kernel = lambda: sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
        self.torch, self.name = torch, Path(path).name
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype)).to("cuda").eval()  # 环境里没装 accelerate，不用 device_map
        self.dtype = dtype
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)

    def text(self, prompt):
        return self.tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def n_tokens(self, prompt):
        return len(self.tok(self.text(prompt))["input_ids"])

    def generate(self, prompt):
        key = hashlib.sha256(json.dumps([self.name, self.dtype, SYSTEM, prompt, GEN_TOKENS]).encode()).hexdigest()
        f = self.cache / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        torch = self.torch
        enc = self.tok(self.text(prompt), return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode(), self.kernel():
            g = self.model.generate(**enc, max_new_tokens=GEN_TOKENS, do_sample=False, temperature=None, top_p=None,
                                    top_k=None, pad_token_id=self.tok.eos_token_id)
        torch.cuda.synchronize()
        rec = {"text": self.tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip(),
               "prompt_tokens": int(enc["input_ids"].shape[1]), "seconds": time.perf_counter() - t0}
        f.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        return rec


def load_deepseek(tasks):
    out = {}
    for k, fn in DEEPSEEK.items():
        p = R / fn
        if p.exists():
            rows = {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
            out[k] = {"B": [set(rows[t["id"]]["B"]) for t in tasks], "A": [set(rows[t["id"]]["A"]) for t in tasks]}
    return out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main():
    ap = argparse.ArgumentParser()
    for x in ("ann", "tools", "model", "out"):
        ap.add_argument(x)
    ap.add_argument("--rankings", default="run/rankings.json")
    ap.add_argument("--rankings-decomp", default="run/rankings_decomp.json")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    tools = load_tools(a.tools)
    tasks = load_tasks(a.ann, {t["name"] for t in tools})
    if a.limit:
        tasks = tasks[: a.limit]
    n = len(tasks)
    rk = {"plain": json.loads(Path(a.rankings).read_text()), "decomp": json.loads(Path(a.rankings_decomp).read_text())}
    llm = Local(a.model, a.dtype, R / "llm_cache_local")
    cfg = llm.model.config

    # A 全量：只数 token
    full_tokens = [llm.n_tokens(prompt_of(tools, range(len(tools)), t)) for t in tasks]
    kv_gb = cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * (cfg.hidden_size // cfg.num_attention_heads
                                                                     if not getattr(cfg, "head_dim", None) else cfg.head_dim) \
        * statistics.mean(full_tokens) * 2 / 1e9
    # A 截断：按原始顺序放进能装下的前 K 个工具（以最长的任务为准）
    longest = max(tasks, key=lambda t: len(clean_query(t["query"])))
    lo, hi = 0, len(tools)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if llm.n_tokens(prompt_of(tools, range(mid), longest)) + GEN_TOKENS <= NATIVE_CONTEXT:
            lo = mid
        else:
            hi = mid - 1
    k_fit = lo
    head = {t["name"] for t in tools[:k_fit]}
    trunc_cap = statistics.mean(len(set(t["gt"]) & head) / len(t["gt"]) for t in tasks)
    trunc_all = sum(set(t["gt"]) <= head for t in tasks)

    ds = load_deepseek(tasks)
    rows, per_task = [], {}
    torch = llm.torch
    torch.cuda.reset_peak_memory_stats()
    for mode in ("plain", "decomp"):
        for k in (10, 20):
            recs = [llm.generate(prompt_of(tools, rk[mode][t["id"]][:k], t)) for t in tasks]
            picks = [parse_tool_picks(r["text"])[0] for r in recs]
            rec_, prec_, comp_ = score(tasks, picks)
            secs = [r["seconds"] for r in recs]
            row = {"mode": mode, "k": k, "recall": rec_, "precision": prec_, "all": comp_,
                   "tokens": statistics.mean(r["prompt_tokens"] for r in recs), "p50": pct(secs, 0.5), "p95": pct(secs, 0.95),
                   "empty": sum(not r["text"] for r in recs), "unparsed": sum(not p for p in picks)}
            if (mode, k) in ds:
                d = ds[(mode, k)]
                row["vs_ds_A"] = paired_ci([recall_of(t, picks[i]) - recall_of(t, d["A"][i]) for i, t in enumerate(tasks)])
                row["vs_ds_B"] = paired_ci([recall_of(t, picks[i]) - recall_of(t, d["B"][i]) for i, t in enumerate(tasks)])
                row["ds_B"] = score(tasks, d["B"])[0]
            rows.append(row)
            for i, t in enumerate(tasks):
                per_task.setdefault(t["id"], {})[f"{mode}_{k}"] = sorted(picks[i])
            print(f"{mode} k={k}: recall {rec_:.3f} all {comp_:.3f} p50 {row['p50']:.1f}s", flush=True)
    peak = torch.cuda.max_memory_allocated() / 1e9
    ds_a = score(tasks, next(iter(ds.values()))["A"])[0] if ds else float("nan")

    names = {("plain", 10): "检索前 10 个", ("plain", 20): "检索前 20 个", ("decomp", 10): "查询分解 + 前 10 个", ("decomp", 20): "查询分解 + 前 20 个"}
    L = [f"# 本地小模型 + 网关：{llm.name}（{a.dtype}，关闭思考，TITAN Xp 12 GB）", "",
         f"- 任务 {n} 个，工具 {len(tools)} 个；提示词、工具目录格式、输出解析和检索排名都与第 3 节相同。方案见 experiments/PLAN_small_model.md。",
         f"- **A 全量（不运行）**：525 个工具的提示词平均 {statistics.mean(full_tokens):,.0f} token，最长 {max(full_tokens):,}，"
         f"超过模型的原生上下文 {NATIVE_CONTEXT:,}；光 KV cache 就要约 {kv_gb:.1f} GB（fp16），加上权重放不进 12 GB 显存。",
         f"- **A 截断（不运行）**：按原始顺序最多放得下前 {k_fit} 个工具（占 {k_fit / len(tools):.0%}）。任务所需工具落在其中的比例平均 {trunc_cap:.3f}，"
         f"全部落在其中的任务 {trunc_all}/{n}，这是截断方案选择召回的上限。",
         f"- 参照：DeepSeek 把 525 个工具全放进上下文（第 3 节 A 组）的选择召回 {ds_a:.3f}。", "",
         "| B 组配置 | 选择召回 | 选择精确率 | 全对 | 平均输入 token | 耗时 p50 / p95 | 减 DeepSeek 全量（A） | DeepSeek 同配置 B | 减 DeepSeek 同配置 B |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = lambda c: f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]" if c else "—"  # noqa: E731
        L.append(f"| {names[(r['mode'], r['k'])]} | {r['recall']:.3f} | {r['precision']:.3f} | {r['all']:.3f} | {r['tokens']:,.0f} | "
                 f"{r['p50']:.1f} s / {r['p95']:.1f} s | {ci(r.get('vs_ds_A'))} | {r.get('ds_B', float('nan')):.3f} | {ci(r.get('vs_ds_B'))} |")
    L += ["", f"显存峰值 {peak:.1f} GB。输出为空 {sum(r['empty'] for r in rows)} 次、解析不出工具名 {sum(r['unparsed'] for r in rows)} 次（四种配置合计）。"]
    out = Path(a.out)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    out.with_suffix(".tasks.json").write_text(json.dumps(per_task, ensure_ascii=False), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
