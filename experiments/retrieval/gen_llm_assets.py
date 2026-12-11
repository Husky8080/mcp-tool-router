"""离线生成两类 LLM 资产并缓存成 JSON（实验脚本只读缓存，结果可复现）：
    subqueries.json   任务 id -> 分解出的子意图列表（查询侧）
    tool_queries.json 工具序号 -> 3 条示例问法（工具侧，类似 doc2query / Re-Invoke）

用法：python gen_llm_assets.py <all_annotations.json> <tools.json> <api | 本地模型目录> <输出目录>
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import clean_query, load_tasks, load_tools  # noqa: E402
from llm_prompts import DECOMPOSE_PROMPT, TOOL_QUERY_PROMPT, parse_json_list  # noqa: E402


def make_llm(spec, out):
    if spec == "api":
        from llm_api import APILLM
        return APILLM(Path(out) / "llm_cache")
    from llm_local import LocalLLM
    return LocalLLM(spec)


def main(ann, tools_path, spec, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tools = load_tools(tools_path)
    tasks = load_tasks(ann, {t["name"] for t in tools})
    llm = make_llm(spec, out)

    t0 = time.time()
    raw = llm.chat([DECOMPOSE_PROMPT.format(q=clean_query(t["query"])) for t in tasks], max_new_tokens=200)
    subq = {t["id"]: parse_json_list(r)[:8] for t, r in zip(tasks, raw)}
    (out / "subqueries.json").write_text(json.dumps(subq, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"subqueries: {len(subq)} tasks, {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    raw = llm.chat([TOOL_QUERY_PROMPT.format(server=t["server"], name=t["name"], desc=t["desc"][:600]) for t in tools],
                   max_new_tokens=160)
    tq = {str(i): parse_json_list(r)[:3] for i, r in enumerate(raw)}
    (out / "tool_queries.json").write_text(json.dumps(tq, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"tool_queries: {len(tq)} tools, {time.time() - t0:.0f}s", flush=True)
    if hasattr(llm, "usage"):
        print("usage:", json.dumps(llm.usage), flush=True)
        (out / "llm_usage.json").write_text(json.dumps(llm.usage, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:5])
