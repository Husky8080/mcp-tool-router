"""用线上检索服务同一套代码（router-service 的 Retriever）为每个任务导出前 50 名，供选工具实验使用。

用法：python dump_rankings.py <all_annotations.json> <tools.json> <模型目录> <输出.json> [--decompose]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "router-service"))
from common import load_tasks, load_tools  # noqa: E402
from app.retriever import LocalEmbedder, LocalReranker, Retriever, Tool  # noqa: E402


def main(ann, tools_path, models, out, *flags):
    tools = load_tools(tools_path)
    tasks = load_tasks(ann, {t["name"] for t in tools})
    dec = None
    if "--decompose" in flags:
        from app.main import _NoThinking  # noqa: F401  复用服务端的关思考包装
        from app.retriever import LLMDecomposer
        from llm_api import load_env
        from openai import OpenAI
        import os
        load_env()
        dec = LLMDecomposer(_NoThinking(OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")),
                            "deepseek-flash")
    r = Retriever(LocalEmbedder(f"{models}/Qwen__Qwen3-Embedding-0.6B"), LocalReranker(f"{models}/BAAI__bge-reranker-v2-m3"),
                  dec, cache_dir=str(Path(out).parent / "vec_cache"))
    r.upsert([Tool(server=t["server"], name=t["name"], description=t["desc"], input_schema=t["schema"],
                   server_description=t["server_desc"]) for t in tools])
    pos = {(t["server"], t["name"]): i for i, t in enumerate(tools)}
    res = {}
    for task in tasks:
        hits = r.search(task["query"], top_k=50, rerank=True, decompose=dec is not None)["tools"]
        res[task["id"]] = [pos[(h["server"], h["name"])] for h in hits]
    Path(out).write_text(json.dumps(res), encoding="utf-8")
    print(f"dumped {len(res)} rankings -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
