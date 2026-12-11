"""从 ModelScope 下载实验用的开源模型到本地目录。

用法：python download_models.py <模型目录> [模型ID ...]
默认：Qwen3-Embedding-0.6B（向量）、bge-reranker-v2-m3（重排）、Qwen3-1.7B（查询分解、生成示例问法）
"""
import sys
from pathlib import Path

from modelscope import snapshot_download

DEFAULT = ["Qwen/Qwen3-Embedding-0.6B", "BAAI/bge-reranker-v2-m3", "Qwen/Qwen3-1.7B"]

if __name__ == "__main__":
    root = Path(sys.argv[1])
    for mid in sys.argv[2:] or DEFAULT:
        local = root / mid.replace("/", "__")
        snapshot_download(mid, local_dir=str(local), ignore_patterns=["*.onnx", "onnx/*", "*.msgpack", "*.h5", "*.ot"])
        print("ok", mid, "->", local, flush=True)
