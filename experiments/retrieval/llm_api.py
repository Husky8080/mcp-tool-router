"""OpenAI 兼容接口的模型客户端（默认 DeepSeek），带磁盘缓存和并发。

- Key 只从环境变量或 .env 文件读取（DEEPSEEK_API_KEY / LLM_API_KEY），不写进代码，不打印。
- 缓存：按（模型、提示词、参数）的哈希存 JSON，重跑实验不重复花钱，结果可复现。
- 记录 token 用量（含缓存命中），用于成本统计。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI


def load_env(path: str | Path | None = None):
    for p in [path, os.environ.get("JOBPREP_ENV"), "/root/autodl-tmp/jobprep/.env"]:
        if p and Path(p).exists():
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            return


class APILLM:
    def __init__(self, cache_dir: str | Path, model: str | None = None, base_url: str | None = None, workers: int = 8,
                 thinking: bool = False):
        load_env()
        key = os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("没有找到 API Key：请在 /root/autodl-tmp/jobprep/.env 里写 DEEPSEEK_API_KEY=...")
        self.model = model or os.environ.get("LLM_MODEL", "deepseek-flash")
        self.client = OpenAI(api_key=key, base_url=base_url or os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"),
                             timeout=120, max_retries=3)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.thinking = thinking  # DeepSeek 默认开启思考；简单任务关掉，省 token 也更快
        self.usage = {"prompt": 0, "cached": 0, "completion": 0, "reasoning": 0, "calls": 0, "cache_file_hits": 0}
        self._lock = threading.Lock()

    def _one(self, prompt: str, max_tokens: int, temperature: float, system: str | None, json_mode: bool) -> str:
        key = hashlib.sha256(json.dumps([self.model, system, prompt, max_tokens, temperature, json_mode, self.thinking]).encode()).hexdigest()
        f = self.cache / f"{key}.json"
        if f.exists():
            rec = json.loads(f.read_text(encoding="utf-8"))
            with self._lock:  # 缓存重放也按当时记录的用量累计，重跑时报告的 token 数不会变成 0；calls 只数实际请求
                self.usage["cache_file_hits"] += 1
                self._add(rec.get("usage") or {})
            return rec["text"]
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        kw = {"response_format": {"type": "json_object"}} if json_mode else {}
        kw["extra_body"] = {"thinking": {"type": "enabled" if self.thinking else "disabled"}}
        for attempt in range(4):
            try:
                r = self.client.chat.completions.create(model=self.model, messages=msgs, max_tokens=max_tokens,
                                                        temperature=temperature, **kw)
                break
            except Exception as e:  # 网络或限流：退避重试
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        text = r.choices[0].message.content or ""
        u = r.usage
        with self._lock:
            self.usage["calls"] += 1
            self._add(u.model_dump())
        f.write_text(json.dumps({"model": self.model, "text": text, "usage": u.model_dump()}, ensure_ascii=False),
                     encoding="utf-8")
        return text

    def _add(self, u: dict):
        self.usage["prompt"] += u.get("prompt_tokens") or 0
        self.usage["completion"] += u.get("completion_tokens") or 0
        self.usage["cached"] += u.get("prompt_cache_hit_tokens") or 0
        self.usage["reasoning"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0

    def chat(self, prompts: list[str], max_new_tokens: int = 256, temperature: float = 0.0, system: str | None = None,
             json_mode: bool = False, **_) -> list[str]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda p: self._one(p, max_new_tokens, temperature, system, json_mode), prompts))
