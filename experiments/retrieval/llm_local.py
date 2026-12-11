"""本地小模型（Qwen3-1.7B）批量生成，用于离线实验：查询分解、为工具生成示例问法。

线上服务用 OpenAI 兼容接口（见 router-service），这里只为离线实验不依赖 API Key。
"""
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LocalLLM:
    def __init__(self, path):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()

    @torch.inference_mode()
    def chat(self, prompts: list[str], max_new_tokens=256, batch_size=16) -> list[str]:
        outs = []
        for i in range(0, len(prompts), batch_size):
            texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
                     for p in prompts[i:i + batch_size]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to("cuda")
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id)
            for row in gen[:, enc["input_ids"].shape[1]:]:
                outs.append(self.tok.decode(row, skip_special_tokens=True).strip())
        return outs


def parse_json_list(s: str) -> list[str]:
    m = re.search(r"\[.*\]", s, re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            return [str(x).strip() for x in v if str(x).strip()]
        except json.JSONDecodeError:
            pass
    return [l.strip(" -*0123456789.\"") for l in s.splitlines() if len(l.strip()) > 3]


DECOMPOSE_PROMPT = """You help an AI agent pick tools. Split the user task into the minimal list of atomic tool actions needed to complete it.
Each action is a short imperative phrase that names the operation and object (e.g. "search the web for news", "create a word document", "convert docx to pdf", "get current stock price").
Do not include file paths or specific names. Output only a JSON array of strings.

Task: {q}"""

TOOL_QUERY_PROMPT = """Here is a tool an AI agent can call.
Server: {server}
Tool name: {name}
Description: {desc}

Write 3 different short user requests (one sentence each) that would need this tool. Vary wording; do not copy the tool name. Output only a JSON array of 3 strings."""
