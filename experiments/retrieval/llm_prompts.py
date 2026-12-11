"""实验用的提示词和输出解析（与模型后端无关）。"""
import json
import re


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
