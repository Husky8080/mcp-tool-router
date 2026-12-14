"""把 MCP-Zero 的 mcp_tools_with_embedding.json 转成与 common.load_tools 相同字段的工具列表，作为规模实验的干扰工具。
只保留服务器名、服务器描述、工具名、工具描述和参数，丢掉预先算好的向量（检索用网关自己的模型重新编码）。

MCP-Zero 的参数写成 {"参数名": "(类型) 说明"}，这里还原成 JSON Schema 的 properties；类型认不出时按 string 处理。

用法：python -I convert_mcpzero.py <mcp_tools_with_embedding.json> <输出.json>
"""
import json
import re
import sys
from pathlib import Path

TYPES = {"string", "number", "integer", "boolean", "array", "object"}
PARAM = re.compile(r"^\s*\(([^)]*)\)\s*(.*)$", re.S)


def to_schema(params: dict) -> dict:
    props = {}
    for k, v in (params or {}).items():
        m = PARAM.match(v if isinstance(v, str) else "")
        t, desc = (m.group(1).split(",")[0].strip().lower(), m.group(2).strip()) if m else ("string", str(v or ""))
        props[str(k)] = {"type": t if t in TYPES else "string", "description": desc}
    return {"type": "object", "properties": props}


def main(src, dst):
    servers = json.loads(Path(src).read_text(encoding="utf-8"))
    out = []
    for s in servers:
        for t in s.get("tools") or []:
            schema = to_schema(t.get("parameter"))
            out.append({
                "name": str(t.get("name", "")).strip(),
                "server": str(s.get("name", "")).strip(),
                "server_desc": s.get("description") or "",
                "category": "mcp-zero",
                "desc": t.get("description") or "",
                "params": " ".join(f"{k} {p['description']}" for k, p in schema["properties"].items()),
                "schema": schema,
            })
    out = [t for t in out if t["name"] and t["server"]]
    Path(dst).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{len(servers)} servers, {len(out)} tools -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
