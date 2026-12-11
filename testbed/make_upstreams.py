"""生成网关的上游清单 upstreams.json：LiveMCPBench 的每个服务器起一个模拟上游进程。

用法：python make_upstreams.py <tools.json> <python 解释器> <mock_upstream.py> <输出 upstreams.json> [最多 N 个]
"""
import json
import sys

tools_path, py, mock, out = sys.argv[1:5]
limit = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
specs = []
for s in json.load(open(tools_path, encoding="utf-8"))[:limit]:
    specs.append({"name": s["name"], "command": py, "args": [mock, tools_path, s["name"]],
                  "env": {}, "description": s.get("description") or ""})
json.dump(specs, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{len(specs)} upstreams -> {out}")
