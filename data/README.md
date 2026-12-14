# 数据

工具定义和任务标注来自 [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench)（Apache-2.0），本仓库不再分发原始文件。运行实验前，从该仓库取下面三个文件，放到 `data/raw/livemcpbench/`：

- `tools.json`：MCP 服务器和工具定义（525 个工具，69 个服务器）
- `all_config.json`：服务器配置
- `all_annotations.json`：任务和标注（94 个任务）

工具规模实验（`experiments/retrieval/scale_eval.py`）的干扰工具来自 [MCP-Zero](https://github.com/xfey/MCP-Zero)（MIT）的 MCP-tools 数据集（308 个服务器、2,797 个工具，整理自官方 `modelcontextprotocol/servers` 仓库）。下载链接见该仓库的 `MCP-tools/download_data.md`，得到 `mcp_tools_with_embedding.json` 后用 `experiments/retrieval/convert_mcpzero.py` 转换，输出放到 `data/raw/mcpzero/distractors.json`。转换时只保留服务器名、服务器描述、工具名、工具描述和参数，丢掉预先算好的向量。

本仓库自己写的数据：`testbed/redteam/`（红队工具集，由 `build_redteam.py` 生成）、`experiments/assets/`（查询分解等缓存结果）。
