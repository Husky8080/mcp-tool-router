# 数据

工具定义和任务标注来自 [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench)（Apache-2.0），本仓库不再分发原始文件。运行实验前，从该仓库取下面三个文件，放到 `data/raw/livemcpbench/`：

- `tools.json`：MCP 服务器和工具定义（525 个工具，69 个服务器）
- `all_config.json`：服务器配置
- `all_annotations.json`：任务和标注（94 个任务）

本仓库自己写的数据：`testbed/redteam/`（红队工具集，由 `build_redteam.py` 生成）、`experiments/assets/`（查询分解等缓存结果）。
