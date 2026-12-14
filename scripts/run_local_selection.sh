#!/usr/bin/env bash
# 本地小模型 + 网关的选工具实验（方案见 experiments/PLAN_small_model.md）。需要先跑过 run_offline.sh 和 run_selection_variants.sh（检索排名和 DeepSeek 对照）。
set -e
cd "$(dirname "$0")/.."
. /root/autodl-tmp/venv/bin/activate
D=data/raw/livemcpbench; M=/root/autodl-tmp/models; R=experiments/results
python experiments/retrieval/local_selection_eval.py $D/all_annotations.json $D/tools.json $M/Qwen__Qwen3-4B $R/local_selection_qwen3_4b.md --dtype float16
python experiments/retrieval/local_selection_eval.py $D/all_annotations.json $D/tools.json $M/Qwen__Qwen3-1.7B $R/local_selection_qwen3_1.7b.md --dtype float32
echo LOCAL_DONE
