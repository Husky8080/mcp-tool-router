#!/usr/bin/env bash
# 工具规模曲线（方案见 experiments/PLAN_scale.md）。干扰工具的准备见 data/README.md。
set -e
cd "$(dirname "$0")/.."
. /root/autodl-tmp/venv/bin/activate
# 容器只有 7 核配额（见 router-service/app/__init__.py）。线上服务限 2 线程是为了降低单条延迟；这里是独占机器的批处理，
# 用 6 个线程。注意 MKL_NUM_THREADS=1 会让 PyTorch 在 CPU 上的矩阵乘法只用一个核。
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} MKL_NUM_THREADS=${MKL_NUM_THREADS:-6} OPENBLAS_NUM_THREADS=1
D=data/raw/livemcpbench; M=/root/autodl-tmp/models; R=experiments/results
python experiments/retrieval/scale_eval.py $D/all_annotations.json $D/tools.json data/raw/mcpzero/distractors.json $M   experiments/assets/subqueries.json $R/scale_eval.md "$@"
echo SCALE_DONE
