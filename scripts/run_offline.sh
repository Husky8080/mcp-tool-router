#!/usr/bin/env bash
# 离线实验：稠密/混合/重排/查询分解/工具侧合成查询，以及 LLM 选工具对比（全量工具 vs 网关检索 top-k）。
set -e
cd "$(dirname "$0")/.."
. /root/autodl-tmp/venv/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  # 容器只有 7 核配额，原因见 router-service/app/__init__.py
D=data/raw/livemcpbench; M=/root/autodl-tmp/models; R=experiments/results; mkdir -p $R run
python experiments/retrieval/exp_dense.py $D/all_annotations.json $D/tools.json $M experiments/assets $R/week2_dense_hybrid.md
python experiments/retrieval/dump_rankings.py $D/all_annotations.json $D/tools.json $M run/rankings.json
python experiments/retrieval/selection_eval.py $D/all_annotations.json $D/tools.json run/rankings.json $R/selection_eval.md 10
echo OFFLINE_DONE
