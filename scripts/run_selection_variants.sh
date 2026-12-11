#!/usr/bin/env bash
# LLM 选工具的权衡曲线：网关检索返回 K 个（10/20），检索时是否做查询分解。全量组 A 有缓存，不重复计费。
set -e
cd "$(dirname "$0")/.."
. /root/autodl-tmp/venv/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=data/raw/livemcpbench; M=/root/autodl-tmp/models; R=experiments/results
python experiments/retrieval/selection_eval.py $D/all_annotations.json $D/tools.json run/rankings.json $R/selection_eval_k20.md 20
python experiments/retrieval/dump_rankings.py $D/all_annotations.json $D/tools.json $M run/rankings_decomp.json --decompose
python experiments/retrieval/selection_eval.py $D/all_annotations.json $D/tools.json run/rankings_decomp.json $R/selection_eval_decomp_k10.md 10
python experiments/retrieval/selection_eval.py $D/all_annotations.json $D/tools.json run/rankings_decomp.json $R/selection_eval_decomp_k20.md 20
echo SEL_DONE
