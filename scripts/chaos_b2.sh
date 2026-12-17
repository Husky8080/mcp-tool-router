#!/usr/bin/env bash
# 一次故障演练：用指定的 jar 拉起服务，依次跑 Agent 闭环（上游故障）和检索服务故障。用法：bash scripts/chaos_b2.sh <jar> <pre|post>
cd "$(dirname "$0")/.."
export JAR=$1 LANG=C.UTF-8 LC_ALL=C.UTF-8
T=$2; P=/root/autodl-tmp/venv/bin/python; O=run/chaos
now() { TZ=Asia/Shanghai date +%T; }
echo "start $T $(now)"
bash scripts/serve_sim.sh start || exit 1
echo "agent $(now)"; $P testbed/chaos/run_chaos.py agent chaos_$T
echo "retrieval agent $(now)"; $P testbed/chaos/run_retrieval_chaos.py agent rstuck_$T
echo "retrieval tool $(now)"; $P testbed/chaos/run_retrieval_chaos.py tool $O/retrieval_$T.json
bash scripts/serve_sim.sh stop
echo "B2_DONE $T $(now)"
