#!/usr/bin/env bash
# 多轮 Agent 闭环评测：启动检索服务（开启 LLM 拆分，供 search_tools 的 decompose 参数使用）→ 70 个上游 → 网关
# （调高两个限流阈值，评测并发不受限流影响；写操作确认保持开启）→ 跑 testbed/agent_eval.py → 关闭全部进程。
# 用法：bash scripts/run_agent_eval.sh [传给 agent_eval.py 的额外参数，如 --limit 5]
# 环境变量：GATEWAY_ARGS 追加给网关的启动参数（如 "--router.search.decompose=always --router.search.min-top-k=8"），
#           OUT 报告路径（默认 experiments/results/agent_eval.md）
set -e
export LANG=C.UTF-8 LC_ALL=C.UTF-8
cd "$(dirname "$0")/.."
ROOT=$PWD
. /root/autodl-tmp/venv/bin/activate
PY=$(which python)
D=$ROOT/data/raw/livemcpbench; M=/root/autodl-tmp/models; R=$ROOT/experiments/results; RUN=$ROOT/run/agent
mkdir -p $R $RUN

# 结束时等进程真正退出，避免下一个脚本的健康检查打到正在退出的旧进程上
cleanup() { for f in router gateway; do if [ -f $RUN/$f.pid ]; then p=$(cat $RUN/$f.pid); kill $p 2>/dev/null || true
  for i in $(seq 1 30); do kill -0 $p 2>/dev/null || break; sleep 0.5; done; fi; done; }
# 启动前等 8090 / 8080 空出来（上一次运行可能还在退出）
for i in $(seq 1 60); do curl -s -o /dev/null 127.0.0.1:8090/health || curl -s -o /dev/null 127.0.0.1:8080/healthz || break; sleep 1; done
trap cleanup EXIT

cd $ROOT/router-service
DECOMPOSE=1 EMBED_MODEL=$M/Qwen__Qwen3-Embedding-0.6B RERANK_MODEL=$M/BAAI__bge-reranker-v2-m3 DEVICE=cuda CACHE_DIR=$ROOT/run/vec_cache \
  nohup $PY -m uvicorn app.main:app --host 127.0.0.1 --port 8090 > $RUN/router.log 2>&1 &
echo $! > $RUN/router.pid
cd $ROOT
until curl -sf 127.0.0.1:8090/health >/dev/null; do sleep 2; done
echo "router up"

# 复用端到端评测生成的上游配置（69 个模拟服务器 + 截断自测服务器）
[ -f $ROOT/run/upstreams.json ] || { echo "先跑一次 scripts/run_e2e.sh 生成 run/upstreams.json"; exit 1; }
rm -f $RUN/guard-pins.json  # 每次从全新的定义哈希开始（首次信任），结果可复现
UPSTREAMS_FILE=$ROOT/run/upstreams.json GUARD_PIN_FILE=$RUN/guard-pins.json AUDIT_FILE=$RUN/audit.jsonl nohup java -jar gateway/target/mcp-tool-router-gateway-0.1.0.jar \
  --router.search-rate.capacity=100000 --router.search-rate.refill-per-second=100000 \
  --router.call-rate.capacity=100000 --router.call-rate.refill-per-second=100000 ${GATEWAY_ARGS:-} > $RUN/gateway.log 2>&1 &
echo $! > $RUN/gateway.pid
until curl -sf 127.0.0.1:8080/healthz >/dev/null; do sleep 2; done
echo "gateway up"
EXPECT=$($PY -c "import sys;sys.path.insert(0,'experiments/retrieval');from common import load_tools;print(len(load_tools('$D/tools.json'))+1)")
for i in $(seq 1 120); do
  N=$(curl -s 127.0.0.1:8090/v1/stats | $PY -c "import sys,json;print(json.load(sys.stdin).get('tools',0))")
  [ "$N" -ge "$EXPECT" ] && break; sleep 3
done
echo "indexed $N / $EXPECT tools"

$PY testbed/agent_eval.py http://127.0.0.1:8080/mcp $D/all_annotations.json $D/tools.json ${OUT:-$R/agent_eval.md} "$@"
curl -s 127.0.0.1:8080/stats > $RUN/gateway_stats.json
echo AGENT_DONE
