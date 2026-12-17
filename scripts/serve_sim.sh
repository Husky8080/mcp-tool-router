#!/usr/bin/env bash
# 模拟用户会话用：启动检索服务 + 70 个模拟上游 + 网关（related-on-call=3，与 agent_eval 的 gateway_related 组同配置），常驻不退出。
# 用法：bash scripts/serve_sim.sh start | stop（JAR=... 指定网关的 jar，故障演练对比修复前后用）
set -e
export LANG=C.UTF-8 LC_ALL=C.UTF-8
cd "$(dirname "$0")/.."
ROOT=$PWD
. /root/autodl-tmp/venv/bin/activate
PY=$(which python)
M=/root/autodl-tmp/models; RUN=$ROOT/run/sim
mkdir -p $RUN

if [ "$1" = stop ]; then
  for f in gateway router; do [ -f $RUN/$f.pid ] && kill $(cat $RUN/$f.pid) 2>/dev/null && echo "stopped $f"; rm -f $RUN/$f.pid; done
  exit 0
fi
for p in 8090 8080; do if curl -s -o /dev/null 127.0.0.1:$p/health || curl -s -o /dev/null 127.0.0.1:$p/healthz; then echo "port $p busy"; exit 1; fi; done

cd $ROOT/router-service
DECOMPOSE=1 EMBED_MODEL=$M/Qwen__Qwen3-Embedding-0.6B RERANK_MODEL=$M/BAAI__bge-reranker-v2-m3 DEVICE=cuda CACHE_DIR=$ROOT/run/vec_cache \
  nohup $PY -m uvicorn app.main:app --host 127.0.0.1 --port 8090 > $RUN/router.log 2>&1 &
echo $! > $RUN/router.pid
cd $ROOT
until curl -sf 127.0.0.1:8090/health >/dev/null; do sleep 2; done
echo "router up"
rm -f $RUN/guard-pins.json
UPSTREAMS_FILE=$ROOT/run/upstreams.json GUARD_PIN_FILE=$RUN/guard-pins.json AUDIT_FILE=$RUN/audit.jsonl nohup java -jar ${JAR:-gateway/target/mcp-tool-router-gateway-0.1.0.jar} \
  --router.search.related-on-call=3 > $RUN/gateway.log 2>&1 &
echo $! > $RUN/gateway.pid
until curl -sf 127.0.0.1:8080/healthz >/dev/null; do sleep 2; done
EXPECT=$($PY -c "import sys;sys.path.insert(0,'experiments/retrieval');from common import load_tools;print(len(load_tools('data/raw/livemcpbench/tools.json'))+1)")
for i in $(seq 1 120); do
  N=$(curl -s 127.0.0.1:8090/v1/stats | $PY -c "import sys,json;print(json.load(sys.stdin).get('tools',0))")
  [ "$N" -ge "$EXPECT" ] && break; sleep 3
done
echo "gateway up, indexed $N / $EXPECT tools"
