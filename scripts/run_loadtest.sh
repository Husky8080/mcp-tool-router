#!/usr/bin/env bash
# 压测和调用方权限检查（70 个模拟上游，检索服务在 GPU 上）：
#   1. 改进前的网关（BEFORE_JAR，没有分级降级、关键词降级每次现分词）压 search_tools
#   2. 当前网关：权限端到端检查 → search_tools（分级降级）→ call_tool 两个场景 → 抓 Prometheus 指标
#   3. 停掉检索服务，当前网关和改进前网关分别压关键词降级路径
#   4. 生成报告，关闭全部进程
# 用的 API Key 是本脚本临时编的测试值，只在本机这次运行里有效。
set -e
export LANG=C.UTF-8 LC_ALL=C.UTF-8
cd "$(dirname "$0")/.."
ROOT=$PWD
. /root/autodl-tmp/venv/bin/activate
PY=$(which python)
D=$ROOT/data/raw/livemcpbench; M=/root/autodl-tmp/models; R=$ROOT/experiments/results; RUN=$ROOT/run
SECS=${SECS:-30}
NEW_JAR=gateway/target/mcp-tool-router-gateway-0.1.0.jar
BEFORE_JAR=${BEFORE_JAR:-$RUN/gateway_before_tiered.jar}
mkdir -p $R $RUN

cleanup() { for f in router gateway; do if [ -f $RUN/$f.pid ]; then p=$(cat $RUN/$f.pid); kill $p 2>/dev/null || true
  for i in $(seq 1 30); do kill -0 $p 2>/dev/null || break; sleep 0.5; done; rm -f $RUN/$f.pid; fi; done; }
for i in $(seq 1 60); do curl -s -o /dev/null 127.0.0.1:8090/health || curl -s -o /dev/null 127.0.0.1:8080/healthz || break; sleep 1; done
trap cleanup EXIT

cd $ROOT/router-service
EMBED_MODEL=$M/Qwen__Qwen3-Embedding-0.6B RERANK_MODEL=$M/BAAI__bge-reranker-v2-m3 DEVICE=cuda CACHE_DIR=$RUN/vec_cache \
  nohup $PY -m uvicorn app.main:app --host 127.0.0.1 --port 8090 > $RUN/router_lt.log 2>&1 &
echo $! > $RUN/router.pid
cd $ROOT
until curl -sf 127.0.0.1:8090/health >/dev/null; do sleep 2; done
echo "router up"

# 权限规则：受限 Key 只允许两个服务器（其中一个有写工具），只读；另选一个不允许的服务器和它的只读工具
read A B WT C CT < <($PY - "$D/tools.json" <<'PYEOF'
import json, re, sys
sys.path.insert(0, "experiments/retrieval"); sys.path.insert(0, "testbed")
from common import load_tools
from loadtest import RISKY
by = {}
for t in load_tools(sys.argv[1]):
    by.setdefault(t["server"], []).append(t["name"])
ok = lambda s: re.fullmatch(r"[A-Za-z0-9_.-]+", s)
a = next(s for s, ns in sorted(by.items()) if ok(s) and any(RISKY.search(n) for n in ns))
wt = next(n for n in by[a] if RISKY.search(n))
b = next(s for s in sorted(by) if ok(s) and s != a)
c = next(s for s, ns in sorted(by.items()) if ok(s) and s not in (a, b) and any(not RISKY.search(n) for n in ns))
ct = next(n for n in by[c] if not RISKY.search(n))
print(a, b, wt, c, ct)
PYEOF
)
echo "ACL: allowed=$A,$B write_tool=$WT other=$C/$CT"
ADMIN=lt-admin-$RANDOM$RANDOM; CI=lt-ci-$RANDOM$RANDOM
CIH=key:$(printf %s "$CI" | sha256sum | cut -c1-8)

EXPECT=$($PY -c "import sys;sys.path.insert(0,'experiments/retrieval');from common import load_tools;print(len(load_tools('$D/tools.json'))+1)")
start_gw() {  # start_gw <jar> [额外参数...]
  local jar=$1; shift
  rm -f $RUN/guard-pins_lt.json
  ROUTER_API_KEYS=$ADMIN,$CI UPSTREAMS_FILE=$RUN/upstreams.json GUARD_PIN_FILE=$RUN/guard-pins_lt.json AUDIT_FILE=$RUN/audit_lt.jsonl \
    nohup java -jar $jar \
    --router.search-rate.capacity=1000000 --router.search-rate.refill-per-second=1000000 \
    --router.call-rate.capacity=1000000 --router.call-rate.refill-per-second=1000000 "$@" > $RUN/gateway_lt.log 2>&1 &
  echo $! > $RUN/gateway.pid
  for i in $(seq 1 120); do
    N=$(curl -s 127.0.0.1:8080/healthz | $PY -c "import sys,json;print(json.load(sys.stdin).get('tools',0))" 2>/dev/null || echo 0)
    [ "$N" -ge "$EXPECT" ] && break; sleep 2
  done
  if [ -f $RUN/router.pid ]; then  # 检索服务在跑时，等网关把工具全部推进索引
    for i in $(seq 1 120); do
      M=$(curl -s 127.0.0.1:8090/v1/stats | $PY -c "import sys,json;print(json.load(sys.stdin).get('tools',0))")
      [ "$M" -ge "$EXPECT" ] && break; sleep 3
    done
    curl -s -X POST 127.0.0.1:8090/v1/search -H 'content-type: application/json' -d '{"query":"warm up","top_k":5}' >/dev/null
  fi
  sleep 5
  echo "gateway up ($jar): $N / $EXPECT tools"
}
stop_gw() { p=$(cat $RUN/gateway.pid); kill $p; for i in $(seq 1 30); do kill -0 $p 2>/dev/null || break; sleep 0.5; done; rm -f $RUN/gateway.pid; }

URL=http://127.0.0.1:8080/mcp
OUT=$R/loadtest.json; rm -f $OUT
LT="$PY testbed/loadtest.py $URL $D/all_annotations.json $D/tools.json $OUT --key $ADMIN --secs $SECS"

# 1. 改进前
if [ -f "$BEFORE_JAR" ]; then
  start_gw $BEFORE_JAR
  $LT --scenario search --conc 1,4,8,16 --label "改进前（重排不限并发）"
  stop_gw
fi

# 2. 当前网关
start_gw $NEW_JAR "--router.access[0].caller=$CIH" "--router.access[0].servers[0]=$A" "--router.access[0].servers[1]=$B" \
  "--router.access[0].read-only=true"
$PY testbed/acl_check.py $URL $ADMIN $CI "$A,$B" "$WT" "$C" "$CT" | tee $RUN/acl_check.log
$LT --scenario search --conc 1,4,8,16 --label "分级降级（重排并发上限 3）"
$LT --scenario call_spread --conc 1,8,32
$LT --scenario call_same --conc 1,8,32
curl -s 127.0.0.1:8080/actuator/prometheus > $RUN/prometheus_lt.txt

# 3. 停掉检索服务：关键词降级路径
kill $(cat $RUN/router.pid); rm -f $RUN/router.pid; sleep 3
$LT --scenario search --conc 1,8,32 --label "检索服务停掉：改进后（分词缓存）"
curl -s 127.0.0.1:8080/actuator/prometheus > $RUN/prometheus_lt_after.txt
stop_gw
if [ -f "$BEFORE_JAR" ]; then
  start_gw $BEFORE_JAR
  $LT --scenario search --conc 1,8,32 --label "检索服务停掉：改进前（每次现分词）"
  stop_gw
fi

$PY testbed/loadtest_report.py $OUT $RUN/prometheus_lt.txt $RUN/acl_check.log $R/loadtest.md > /dev/null
echo LOADTEST_DONE
