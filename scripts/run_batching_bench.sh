#!/usr/bin/env bash
# 检索服务动态合批的压测（方案见 experiments/PLAN_batching.md）：V0 不合批 / V1～V3 合批 + 不同的网关重排并发上限。
# 每组：启动检索服务 → 启动网关 → search_tools 压测 1/4/8/16 并发 → 记下服务端合批统计 → 关闭。最后生成报告。
set -e
export LANG=C.UTF-8 LC_ALL=C.UTF-8
cd "$(dirname "$0")/.."
ROOT=$PWD
. /root/autodl-tmp/venv/bin/activate
PY=$(which python)
D=$ROOT/data/raw/livemcpbench; M=/root/autodl-tmp/models; R=$ROOT/experiments/results; RUN=$ROOT/run
SECS=${SECS:-30}
JAR=gateway/target/mcp-tool-router-gateway-0.1.0.jar
OUT=$R/batching.json; rm -f $OUT $RUN/batching_stats.jsonl
mkdir -p $R $RUN
[ -f $RUN/upstreams.json ] || { echo "先跑一次 scripts/run_e2e.sh 生成 run/upstreams.json"; exit 1; }

stop() {  # 停网关和检索服务：等最多 30 秒，不退就强制结束，再确认端口已经空出来
  for f in gateway router; do if [ -f $RUN/$f.pid ]; then p=$(cat $RUN/$f.pid); kill $p 2>/dev/null || true
    for i in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 0.5; done
    kill -0 $p 2>/dev/null && kill -9 $p; rm -f $RUN/$f.pid; fi; done
  for i in $(seq 1 60); do curl -s -o /dev/null 127.0.0.1:8090/health || curl -s -o /dev/null 127.0.0.1:8080/healthz || return 0; sleep 1; done
  echo "端口 8090/8080 仍被占用"; exit 1; }
for i in $(seq 1 60); do curl -s -o /dev/null 127.0.0.1:8090/health || curl -s -o /dev/null 127.0.0.1:8080/healthz || break; sleep 1; done
trap stop EXIT
EXPECT=$($PY -c "import sys;sys.path.insert(0,'experiments/retrieval');from common import load_tools;print(len(load_tools('$D/tools.json'))+1)")
KEY=bench-$RANDOM$RANDOM

run() {  # run <标签> <BATCH 0/1> <网关重排并发上限>
  local label=$1 batch=$2 inflight=$3
  # 注意：不能写成 (cd x && nohup cmd & ...)，那样 & 会把整个 && 链放进后台子 shell，$! 是子 shell 而不是 uvicorn，
  # 停服务时杀不掉 uvicorn（第一次压测就因此四组共用了同一个不合批的检索服务）
  cd $ROOT/router-service
  BATCH=$batch EMBED_MODEL=$M/Qwen__Qwen3-Embedding-0.6B RERANK_MODEL=$M/BAAI__bge-reranker-v2-m3 DEVICE=cuda \
    CACHE_DIR=$RUN/vec_cache nohup $PY -m uvicorn app.main:app --host 127.0.0.1 --port 8090 > $RUN/router_batch_$batch.log 2>&1 &
  echo $! > $RUN/router.pid
  cd $ROOT
  until curl -sf 127.0.0.1:8090/health >/dev/null; do kill -0 $(cat $RUN/router.pid) 2>/dev/null || { echo "检索服务没起来"; exit 1; }; sleep 2; done
  S0=$(curl -s 127.0.0.1:8090/v1/stats | $PY -c "import sys,json;print(json.load(sys.stdin).get('search',-1))")
  [ "$S0" = "0" ] || { echo "检索服务不是新进程（search=$S0）"; exit 1; }
  rm -f $RUN/guard-pins_bt.json
  ROUTER_API_KEYS=$KEY UPSTREAMS_FILE=$RUN/upstreams.json GUARD_PIN_FILE=$RUN/guard-pins_bt.json AUDIT_FILE=$RUN/audit_bt.jsonl \
    nohup java -Xmx1g -jar $JAR --router.search-rate.capacity=1000000 --router.search-rate.refill-per-second=1000000 \
    --router.search.rerank-max-inflight=$inflight > $RUN/gateway_bt.log 2>&1 &
  echo $! > $RUN/gateway.pid
  for i in $(seq 1 120); do
    N=$(curl -s 127.0.0.1:8090/v1/stats | $PY -c "import sys,json;print(json.load(sys.stdin).get('tools',0))" 2>/dev/null || echo 0)
    [ "$N" -ge "$EXPECT" ] && break; sleep 3
  done
  curl -s -X POST 127.0.0.1:8090/v1/search -H 'content-type: application/json' -d '{"query":"warm up","top_k":5}' >/dev/null
  HAS=$(curl -s 127.0.0.1:8090/v1/stats | $PY -c "import sys,json;print(int('embed_batch' in json.load(sys.stdin)))")
  [ "$HAS" = "$batch" ] || { echo "合批开关和服务端状态不一致（BATCH=$batch，服务端 embed_batch=$HAS）"; exit 1; }
  sleep 5
  echo "== $label：检索服务 BATCH=$batch，网关重排并发上限 $inflight，已索引 $N / $EXPECT"
  $PY testbed/loadtest.py http://127.0.0.1:8080/mcp $D/all_annotations.json $D/tools.json $OUT --key $KEY --secs $SECS \
    --scenario search --conc 1,4,8,16 --label "$label"
  curl -s 127.0.0.1:8090/v1/stats | $PY -c "import sys,json;d=json.load(sys.stdin);d['label']='$label';print(json.dumps(d,ensure_ascii=False))" >> $RUN/batching_stats.jsonl
  stop
}

run "V0 不合批，重排上限 3（现状）" 0 3
run "V1 合批，重排上限 3" 1 3
run "V2 合批，重排上限 8" 1 8
run "V3 合批，重排不限" 1 0

$PY - $OUT $RUN/batching_stats.jsonl $R/batching.md <<'PYEOF'
import json, sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
stats = {d["label"]: d for d in map(json.loads, open(sys.argv[2], encoding="utf-8"))}
L = ["# 检索服务动态合批：压测", "", "方案见 [../PLAN_batching.md](../PLAN_batching.md)。单机，网关 + 检索服务（TITAN Xp）+ 70 个模拟上游；"
     "search_tools 场景，每档 30 秒、前 2 秒预热，闭环发请求。", "",
     "| 配置 | 并发 | 吞吐（请求/秒） | P50 ms | P95 ms | P99 ms | 错误 | 没有重排 | 关键词降级 | Recall@5 |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['label']} | {r['conc']} | {r['qps']} | {r['p50']} | {r['p95']} | {r['p99']} | {r['errors']}/{r['requests']} | "
             f"{r['no_rerank']} | {r['degraded']} | {r['recall5']} |")
L += ["", "服务端合批统计（整组压测累计）：", ""]
for lab, d in stats.items():
    rb, eb = d.get("rerank_batch"), d.get("embed_batch")
    L.append(f"- {lab}：" + ("不合批" if not rb and not eb else
             f"重排每批平均 {rb['jobs_per_batch'] if rb else '—'} 个请求、{rb['items_per_batch'] if rb else '—'} 对；"
             f"查询向量化每批平均 {eb['jobs_per_batch'] if eb else '—'} 个请求"))
open(sys.argv[3], "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
PYEOF
echo BATCH_BENCH_DONE
