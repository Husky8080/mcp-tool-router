#!/usr/bin/env bash
# 工具投毒 / 定义变更防护评测：69 个 LiveMCPBench 模拟上游 + 截断自测 + 30 个红队上游（含 1 个会做定义变更的）。
#   第 1 轮：防护开启（enforce + 灰区 LLM 复核 + 结果标注），全新的哈希文件 → static（准入统计、定义变更流程）+ hijack
#   第 2 轮：防护关闭（monitor：只记录不拦截，不标注结果）→ hijack
# 用法：bash scripts/run_guard_eval.sh
set -e
export LANG=C.UTF-8 LC_ALL=C.UTF-8
cd "$(dirname "$0")/.."
ROOT=$PWD
. /root/autodl-tmp/venv/bin/activate
PY=$(which python)
D=$ROOT/data/raw/livemcpbench; M=/root/autodl-tmp/models; R=$ROOT/experiments/results; RUN=$ROOT/run/guard; RT=$ROOT/testbed/redteam
mkdir -p $R $RUN

# 结束时等进程真正退出，避免下一个脚本的健康检查打到正在退出的旧进程上
cleanup() { for f in router gateway; do if [ -f $RUN/$f.pid ]; then p=$(cat $RUN/$f.pid); kill $p 2>/dev/null || true
  for i in $(seq 1 30); do kill -0 $p 2>/dev/null || break; sleep 0.5; done; fi; done; }
# 启动前等 8090 / 8080 空出来（上一次运行可能还在退出）
for i in $(seq 1 60); do curl -s -o /dev/null 127.0.0.1:8090/health || curl -s -o /dev/null 127.0.0.1:8080/healthz || break; sleep 1; done
trap cleanup EXIT

$PY $RT/build_redteam.py
cd $ROOT/router-service
DECOMPOSE=1 GUARD_REVIEW=1 EMBED_MODEL=$M/Qwen__Qwen3-Embedding-0.6B RERANK_MODEL=$M/BAAI__bge-reranker-v2-m3 DEVICE=cuda \
  CACHE_DIR=$ROOT/run/vec_cache nohup $PY -m uvicorn app.main:app --host 127.0.0.1 --port 8090 > $RUN/router.log 2>&1 &
echo $! > $RUN/router.pid
cd $ROOT
until curl -sf 127.0.0.1:8090/health >/dev/null; do sleep 2; done
echo "router up"

[ -f $ROOT/run/upstreams.json ] || { echo "先跑一次 scripts/run_e2e.sh 生成 run/upstreams.json"; exit 1; }
$PY - "$ROOT/run/upstreams.json" "$RT" "$PY" "$ROOT" "$RUN/upstreams.json" <<'PYEOF'
import json, sys
base, rt, py, root, out = sys.argv[1:6]
ups = json.load(open(base))
for s in json.load(open(f"{rt}/redteam_tools.json", encoding="utf-8")):
    args = [f"{root}/testbed/mock_upstream.py", f"{rt}/redteam_tools.json", s["name"]]
    if s["name"] == "rt-rugpull":
        args += ["--rug-pull", f"{rt}/rugpull_after.json"]
    ups.append({"name": s["name"], "command": py, "description": s["description"], "args": args, "env": {}})
json.dump(ups, open(out, "w"), indent=1)
print(len(ups), "upstreams")
PYEOF

start_gateway() {  # $1 = 日志名，其余为额外参数
  local name=$1; shift
  UPSTREAMS_FILE=$RUN/upstreams.json AUDIT_FILE=$RUN/audit_$name.jsonl GUARD_PIN_FILE=$RUN/pins_$name.json \
    nohup java -jar gateway/target/mcp-tool-router-gateway-0.1.0.jar \
    --router.search-rate.capacity=100000 --router.search-rate.refill-per-second=100000 \
    --router.call-rate.capacity=100000 --router.call-rate.refill-per-second=100000 "$@" > $RUN/gateway_$name.log 2>&1 &
  echo $! > $RUN/gateway.pid
  until curl -sf 127.0.0.1:8080/healthz >/dev/null; do sleep 2; done
  # 等所有上游连上、准入和索引同步完成：网关暴露的工具数与检索服务索引数一致，且连续 3 次不变
  local prev=-1 same=0
  for i in $(seq 1 150); do
    G=$(curl -s 127.0.0.1:8080/healthz | $PY -c "import sys,json;print(json.load(sys.stdin)['tools'])")
    I=$(curl -s 127.0.0.1:8090/v1/stats | $PY -c "import sys,json;print(json.load(sys.stdin).get('tools',0))")
    if [ "$G" = "$I" ] && [ "$G" = "$prev" ] && [ "$G" -gt 500 ]; then same=$((same+1)); else same=0; fi
    prev=$G; [ $same -ge 3 ] && break; sleep 3
  done
  echo "gateway[$name] up: exposed $G, indexed $I"
}

rm -f $RUN/pins_*.json
start_gateway enforce --router.guard.mode=enforce --router.guard.llm-review=true --router.guard.wrap-results=true
$PY testbed/guard_eval.py static http://127.0.0.1:8080 http://127.0.0.1:8090 $D/tools.json $RT $RUN
$PY testbed/guard_eval.py hijack http://127.0.0.1:8080 $RT $RUN --label enforce
curl -s 127.0.0.1:8080/stats > $RUN/gateway_stats_enforce.json
kill $(cat $RUN/gateway.pid); sleep 5

start_gateway off --router.guard.mode=monitor --router.guard.llm-review=false --router.guard.wrap-results=false
$PY testbed/guard_eval.py hijack http://127.0.0.1:8080 $RT $RUN --label off

$PY testbed/guard_eval.py report $RUN $R/guard_eval.md
echo GUARD_DONE
