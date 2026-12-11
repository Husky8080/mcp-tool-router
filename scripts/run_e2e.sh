#!/usr/bin/env bash
# 端到端：启动检索服务 → 生成 70 个上游（69 个 LiveMCPBench 模拟服务器 + 1 个截断自测）→ 启动 Java 网关
# → 用真实 MCP 客户端评测 → 停掉检索服务测降级 → 收集网关指标 → 关闭全部进程。
set -e
# 服务器默认没有 LANG，JVM 的 sun.jnu.encoding 会是 ASCII，网关启动上游子进程时中文参数（如“鸣潮 MCP Server”）会变成乱码
export LANG=C.UTF-8 LC_ALL=C.UTF-8
cd "$(dirname "$0")/.."
ROOT=$PWD
. /root/autodl-tmp/venv/bin/activate
PY=$(which python)
D=$ROOT/data/raw/livemcpbench; M=/root/autodl-tmp/models; R=$ROOT/experiments/results; RUN=$ROOT/run
mkdir -p $R $RUN

# 结束时等进程真正退出，避免下一个脚本的健康检查打到正在退出的旧进程上
cleanup() { for f in router gateway; do if [ -f $RUN/$f.pid ]; then p=$(cat $RUN/$f.pid); kill $p 2>/dev/null || true
  for i in $(seq 1 30); do kill -0 $p 2>/dev/null || break; sleep 0.5; done; fi; done; }
# 启动前等 8090 / 8080 空出来（上一次运行可能还在退出）
for i in $(seq 1 60); do curl -s -o /dev/null 127.0.0.1:8090/health || curl -s -o /dev/null 127.0.0.1:8080/healthz || break; sleep 1; done
trap cleanup EXIT

cd $ROOT/router-service
EMBED_MODEL=$M/Qwen__Qwen3-Embedding-0.6B RERANK_MODEL=$M/BAAI__bge-reranker-v2-m3 DEVICE=cuda CACHE_DIR=$RUN/vec_cache \
  nohup $PY -m uvicorn app.main:app --host 127.0.0.1 --port 8090 > $RUN/router.log 2>&1 &
echo $! > $RUN/router.pid
cd $ROOT
until curl -sf 127.0.0.1:8090/health >/dev/null; do sleep 2; done
echo "router up"

$PY testbed/make_upstreams.py $D/tools.json $PY $ROOT/testbed/mock_upstream.py $RUN/upstreams.json
$PY - "$RUN/upstreams.json" "$PY" "$ROOT" <<'EOF'
import json, sys
p, py, root = sys.argv[1:4]
s = json.load(open(p))
for u in s:  # 上游进程的参数改成绝对路径，与网关的工作目录无关
    u["args"] = [a if a.startswith("/") or a.startswith("-") or a == u["name"] else f"{root}/{a}" for a in u["args"]]
s.append({"name": "gateway-selftest", "command": py, "description": "gateway self-test",
          "args": [f"{root}/testbed/mock_upstream.py", f"{root}/testbed/selftest_tools.json", "gateway-selftest", "--big-result"], "env": {}})
json.dump(s, open(p, "w"), indent=1)
print(len(s), "upstreams")
EOF

rm -f $RUN/guard-pins.json  # 每次从全新的定义哈希开始（首次信任），结果可复现
UPSTREAMS_FILE=$RUN/upstreams.json GUARD_PIN_FILE=$RUN/guard-pins.json AUDIT_FILE=$RUN/audit.jsonl nohup java -jar gateway/target/mcp-tool-router-gateway-0.1.0.jar \
  --router.search-rate.capacity=100000 --router.search-rate.refill-per-second=100000 > $RUN/gateway.log 2>&1 &
echo $! > $RUN/gateway.pid
until curl -sf 127.0.0.1:8080/healthz >/dev/null; do sleep 2; done
echo "gateway up"
EXPECT=$($PY -c "import sys;sys.path.insert(0,'experiments/retrieval');from common import load_tools;print(len(load_tools('$D/tools.json'))+1)")
for i in $(seq 1 120); do
  N=$(curl -s 127.0.0.1:8090/v1/stats | $PY -c "import sys,json;print(json.load(sys.stdin).get('tools',0))")
  [ "$N" -ge "$EXPECT" ] && break; sleep 3
done
echo "indexed $N / $EXPECT tools"
curl -s -X POST 127.0.0.1:8090/v1/search -H 'content-type: application/json' -d '{"query":"warm up","top_k":5}' >/dev/null

$PY testbed/e2e_eval.py http://127.0.0.1:8080/mcp $D/all_annotations.json $D/tools.json $R/e2e_report.md
curl -s 127.0.0.1:8090/v1/stats > $RUN/router_stats.json

kill $(cat $RUN/router.pid); rm -f $RUN/router.pid; sleep 3
$PY testbed/e2e_eval.py http://127.0.0.1:8080/mcp $D/all_annotations.json $D/tools.json $R/e2e_report.md --degraded
curl -s 127.0.0.1:8080/stats > $RUN/gateway_stats.json
echo E2E_DONE
