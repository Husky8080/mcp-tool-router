#!/usr/bin/env bash
# 只起网关 + 模拟上游，不起检索服务（不占 GPU）：工具层故障演练用。用法：bash scripts/serve_gateway_only.sh start | stop
set -e
export LANG=C.UTF-8 LC_ALL=C.UTF-8
cd "$(dirname "$0")/.."
ROOT=$PWD; RUN=$ROOT/run/chaos; mkdir -p $RUN
if [ "$1" = stop ]; then [ -f $RUN/gateway.pid ] && kill $(cat $RUN/gateway.pid) && rm -f $RUN/gateway.pid && echo stopped; exit 0; fi
if curl -s -o /dev/null 127.0.0.1:8080/healthz; then echo "port 8080 busy"; exit 1; fi
rm -f $RUN/guard-pins.json
UPSTREAMS_FILE=$ROOT/run/upstreams.json GUARD_PIN_FILE=$RUN/guard-pins.json AUDIT_FILE=$RUN/audit.jsonl nohup java -jar ${JAR:-gateway/target/mcp-tool-router-gateway-0.1.0.jar} \
  --router.search.related-on-call=0 > $RUN/gateway.log 2>&1 < /dev/null &
echo $! > $RUN/gateway.pid
until curl -sf 127.0.0.1:8080/healthz >/dev/null; do sleep 1; done
for i in $(seq 1 60); do
  UP=$(curl -s 127.0.0.1:8080/stats | /root/autodl-tmp/venv/bin/python -c "import sys,json;d=json.load(sys.stdin)['upstreams'];print(d['up'],d['upstreams'])")
  set -- $UP
  [ "$1" = "$2" ] && break; sleep 2
done
echo "gateway up: upstreams $UP"
