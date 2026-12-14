package com.jobprep.mcprouter.web;

import java.time.Duration;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.ToDoubleFunction;

import io.micrometer.core.instrument.DistributionSummary;
import io.micrometer.core.instrument.Gauge;
import io.micrometer.core.instrument.MeterRegistry;
import io.micrometer.core.instrument.Timer;
import org.springframework.stereotype.Component;

/**
 * 网关指标。全部注册到 Micrometer，由 /actuator/prometheus 暴露给 Prometheus；同时在内存里保留一份计数和最近 2000 次耗时，
 * 供 /stats 直接查看。
 *
 * <ul>
 * <li>router_request_seconds{op, status}：search_tools / call_tool 的耗时直方图（可在 Prometheus 里算 P50/P95/P99）和次数；</li>
 * <li>router_events_total{op, event}：限流、降级、截断、准入拦截、权限拒绝等事件；</li>
 * <li>router_caller_requests_total{caller, op, status}：按调用方计量（调用方是 API Key 哈希前缀，数量有限）；</li>
 * <li>router_upstream_call_seconds{server, outcome}：每个上游的调用耗时和结果，算失败率；</li>
 * <li>router_search_result_chars：每次检索返回给 Agent 的字符数，和 router_catalog_chars（全部工具定义的字符数）对比得到省下的上下文。</li>
 * </ul>
 */
@Component
public class Metrics {

    private final MeterRegistry registry;

    private final ConcurrentHashMap<String, AtomicLong> counters = new ConcurrentHashMap<>();

    private final ConcurrentHashMap<String, Ring> latencies = new ConcurrentHashMap<>();

    private final DistributionSummary resultChars;

    public Metrics(MeterRegistry registry) {
        this.registry = registry;
        this.resultChars = DistributionSummary.builder("router.search.result.chars")
                .description("search_tools 返回给 Agent 的字符数").baseUnit("chars").register(registry);
    }

    /** 事件计数。name 形如 "call.truncated"：点前是操作，点后是事件。 */
    public void inc(String name) {
        counters.computeIfAbsent(name, k -> new AtomicLong()).incrementAndGet();
        int i = name.indexOf('.');
        registry.counter("router.events", "op", i < 0 ? name : name.substring(0, i),
                "event", i < 0 ? "none" : name.substring(i + 1)).increment();
    }

    /** 一次请求结束：记耗时直方图（带状态），并按调用方计数。 */
    public void request(String op, String status, String caller, long millis) {
        latencies.computeIfAbsent(op, k -> new Ring(2000)).add(millis);
        Timer.builder("router.request").description("MCP 工具请求耗时").tags("op", op, "status", status)
                .publishPercentileHistogram().minimumExpectedValue(Duration.ofMillis(1))
                .maximumExpectedValue(Duration.ofSeconds(60)).register(registry)
                .record(millis, TimeUnit.MILLISECONDS);
        registry.counter("router.caller.requests", "caller", caller, "op", op, "status", status).increment();
    }

    public void upstreamCall(String server, String outcome, long nanos) {
        Timer.builder("router.upstream.call").description("转发到上游 MCP 服务器的调用").tags("server", server, "outcome", outcome)
                .publishPercentileHistogram().minimumExpectedValue(Duration.ofMillis(1))
                .maximumExpectedValue(Duration.ofSeconds(120)).register(registry)
                .record(nanos, TimeUnit.NANOSECONDS);
    }

    public void searchResultChars(int chars) {
        resultChars.record(chars);
    }

    /** 注册一个按需取值的仪表（每次抓取时调用 fn）。 */
    public <T> void gauge(String name, String description, T obj, ToDoubleFunction<T> fn, String... tags) {
        Gauge.builder(name, obj, fn).description(description).tags(tags).strongReference(true).register(registry);
    }

    public Map<String, Object> snapshot() {
        Map<String, Object> m = new LinkedHashMap<>();
        counters.forEach((k, v) -> m.put(k, v.get()));
        latencies.forEach((k, r) -> m.put(k + ".latency_ms", r.percentiles()));
        return m;
    }

    private static final class Ring {

        private final long[] buf;

        private int n;

        private int idx;

        Ring(int size) {
            buf = new long[size];
        }

        synchronized void add(long v) {
            buf[idx] = v;
            idx = (idx + 1) % buf.length;
            n = Math.min(n + 1, buf.length);
        }

        synchronized Map<String, Long> percentiles() {
            long[] a = Arrays.copyOf(buf, n);
            Arrays.sort(a);
            if (a.length == 0) {
                return Map.of();
            }
            return Map.of("count", (long) a.length, "p50", a[a.length / 2], "p95", a[(int) Math.min(a.length - 1, Math.floor(a.length * 0.95))]);
        }
    }
}
