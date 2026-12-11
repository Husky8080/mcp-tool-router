package com.jobprep.mcprouter.web;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

import org.springframework.stereotype.Component;

/** 轻量指标：按名字计数，并为每类操作保留最近 2000 次耗时算 p50/p95。 */
@Component
public class Metrics {

    private final ConcurrentHashMap<String, AtomicLong> counters = new ConcurrentHashMap<>();

    private final ConcurrentHashMap<String, Ring> latencies = new ConcurrentHashMap<>();

    public void inc(String name) {
        counters.computeIfAbsent(name, k -> new AtomicLong()).incrementAndGet();
    }

    public void observe(String name, long millis) {
        latencies.computeIfAbsent(name, k -> new Ring(2000)).add(millis);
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
