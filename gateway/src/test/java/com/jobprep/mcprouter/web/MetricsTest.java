package com.jobprep.mcprouter.web;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.Map;

import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import org.junit.jupiter.api.Test;

class MetricsTest {

    @Test
    void requestsAndEventsAreTaggedForPrometheus() {
        SimpleMeterRegistry reg = new SimpleMeterRegistry();
        Metrics m = new Metrics(reg);
        m.request("search", "ok", "key:aaaa", 120);
        m.request("search", "ok", "key:aaaa", 80);
        m.request("search", "degraded", "key:bbbb", 30);
        m.inc("call.truncated");
        m.upstreamCall("github", "error", 5_000_000);
        m.searchResultChars(1500);

        assertThat(reg.get("router.request").tags("op", "search", "status", "ok").timer().count()).isEqualTo(2);
        assertThat(reg.get("router.caller.requests").tags("caller", "key:bbbb").counter().count()).isEqualTo(1);
        assertThat(reg.get("router.events").tags("op", "call", "event", "truncated").counter().count()).isEqualTo(1);
        assertThat(reg.get("router.upstream.call").tags("server", "github", "outcome", "error").timer().count()).isEqualTo(1);
        assertThat(reg.get("router.search.result.chars").summary().totalAmount()).isEqualTo(1500);
        // /stats 的内存快照照旧
        assertThat(m.snapshot()).containsEntry("call.truncated", 1L);
        @SuppressWarnings("unchecked")
        Map<String, Long> lat = (Map<String, Long>) m.snapshot().get("search.latency_ms");
        assertThat(lat).containsEntry("count", 3L);
    }

    @Test
    void gaugeReadsValueOnScrape() {
        SimpleMeterRegistry reg = new SimpleMeterRegistry();
        Metrics m = new Metrics(reg);
        int[] v = {1};
        m.gauge("router.upstream.up", "x", v, a -> a[0], "server", "s1");
        v[0] = 0;
        assertThat(reg.get("router.upstream.up").tags("server", "s1").gauge().value()).isEqualTo(0.0);
    }
}
