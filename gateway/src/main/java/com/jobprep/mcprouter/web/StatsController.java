package com.jobprep.mcprouter.web;

import java.util.LinkedHashMap;
import java.util.Map;

import com.jobprep.mcprouter.audit.AuditLogger;
import com.jobprep.mcprouter.upstream.UpstreamManager;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

/** 运维查看：上游连接与熔断状态、调用计数与延迟分位、审计队列。只在内网或 SSH 隧道里访问。 */
@RestController
public class StatsController {

    private final UpstreamManager upstreams;

    private final Metrics metrics;

    private final AuditLogger audit;

    public StatsController(UpstreamManager upstreams, Metrics metrics, AuditLogger audit) {
        this.upstreams = upstreams;
        this.metrics = metrics;
        this.audit = audit;
    }

    @GetMapping("/healthz")
    public Map<String, Object> health() {
        return Map.of("status", "ok", "tools", upstreams.catalogSize());
    }

    @GetMapping("/stats")
    public Map<String, Object> stats() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("metrics", metrics.snapshot());
        m.put("audit", audit.stats());
        m.put("upstreams", upstreams.stats());
        return m;
    }
}
