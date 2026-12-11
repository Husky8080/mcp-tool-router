package com.jobprep.mcprouter.web;

import java.util.Map;

import com.jobprep.mcprouter.policy.ToolGuard;
import com.jobprep.mcprouter.upstream.UpstreamManager;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * 工具准入的运维接口：查看每个工具的准入状态和命中的规则；审批被隔离或定义变更待审批的工具。
 * 配置了 API Key 时与 /mcp 共用鉴权（见 ApiKeyFilter）。
 */
@RestController
public class GuardController {

    private final ToolGuard guard;

    private final UpstreamManager upstreams;

    public GuardController(ToolGuard guard, UpstreamManager upstreams) {
        this.guard = guard;
        this.upstreams = upstreams;
    }

    @GetMapping("/admin/guard")
    public Map<String, Object> report() {
        return guard.report();
    }

    @PostMapping("/admin/guard/approve")
    public ResponseEntity<Map<String, Object>> approve(@RequestParam String server, @RequestParam String tool) {
        boolean ok = upstreams.approve(server, tool);
        return ok ? ResponseEntity.ok(Map.of("approved", server + "/" + tool))
                : ResponseEntity.status(404).body(Map.of("error", "unknown tool " + server + "/" + tool));
    }
}
