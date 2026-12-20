package com.jobprep.mcprouter.ops;

import java.util.List;
import java.util.Map;
import java.util.Optional;

import com.jobprep.mcprouter.web.ApiKeyFilter;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestAttribute;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/** 给人用的接口：审批写操作、查看每次排查取了哪些证据。页面是 /ops.html，鉴权见 {@link ApiKeyFilter}。 */
@RestController
public class OpsController {

    private final Approvals approvals;

    private final Investigations investigations;

    public OpsController(Approvals approvals, Investigations investigations) {
        this.approvals = approvals;
        this.investigations = investigations;
    }

    @GetMapping("/admin/approvals")
    public List<Approvals.Approval> approvals() {
        return approvals.recent();
    }

    @PostMapping("/admin/approvals/{id}")
    public ResponseEntity<Map<String, String>> decide(@PathVariable String id, @RequestParam boolean approve,
            @RequestAttribute(ApiKeyFilter.PRINCIPAL_ATTR) String by) {
        Optional<String> problem = approvals.decide(id, approve, by);
        return problem.map(p -> ResponseEntity.status(409).body(Map.of("error", p)))
                .orElseGet(() -> ResponseEntity.ok(Map.of("id", id)));
    }

    @GetMapping("/admin/investigations")
    public List<Investigations.Investigation> investigations() {
        return investigations.recent().stream().limit(50).toList();
    }
}
