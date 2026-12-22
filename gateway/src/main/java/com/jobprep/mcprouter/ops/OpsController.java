package com.jobprep.mcprouter.ops;

import java.util.List;
import java.util.Map;
import java.util.Optional;

import com.jobprep.mcprouter.web.ApiKeyFilter;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestAttribute;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

/** 给人用的接口：审批写操作、查看每次排查取了哪些证据。页面是 /ops.html，鉴权见 {@link ApiKeyFilter}。 */
@RestController
public class OpsController {

    private final Approvals approvals;

    private final Investigations investigations;

    private final LiveFeed feed;

    public OpsController(Approvals approvals, Investigations investigations, LiveFeed feed) {
        this.approvals = approvals;
        this.investigations = investigations;
        this.feed = feed;
    }

    /** 排查进展的实时推送（SSE）。断线重连时带上 Last-Event-ID，补发之后的事件。 */
    @GetMapping(value = "/admin/investigations/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public SseEmitter stream(@RequestHeader(value = "Last-Event-ID", required = false) Long lastId) {
        return feed.subscribe(lastId);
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

    /** 确认结论没错，写进经验库，以后遇到相似的现象，Agent 能查到它当线索。 */
    @PostMapping("/admin/investigations/confirm")
    public ResponseEntity<Map<String, String>> confirm(@RequestParam String session, @RequestParam(required = false) String replaces,
            @RequestAttribute(ApiKeyFilter.PRINCIPAL_ATTR) String by) {
        Optional<String> problem = investigations.confirm(session, by, replaces);
        return problem.map(p -> ResponseEntity.status(409).body(Map.of("error", p)))
                .orElseGet(() -> ResponseEntity.ok(Map.of("session", session)));
    }

    /** 经验库的全部记录和状态（有效 / 已撤回 / 已被替换），最新的在前。 */
    @GetMapping("/admin/cases")
    public List<Investigations.CaseEntry> cases() {
        return investigations.cases().stream().limit(200).toList();
    }

    /** 发现经验库里的一条是错的，撤回它，Agent 以后就查不到了。 */
    @PostMapping("/admin/cases/{id}/retract")
    public ResponseEntity<Map<String, String>> retract(@PathVariable String id, @RequestParam String why,
            @RequestAttribute(ApiKeyFilter.PRINCIPAL_ATTR) String by) {
        Optional<String> problem = investigations.retract(id, by, why);
        return problem.map(p -> ResponseEntity.status(409).body(Map.of("error", p)))
                .orElseGet(() -> ResponseEntity.ok(Map.of("id", id)));
    }

    @GetMapping("/admin/investigations")
    public List<Investigations.Investigation> investigations() {
        return investigations.recent().stream().limit(50).toList();
    }
}
