package com.jobprep.mcprouter.ops;

import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import org.springframework.stereotype.Component;

/**
 * 写操作审批：Agent 申请 → 人在网页上批准 → Agent 凭编号执行一次。
 *
 * <pre>
 * PENDING ─批准→ APPROVED ─开始执行→ EXECUTING ─→ DONE / FAILED
 *    └──拒绝→ REJECTED                     └─超时、上游退出、网关重启→ UNKNOWN（可能已经执行，不能再试）
 * </pre>
 *
 * 每次状态变化都先写入文件再生效，网关重启后从文件恢复。只支持单个网关实例。
 */
@Component
public class Approvals {

    static final Duration TTL = Duration.ofMinutes(30);

    public enum State {
        PENDING, APPROVED, REJECTED, EXECUTING, DONE, FAILED, UNKNOWN
    }

    public record Approval(String id, Instant createdAt, String requester, String server, String tool, String args,
            String reason, State state, String decidedBy, Instant decidedAt, String result) {

        Approval with(State s, String by, Instant at, String r) {
            return new Approval(id, createdAt, requester, server, tool, args, reason, s, by, at, r);
        }

        boolean expired(Instant now) {
            return Duration.between(createdAt, now).compareTo(TTL) > 0;
        }
    }

    private final Map<String, Approval> all = new LinkedHashMap<>();

    private final OpsProperties props;

    private final JsonLines file;

    private final ObjectMapper sorted;

    public Approvals(OpsProperties props, ObjectMapper om) {
        this.props = props;
        this.file = new JsonLines(props.approvalFile(), om);
        this.sorted = om.copy().configure(SerializationFeature.ORDER_MAP_ENTRIES_BY_KEYS, true);
        if (props.approval()) {
            file.read(Approval.class).forEach(a -> all.put(a.id(), a));
            // 重启前正在执行的，不知道执行到哪一步了
            List.copyOf(all.values()).stream().filter(a -> a.state() == State.EXECUTING)
                    .forEach(a -> save(a.with(State.UNKNOWN, a.decidedBy(), a.decidedAt(), "执行过程中网关重启，结果未知")));
        }
    }

    public boolean enabled() {
        return props.approval();
    }

    /** 提出申请。同一个调用方对同样的操作重复申请，返回原来那条，不让审批人看到一堆重复的。 */
    public synchronized Approval request(String requester, String server, String tool, Map<String, Object> args, String reason) {
        String json = canonical(args);
        Instant now = Instant.now();
        for (Approval a : all.values()) {
            if (a.state() == State.PENDING && !a.expired(now) && a.requester().equals(requester) && a.server().equals(server)
                    && a.tool().equals(tool) && a.args().equals(json)) {
                return a;
            }
        }
        return save(new Approval("A" + (all.size() + 1), now, requester, server, tool, json, reason, State.PENDING, null, null, null));
    }

    /** 批准或拒绝。返回失败原因，成功时为空。 */
    public synchronized Optional<String> decide(String id, boolean approve, String by) {
        Approval a = all.get(id);
        if (a == null) {
            return Optional.of("没有这条申请");
        }
        if (a.state() != State.PENDING) {
            return Optional.of("这条申请已经处理过了");
        }
        if (a.expired(Instant.now())) {
            return Optional.of("申请超过 30 分钟已失效，情况可能变了，需要重新申请");
        }
        save(a.with(approve ? State.APPROVED : State.REJECTED, by, Instant.now(), null));
        return Optional.empty();
    }

    /** 开始执行。批准的是“谁、用哪个工具、什么参数”，任何一项对不上都不行；成功后状态变为执行中，不能再用第二次。 */
    public synchronized Optional<String> begin(String id, String requester, String server, String tool, Map<String, Object> args) {
        Approval a = all.get(id);
        if (a == null || !a.requester().equals(requester)) {
            return Optional.of("没有编号为 " + id + " 的审批。不带 approval_id 调用一次，就会提交申请。");
        }
        if (!a.server().equals(server) || !a.tool().equals(tool) || !a.args().equals(canonical(args))) {
            return Optional.of("审批 " + id + " 批准的是 " + a.server() + "/" + a.tool() + " " + a.args() + "，和这次调用不一致，没有执行。");
        }
        if (a.state() == State.APPROVED && a.expired(Instant.now())) {
            return Optional.of("审批 " + id + " 已超过 30 分钟失效，需要重新申请，没有执行。");
        }
        return switch (a.state()) {
            case APPROVED -> {
                save(a.with(State.EXECUTING, a.decidedBy(), a.decidedAt(), null));
                yield Optional.empty();
            }
            case PENDING -> Optional.of("审批 " + id + " 还没有人处理，没有执行。把建议写进结论就可以结束，不用等。");
            case REJECTED -> Optional.of("审批 " + id + " 被拒绝了，没有执行。不要换个方式绕过。");
            case EXECUTING -> Optional.of("审批 " + id + " 正在执行，不要重复调用。");
            case DONE, FAILED -> Optional.of("审批 " + id + " 已经执行过了，结果：" + a.result());
            case UNKNOWN -> Optional.of("审批 " + id + " 上次执行的结果未知，可能已经生效。先用只读工具查看现在的状态。");
        };
    }

    public synchronized void finish(String id, State state, String result) {
        Approval a = all.get(id);
        save(a.with(state, a.decidedBy(), a.decidedAt(), result == null || result.length() <= 500 ? result : result.substring(0, 500)));
    }

    public synchronized List<Approval> recent() {
        List<Approval> out = new ArrayList<>(all.values());
        java.util.Collections.reverse(out);
        return out.subList(0, Math.min(100, out.size()));
    }

    /** 先落盘，再改内存：写文件失败时状态不变，也就不会执行。 */
    private Approval save(Approval a) {
        file.append(a, true);
        all.put(a.id(), a);
        return a;
    }

    private String canonical(Map<String, Object> args) {
        try {
            return sorted.writeValueAsString(args);
        }
        catch (JsonProcessingException e) {
            throw new IllegalArgumentException(e);
        }
    }
}
