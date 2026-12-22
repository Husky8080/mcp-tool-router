package com.jobprep.mcprouter.ops;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.Executors;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.datatype.jsr310.JavaTimeModule;
import com.jobprep.mcprouter.ops.Approvals.State;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ApprovalsTest {

    private static final Map<String, Object> ARGS = Map.of("userId", 3, "maxGpu", 2);

    @TempDir
    Path dir;

    private Approvals approvals;

    @BeforeEach
    void setUp() {
        approvals = open();
    }

    private Approvals open() {
        return new Approvals(new OpsProperties(false, "unused", true, dir.resolve("a.jsonl").toString(), List.of("admin"), 0, List.of("knowledge"), "unused"),
                new ObjectMapper().registerModule(new JavaTimeModule()));
    }

    private String request() {
        return approvals.request("agent", "platform", "set_quota", ARGS, "E3 显示额度为 0").id();
    }

    private String begin(String id) {
        return approvals.begin(id, "agent", "platform", "set_quota", ARGS).orElse("可以执行");
    }

    private State state(String id) {
        return approvals.recent().stream().filter(a -> a.id().equals(id)).findFirst().orElseThrow().state();
    }

    @Test
    void runsOnlyAfterApprovalAndOnlyOnce() {
        String id = request();
        assertThat(begin(id)).contains("还没有人处理");
        assertThat(approvals.decide(id, true, "key:admin")).isEmpty();
        assertThat(begin(id)).isEqualTo("可以执行");
        assertThat(begin(id)).contains("正在执行");
        approvals.finish(id, State.DONE, "额度已改为 2");
        assertThat(begin(id)).contains("已经执行过了", "额度已改为 2");
    }

    @Test
    void approvalIsBoundToCallerToolAndArguments() {
        String id = request();
        approvals.decide(id, true, "key:admin");
        assertThat(approvals.begin(id, "agent", "platform", "set_quota", Map.of("userId", 3, "maxGpu", 99))).get().asString().contains("不一致");
        assertThat(approvals.begin(id, "agent", "platform", "cancel_task", ARGS)).get().asString().contains("不一致");
        assertThat(approvals.begin(id, "other", "platform", "set_quota", ARGS)).get().asString().contains("没有编号");
        assertThat(begin(id)).as("前面的失败尝试没有用掉这次批准").isEqualTo("可以执行");
    }

    @Test
    void rejectedOrDecidedRequestsCannotBeChanged() {
        String id = request();
        approvals.decide(id, false, "key:admin");
        assertThat(begin(id)).contains("被拒绝");
        assertThat(approvals.decide(id, true, "key:admin")).get().asString().contains("已经处理过");
    }

    @Test
    void sameRequestIsNotDuplicated() {
        assertThat(request()).isEqualTo(request());
        assertThat(approvals.recent()).hasSize(1);
    }

    @Test
    void restartKeepsApprovalsAndMarksInterruptedOnesUnknown() {
        String waiting = request();
        approvals.decide(waiting, true, "key:admin");
        String interrupted = approvals.request("agent", "platform", "requeue", Map.of("id", 1), "E1").id();
        approvals.decide(interrupted, true, "key:admin");
        approvals.begin(interrupted, "agent", "platform", "requeue", Map.of("id", 1));

        approvals = open();
        assertThat(state(interrupted)).isEqualTo(State.UNKNOWN);
        assertThat(approvals.begin(interrupted, "agent", "platform", "requeue", Map.of("id", 1))).get().asString().contains("结果未知");
        assertThat(begin(waiting)).isEqualTo("可以执行");
    }

    @Test
    void halfWrittenLastLineIsIgnored() throws Exception {
        String id = request();
        Files.writeString(dir.resolve("a.jsonl"), Files.readString(dir.resolve("a.jsonl")) + "{\"id\":\"A2\",\"sta");
        approvals = open();
        assertThat(state(id)).isEqualTo(State.PENDING);
        approvals.decide(id, true, "key:admin");
        approvals = open();
        assertThat(state(id)).as("半行后面的新记录没有丢").isEqualTo(State.APPROVED);
    }

    @Test
    void concurrentCallsRunItOnce() throws Exception {
        String id = request();
        approvals.decide(id, true, "key:admin");
        try (var pool = Executors.newFixedThreadPool(8)) {
            Callable<Boolean> call = () -> approvals.begin(id, "agent", "platform", "set_quota", ARGS).isEmpty();
            long winners = 0;
            for (var f : pool.invokeAll(java.util.Collections.nCopies(50, call))) {
                winners += f.get() ? 1 : 0;
            }
            assertThat(winners).isEqualTo(1);
        }
    }

    @Test
    void cannotEnableWithoutAnApprover() {
        assertThatThrownBy(() -> new OpsProperties(false, "x", true, "y", List.of(" "), 0, List.of(), "z")).hasMessageContaining("admin-keys");
    }
}
