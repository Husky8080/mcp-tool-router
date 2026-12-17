package com.jobprep.mcprouter.upstream;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.catchThrowable;
import static org.mockito.Mockito.mock;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.jobprep.mcprouter.config.RouterProperties;
import com.jobprep.mcprouter.policy.ToolGuard;
import com.jobprep.mcprouter.retrieval.RetrievalClient;
import com.jobprep.mcprouter.web.Metrics;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** 用真实子进程演练上游故障：一直不返回、调用中途进程退出、Agent 传错参数。 */
class UpstreamFaultTest {

    private static final int TIMEOUT_MS = 800;

    @TempDir
    Path dir;

    private UpstreamManager m;

    @BeforeEach
    void start() throws Exception {
        ObjectMapper om = new ObjectMapper();
        Path file = dir.resolve("upstreams.json");
        Files.writeString(file, om.writeValueAsString(List.of(Map.of("name", "fake",
                "command", Path.of(System.getProperty("java.home"), "bin", "java").toString(),
                "args", List.of("-cp", System.getProperty("java.class.path"), FakeStdioServer.class.getName()),
                "callTimeoutMs", TIMEOUT_MS))));
        RetrievalClient retrieval = mock(RetrievalClient.class);
        RouterProperties props = new RouterProperties("http://127.0.0.1:1", 100, file.toString(), List.of(), null, null, 6000,
                true, dir.resolve("audit.jsonl").toString(), 1,
                new RouterProperties.Guard("off", dir.resolve("pins.json").toString(), 3, true, false), null, List.of(),
                new RouterProperties.Call(10_000));
        m = new UpstreamManager(props, retrieval, om, new ToolGuard(props, om, retrieval), new Metrics(new SimpleMeterRegistry()));
        m.start();
        assertThat(m.healthy("fake")).isTrue();
    }

    @AfterEach
    void stop() {
        m.destroy();
    }

    private UpstreamException fail(String tool) {
        Throwable t = catchThrowable(() -> m.call("fake", tool, Map.of()));
        assertThat(t).isInstanceOf(UpstreamException.class);
        return (UpstreamException) t;
    }

    private static long millis(Runnable r) {
        long t = System.nanoTime();
        r.run();
        return (System.nanoTime() - t) / 1_000_000;
    }

    @Test
    void hangingCallIsCutAtPerServerTimeoutAndTripsBreakerOnSecondOne() {
        long ms = millis(() -> assertThat(fail("hang").kind()).isEqualTo(UpstreamException.Kind.TIMEOUT));
        assertThat(ms).isBetween((long) TIMEOUT_MS - 50, TIMEOUT_MS + 2_000L);
        assertThat(fail("hang").kind()).isEqualTo(UpstreamException.Kind.TIMEOUT);
        UpstreamException open = fail("ok");
        assertThat(open.kind()).isEqualTo(UpstreamException.Kind.CIRCUIT_OPEN);
        assertThat(open.seconds()).isBetween(1L, 30L);
        assertThat(open.mayHaveExecuted()).isFalse();
        assertThat(m.healthy("fake")).isFalse();
    }

    @Test
    void processExitFailsTheWaitingCallBeforeTimeoutThenReconnects() throws Exception {
        // 连接刚建立 10 秒内退出不立刻重连（防崩溃循环），由健康检查重连；这里直接触发健康检查
        long ms = millis(() -> assertThat(fail("crash").kind()).isEqualTo(UpstreamException.Kind.EXITED));
        assertThat(ms).isLessThan(TIMEOUT_MS);
        assertThat(fail("ok").kind()).isEqualTo(UpstreamException.Kind.DOWN);
        m.healthCheck();
        for (int i = 0; i < 100 && !m.healthy("fake"); i++) {
            Thread.sleep(100);
        }
        assertThat(m.call("fake", "ok", Map.of()).isError()).isFalse();
    }

    @Test
    void wrongArgumentsFromOneAgentDoNotTripTheBreakerForEveryone() {
        for (int i = 0; i < 6; i++) {
            Throwable t = catchThrowable(() -> m.call("fake", "bad_params", Map.of()));
            assertThat(t).hasMessageContaining("missing argument city");
        }
        assertThat(m.call("fake", "ok", Map.of()).isError()).isFalse();
    }

    @Test
    void retryRightAfterACrashWaitsForTheReconnectInsteadOfFailing() {
        m.crashLoopMs = 0;                      // 当作已经稳定运行了一段时间
        assertThat(fail("crash").kind()).isEqualTo(UpstreamException.Kind.EXITED);
        assertThat(m.call("fake", "ok", Map.of()).isError()).isFalse();
    }
}
