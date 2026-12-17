package com.jobprep.mcprouter.mcp;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;
import java.util.Map;

import com.jobprep.mcprouter.retrieval.RetrievalClient.SearchHit;
import com.jobprep.mcprouter.upstream.UpstreamException;
import com.jobprep.mcprouter.upstream.UpstreamException.Kind;
import org.junit.jupiter.api.Test;

/** 上游故障时给 Agent 的说明。 */
class FailureTextTest {

    private static String text(Kind kind, boolean risky, List<SearchHit> alt) {
        return text(kind, risky, alt, 1);
    }

    private static String text(Kind kind, boolean risky, List<SearchHit> alt, int fails) {
        return ToolHandlers.failureText(new UpstreamException(kind, 10, "x"), "mail", "send_mail", risky, alt, Object::toString, fails);
    }

    @Test
    void writeThatMayHaveExecutedMustNotBeRetriedBlindly() {
        assertThat(text(Kind.TIMEOUT, true, List.of())).contains("可能已经执行", "不要直接重试").doesNotContain("可以再试一次");
        assertThat(text(Kind.EXITED, true, List.of())).contains("可能已经执行");
        assertThat(text(Kind.TIMEOUT, false, List.of())).contains("可以再试一次").doesNotContain("可能已经执行");
    }

    @Test
    void requestsNeverSentSaySo() {
        assertThat(text(Kind.CIRCUIT_OPEN, true, List.of())).contains("没有执行", "先不要再调用").doesNotContain("可能已经执行");
        assertThat(text(Kind.DOWN, true, List.of())).contains("没有执行").doesNotContain("可能已经执行");
    }

    @Test
    void offersAlternativesAndAsksForHonestReport() {
        String s = text(Kind.DOWN, false, List.of(new SearchHit("other", "post_mail", "send a mail", Map.of(), 1)));
        assertThat(s).contains("server=other tool=post_mail").contains("不要编造结果");
        assertThat(text(Kind.DOWN, false, List.of())).doesNotContain("可能相近的工具").contains("不要编造结果");
    }

    @Test
    void emptyOrPartialIndexAfterRestartCountsAsIncomplete() {
        assertThat(ToolHandlers.indexIncomplete(0, 526)).isTrue();
        assertThat(ToolHandlers.indexIncomplete(300, 526)).isTrue();
        assertThat(ToolHandlers.indexIncomplete(520, 526)).isFalse();   // 某个上游正在更新工具列表
        assertThat(ToolHandlers.indexIncomplete(-1, 526)).isFalse();    // 旧版检索服务不返回这个字段
        assertThat(ToolHandlers.indexIncomplete(0, 0)).isFalse();
    }

    @Test
    void repeatedCallsGetAShortOrderToStopWithoutCountdown() {
        SearchHit alt = new SearchHit("other", "post_mail", "send a mail", Map.of(), 1);
        for (Kind k : List.of(Kind.CIRCUIT_OPEN, Kind.DOWN)) {
            assertThat(text(k, false, List.of(alt), 1)).doesNotContain("10 秒").contains("post_mail");
            assertThat(text(k, false, List.of(alt), 2)).contains("连续失败 2 次", "不要再调用这个服务器", "现在就回复用户").doesNotContain("post_mail", "秒");
        }
        assertThat(text(Kind.TIMEOUT, false, List.of(), 2)).contains("已经失败两次，不要再试");
        assertThat(text(Kind.TIMEOUT, false, List.of(), 3)).contains("现在就回复用户");
        assertThat(text(Kind.TIMEOUT, true, List.of(), 3)).contains("可能已经执行了");
    }
}
