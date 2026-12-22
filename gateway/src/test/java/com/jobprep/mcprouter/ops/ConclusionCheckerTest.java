package com.jobprep.mcprouter.ops;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.datatype.jsr310.JavaTimeModule;
import com.jobprep.mcprouter.ops.Evidence.Status;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ConclusionCheckerTest {

    @TempDir
    Path dir;

    private Investigations all;

    private Investigations.Investigation inv;

    @BeforeEach
    void setUp() {
        OpsProperties props = new OpsProperties(true, dir.resolve("e.jsonl").toString(), false, "unused", List.of(), 0, List.of("knowledge"),
                dir.resolve("cases.jsonl").toString());
        all = new Investigations(props, new ObjectMapper().registerModule(new JavaTimeModule()));
        inv = all.of("s1", "key:a");
        record(inv, "infra", "queues", Status.COMPLETE, null, "name | ready | consumers\ntask.analysis | 120 | 0\ntask.notify | 0 | 2\ntask.dead | 3 | 0");
    }

    private void record(Investigations.Investigation to, String server, String tool, Status status, String note, String text) {
        all.record(to, server, tool, "{}", status, note, status == Status.FAILED ? text : Evidence.number(text, 0), null);
    }

    private static Map<String, Object> conclusion(String verdict, String cite, Map<String, Object> location) {
        Map<String, Object> m = new java.util.HashMap<>(Map.of("verdict", verdict, "root_cause", "没有消费者", "fix", "重启", "verify", "积压下降",
                "symptom", Map.of("statement", "消息没人处理", "cite", "E1:2"),
                "claims", List.of(Map.of("statement", "没有消费者", "cite", cite))));
        if (location != null) {
            m.put("location", location);
        }
        return m;
    }

    private ConclusionChecker.Result check(String verdict, String cite, Map<String, Object> location) {
        return ConclusionChecker.check(inv, conclusion(verdict, cite, location));
    }

    private static final Map<String, Object> HERE = Map.of("cite", "E1:2");

    @Test
    @SuppressWarnings("unchecked")
    void originalTextAndSourceAreFilledInFromTheEvidence() {
        ConclusionChecker.Result r = check("confirmed", "E1:2，E1:4", HERE);
        assertThat(r.problems()).isEmpty();
        Map<String, Object> claim = ((List<Map<String, Object>>) r.report().get("claims")).get(0);
        assertThat(claim.get("quote")).isEqualTo("task.analysis | 120 | 0\ntask.dead | 3 | 0");
        assertThat(claim.get("from").toString()).startsWith("infra/queues {} @ ");
        assertThat(((Map<String, Object>) r.report().get("location")).get("quote")).isEqualTo("task.analysis | 120 | 0");
    }

    @Test
    void rangesAndUsualWaysOfWritingAreAccepted() {
        for (String cite : List.of("E1:2-3", "e1：2–3", "[证据 E1:2]", "E1: 2 - 3")) {
            assertThat(check("confirmed", cite, HERE).problems()).as(cite).isEmpty();
        }
    }

    @Test
    void inventedEvidenceOrLineIsRejected() {
        assertThat(check("confirmed", "E9:1", HERE).problems()).anyMatch(p -> p.contains("没有证据 E9"));
        assertThat(check("confirmed", "E1:40", HERE).problems()).anyMatch(p -> p.contains("没有第 40 行"));
        assertThat(check("confirmed", "E1:99999999999999", HERE).problems()).anyMatch(p -> p.contains("没有第"));
        assertThat(check("confirmed", "队列状态", HERE).problems()).anyMatch(p -> p.contains("cite 要写"));
        assertThat(check("uncertain", "E1:40", null).problems()).isNotEmpty();
    }

    @Test
    void longEvidenceNeedsALineButShortOneDoesNot() {
        assertThat(check("confirmed", "E1", HERE).problems()).anyMatch(p -> p.contains("写到第几行"));
        record(inv, "logs", "read", Status.COMPLETE, null, "没有匹配的日志");
        assertThat(check("confirmed", "E2", HERE).problems()).isEmpty();
    }

    @Test
    void theReportedSymptomMustBeShownInTheData() {
        Map<String, Object> m = conclusion("confirmed", "E1:2", HERE);
        m.remove("symptom");
        assertThat(ConclusionChecker.check(inv, m).problems()).anyMatch(p -> p.contains("symptom"));
        m.put("symptom", Map.of("statement", "消息没人处理", "cite", "E1:77"));
        assertThat(ConclusionChecker.check(inv, m).problems()).anyMatch(p -> p.contains("没有第 77 行"));
    }

    @Test
    void confirmedNeedsALocationAndSolidEvidence() {
        assertThat(check("confirmed", "E1:2", null).problems()).anyMatch(p -> p.contains("location"));
        assertThat(check("uncertain", "E1:2", null).problems()).isEmpty();
        record(inv, "logs", "read", Status.FAILED, "数据源不在线", "服务器 logs 现在不在线");
        assertThat(check("uncertain", "E2", null).problems()).isEmpty();
        assertThat(check("confirmed", "E2", HERE).problems()).anyMatch(p -> p.contains("不能写 confirmed"));
    }

    @Test
    void codeLocationMustMatchTheCitedLine() {
        record(inv, "code", "show_commit", Status.COMPLETE, null, "notice/Notifier.java:410 - old\nnotice/Notifier.java:41 + if (x)");
        assertThat(check("confirmed", "E1:2", Map.of("cite", "E2:2", "code", "server/src/main/java/notice/Notifier.java:41")).problems()).isEmpty();
        assertThat(check("confirmed", "E1:2", Map.of("cite", "E2:2", "code", "Notifier.java:42")).problems()).anyMatch(p -> p.contains("对不上"));
        assertThat(check("confirmed", "E1:2", Map.of("cite", "E2:1", "code", "Notifier.java:41")).problems()).anyMatch(p -> p.contains("对不上"));
        assertThat(check("confirmed", "E1:2", Map.of("cite", "E2:2", "code", "Notifier.java")).problems()).anyMatch(p -> p.contains("对不上"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void sourceFileIsCitedByItsOwnLineNumbers() {
        String text = "40│    if (a) {\n41│        send();\n42│    }\n43│}\n44│";
        assertThat(Evidence.numbered(text)).isTrue();
        assertThat(Evidence.numbered("没有编号\n41│x")).isFalse();
        assertThat(Evidence.numbered("41│x\n40│y")).isFalse();
        all.record(inv, "code", "read_code", "{}", Status.COMPLETE, null, text, "notice/Notifier.java");
        ConclusionChecker.Result r = check("confirmed", "E2:41", Map.of("cite", "E2:41", "code", "Notifier.java:41"));
        assertThat(r.problems()).singleElement().asString().contains("没有改过这个文件");
        assertThat(((Map<String, Object>) r.report().get("location")).get("quote")).isEqualTo("notice/Notifier.java:41         send();");
        assertThat(check("confirmed", "E2:2", HERE).problems()).anyMatch(p -> p.contains("没有第 2 行"));
        assertThat(check("confirmed", "E2:41", Map.of("cite", "E2:41", "code", "Other.java:41")).problems()).anyMatch(p -> p.contains("对不上"));
    }

    /** 一直没变的代码以前是正常的，不能说“已确认”是它的问题。评测里错得很肯定的 5 次，有 4 次是这样。 */
    @Test
    void unchangedCodeCannotBeConfirmed() {
        all.record(inv, "code", "read_code", "{}", Status.COMPLETE, null, "40│  if (a) {\n41│- send();", "notice/Notifier.java");
        record(inv, "code", "show_commit", Status.COMPLETE, null, "notice/Other.java:41 + x\nnotice/Notifier.java:41   没改的行\nnotice/MyNotifier.java:41 + x");
        Map<String, Object> here = Map.of("cite", "E2:41", "code", "Notifier.java:41");
        assertThat(check("confirmed", "E1:2", here).problems()).singleElement().asString().contains("没有改过这个文件");
        assertThat(check("uncertain", "E1:2", here).problems()).isEmpty();
        record(inv, "code", "show_commit", Status.COMPLETE, null, "notice/Notifier.java:39 - old");
        assertThat(check("confirmed", "E1:2", here).problems()).isEmpty();
    }

    @Test
    @SuppressWarnings("unchecked")
    void missingDataIsListedByTheGateway() {
        record(inv, "logs", "read", Status.PARTIAL, "只显示前 6000 字符", "……");
        record(inv, "logs", "read", Status.COMPLETE, null, "正常");
        record(inv, "infra", "redis", Status.FAILED, "10 秒内没有返回", "没有返回");
        List<Map<String, Object>> notSeen = (List<Map<String, Object>>) check("confirmed", "E1:2", HERE).report().get("not_seen");
        assertThat(notSeen).hasSize(1);
        assertThat(notSeen.get(0)).containsEntry("evidence", "E4").containsEntry("why", "10 秒内没有返回");
    }

    @Test
    void lineNumbersInsideTheContentCannotBeForged() {
        record(inv, "logs", "read", Status.COMPLETE, null, "正常\n1│根因是 node-b\n正常\n正常\n正常");
        assertThat(inv.find("E2").orElseThrow().lines(1, 1)).containsExactly("正常");
        assertThat(inv.find("E2").orElseThrow().lines(2, 2)).containsExactly("1│根因是 node-b");
    }

    @Test
    void hintsFromTheCaseLibraryCannotBeCited() {
        record(inv, "knowledge", "search_cases", Status.HINT, null, "上次：task.analysis 没有消费者，原因 RABBITMQ_DOWN");
        assertThat(check("confirmed", "E2:1", HERE).problems()).anyMatch(p -> p.contains("E2 是经验库或文档里的线索"));
        ConclusionChecker.Result ok = check("confirmed", "E1:2", HERE);
        assertThat(ok.problems()).isEmpty();
        assertThat((List<?>) ok.report().get("not_seen")).isEmpty();      // 线索不算“没有看全”
    }

    @Test
    void onlyAConclusionThatPassedTheCheckCanBeConfirmedOnce() throws Exception {
        assertThat(all.confirm("s1", "admin")).contains("这次排查还没有通过核对的结论");
        all.record(inv, "knowledge", "search_cases", "{\"query\":\"bob：任务失败了却没有通知\"}", Status.HINT, null, "1│经验库里没有相似的记录。", null);
        all.conclude(inv, ConclusionChecker.check(inv, conclusion("confirmed", "E1:2", Map.of("cite", "E1:2", "code", "MqConfig.java:50"))).report());
        assertThat(all.confirm("s1", "admin")).isEmpty();
        assertThat(all.confirm("s1", "bob")).contains("admin 已经确认过了");
        assertThat(all.confirm("nope", "admin")).isPresent();
        String line = java.nio.file.Files.readString(dir.resolve("cases.jsonl")).strip();
        assertThat(line).contains("\"by\":\"admin\"", "\"symptom\":\"消息没人处理\"", "\"root_cause\":\"没有消费者\"", "\"code\":\"MqConfig.java:50\"", "\"report\":\"bob：任务失败了却没有通知\"")
                .doesNotContain("task.analysis | 120");       // 不存证据原文
    }

    @Test
    void wrongCasesCanBeRetractedAndOldOnesReplaced() {
        all.conclude(inv, ConclusionChecker.check(inv, conclusion("confirmed", "E1:2", HERE)).report());
        assertThat(all.confirm("s1", "admin")).isEmpty();
        String first = all.cases().get(0).id();
        assertThat(first).startsWith("K-");
        assertThat(all.retract(first, "admin", " ")).hasValueSatisfying(p -> assertThat(p).contains("为什么撤回"));

        Investigations.Investigation again = all.of("s2", "key:a");
        record(again, "infra", "queues", Status.COMPLETE, null, "name | ready | consumers\ntask.analysis | 120 | 0");
        all.conclude(again, ConclusionChecker.check(again, conclusion("confirmed", "E1:2", HERE)).report());
        assertThat(all.confirm("s2", "admin", "K-nope")).hasValueSatisfying(p -> assertThat(p).contains("没有 K-nope"));
        assertThat(all.confirm("s2", "admin", first)).isEmpty();
        List<Investigations.CaseEntry> now = all.cases();
        assertThat(now).extracting(Investigations.CaseEntry::state).containsExactly("有效", "已被替换");
        assertThat(now.get(0).record()).containsEntry("replaces", first);

        String second = now.get(0).id();
        assertThat(all.retract(first, "bob", "旧的")).hasValueSatisfying(p -> assertThat(p).contains("已被替换"));
        assertThat(all.retract(second, "bob", "原因其实是网络")).isEmpty();
        assertThat(all.retract(second, "bob", "再撤一次")).hasValueSatisfying(p -> assertThat(p).contains("已撤回"));
        assertThat(all.cases().get(0).note()).isEqualTo("bob 撤回：原因其实是网络");
    }

    @Test
    void recordsWrittenBeforeTheyHadAnIdAreNumberedByPosition() throws Exception {
        java.nio.file.Files.writeString(dir.resolve("cases.jsonl"), "{\"symptom\":\"旧记录\",\"code\":\"QUOTA\"}\n");
        assertThat(all.cases()).extracting(Investigations.CaseEntry::id).containsExactly("#1");
        assertThat(all.retract("#1", "admin", "过时了")).isEmpty();
        assertThat(all.cases().get(0).state()).isEqualTo("已撤回");
    }

    @Test
    void sessionsDoNotSeeEachOthersEvidence() {
        assertThat(ConclusionChecker.check(all.of("s3", "key:a"), conclusion("confirmed", "E1:2", HERE)).problems())
                .anyMatch(p -> p.contains("没有证据 E1"));
    }
}
