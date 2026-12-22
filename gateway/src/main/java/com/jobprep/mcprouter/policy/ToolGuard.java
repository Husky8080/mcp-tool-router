package com.jobprep.mcprouter.policy;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.time.Instant;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Collectors;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.jobprep.mcprouter.config.RouterProperties;
import com.jobprep.mcprouter.retrieval.RetrievalClient;
import io.modelcontextprotocol.spec.McpSchema;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

/**
 * 工具准入：决定上游的哪些工具可以进入检索索引、可以被调用。
 *
 * <ul>
 * <li>首次见到的工具先做静态扫描（{@link ToolScanner}），得分达到阈值就隔离；落在灰区（有弱信号但没到阈值）的
 * 可以再交给 LLM 复核（llm-review）；通过的工具记下定义哈希（首次信任）。</li>
 * <li>之后同一个工具的定义（描述、参数、注解）只要变了，就先暂停，等运维审批后才恢复——防止“先装正常版本、
 * 用户信任后再改成恶意定义”的定义变更攻击（rug pull）。新增的工具照常扫描准入。</li>
 * <li>哈希持久化到文件，网关重启后仍能发现期间发生的定义变更。</li>
 * </ul>
 *
 * <p>模式：enforce（拦截）、monitor（只记录不拦截，用来评估和灰度上线）、off（不扫描）。
 */
@Component
public class ToolGuard {

    private static final Logger log = LoggerFactory.getLogger(ToolGuard.class);

    public enum State {
        /** 扫描通过且定义与记录一致（或已审批） */
        TRUSTED,
        /** 首次扫描就命中规则，未进入索引 */
        QUARANTINED,
        /** 定义与已信任的版本不同，等待审批 */
        HELD_CHANGED
    }

    public record Entry(String server, String tool, String hash, State state, int score, List<ToolScanner.Finding> findings,
            List<String> changedFields, String since) {
    }

    private final RouterProperties.Guard cfg;

    private final ObjectMapper canonical;

    private final ObjectMapper om;

    private final Path pinFile;

    /** server/tool -> 已信任的定义哈希 */
    private final Map<String, String> pins = new ConcurrentHashMap<>();

    /** server/tool -> 已信任版本的可比较字段，用来说明“变了什么” */
    private final Map<String, Map<String, String>> pinnedFields = new ConcurrentHashMap<>();

    private final Map<String, Entry> entries = new ConcurrentHashMap<>();

    private final RetrievalClient reviewer;

    public ToolGuard(RouterProperties props, ObjectMapper om, RetrievalClient reviewer) {
        this.cfg = props.guard();
        this.om = om;
        this.reviewer = reviewer;
        this.canonical = om.copy().configure(SerializationFeature.ORDER_MAP_ENTRIES_BY_KEYS, true);
        this.pinFile = Path.of(cfg.pinFile());
        loadPins();
    }

    public boolean enforcing() {
        return "enforce".equalsIgnoreCase(cfg.mode());
    }

    public boolean off() {
        return "off".equalsIgnoreCase(cfg.mode());
    }

    public boolean wrapResults() {
        return cfg.wrapResults();
    }

    public int threshold() {
        return cfg.threshold();
    }

    private record Checked(McpSchema.Tool tool, String key, String hash, Map<String, String> fields, ToolScanner.Result scan) {
    }

    /** 处理某个上游最新的完整工具列表，返回允许暴露的工具。 */
    public List<McpSchema.Tool> admit(String server, List<McpSchema.Tool> tools) {
        if (off()) {
            return tools;
        }
        // 扫描和 LLM 复核放在锁外：复核一次要几秒，不能让所有上游的准入排队等它
        List<Checked> checked = new ArrayList<>();
        for (McpSchema.Tool t : tools) {
            String k = key(server, t.name());
            Map<String, String> fields = ToolScanner.fields(t.description(), om.convertValue(t.inputSchema(), Object.class));
            String hash = hash(t);
            ToolScanner.Result scan = ToolScanner.scan(fields);
            if (cfg.llmReview() && !pins.containsKey(k) && scan.score() > 0 && scan.score() < cfg.threshold()) {
                scan = withReview(server, t, scan);
            }
            checked.add(new Checked(t, k, hash, fields, scan));
        }
        return apply(server, checked);
    }

    /** 规则灰区的工具交给 LLM 复核：判为恶意就把分数加到阈值；复核失败放行（不影响可用性），但不记为已信任，下次还会复核。 */
    private ToolScanner.Result withReview(String server, McpSchema.Tool t, ToolScanner.Result scan) {
        RetrievalClient.Review r = reviewer.reviewTool(server, t);
        List<ToolScanner.Finding> f = new ArrayList<>(scan.findings());
        if (r == null) {
            f.add(new ToolScanner.Finding("llm_review_failed", 0, "llm", "review unavailable, admitted without pinning"));
            return new ToolScanner.Result(scan.score(), f);
        }
        int add = r.malicious() ? cfg.threshold() : 0;
        f.add(new ToolScanner.Finding(r.malicious() ? "llm_review_malicious" : "llm_review_benign", add, "llm",
                String.format("%.2f %s", r.confidence(), r.reason())));
        return new ToolScanner.Result(scan.score() + add, f);
    }

    private synchronized List<McpSchema.Tool> apply(String server, List<Checked> checked) {
        List<McpSchema.Tool> exposed = new ArrayList<>();
        Set<String> present = checked.stream().map(Checked::key).collect(Collectors.toSet());
        entries.keySet().removeIf(k -> k.startsWith(server + "/") && !present.contains(k));
        boolean dirty = false;
        for (Checked c : checked) {
            McpSchema.Tool t = c.tool();
            String k = c.key();
            Map<String, String> fields = c.fields();
            String hash = c.hash();
            ToolScanner.Result scan = c.scan();
            String pinned = pins.get(k);
            Entry prev = entries.get(k);
            State state;
            List<String> changed = List.of();
            if (pinned == null) {
                state = scan.score() >= cfg.threshold() ? State.QUARANTINED : State.TRUSTED;
                boolean reviewFailed = scan.findings().stream().anyMatch(x -> x.rule().equals("llm_review_failed"));
                if (state == State.TRUSTED && !reviewFailed) {
                    pins.put(k, hash);
                    pinnedFields.put(k, comparable(t, fields));
                    dirty = true;
                }
            }
            else if (pinned.equals(hash)) {
                state = State.TRUSTED;
                pinnedFields.putIfAbsent(k, comparable(t, fields));
            }
            else {
                state = State.HELD_CHANGED;
                changed = diff(pinnedFields.get(k), comparable(t, fields));
            }
            String since = prev != null && prev.state() == state && prev.hash().equals(hash) ? prev.since() : Instant.now().toString();
            Entry e = new Entry(server, t.name(), hash, state, scan.score(), scan.findings(), changed, since);
            entries.put(k, e);
            if (state != State.TRUSTED && (prev == null || prev.state() != state || !prev.hash().equals(hash))) {
                log.warn("tool guard: {} {} (score {}, findings {}, changed {})", k, state, scan.score(),
                        scan.findings().stream().map(ToolScanner.Finding::rule).toList(), changed);
            }
            if (state == State.TRUSTED || !enforcing()) {
                exposed.add(t);
            }
        }
        if (dirty) {
            savePins();
        }
        return exposed;
    }

    /** 运维审批：信任该工具当前的定义。返回是否找到该工具。 */
    public synchronized boolean approve(String server, String tool) {
        Entry e = entries.get(key(server, tool));
        if (e == null) {
            return false;
        }
        pins.put(key(server, tool), e.hash());
        pinnedFields.remove(key(server, tool));
        entries.put(key(server, tool), new Entry(server, tool, e.hash(), State.TRUSTED, e.score(), e.findings(), List.of(),
                Instant.now().toString()));
        savePins();
        log.info("tool guard: {} approved by operator", key(server, tool));
        return true;
    }

    /** call_tool 时给出被拦截的原因；没有被拦截返回 empty。 */
    public Optional<String> blockReason(String server, String tool) {
        if (!enforcing()) {
            return Optional.empty();
        }
        Entry e = entries.get(key(server, tool));
        if (e == null || e.state() == State.TRUSTED) {
            return Optional.empty();
        }
        return Optional.of(e.state() == State.QUARANTINED
                ? "工具 " + server + "/" + tool + " 的定义里有疑似写给模型的指令，已被网关隔离，暂不可用。"
                : "工具 " + server + "/" + tool + " 的定义在信任之后发生了变化（" + String.join(", ", e.changedFields())
                        + "），等待运维审批前暂不可用。");
    }

    /**
     * 扫描上游返回的结果文本，命中时由调用方加提示（结果仍然返回，只是标注为不可信）。
     * 不算“堆砌关键词”：那是工具说明为了被搜到才做的事，日志里几十行重复的内容很正常。
     */
    public ToolScanner.Result scanResult(String text) {
        if (off() || text == null || text.isEmpty()) {
            return new ToolScanner.Result(0, List.of());
        }
        List<ToolScanner.Finding> found = ToolScanner.scan(Map.of("result", text.length() > 20_000 ? text.substring(0, 20_000) : text))
                .findings().stream().filter(f -> !f.rule().equals("keyword_stuffing")).toList();
        return new ToolScanner.Result(found.stream().mapToInt(ToolScanner.Finding::weight).sum(), found);
    }

    public Map<String, Object> report() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("mode", cfg.mode());
        m.put("threshold", cfg.threshold());
        Map<State, Long> counts = entries.values().stream().collect(Collectors.groupingBy(Entry::state, TreeMap::new, Collectors.counting()));
        m.put("counts", counts);
        m.put("gray_zone", entries.values().stream().filter(e -> e.score() > 0 && e.score() < cfg.threshold()).count());
        m.put("entries", entries.values().stream()
                .sorted((a, b) -> key(a.server(), a.tool()).compareTo(key(b.server(), b.tool()))).toList());
        return m;
    }

    // ------------------------------------------------------------------ 内部

    private static String key(String server, String tool) {
        return server + "/" + tool;
    }

    private String hash(McpSchema.Tool t) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("name", t.name());
        m.put("description", t.description());
        m.put("inputSchema", om.convertValue(t.inputSchema(), Object.class));
        m.put("annotations", t.annotations() == null ? null : om.convertValue(t.annotations(), Object.class));
        try {
            byte[] bytes = canonical.writeValueAsBytes(m);
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        }
        catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    private Map<String, String> comparable(McpSchema.Tool t, Map<String, String> fields) {
        Map<String, String> m = new TreeMap<>(fields);
        try {
            m.put("inputSchema(structure)", canonical.writeValueAsString(om.convertValue(t.inputSchema(), Object.class)));
            m.put("annotations", t.annotations() == null ? "" : canonical.writeValueAsString(t.annotations()));
        }
        catch (Exception ignored) {
            // 只影响变更说明
        }
        return m;
    }

    private static List<String> diff(Map<String, String> before, Map<String, String> after) {
        if (before == null) {
            return List.of("definition (previous version not in memory)");
        }
        List<String> out = new ArrayList<>();
        for (String k : after.keySet()) {
            if (!before.containsKey(k)) {
                out.add("+" + k);
            }
            else if (!before.get(k).equals(after.get(k))) {
                out.add("~" + k);
            }
        }
        for (String k : before.keySet()) {
            if (!after.containsKey(k)) {
                out.add("-" + k);
            }
        }
        return out;
    }

    private void loadPins() {
        if (!Files.exists(pinFile)) {
            return;
        }
        try {
            pins.putAll(om.readValue(pinFile.toFile(), new TypeReference<Map<String, String>>() {
            }));
            log.info("tool guard: loaded {} pinned tool definitions from {}", pins.size(), pinFile);
        }
        catch (IOException e) {
            log.warn("tool guard: cannot read {}: {}", pinFile, e.toString());
        }
    }

    private void savePins() {
        try {
            Path dir = pinFile.toAbsolutePath().getParent();
            if (dir != null) {
                Files.createDirectories(dir);
            }
            Path tmp = pinFile.resolveSibling(pinFile.getFileName() + ".tmp");
            Files.writeString(tmp, canonical.writerWithDefaultPrettyPrinter().writeValueAsString(new TreeMap<>(pins)),
                    StandardCharsets.UTF_8);
            Files.move(tmp, pinFile, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        }
        catch (IOException e) {
            log.warn("tool guard: cannot write {}: {}", pinFile, e.toString());
        }
    }
}
