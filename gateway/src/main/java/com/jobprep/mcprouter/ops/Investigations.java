package com.jobprep.mcprouter.ops;

import java.time.Instant;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

/** 每个 MCP 会话是一次排查：按顺序记下取到的证据和提交的结论。 */
@Component
public class Investigations {

    private static final int MAX_SESSIONS = 500;

    private static final int MAX_EVIDENCE = 300;

    /** 一次排查。session 是内部标识，不给 Agent 看。 */
    public static final class Investigation {

        private final String session;

        private final String caller;

        private final List<Evidence> evidence = new ArrayList<>();

        private Map<String, Object> conclusion;

        private String confirmedBy;

        Investigation(String session, String caller) {
            this.session = session;
            this.caller = caller;
        }

        public String getSession() {
            return session;
        }

        public String getCaller() {
            return caller;
        }

        public synchronized List<Evidence> getEvidence() {
            return List.copyOf(evidence);
        }

        public synchronized Map<String, Object> getConclusion() {
            return conclusion;
        }

        /** 谁确认了这次的结论、写进了经验库；没确认是 null。 */
        public synchronized String getConfirmedBy() {
            return confirmedBy;
        }

        public Optional<Evidence> find(String id) {
            return getEvidence().stream().filter(e -> e.id().equalsIgnoreCase(id)).findFirst();
        }
    }

    private final Map<String, Investigation> sessions = new LinkedHashMap<>(64, 0.75f, true) {
        @Override
        protected boolean removeEldestEntry(Map.Entry<String, Investigation> eldest) {
            return size() > MAX_SESSIONS;
        }
    };

    private final OpsProperties props;

    private final JsonLines file;

    private final JsonLines cases;

    private final ObjectMapper om;

    /** 先查“这一条还有效吗”再追加，两步要连在一起，免得同一条被撤回两次、或者替换一条刚被撤回的 */
    private final Object caseLock = new Object();

    /**
     * 经验库里的一条和它现在的状态。文件只追加：撤回、替换也各写一行，读的时候再算出哪些还有效，
     * 这样能看到每条是谁在什么时候、为什么撤回的。knowledge.py 用同样的规则读这个文件。
     *
     * @param state 有效 / 已撤回 / 已被替换
     */
    public record CaseEntry(String id, Map<String, Object> record, String state, String note) {
    }

    /** 页面上的实时进展；测试里可以没有 */
    private final LiveFeed feed;

    public Investigations(OpsProperties props, ObjectMapper om) {
        this(props, om, null);
    }

    @Autowired
    public Investigations(OpsProperties props, ObjectMapper om, LiveFeed feed) {
        this.props = props;
        this.file = new JsonLines(props.evidenceFile(), om);
        this.cases = new JsonLines(props.caseFile(), om);
        this.om = om;
        this.feed = feed;
    }

    /** 推给页面的只有摘要，不带结果原文：原文可能很长，页面要看时点开这次排查再取 */
    private void tell(Investigation inv, String type, Map<String, Object> fields) {
        if (feed == null) {
            return;
        }
        Map<String, Object> e = new LinkedHashMap<>();
        e.put("type", type);
        e.put("session", inv.session);
        e.put("caller", inv.caller);
        e.put("at", Instant.now().toString());
        e.putAll(fields);
        feed.publish(e);
    }

    public boolean enabled() {
        return props.evidence();
    }

    public synchronized Investigation of(String session, String caller) {
        return sessions.computeIfAbsent(session, s -> new Investigation(s, caller));
    }

    public synchronized List<Investigation> recent() {
        List<Investigation> all = new ArrayList<>(sessions.values());
        java.util.Collections.reverse(all);
        return all;
    }

    public Evidence record(Investigation inv, String server, String tool, String args, Evidence.Status status, String note, String text, String sourceFile) {
        Evidence e;
        synchronized (inv) {
            if (inv.evidence.size() >= MAX_EVIDENCE) {
                throw new IllegalStateException("这次排查的工具调用太多了，请先给出结论");
            }
            e = new Evidence("E" + (inv.evidence.size() + 1), Instant.now(), server, tool, args, status, note, text, sourceFile);
            inv.evidence.add(e);
        }
        file.append(Map.of("session", inv.session, "caller", inv.caller, "evidence", e), false);
        Map<String, Object> step = new LinkedHashMap<>();
        step.put("evidence", e.id());
        step.put("tool", server + "/" + tool);
        step.put("args", args.length() > 200 ? args.substring(0, 200) + "…" : args);
        step.put("status", status.name());
        step.put("note", note == null ? "" : note);
        tell(inv, "evidence", step);
        return e;
    }

    /**
     * 审批人确认一次排查的结论，写进经验库。只有人能写：Agent 自己写的话，错的结论、日志里的投毒内容都会变成“经验”。
     * 只存以后查得到线索的几项，不存证据原文。返回为什么不能确认，能确认就是空。
     */
    public Optional<String> confirm(String session, String by) {
        return confirm(session, by, null);
    }

    /** replaces 不为空时，这次的结论替换经验库里的那一条：同样的现象，以前的结论后来发现不对或者过时了。 */
    public Optional<String> confirm(String session, String by, String replaces) {
        Investigation inv;
        Map<String, Object> record = new LinkedHashMap<>();
        synchronized (this) {
            inv = sessions.get(session);
        }
        if (inv == null) {
            return Optional.of("没有这次排查，可能已经太久了");
        }
        synchronized (caseLock) {
            if (replaces != null && !replaces.isBlank()) {
                Optional<String> problem = active(replaces.strip());
                if (problem.isPresent()) {
                    return problem;
                }
            }
            return confirm(inv, session, by, replaces == null || replaces.isBlank() ? null : replaces.strip(), record);
        }
    }

    private Optional<String> confirm(Investigation inv, String session, String by, String replaces, Map<String, Object> record) {
        synchronized (inv) {
            if (inv.conclusion == null) {
                return Optional.of("这次排查还没有通过核对的结论");
            }
            if (inv.confirmedBy != null) {
                return Optional.of(inv.confirmedBy + " 已经确认过了");
            }
            Map<String, Object> c = inv.conclusion;
            record.put("id", "K-" + UUID.randomUUID().toString().substring(0, 8));
            if (replaces != null) {
                record.put("replaces", replaces);
            }
            record.put("at", Instant.now().toString());
            record.put("by", by);
            record.put("session", session);
            // 成员的原话：排查开始时 Agent 用它查过一次经验库，就留在了这次的证据里。以后别人多半也这么说，检索最准
            inv.evidence.stream().filter(e -> e.status() == Evidence.Status.HINT && e.tool().equals("search_cases")).findFirst()
                    .map(e -> query(e.args())).filter(q -> !q.isBlank()).ifPresent(q -> record.put("report", q));
            record.put("symptom", c.get("symptom") instanceof Map<?, ?> s ? s.get("statement") : null);
            for (String k : List.of("verdict", "code", "target", "root_cause", "fix", "verify")) {
                record.put(k, c.get(k));
            }
            if (c.get("location") instanceof Map<?, ?> loc) {
                Map<String, Object> where = new LinkedHashMap<>();
                for (String k : List.of("code", "commit")) {
                    if (loc.get(k) != null && !loc.get(k).toString().isBlank()) {
                        where.put(k, loc.get(k));
                    }
                }
                record.put("location", where);
            }
            inv.confirmedBy = by;
        }
        cases.append(record, true);     // 写完再返回：页面上显示“已写入”，重启后就一定还在
        return Optional.empty();
    }

    /** 审批人发现经验库里的一条是错的：撤回以后 Agent 就查不到它了。必须写原因。 */
    public Optional<String> retract(String id, String by, String why) {
        if (why == null || why.isBlank()) {
            return Optional.of("要写清楚为什么撤回，以后看记录的人才知道它错在哪");
        }
        synchronized (caseLock) {
            Optional<String> problem = active(id);
            if (problem.isPresent()) {
                return problem;
            }
            Map<String, Object> event = new LinkedHashMap<>();
            event.put("retract", id);
            event.put("at", Instant.now().toString());
            event.put("by", by);
            event.put("why", why.strip());
            cases.append(event, true);
            return Optional.empty();
        }
    }

    private Optional<String> active(String id) {
        for (CaseEntry e : cases()) {
            if (e.id().equals(id)) {
                return e.state().equals("有效") ? Optional.empty() : Optional.of(id + " " + e.state() + "：" + e.note());
            }
        }
        return Optional.of("经验库里没有 " + id);
    }

    /** 全部记录和状态，最新的在前。以前没有编号的记录按它在文件里是第几条，编成 #1、#2…… */
    @SuppressWarnings("unchecked")
    public List<CaseEntry> cases() {
        List<Map<String, Object>> rows = (List<Map<String, Object>>) (List<?>) cases.read(Map.class);
        Map<String, String> retracted = new HashMap<>(), replaced = new HashMap<>();
        List<Map<String, Object>> records = new ArrayList<>();
        for (Map<String, Object> r : rows) {
            if (r.get("retract") != null) {
                retracted.putIfAbsent(r.get("retract").toString(), r.get("by") + " 撤回：" + r.get("why"));
                continue;
            }
            records.add(r);
            if (r.get("replaces") != null) {
                replaced.putIfAbsent(r.get("replaces").toString(), "被 " + r.get("id") + " 替换（" + r.get("by") + "）");
            }
        }
        List<CaseEntry> out = new ArrayList<>();
        for (int i = 0; i < records.size(); i++) {
            Map<String, Object> r = records.get(i);
            String id = r.get("id") != null ? r.get("id").toString() : "#" + (i + 1);
            String state = retracted.containsKey(id) ? "已撤回" : replaced.containsKey(id) ? "已被替换" : "有效";
            out.add(new CaseEntry(id, r, state, retracted.getOrDefault(id, replaced.getOrDefault(id, ""))));
        }
        java.util.Collections.reverse(out);
        return out;
    }

    private String query(String args) {
        try {
            return om.readTree(args).path("query").asText("");
        }
        catch (com.fasterxml.jackson.core.JacksonException e) {
            return "";
        }
    }

    public void conclude(Investigation inv, Map<String, Object> conclusion) {
        synchronized (inv) {
            inv.conclusion = conclusion;
        }
        file.append(Map.of("session", inv.session, "caller", inv.caller, "at", Instant.now(), "conclusion", conclusion), false);
        Map<String, Object> c = new LinkedHashMap<>();
        c.put("verdict", conclusion.get("verdict"));
        c.put("root_cause", conclusion.get("root_cause"));
        tell(inv, "conclusion", c);
    }

    /** 结论没通过核对，退回给 Agent 改：只推给页面，不写文件（排查记录只存通过的结论） */
    public void rejected(Investigation inv, List<String> problems) {
        tell(inv, "rejected", Map.of("problems", problems));
    }
}
