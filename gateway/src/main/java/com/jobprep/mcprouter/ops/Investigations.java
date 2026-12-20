package com.jobprep.mcprouter.ops;

import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import com.fasterxml.jackson.databind.ObjectMapper;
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

    public Investigations(OpsProperties props, ObjectMapper om) {
        this.props = props;
        this.file = new JsonLines(props.evidenceFile(), om);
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
        return e;
    }

    public void conclude(Investigation inv, Map<String, Object> conclusion) {
        synchronized (inv) {
            inv.conclusion = conclusion;
        }
        file.append(Map.of("session", inv.session, "caller", inv.caller, "at", Instant.now(), "conclusion", conclusion), false);
    }
}
