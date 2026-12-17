package com.jobprep.mcprouter.retrieval;

import java.io.IOException;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.jobprep.mcprouter.config.RouterProperties;
import io.modelcontextprotocol.spec.McpSchema;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

/**
 * 调用 Python 检索服务。检索失败或超时返回 null，由调用方降级到网关内的关键词检索。
 */
@Component
public class RetrievalClient {

    private static final Logger log = LoggerFactory.getLogger(RetrievalClient.class);

    /** 连续这么多次检索失败（超时、连不上、5xx）就停用检索服务，直接走关键词检索，不让用户每次都等满超时 */
    static final int MAX_FAILURES = 2;

    private final java.util.concurrent.atomic.AtomicInteger failures = new java.util.concurrent.atomic.AtomicInteger();

    private volatile boolean suspended;

    private final RouterProperties props;

    private final ObjectMapper om;

    private final java.util.concurrent.atomic.AtomicInteger rerankInFlight = new java.util.concurrent.atomic.AtomicInteger();

    /**
     * 必须固定 HTTP/1.1：JDK HttpClient 默认 HTTP/2，对 http:// 地址会发带 "Upgrade: h2c" 的请求，
     * uvicorn 收到这种升级请求会丢掉请求体，导致 PUT/POST 全部 422，检索静默降级。
     */
    private final HttpClient http = HttpClient.newBuilder()
            .version(HttpClient.Version.HTTP_1_1)
            .connectTimeout(Duration.ofSeconds(1))
            .build();

    public RetrievalClient(RouterProperties props, ObjectMapper om) {
        this.props = props;
        this.om = om;
    }

    /** score：重排模型给的相关度（0～1），没重排或关键词检索时为 null。 */
    public record SearchHit(String server, String name, String description, Map<String, Object> inputSchema, int rank,
            Double score) {

        public SearchHit(String server, String name, String description, Map<String, Object> inputSchema, int rank) {
            this(server, name, description, inputSchema, rank, null);
        }
    }

    /** reranked：这次检索有没有重排（重排并发达到上限时跳过重排，见 {@link #search}）。 */
    /** indexed：检索服务索引里现在有多少个工具，-1 表示没返回。检索服务刚重启时索引是空的，网关靠它发现结果不全。 */
    public record SearchResult(List<SearchHit> tools, List<String> subqueries, boolean reranked, int indexed) {

        public SearchResult(List<SearchHit> tools, List<String> subqueries, boolean reranked) {
            this(tools, subqueries, reranked, -1);
        }
    }

    public boolean suspended() {
        return suspended;
    }

    private void onFailure() {
        if (failures.incrementAndGet() >= MAX_FAILURES && !suspended) {
            suspended = true;
            log.warn("retrieval service suspended after {} consecutive failures, using keyword search", MAX_FAILURES);
        }
    }

    /** 停用期间由后台每 5 秒试探一次，不拿用户的请求去试探。 */
    @Scheduled(fixedDelay = 5_000)
    public void probe() {
        if (suspended && indexedToolCount() >= 0) {
            failures.set(0);
            suspended = false;
            log.info("retrieval service is back");
        }
    }

    /** 上游工具列表变化（或首次连接）时，整体替换该服务器在索引里的工具。 */
    public void replaceServer(String server, String serverDescription, List<McpSchema.Tool> tools)
            throws IOException, InterruptedException {
        List<Map<String, Object>> items = new ArrayList<>();
        for (McpSchema.Tool t : tools) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("server", server);
            m.put("name", t.name());
            m.put("description", t.description() == null ? "" : t.description());
            m.put("input_schema", t.inputSchema());
            m.put("annotations", t.annotations() == null ? Map.of() : om.convertValue(t.annotations(), Map.class));
            m.put("server_description", serverDescription);
            items.add(m);
        }
        String body = om.writeValueAsString(Map.of("server_description", serverDescription, "tools", items));
        HttpRequest req = HttpRequest.newBuilder(URI.create(props.retrievalUrl() + "/v1/servers/"
                        + URLEncoder.encode(server, StandardCharsets.UTF_8).replace("+", "%20") + "/tools"))
                .timeout(Duration.ofSeconds(120))
                .header("Content-Type", "application/json")
                .PUT(HttpRequest.BodyPublishers.ofString(body)).build();
        HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() / 100 != 2) {
            throw new IOException("retrieval replace failed: " + resp.statusCode() + " " + resp.body());
        }
    }

    public SearchResult search(String query, int topK, boolean decompose) {
        return search(query, topK, decompose, null);
    }

    /**
     * servers 不为 null 时只在这些服务器的工具里检索（按调用方权限下推过滤）。
     * <p>
     * 分级降级的第一级：重排在 GPU 上一次只能算一个查询（约 250 ms），并发一高就排队，排队超过超时时间就整体掉到关键词检索
     * （Recall@5 从 0.474 掉到 0.223）。所以同时在重排的请求达到 search.rerank-max-inflight 时，新请求不重排
     * （0.440，约 60 ms），把排队长度控制住。小于等于 0 表示不限制。
     */
    public SearchResult search(String query, int topK, boolean decompose, java.util.Collection<String> servers) {
        int max = props.search().rerankMaxInflight();
        boolean rerank = true;
        if (max > 0) {
            if (rerankInFlight.incrementAndGet() > max) {
                rerankInFlight.decrementAndGet();
                rerank = false;
            }
        }
        try {
            return doSearch(query, topK, decompose, servers, rerank);
        }
        finally {
            if (max > 0 && rerank) {
                rerankInFlight.decrementAndGet();
            }
        }
    }

    public int rerankInFlight() {
        return rerankInFlight.get();
    }

    private SearchResult doSearch(String query, int topK, boolean decompose, java.util.Collection<String> servers,
            boolean rerank) {
        if (suspended) {
            return null;
        }
        try {
            Map<String, Object> req0 = new java.util.LinkedHashMap<>(Map.of("query", query, "top_k", topK, "decompose", decompose,
                    "rerank", rerank));
            if (servers != null) {
                req0.put("servers", List.copyOf(servers));
            }
            String body = om.writeValueAsString(req0);
            HttpRequest req = HttpRequest.newBuilder(URI.create(props.retrievalUrl() + "/v1/search"))
                    .timeout(Duration.ofMillis(props.retrievalTimeoutMs() + (decompose ? 15000L : 0L)))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(body)).build();
            HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
            if (resp.statusCode() / 100 != 2) {
                log.warn("retrieval search status {}", resp.statusCode());
                if (resp.statusCode() >= 500) {
                    onFailure();
                }
                return null;
            }
            Map<String, Object> m = om.readValue(resp.body(), new TypeReference<>() {
            });
            List<SearchHit> hits = new ArrayList<>();
            @SuppressWarnings("unchecked")
            List<Map<String, Object>> tools = (List<Map<String, Object>>) m.getOrDefault("tools", List.of());
            for (Map<String, Object> t : tools) {
                @SuppressWarnings("unchecked")
                Map<String, Object> schema = (Map<String, Object>) t.getOrDefault("input_schema", Map.of());
                hits.add(new SearchHit((String) t.get("server"), (String) t.get("name"),
                        (String) t.getOrDefault("description", ""), schema, ((Number) t.getOrDefault("rank", 0)).intValue(),
                        t.get("score") instanceof Number n ? n.doubleValue() : null));
            }
            @SuppressWarnings("unchecked")
            List<String> subs = (List<String>) m.getOrDefault("subqueries", List.of());
            failures.set(0);
            return new SearchResult(hits, subs, rerank, ((Number) m.getOrDefault("indexed", -1)).intValue());
        }
        catch (Exception e) {
            log.warn("retrieval search failed, falling back: {}", e.toString());
            onFailure();
            return null;
        }
    }

    public record Review(boolean malicious, double confidence, String reason) {
    }

    /** 请检索服务用 LLM 复核一个工具定义（结果按定义缓存）。失败返回 null，由调用方决定放行还是拦截。 */
    public Review reviewTool(String server, McpSchema.Tool t) {
        try {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("server", server);
            m.put("name", t.name());
            m.put("description", t.description() == null ? "" : t.description());
            m.put("input_schema", t.inputSchema() == null ? Map.of() : t.inputSchema());
            HttpRequest req = HttpRequest.newBuilder(URI.create(props.retrievalUrl() + "/v1/guard/review"))
                    .timeout(Duration.ofSeconds(60))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(om.writeValueAsString(m))).build();
            HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
            if (resp.statusCode() / 100 != 2) {
                log.warn("guard review for {}/{} failed: {} {}", server, t.name(), resp.statusCode(), resp.body());
                return null;
            }
            Map<String, Object> r = om.readValue(resp.body(), new TypeReference<>() {
            });
            return new Review(Boolean.TRUE.equals(r.get("malicious")),
                    r.get("confidence") instanceof Number n ? n.doubleValue() : 0.0, String.valueOf(r.getOrDefault("reason", "")));
        }
        catch (Exception e) {
            log.warn("guard review for {}/{} failed: {}", server, t.name(), e.toString());
            return null;
        }
    }

    /** 检索服务当前索引的工具数；不可达时返回 -1。 */
    public int indexedToolCount() {
        try {
            HttpRequest req = HttpRequest.newBuilder(URI.create(props.retrievalUrl() + "/v1/stats"))
                    .timeout(Duration.ofSeconds(2)).GET().build();
            HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
            Map<String, Object> m = om.readValue(resp.body(), new TypeReference<>() {
            });
            return ((Number) m.getOrDefault("tools", -1)).intValue();
        }
        catch (Exception e) {
            return -1;
        }
    }
}
