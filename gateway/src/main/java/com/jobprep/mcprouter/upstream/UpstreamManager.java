package com.jobprep.mcprouter.upstream;

import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Collectors;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.jobprep.mcprouter.config.RouterProperties;
import com.jobprep.mcprouter.policy.ToolGuard;
import com.jobprep.mcprouter.retrieval.RetrievalClient;
import com.jobprep.mcprouter.web.Metrics;
import io.modelcontextprotocol.client.McpClient;
import io.modelcontextprotocol.client.McpSyncClient;
import io.modelcontextprotocol.client.transport.ServerParameters;
import io.modelcontextprotocol.client.transport.StdioClientTransport;
import io.modelcontextprotocol.json.McpJsonDefaults;
import io.modelcontextprotocol.json.McpJsonMapper;
import io.modelcontextprotocol.spec.McpError;
import io.modelcontextprotocol.spec.McpSchema;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.DisposableBean;
import org.springframework.boot.context.event.ApplicationReadyEvent;
import org.springframework.context.event.EventListener;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

/**
 * 管理到所有上游 MCP 服务器的连接：并行初始化、拉取工具列表并同步到检索索引、
 * 监听 tools/list_changed 让索引失效重建、定时健康检查与断线重连、每个上游一个熔断器。
 * 工具在进入索引之前要经过 {@link ToolGuard} 准入：被隔离或定义变更待审批的工具不进索引、不能调用。
 */
@Component
public class UpstreamManager implements DisposableBean {

    private static final Logger log = LoggerFactory.getLogger(UpstreamManager.class);

    private final RouterProperties props;

    private final RetrievalClient retrieval;

    private final ObjectMapper om;

    private final ToolGuard guard;

    private final McpJsonMapper mcpJson = McpJsonDefaults.getMapper();

    private final Map<String, Upstream> upstreams = new ConcurrentHashMap<>();

    private final Metrics metrics;

    /** 超时和进程退出在熔断器里记 3 分（阈值 5）：连续两次就熔断 */
    static final int SLOW_FAILURE = 3;

    /** 刚连上就又退出的上游不立刻重连，交给 30 秒一次的健康检查，避免崩溃循环 */
    long crashLoopMs = 10_000;

    private static final long RECONNECT_WAIT_MS = 3_000;

    private ExecutorService pool;

    private final ExecutorService callPool = Executors.newVirtualThreadPerTaskExecutor();

    private volatile boolean stopping;

    public UpstreamManager(RouterProperties props, RetrievalClient retrieval, ObjectMapper om, ToolGuard guard,
            Metrics metrics) {
        this.props = props;
        this.retrieval = retrieval;
        this.om = om;
        this.guard = guard;
        this.metrics = metrics;
        metrics.gauge("router.catalog.tools", "通过准入、可被检索和调用的工具数", this, UpstreamManager::catalogSize);
        metrics.gauge("router.catalog.chars", "全部可用工具定义（名称、描述、参数 schema）的字符数，即不做检索时要塞进上下文的量",
                this, UpstreamManager::catalogChars);
    }

    public static final class Upstream {

        final UpstreamSpec spec;

        final CircuitBreaker breaker = new CircuitBreaker(5, 30_000);

        volatile McpSyncClient client;

        /** 上游声明的全部工具 */
        volatile List<McpSchema.Tool> tools = List.of();

        /** 通过准入、可以进索引和被调用的工具 */
        volatile List<McpSchema.Tool> exposed = List.of();

        /** exposed 的分词结果，给关键词降级检索用；和 exposed 一起更新 */
        volatile List<KwEntry> kw = List.of();

        void expose(List<McpSchema.Tool> tools) {
            kw = tools.stream().map(t -> new KwEntry(t, tokens(t.name()),
                    tokens(t.description() == null ? "" : t.description()))).toList();
            exposed = tools;
        }

        volatile String status = "starting";

        volatile String lastError;

        volatile boolean indexed;

        /** 当前这条连接的上游进程退出时完成；用来让正在等的调用马上失败 */
        volatile CompletableFuture<Void> exited = new CompletableFuture<>();

        volatile long connectedAt;

        final AtomicBoolean connecting = new AtomicBoolean();

        /** 进程刚退出、正在立刻重连：这时来的调用值得等一下 */
        volatile boolean reconnecting;

        Upstream(UpstreamSpec spec) {
            this.spec = spec;
        }
    }

    @EventListener(ApplicationReadyEvent.class)
    public void start() throws Exception {
        Path file = Path.of(props.upstreamsFile());
        if (!Files.exists(file)) {
            log.warn("upstreams file {} not found; gateway starts with no upstream", file.toAbsolutePath());
            return;
        }
        List<UpstreamSpec> specs = om.readValue(file.toFile(), new TypeReference<>() {
        });
        pool = Executors.newFixedThreadPool(Math.max(1, props.upstreamInitThreads()));
        long t0 = System.currentTimeMillis();
        var futures = new ArrayList<java.util.concurrent.Future<?>>();
        for (UpstreamSpec s : specs) {
            Upstream u = new Upstream(s);
            upstreams.put(s.name(), u);
            metrics.gauge("router.upstream.up", "上游是否在线（1 在线）", u, x -> "up".equals(x.status) ? 1 : 0, "server", s.name());
            metrics.gauge("router.upstream.circuit.state", "熔断器状态：0 关闭、1 半开、2 打开", u,
                    x -> switch (x.breaker.state()) {
                        case CLOSED -> 0;
                        case HALF_OPEN -> 1;
                        case OPEN -> 2;
                    }, "server", s.name());
            futures.add(pool.submit(() -> connect(u)));
        }
        for (var f : futures) {
            f.get();
        }
        long up = upstreams.values().stream().filter(u -> "up".equals(u.status)).count();
        log.info("connected {}/{} upstreams, {} tools, in {} ms", up, specs.size(), catalogSize(),
                System.currentTimeMillis() - t0);
    }

    private void connect(Upstream u) {
        if (stopping || !u.connecting.compareAndSet(false, true)) {
            return; // 健康检查和退出重连可能同时触发
        }
        try {
            ServerParameters params = ServerParameters.builder(u.spec.command()).args(u.spec.args()).env(u.spec.env())
                    .build();
            StdioClientTransport transport = new StdioClientTransport(params, mcpJson);
            McpSyncClient client = McpClient.sync(transport)
                    .requestTimeout(Duration.ofMillis(Math.max(30_000, callTimeoutMs(u) + 1_000)))
                    .initializationTimeout(Duration.ofSeconds(60))
                    .clientInfo(new McpSchema.Implementation("mcp-tool-router", "0.1.0"))
                    .toolsChangeConsumer(tools -> onToolsChanged(u, tools))
                    .build();
            client.initialize();
            u.tools = listAllTools(client);
            CompletableFuture<Void> exited = new CompletableFuture<>();
            u.exited = exited;
            u.connectedAt = System.currentTimeMillis();
            u.client = client;
            u.expose(guard.admit(u.spec.name(), u.tools));
            u.status = "up";
            u.lastError = null;
            Thread.ofVirtual().name("watch-" + u.spec.name()).start(() -> {
                transport.awaitForExit();
                onExit(u, client, exited);
            });
            syncIndex(u);
        }
        catch (Exception e) {
            u.status = "down";
            u.lastError = e.toString();
            log.warn("upstream {} connect failed: {}", u.spec.name(), e.toString());
        }
        finally {
            u.connecting.set(false);
            u.reconnecting = false;
        }
    }

    /**
     * 上游进程退出。以前网关不知道进程没了，每次调用都要等满超时；现在让正在等的调用马上失败、标记掉线并重连。
     * 不是当前连接（重连后旧进程才退出、网关主动关闭）时忽略。
     */
    private void onExit(Upstream u, McpSyncClient client, CompletableFuture<Void> exited) {
        boolean current = u.client == client;
        boolean loop = System.currentTimeMillis() - u.connectedAt < crashLoopMs;
        if (current) {
            u.reconnecting = !loop && !stopping; // 要在放行等待中的调用之前设好，否则它的重试会看到“不在线”
            u.status = "down";
            u.lastError = "process exited";
            u.client = null;
        }
        exited.complete(null);
        if (stopping || !current) {
            return;
        }
        metrics.inc("upstream.exited");
        log.warn("upstream {} process exited, {}", u.spec.name(), loop ? "reconnect at next health check" : "reconnecting");
        if (!loop) {
            pool.submit(() -> connect(u));
        }
        try {
            client.closeGracefully();
        }
        catch (Exception ignored) {
        }
    }

    private int callTimeoutMs(Upstream u) {
        return u.spec.callTimeoutMs() != null ? u.spec.callTimeoutMs() : props.call().timeoutMs();
    }

    private List<McpSchema.Tool> listAllTools(McpSyncClient client) {
        List<McpSchema.Tool> all = new ArrayList<>();
        String cursor = null;
        do {
            McpSchema.ListToolsResult r = client.listTools(cursor);
            all.addAll(r.tools());
            cursor = r.nextCursor();
        }
        while (cursor != null && !cursor.isEmpty());
        return all;
    }

    /** 上游通知工具列表变化：更新本地目录，并让检索索引里该服务器的工具整体失效重建。 */
    private void onToolsChanged(Upstream u, List<McpSchema.Tool> tools) {
        log.info("upstream {} tools/list_changed: {} tools", u.spec.name(), tools.size());
        u.tools = List.copyOf(tools);
        u.expose(guard.admit(u.spec.name(), u.tools));
        syncIndex(u);
    }

    /** 运维审批某个工具的当前定义后，重新准入并同步该服务器的索引。 */
    public boolean approve(String server, String tool) {
        Upstream u = upstreams.get(server);
        if (u == null || !guard.approve(server, tool)) {
            return false;
        }
        u.expose(guard.admit(server, u.tools));
        syncIndex(u);
        return true;
    }

    private void syncIndex(Upstream u) {
        try {
            retrieval.replaceServer(u.spec.name(), u.spec.description(), u.exposed);
            u.indexed = true;
        }
        catch (Exception e) {
            u.indexed = false;
            log.warn("index sync for {} failed (will retry): {}", u.spec.name(), e.toString());
        }
    }

    private final AtomicBoolean reindexing = new AtomicBoolean();

    /** 检索时发现索引不全（检索服务刚重启）：立刻在后台重推，不等 30 秒一次的健康检查。 */
    public void reindexNow() {
        if (stopping || pool == null || !reindexing.compareAndSet(false, true)) {
            return;
        }
        metrics.inc("index.rebuild");
        pool.submit(() -> {
            try {
                upstreams.values().stream().filter(u -> "up".equals(u.status)).forEach(this::syncIndex);
            }
            finally {
                reindexing.set(false);
            }
        });
    }

    /** 每 30 秒：重连掉线的上游；检索服务重启丢了索引时整体重推。 */
    @Scheduled(fixedDelay = 30_000, initialDelay = 30_000)
    public void healthCheck() {
        int indexed = retrieval.indexedToolCount();
        boolean reindexAll = indexed >= 0 && indexed < catalogSize();
        for (Upstream u : upstreams.values()) {
            if (!"up".equals(u.status) || u.client == null) {
                pool.submit(() -> connect(u));
                continue;
            }
            try {
                u.client.ping();
            }
            catch (Exception e) {
                u.status = "down";
                u.lastError = "ping failed: " + e;
                closeQuietly(u);
                continue;
            }
            if (reindexAll || !u.indexed) {
                syncIndex(u);
            }
        }
    }

    public McpSchema.CallToolResult call(String server, String tool, Map<String, Object> arguments) {
        Upstream u = upstreams.get(server);
        if (u == null) {
            throw new IllegalArgumentException("unknown server: " + server);
        }
        long t0 = System.nanoTime();
        awaitReconnect(u);
        McpSyncClient c = u.client;
        CompletableFuture<Void> exited = u.exited;
        if (c == null || !"up".equals(u.status)) { // 先看在不在线：没发出去的请求不算熔断器的试探
            metrics.upstreamCall(server, "down", System.nanoTime() - t0);
            throw new UpstreamException(UpstreamException.Kind.DOWN, 0, "upstream " + server + " is down: " + u.lastError);
        }
        if (!u.breaker.allowRequest()) {
            metrics.upstreamCall(server, "circuit_open", System.nanoTime() - t0);
            throw new UpstreamException(UpstreamException.Kind.CIRCUIT_OPEN, (u.breaker.retryAfterMillis() + 999) / 1000,
                    "upstream " + server + " circuit is open");
        }
        int timeoutMs = callTimeoutMs(u);
        CompletableFuture<McpSchema.CallToolResult> f = CompletableFuture.supplyAsync(
                () -> c.callTool(McpSchema.CallToolRequest.builder(tool).arguments(arguments).build()), callPool);
        try {
            CompletableFuture.anyOf(f, exited).get(timeoutMs, TimeUnit.MILLISECONDS);
            if (!f.isDone()) {
                throw exitedDuringCall(u, server, t0);
            }
            McpSchema.CallToolResult r = f.get();
            u.breaker.onSuccess(); // 工具自身返回 isError 属于业务错误，不计入熔断
            metrics.upstreamCall(server, Boolean.TRUE.equals(r.isError()) ? "tool_error" : "ok", System.nanoTime() - t0);
            return r;
        }
        catch (TimeoutException e) {
            u.breaker.onFailure(SLOW_FAILURE);
            metrics.upstreamCall(server, "timeout", System.nanoTime() - t0);
            throw new UpstreamException(UpstreamException.Kind.TIMEOUT, (timeoutMs + 999) / 1000,
                    "upstream " + server + " did not answer in " + timeoutMs + " ms");
        }
        catch (ExecutionException e) {
            if (exited.isDone()) {
                throw exitedDuringCall(u, server, t0);
            }
            RuntimeException cause = e.getCause() instanceof RuntimeException re ? re : new IllegalStateException(e.getCause());
            if (callerMistake(cause)) {
                u.breaker.onSuccess();
                metrics.upstreamCall(server, "tool_error", System.nanoTime() - t0);
            }
            else {
                u.breaker.onFailure();
                metrics.upstreamCall(server, "error", System.nanoTime() - t0);
            }
            throw cause;
        }
        catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            u.breaker.onFailure(); // 释放半开状态占用的试探名额
            throw new IllegalStateException("interrupted while calling " + server);
        }
    }

    /** 进程刚退出、正在重连时最多等 3 秒：重连一般 1 秒左右，直接报“不在线”会让 Agent 放弃一个马上就好的服务。 */
    private void awaitReconnect(Upstream u) {
        long until = System.currentTimeMillis() + RECONNECT_WAIT_MS;
        while (u.reconnecting && !"up".equals(u.status) && !stopping && System.currentTimeMillis() < until) {
            try {
                Thread.sleep(50);
            }
            catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
        }
    }

    private UpstreamException exitedDuringCall(Upstream u, String server, long t0) {
        u.breaker.onFailure(SLOW_FAILURE);
        metrics.upstreamCall(server, "exited", System.nanoTime() - t0);
        return new UpstreamException(UpstreamException.Kind.EXITED, 0, "upstream " + server + " process exited during the call");
    }

    /** 上游明确回答“参数不对”“没有这个方法”：它是活着的，不能因为某个 Agent 传错参数就给所有调用方熔断。 */
    static boolean callerMistake(Throwable e) {
        return e instanceof McpError m && m.getJsonRpcError() != null && m.getJsonRpcError().code() != null
                && (m.getJsonRpcError().code() == McpSchema.ErrorCodes.INVALID_PARAMS
                        || m.getJsonRpcError().code() == McpSchema.ErrorCodes.METHOD_NOT_FOUND);
    }

    /** 现在能不能接受调用：推荐替代工具时只推荐这样的服务器。 */
    public boolean healthy(String server) {
        Upstream u = upstreams.get(server);
        return u != null && "up".equals(u.status) && u.breaker.state() != CircuitBreaker.State.OPEN;
    }

    public Optional<McpSchema.Tool> findTool(String server, String name) {
        Upstream u = upstreams.get(server);
        if (u == null) {
            return Optional.empty();
        }
        return u.exposed.stream().filter(t -> t.name().equals(name)).findFirst();
    }

    /**
     * server 名对不上时的候选：Agent 经常把很长的服务器名缩写或改写（如把 "mcp-server-git: A git MCP server" 写成
     * "mcp-server-git"）。只在已准入的工具里找：工具名在所有上游中唯一就直接用；否则按归一化后的名字互相包含来缩小范围。
     */
    public List<String> resolveServer(String server, String tool) {
        List<String> owners = upstreams.values().stream()
                .filter(u -> u.exposed.stream().anyMatch(t -> t.name().equals(tool)))
                .map(u -> u.spec.name()).sorted().toList();
        return narrowByName(server, owners);
    }

    /** 同名工具在多个上游时，按归一化后的服务器名互相包含来缩小范围；缩不出来就全部返回，交给 Agent 选。 */
    static List<String> narrowByName(String server, List<String> owners) {
        if (owners.size() <= 1) {
            return owners;
        }
        String q = normName(server);
        List<String> matched = owners.stream().filter(n -> {
            String x = normName(n);
            return !q.isEmpty() && (x.contains(q) || q.contains(x));
        }).toList();
        return matched.isEmpty() ? owners : matched;
    }

    private static String normName(String s) {
        return s == null ? "" : s.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]", "");
    }

    /** 检索服务不可用时的降级：工具名命中记 3 分，描述命中记 1 分。 */
    public List<RetrievalClient.SearchHit> keywordSearch(String query, int topK) {
        return keywordSearch(query, topK, null);
    }

    /** allowed 不为 null 时只在这些服务器里找。 */
    public List<RetrievalClient.SearchHit> keywordSearch(String query, int topK, Set<String> allowed) {
        Set<String> q = tokens(query);
        record Scored(String server, McpSchema.Tool tool, int score) {
        }
        List<Scored> scored = new ArrayList<>();
        for (Upstream u : upstreams.values()) {
            if (allowed != null && !allowed.contains(u.spec.name())) {
                continue;
            }
            for (KwEntry e : u.kw) {
                int s = 0;
                for (String w : q) {
                    s += (e.name().contains(w) ? 3 : 0) + (e.desc().contains(w) ? 1 : 0);
                }
                if (s > 0) {
                    scored.add(new Scored(u.spec.name(), e.tool(), s));
                }
            }
        }
        scored.sort(Comparator.comparingInt(Scored::score).reversed());
        List<RetrievalClient.SearchHit> out = new ArrayList<>();
        for (int i = 0; i < Math.min(topK, scored.size()); i++) {
            Scored s = scored.get(i);
            out.add(new RetrievalClient.SearchHit(s.server(), s.tool().name(), s.tool().description(),
                    s.tool().inputSchema(), i + 1));
        }
        return out;
    }

    record KwEntry(McpSchema.Tool tool, Set<String> name, Set<String> desc) {
    }

    static Set<String> tokens(String s) {
        String x = s.replaceAll("([a-z])([A-Z])", "$1 $2").toLowerCase(Locale.ROOT);
        return java.util.Arrays.stream(x.split("[^a-z0-9]+")).filter(w -> w.length() > 2).collect(Collectors.toSet());
    }

    /** 调用方能用的工具不超过 limit 个时全部返回；超过时返回空列表，改用检索。 */
    public List<RetrievalClient.SearchHit> listAll(Set<String> allowed, int limit) {
        List<RetrievalClient.SearchHit> out = new ArrayList<>();
        for (Upstream u : upstreams.values()) {
            if (allowed != null && !allowed.contains(u.spec.name())) {
                continue;
            }
            for (KwEntry e : u.kw) {
                if (out.size() == limit) {
                    return List.of();
                }
                out.add(new RetrievalClient.SearchHit(u.spec.name(), e.tool().name(), e.tool().description(), e.tool().inputSchema(),
                        out.size() + 1));
            }
        }
        return out;
    }

    public int catalogSize() {
        return upstreams.values().stream().mapToInt(u -> u.exposed.size()).sum();
    }

    public Set<String> serverNames() {
        return Set.copyOf(upstreams.keySet());
    }

    /** 全部可用工具定义按 tools/list 的形式序列化后的字符数。只在 Prometheus 抓取时计算（几百个工具约几毫秒）。 */
    public double catalogChars() {
        long n = 0;
        for (Upstream u : upstreams.values()) {
            for (McpSchema.Tool t : u.exposed) {
                try {
                    n += om.writeValueAsString(Map.of("name", t.name(), "description",
                            t.description() == null ? "" : t.description(), "inputSchema", t.inputSchema())).length();
                }
                catch (Exception e) {
                    n += t.name().length();
                }
            }
        }
        return n;
    }

    public Map<String, Object> stats() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("upstreams", upstreams.size());
        m.put("up", upstreams.values().stream().filter(u -> "up".equals(u.status)).count());
        m.put("tools", catalogSize());
        List<Map<String, Object>> list = new ArrayList<>();
        for (Upstream u : upstreams.values()) {
            Map<String, Object> x = new LinkedHashMap<>();
            x.put("name", u.spec.name());
            x.put("status", u.status);
            x.put("tools", u.tools.size());
            x.put("exposed", u.exposed.size());
            x.put("indexed", u.indexed);
            x.put("breaker", u.breaker.state().name());
            if (u.lastError != null) {
                x.put("lastError", u.lastError);
            }
            list.add(x);
        }
        m.put("detail", list);
        return m;
    }

    private void closeQuietly(Upstream u) {
        McpSyncClient c = u.client;
        u.client = null; // 先摘掉再关：关闭会让进程退出，不能被 onExit 当成故障，也不能把重连后的新连接清掉
        try {
            if (c != null) {
                c.closeGracefully();
            }
        }
        catch (Exception ignored) {
        }
    }

    @Override
    public void destroy() {
        stopping = true;
        upstreams.values().forEach(this::closeQuietly);
        if (pool != null) {
            pool.shutdownNow();
        }
        callPool.shutdownNow();
    }
}
