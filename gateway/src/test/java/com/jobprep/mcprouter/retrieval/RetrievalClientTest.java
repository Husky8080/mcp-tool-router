package com.jobprep.mcprouter.retrieval;

import static org.assertj.core.api.Assertions.assertThat;

import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executors;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.jobprep.mcprouter.config.RouterProperties;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

/** 分级降级：同时在重排的请求达到上限后，新请求带 rerank=false。用一个慢的假检索服务制造并发。 */
class RetrievalClientTest {

    private HttpServer server;

    private final List<Boolean> rerankFlags = Collections.synchronizedList(new ArrayList<>());

    private RetrievalClient client(int maxInflight) throws Exception {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.setExecutor(Executors.newFixedThreadPool(16));
        ObjectMapper om = new ObjectMapper();
        server.createContext("/v1/search", ex -> {
            var body = om.readTree(ex.getRequestBody());
            rerankFlags.add(body.get("rerank").asBoolean());
            try {
                Thread.sleep(400);
            }
            catch (InterruptedException ignored) {
            }
            byte[] out = "{\"tools\":[],\"subqueries\":[]}".getBytes(StandardCharsets.UTF_8);
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        server.start();
        RouterProperties p = new RouterProperties("http://127.0.0.1:" + server.getAddress().getPort(), 3000, "u.json",
                List.of(), null, null, 6000, true, "a.jsonl", 1, null, new RouterProperties.Search("agent", 1, maxInflight, 0),
                List.of());
        return new RetrievalClient(p, om);
    }

    @AfterEach
    void stop() {
        if (server != null) {
            server.stop(0);
        }
    }

    private List<RetrievalClient.SearchResult> burst(RetrievalClient c, int n) {
        var fs = new ArrayList<CompletableFuture<RetrievalClient.SearchResult>>();
        var pool = Executors.newFixedThreadPool(n);
        for (int i = 0; i < n; i++) {
            fs.add(CompletableFuture.supplyAsync(() -> c.search("q", 5, false), pool));
        }
        return fs.stream().map(CompletableFuture::join).toList();
    }

    @Test
    void requestsBeyondRerankLimitSkipRerank() throws Exception {
        RetrievalClient c = client(2);
        List<RetrievalClient.SearchResult> rs = burst(c, 6);
        assertThat(rs.stream().filter(RetrievalClient.SearchResult::reranked).count()).isEqualTo(2);
        assertThat(rerankFlags.stream().filter(b -> b).count()).isEqualTo(2);
        assertThat(c.rerankInFlight()).isZero();              // 计数在 finally 里归还
        assertThat(c.search("q", 5, false).reranked()).isTrue(); // 空闲后恢复重排
    }

    @Test
    void nonPositiveLimitMeansAlwaysRerank() throws Exception {
        RetrievalClient c = client(0);
        assertThat(burst(c, 4)).allMatch(RetrievalClient.SearchResult::reranked);
    }
}
