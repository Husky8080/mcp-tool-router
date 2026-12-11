package com.jobprep.mcprouter.audit;

import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.jobprep.mcprouter.config.RouterProperties;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

/**
 * 异步审计日志：请求线程只把事件放进有界队列（满了就丢弃并计数，绝不阻塞调用），后台线程批量写 JSON Lines。
 * 默认只记录元数据（工具名、参数摘要、耗时、结果大小），不落原始参数和结果，避免泄露用户数据。
 * 生产环境可把后台线程换成投递 MQ，再由消费者写 MySQL。
 */
@Component
public class AuditLogger {

    private static final Logger log = LoggerFactory.getLogger(AuditLogger.class);

    private final BlockingQueue<Map<String, Object>> queue = new ArrayBlockingQueue<>(10_000);

    private final AtomicLong dropped = new AtomicLong();

    private final AtomicLong written = new AtomicLong();

    private final RouterProperties props;

    private final ObjectMapper om;

    private volatile boolean running = true;

    private Thread worker;

    public AuditLogger(RouterProperties props, ObjectMapper om) {
        this.props = props;
        this.om = om;
    }

    public void log(Map<String, Object> event) {
        if (!queue.offer(event)) {
            dropped.incrementAndGet();
        }
    }

    @PostConstruct
    void start() throws Exception {
        Path file = Path.of(props.auditFile());
        if (file.getParent() != null) {
            Files.createDirectories(file.getParent());
        }
        worker = new Thread(() -> {
            try (BufferedWriter w = Files.newBufferedWriter(file, StandardCharsets.UTF_8, StandardOpenOption.CREATE,
                    StandardOpenOption.APPEND)) {
                List<Map<String, Object>> batch = new ArrayList<>();
                while (running || !queue.isEmpty()) {
                    Map<String, Object> first = queue.poll(500, TimeUnit.MILLISECONDS);
                    if (first == null) {
                        continue;
                    }
                    batch.add(first);
                    queue.drainTo(batch, 500);
                    for (Map<String, Object> e : batch) {
                        w.write(om.writeValueAsString(e));
                        w.newLine();
                    }
                    w.flush();
                    written.addAndGet(batch.size());
                    batch.clear();
                }
            }
            catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            catch (Exception e) {
                log.error("audit writer stopped", e);
            }
        }, "audit-writer");
        worker.setDaemon(true);
        worker.start();
    }

    @PreDestroy
    void stop() throws InterruptedException {
        running = false;
        if (worker != null) {
            worker.join(3000);
        }
    }

    public Map<String, Long> stats() {
        return Map.of("written", written.get(), "dropped", dropped.get(), "queued", (long) queue.size());
    }
}
