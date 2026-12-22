package com.jobprep.mcprouter.ops;

import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

import jakarta.annotation.PreDestroy;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

/**
 * 排查进展的实时推送（SSE）：Agent 每取到一条证据、每提交一次结论，/ops.html 上马上能看到。
 *
 * <p>每个事件有递增的编号，最近 {@value #KEEP} 个留在内存里。页面断线重连时带上 Last-Event-ID，补发它之后的事件；
 * 补发和新事件可能重复一个，页面按编号去重。推送在单独的线程里做：Agent 调工具的线程只往队列里放一下，
 * 页面卡住或者网络慢，不会拖慢排查。队列满了就丢掉，页面刷新一下就能看全，排查记录本身在文件里不受影响。
 */
@Component
public class LiveFeed {

    static final int KEEP = 500;

    private static final long HEARTBEAT_SECONDS = 15;

    private final Deque<Map<String, Object>> recent = new ArrayDeque<>();

    private final AtomicLong ids = new AtomicLong();

    private final AtomicLong dropped = new AtomicLong();

    private final BlockingQueue<Map<String, Object>> outbox = new ArrayBlockingQueue<>(1000);

    private final List<SseEmitter> listeners = new CopyOnWriteArrayList<>();

    private final Thread sender;

    public LiveFeed() {
        sender = Thread.ofPlatform().daemon().name("live-feed").start(this::sendLoop);
    }

    /** 记一个事件，返回它的编号。不会阻塞。 */
    public long publish(Map<String, Object> event) {
        Map<String, Object> e;
        synchronized (recent) {
            e = new java.util.LinkedHashMap<>(event);
            e.put("id", ids.incrementAndGet());
            recent.addLast(e);
            if (recent.size() > KEEP) {
                recent.removeFirst();
            }
        }
        if (!outbox.offer(e)) {
            dropped.incrementAndGet();
        }
        return (long) e.get("id");
    }

    /** 编号大于 lastId 的事件。太早的已经不在内存里了，页面要刷新一次。 */
    public List<Map<String, Object>> since(long lastId) {
        synchronized (recent) {
            return recent.stream().filter(e -> (long) e.get("id") > lastId).toList();
        }
    }

    public SseEmitter subscribe(Long lastId) {
        SseEmitter emitter = new SseEmitter(TimeUnit.MINUTES.toMillis(30));
        emitter.onCompletion(() -> listeners.remove(emitter));
        emitter.onTimeout(() -> listeners.remove(emitter));
        emitter.onError(e -> listeners.remove(emitter));
        listeners.add(emitter);         // 先加进去再补发：中间来的新事件会重复一个，但不会漏
        try {
            for (Map<String, Object> e : since(lastId == null ? ids.get() : lastId)) {
                send(emitter, e);
            }
        }
        catch (IOException e) {
            listeners.remove(emitter);
        }
        return emitter;
    }

    public long dropped() {
        return dropped.get();
    }

    private void sendLoop() {
        while (!Thread.currentThread().isInterrupted()) {
            try {
                Map<String, Object> e = outbox.poll(HEARTBEAT_SECONDS, TimeUnit.SECONDS);
                for (SseEmitter emitter : listeners) {
                    try {
                        if (e == null) {
                            synchronized (emitter) {        // 心跳：代理不会因为太久没数据断开，也能发现页面关了
                                emitter.send(SseEmitter.event().comment("还在"));
                            }
                        }
                        else {
                            send(emitter, e);
                        }
                    }
                    catch (IOException | IllegalStateException ex) {
                        listeners.remove(emitter);
                    }
                }
            }
            catch (InterruptedException ex) {
                return;
            }
        }
    }

    private static void send(SseEmitter emitter, Map<String, Object> e) throws IOException {
        synchronized (emitter) {        // 补发和推送线程可能同时写同一个连接
            emitter.send(SseEmitter.event().id(e.get("id").toString()).name("step").data(e, MediaType.APPLICATION_JSON));
        }
    }

    @PreDestroy
    void stop() {
        sender.interrupt();
        for (SseEmitter emitter : new ArrayList<>(listeners)) {
            emitter.complete();
        }
    }
}
