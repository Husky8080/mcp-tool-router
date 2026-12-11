package com.jobprep.mcprouter.policy;

import java.util.concurrent.ConcurrentHashMap;

import com.jobprep.mcprouter.config.RouterProperties.RateSpec;

/**
 * 按调用方（API Key 或会话）隔离的令牌桶限流。单机内存实现；多实例部署时换成 Redis + Lua 原子扣减。
 */
public class TokenBucketRateLimiter {

    private final RateSpec spec;

    private final ConcurrentHashMap<String, Bucket> buckets = new ConcurrentHashMap<>();

    public TokenBucketRateLimiter(RateSpec spec) {
        this.spec = spec;
    }

    public boolean tryAcquire(String principal) {
        return buckets.computeIfAbsent(principal, k -> new Bucket(spec.capacity())).tryTake(spec);
    }

    private static final class Bucket {

        private double tokens;

        private long lastNanos = System.nanoTime();

        Bucket(int capacity) {
            this.tokens = capacity;
        }

        synchronized boolean tryTake(RateSpec spec) {
            long now = System.nanoTime();
            tokens = Math.min(spec.capacity(), tokens + (now - lastNanos) / 1e9 * spec.refillPerSecond());
            lastNanos = now;
            if (tokens >= 1) {
                tokens -= 1;
                return true;
            }
            return false;
        }
    }
}
