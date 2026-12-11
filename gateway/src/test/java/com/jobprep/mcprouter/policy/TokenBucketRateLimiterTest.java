package com.jobprep.mcprouter.policy;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

import com.jobprep.mcprouter.config.RouterProperties.RateSpec;
import org.junit.jupiter.api.Test;

class TokenBucketRateLimiterTest {

    @Test
    void allowsBurstUpToCapacityThenRejects() {
        TokenBucketRateLimiter l = new TokenBucketRateLimiter(new RateSpec(3, 0.0));
        assertThat(l.tryAcquire("k")).isTrue();
        assertThat(l.tryAcquire("k")).isTrue();
        assertThat(l.tryAcquire("k")).isTrue();
        assertThat(l.tryAcquire("k")).isFalse();
    }

    @Test
    void bucketsAreIsolatedPerCaller() {
        TokenBucketRateLimiter l = new TokenBucketRateLimiter(new RateSpec(1, 0.0));
        assertThat(l.tryAcquire("alice")).isTrue();
        assertThat(l.tryAcquire("alice")).isFalse();
        assertThat(l.tryAcquire("bob")).isTrue();
    }

    @Test
    void refillsOverTime() throws InterruptedException {
        TokenBucketRateLimiter l = new TokenBucketRateLimiter(new RateSpec(1, 200.0));
        assertThat(l.tryAcquire("k")).isTrue();
        assertThat(l.tryAcquire("k")).isFalse();
        Thread.sleep(30);
        assertThat(l.tryAcquire("k")).isTrue();
    }

    @Test
    void concurrentCallersNeverExceedCapacity() throws Exception {
        TokenBucketRateLimiter l = new TokenBucketRateLimiter(new RateSpec(50, 0.0));
        AtomicInteger granted = new AtomicInteger();
        try (ExecutorService pool = Executors.newFixedThreadPool(16)) {
            for (int i = 0; i < 500; i++) {
                pool.submit(() -> {
                    if (l.tryAcquire("shared")) {
                        granted.incrementAndGet();
                    }
                });
            }
        }
        assertThat(granted.get()).isEqualTo(50);
    }
}
