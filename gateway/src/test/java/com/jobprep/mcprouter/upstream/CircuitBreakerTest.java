package com.jobprep.mcprouter.upstream;

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.api.Test;

class CircuitBreakerTest {

    @Test
    void opensAfterConsecutiveFailures() {
        CircuitBreaker b = new CircuitBreaker(3, 60_000);
        b.onFailure();
        b.onFailure();
        assertThat(b.allowRequest()).isTrue();
        b.onFailure();
        assertThat(b.state()).isEqualTo(CircuitBreaker.State.OPEN);
        assertThat(b.allowRequest()).isFalse();
    }

    @Test
    void successResetsFailureCount() {
        CircuitBreaker b = new CircuitBreaker(2, 60_000);
        b.onFailure();
        b.onSuccess();
        b.onFailure();
        assertThat(b.state()).isEqualTo(CircuitBreaker.State.CLOSED);
    }

    @Test
    void halfOpenLetsExactlyOneProbeThrough() throws InterruptedException {
        CircuitBreaker b = new CircuitBreaker(1, 20);
        b.onFailure();
        assertThat(b.allowRequest()).isFalse();
        Thread.sleep(40);
        assertThat(b.allowRequest()).isTrue();
        assertThat(b.state()).isEqualTo(CircuitBreaker.State.HALF_OPEN);
        assertThat(b.allowRequest()).isFalse();
        b.onSuccess();
        assertThat(b.state()).isEqualTo(CircuitBreaker.State.CLOSED);
        assertThat(b.allowRequest()).isTrue();
    }

    @Test
    void failedProbeReopens() throws InterruptedException {
        CircuitBreaker b = new CircuitBreaker(5, 20);
        for (int i = 0; i < 5; i++) {
            b.onFailure();
        }
        Thread.sleep(40);
        assertThat(b.allowRequest()).isTrue();
        b.onFailure();
        assertThat(b.state()).isEqualTo(CircuitBreaker.State.OPEN);
        assertThat(b.allowRequest()).isFalse();
    }

    @Test
    void slowFailuresTripEarlierThanFastOnes() {
        CircuitBreaker b = new CircuitBreaker(5, 60_000);
        b.onFailure(UpstreamManager.SLOW_FAILURE);
        assertThat(b.state()).isEqualTo(CircuitBreaker.State.CLOSED);
        assertThat(b.retryAfterMillis()).isZero();
        b.onFailure(UpstreamManager.SLOW_FAILURE);
        assertThat(b.state()).isEqualTo(CircuitBreaker.State.OPEN);
        assertThat(b.retryAfterMillis()).isBetween(50_000L, 60_000L);
    }
}
