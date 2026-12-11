package com.jobprep.mcprouter.upstream;

/**
 * 每个上游一个熔断器：连续失败 failureThreshold 次后打开，openMillis 内直接拒绝；
 * 到时间后进入半开，放行一次试探调用，成功则关闭，失败则重新打开。
 */
public class CircuitBreaker {

    public enum State { CLOSED, OPEN, HALF_OPEN }

    private final int failureThreshold;

    private final long openMillis;

    private State state = State.CLOSED;

    private int consecutiveFailures;

    private long openedAt;

    private boolean probeInFlight;

    public CircuitBreaker(int failureThreshold, long openMillis) {
        this.failureThreshold = failureThreshold;
        this.openMillis = openMillis;
    }

    public synchronized boolean allowRequest() {
        if (state == State.OPEN && System.currentTimeMillis() - openedAt >= openMillis) {
            state = State.HALF_OPEN;
            probeInFlight = false;
        }
        return switch (state) {
            case CLOSED -> true;
            case OPEN -> false;
            case HALF_OPEN -> {
                if (probeInFlight) {
                    yield false;
                }
                probeInFlight = true;
                yield true;
            }
        };
    }

    public synchronized void onSuccess() {
        consecutiveFailures = 0;
        state = State.CLOSED;
        probeInFlight = false;
    }

    public synchronized void onFailure() {
        consecutiveFailures++;
        if (state == State.HALF_OPEN || consecutiveFailures >= failureThreshold) {
            state = State.OPEN;
            openedAt = System.currentTimeMillis();
            probeInFlight = false;
        }
    }

    public synchronized State state() {
        return state;
    }
}
