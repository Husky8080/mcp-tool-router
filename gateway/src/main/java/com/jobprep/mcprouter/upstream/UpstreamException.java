package com.jobprep.mcprouter.upstream;

/** 上游故障，按原因分类：网关据此决定怎么告诉 Agent（要不要重试、写操作会不会已经执行）。 */
public class UpstreamException extends RuntimeException {

    public enum Kind {
        /** 在超时时间内没有返回，可能已经执行 */
        TIMEOUT,
        /** 执行过程中上游进程退出，可能已经执行 */
        EXITED,
        /** 调用前就不在线，肯定没有执行 */
        DOWN,
        /** 熔断中，没有转发，肯定没有执行 */
        CIRCUIT_OPEN
    }

    private final Kind kind;

    private final long seconds;

    /** @param seconds TIMEOUT 时是等了多久，CIRCUIT_OPEN 时是多久后再试，其余为 0 */
    public UpstreamException(Kind kind, long seconds, String message) {
        super(message);
        this.kind = kind;
        this.seconds = seconds;
    }

    public Kind kind() {
        return kind;
    }

    public long seconds() {
        return seconds;
    }

    /** 请求有没有可能已经在上游执行：决定写操作能不能重试。 */
    public boolean mayHaveExecuted() {
        return kind == Kind.TIMEOUT || kind == Kind.EXITED;
    }
}
