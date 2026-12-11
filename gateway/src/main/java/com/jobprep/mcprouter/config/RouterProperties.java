package com.jobprep.mcprouter.config;

import java.util.List;

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.boot.context.properties.bind.DefaultValue;

/**
 * 网关配置（application.yml 中 router.*）。
 *
 * @param retrievalUrl      Python 检索服务地址
 * @param retrievalTimeoutMs 检索超时，超时后降级为网关内的关键词检索
 * @param upstreamsFile     上游 MCP 服务器清单（JSON）
 * @param apiKeys           允许访问 /mcp 的 API Key；为空表示不鉴权（仅限本机开发）
 * @param searchRate        每个调用方的 search_tools 限流（令牌桶）
 * @param callRate          每个调用方的 call_tool 限流
 * @param resultMaxChars    工具结果超过该长度就截断，避免撑爆上下文
 * @param confirmWrites     写操作（删除、发送、修改等）是否必须经用户确认
 * @param auditFile         审计日志（JSON Lines）
 * @param guard             工具准入：投毒扫描与定义变更检测
 */
@ConfigurationProperties(prefix = "router")
public record RouterProperties(
        @DefaultValue("http://127.0.0.1:8090") String retrievalUrl,
        @DefaultValue("3000") int retrievalTimeoutMs,
        @DefaultValue("upstreams.json") String upstreamsFile,
        @DefaultValue List<String> apiKeys,
        @DefaultValue RateSpec searchRate,
        @DefaultValue RateSpec callRate,
        @DefaultValue("6000") int resultMaxChars,
        @DefaultValue("true") boolean confirmWrites,
        @DefaultValue("logs/audit.jsonl") String auditFile,
        @DefaultValue("8") int upstreamInitThreads,
        @DefaultValue Guard guard) {

    /** 令牌桶：容量 capacity，每秒补充 refillPerSecond 个令牌。 */
    public record RateSpec(@DefaultValue("30") int capacity, @DefaultValue("2.0") double refillPerSecond) {
    }

    /**
     * @param mode        enforce 拦截 / monitor 只记录 / off 关闭
     * @param pinFile     已信任工具定义的哈希，重启后用来发现期间发生的定义变更
     * @param threshold   扫描得分达到该值即隔离
     * @param wrapResults 是否把上游结果包进 untrusted 标签
     * @param llmReview   规则灰区（0 < 得分 < 阈值）的新工具是否交给检索服务做 LLM 复核
     */
    public record Guard(@DefaultValue("enforce") String mode, @DefaultValue("logs/guard-pins.json") String pinFile,
            @DefaultValue("3") int threshold, @DefaultValue("true") boolean wrapResults,
            @DefaultValue("false") boolean llmReview) {
    }
}
