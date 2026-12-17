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
 * @param search            检索策略：由网关而不是 Agent 决定是否做查询分解、最少返回几个工具
 * @param access            按调用方的工具权限；没列出的调用方不受限制
 * @param call              调用上游工具的超时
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
        @DefaultValue Guard guard,
        @DefaultValue Search search,
        @DefaultValue List<Access> access,
        @DefaultValue Call call) {

    /**
     * @param caller   调用方标识，即鉴权后的 principal，如 key:1a2b3c4d（API Key 的 SHA-256 前 8 位）
     * @param servers  允许的上游服务器名，支持 * 通配
     * @param readOnly 只读：不能调用有副作用的工具
     */
    public record Access(String caller, @DefaultValue List<String> servers, @DefaultValue("false") boolean readOnly) {
    }

    /**
     * @param timeoutMs 单次工具调用最多等多久。对面是等着回复的用户，默认 10 秒；慢工具在 upstreams.json 里用
     *                  callTimeoutMs 单独放宽
     */
    public record Call(@DefaultValue("10000") int timeoutMs) {
    }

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
    /**
     * @param decompose agent：听 Agent 传的 decompose 参数（默认）；always：每次都分解；never：从不分解
     * @param minTopK   Agent 传的 top_k 小于它时按它返回（Agent 习惯用默认的 5，多步任务常常不够）
     * @param rerankMaxInflight 同时在重排的检索请求上限，超出的请求不重排（分级降级），小于等于 0 表示不限制
     * @param relatedOnCall call_tool 成功后，在结果后面附上同一服务器上最相关的几个其他工具（0 = 关闭）。
     *                      Agent 常常只调用第一次检索到的工具，漏掉同一服务器上任务还需要的工具；网关不记会话状态，
     *                      按被调用工具自身的名字和描述在该服务器内检索
     */
    public record Search(@DefaultValue("agent") String decompose, @DefaultValue("1") int minTopK,
            @DefaultValue("3") int rerankMaxInflight, @DefaultValue("0") int relatedOnCall) {
    }

    public record Guard(@DefaultValue("enforce") String mode, @DefaultValue("logs/guard-pins.json") String pinFile,
            @DefaultValue("3") int threshold, @DefaultValue("true") boolean wrapResults,
            @DefaultValue("false") boolean llmReview) {
    }
}
