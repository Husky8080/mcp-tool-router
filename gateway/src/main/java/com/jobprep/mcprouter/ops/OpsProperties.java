package com.jobprep.mcprouter.ops;

import java.util.List;

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.boot.context.properties.bind.DefaultValue;

/**
 * 故障排查场景的配置（router.ops.*），默认全部关闭，网关行为和以前一样。
 *
 * @param evidence     给每次工具结果编号、标明是否完整，并提供 submit_conclusion 核对结论。会保存工具返回的原文
 * @param evidenceFile 证据和结论的存档（JSON Lines）
 * @param approval     写操作改为人工在网页上批准；关闭时用原来的确认方式
 * @param approvalFile 审批记录（JSON Lines），重启后从这里恢复
 * @param adminKeys    审批人的密钥。和 Agent 用的 API Key 分开，Agent 不能批准自己的操作
 * @param listAllBelow 调用方能用的工具不超过这个数时，search_tools 直接全部列出，不依赖检索服务
 */
@ConfigurationProperties("router.ops")
public record OpsProperties(@DefaultValue("false") boolean evidence, @DefaultValue("logs/evidence.jsonl") String evidenceFile,
        @DefaultValue("false") boolean approval, @DefaultValue("logs/approvals.jsonl") String approvalFile,
        @DefaultValue List<String> adminKeys, @DefaultValue("0") int listAllBelow) {

    public OpsProperties {
        adminKeys = adminKeys.stream().filter(k -> !k.isBlank()).toList();
        if (approval && adminKeys.isEmpty()) {
            throw new IllegalArgumentException("开启 router.ops.approval 必须配置 router.ops.admin-keys，否则没有人能审批");
        }
    }
}
