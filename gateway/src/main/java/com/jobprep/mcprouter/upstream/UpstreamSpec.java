package com.jobprep.mcprouter.upstream;

import java.util.List;
import java.util.Map;

/**
 * 一个上游 MCP 服务器（stdio 方式启动）。
 *
 * @param callTimeoutMs 单次调用超时，不填用 router.call.timeout-ms；本来就慢的工具（浏览器、视频处理）在这里单独放宽
 */
public record UpstreamSpec(String name, String command, List<String> args, Map<String, String> env, String description,
        Integer callTimeoutMs) {

    public UpstreamSpec {
        args = args == null ? List.of() : List.copyOf(args);
        env = env == null ? Map.of() : Map.copyOf(env);
        description = description == null ? "" : description;
    }
}
