package com.jobprep.mcprouter.upstream;

import java.util.List;
import java.util.Map;

/** 一个上游 MCP 服务器（stdio 方式启动）。 */
public record UpstreamSpec(String name, String command, List<String> args, Map<String, String> env, String description) {

    public UpstreamSpec {
        args = args == null ? List.of() : List.copyOf(args);
        env = env == null ? Map.of() : Map.copyOf(env);
        description = description == null ? "" : description;
    }
}
