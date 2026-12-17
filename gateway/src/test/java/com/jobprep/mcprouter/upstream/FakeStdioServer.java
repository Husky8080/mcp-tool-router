package com.jobprep.mcprouter.upstream;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

/** 最小的 stdio MCP 服务器，作为子进程启动：工具名就是故障类型（ok / hang / crash / bad_params）。 */
public final class FakeStdioServer {

    public static void main(String[] args) throws Exception {
        ObjectMapper om = new ObjectMapper();
        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        for (String line; (line = in.readLine()) != null;) {
            JsonNode m = om.readTree(line);
            if (!m.has("id")) {
                continue;
            }
            String result = switch (m.path("method").asText()) {
                case "initialize" -> "\"result\":{\"protocolVersion\":" + m.path("params").path("protocolVersion")
                        + ",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"fake\",\"version\":\"1\"}}";
                case "tools/list" -> "\"result\":{\"tools\":[" + tool("ok") + "," + tool("hang") + "," + tool("crash") + ","
                        + tool("bad_params") + "]}";
                case "tools/call" -> switch (m.path("params").path("name").asText()) {
                    case "hang" -> null;
                    case "crash" -> {
                        Runtime.getRuntime().halt(1);
                        yield null;
                    }
                    case "bad_params" -> "\"error\":{\"code\":-32602,\"message\":\"missing argument city\"}";
                    default -> "\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"done\"}],\"isError\":false}";
                };
                default -> "\"result\":{}";
            };
            if (result != null) {
                System.out.println("{\"jsonrpc\":\"2.0\",\"id\":" + m.get("id") + "," + result + "}");
                System.out.flush();
            }
        }
    }

    private static String tool(String name) {
        return "{\"name\":\"" + name + "\",\"description\":\"fake " + name + "\",\"inputSchema\":{\"type\":\"object\"}}";
    }
}
