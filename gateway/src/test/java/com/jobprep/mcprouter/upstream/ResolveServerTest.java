package com.jobprep.mcprouter.upstream;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;

import org.junit.jupiter.api.Test;

/** Agent 经常把很长的服务器名缩写或改写，网关按工具名反查并按名字缩小范围。 */
class ResolveServerTest {

    @Test
    void singleOwnerIsReturnedAsIs() {
        assertThat(UpstreamManager.narrowByName("whatever", List.of("mcp-server-git: A git MCP server")))
                .containsExactly("mcp-server-git: A git MCP server");
    }

    @Test
    void abbreviatedNamePicksTheMatchingServer() {
        List<String> owners = List.of("Fetch MCP Server", "mcp-server-git: A git MCP server");
        assertThat(UpstreamManager.narrowByName("mcp-server-git", owners)).containsExactly("mcp-server-git: A git MCP server");
        assertThat(UpstreamManager.narrowByName("fetch", owners)).containsExactly("Fetch MCP Server");
    }

    @Test
    void ambiguousNameReturnsAllCandidates() {
        List<String> owners = List.of("Notion A", "Notion B");
        assertThat(UpstreamManager.narrowByName("notion", owners)).containsExactly("Notion A", "Notion B");
        assertThat(UpstreamManager.narrowByName("", owners)).containsExactly("Notion A", "Notion B");
    }

    @Test
    void noOwnerMeansUnknownTool() {
        assertThat(UpstreamManager.narrowByName("x", List.of())).isEmpty();
    }
}
