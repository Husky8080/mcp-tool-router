package com.jobprep.mcprouter.mcp;

import java.time.Duration;
import java.util.Map;

import com.jobprep.mcprouter.web.ApiKeyFilter;
import io.modelcontextprotocol.common.McpTransportContext;
import io.modelcontextprotocol.json.McpJsonDefaults;
import io.modelcontextprotocol.server.McpServer;
import io.modelcontextprotocol.server.McpSyncServer;
import io.modelcontextprotocol.server.transport.HttpServletStreamableServerTransportProvider;
import io.modelcontextprotocol.spec.McpSchema;
import org.springframework.boot.web.servlet.ServletRegistrationBean;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/** 用 MCP 官方 Java SDK 的 Streamable HTTP 传输，在 /mcp 上提供 MCP 服务。 */
@Configuration
public class McpServerConfig {

    @Bean
    public HttpServletStreamableServerTransportProvider mcpTransport() {
        return HttpServletStreamableServerTransportProvider.builder()
                .jsonMapper(McpJsonDefaults.getMapper())
                .mcpEndpoint("/mcp")
                .keepAliveInterval(Duration.ofSeconds(30))
                // 把鉴权过滤器算出的调用方标识带进 MCP 请求上下文，供限流和审计使用
                .contextExtractor(req -> {
                    Object p = req.getAttribute(ApiKeyFilter.PRINCIPAL_ATTR);
                    return McpTransportContext.create(Map.of(ApiKeyFilter.PRINCIPAL_ATTR, p == null ? "anonymous" : p));
                })
                .build();
    }

    @Bean
    public ServletRegistrationBean<HttpServletStreamableServerTransportProvider> mcpServlet(
            HttpServletStreamableServerTransportProvider transport) {
        ServletRegistrationBean<HttpServletStreamableServerTransportProvider> bean =
                new ServletRegistrationBean<>(transport, "/mcp", "/mcp/*");
        bean.setAsyncSupported(true);
        bean.setLoadOnStartup(1);
        return bean;
    }

    @Bean(destroyMethod = "closeGracefully")
    public McpSyncServer mcpServer(HttpServletStreamableServerTransportProvider transport, ToolHandlers handlers) {
        return McpServer.sync(transport)
                .serverInfo("mcp-tool-router", "0.1.0")
                .instructions("这个服务器把很多 MCP 服务器的工具聚合在一起。需要某种能力时先调用 search_tools 描述任务，"
                        + "再用 call_tool 调用返回的工具；多步任务可以多次检索。")
                .capabilities(McpSchema.ServerCapabilities.builder().tools(true).build())
                .requestTimeout(Duration.ofSeconds(120))
                .tools(handlers.specs())
                .build();
    }
}
