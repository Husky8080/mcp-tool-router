package com.jobprep.mcprouter.web;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.Set;

import com.jobprep.mcprouter.config.RouterProperties;
import com.jobprep.mcprouter.ops.OpsProperties;
import jakarta.servlet.FilterChain;
import jakarta.servlet.ServletException;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.stereotype.Component;
import org.springframework.web.filter.OncePerRequestFilter;

/**
 * /mcp 与 /admin 的鉴权：Authorization: Bearer &lt;key&gt; 或 X-API-Key。
 * 通过后把调用方标识（Key 的哈希前缀，不记录明文）放进请求属性，供限流和审计使用。
 */
@Component
public class ApiKeyFilter extends OncePerRequestFilter {

    public static final String PRINCIPAL_ATTR = "mcp.principal";

    private final Set<String> keys;

    /** 审批人的密钥：只能访问 /admin，不能当 Agent 用；配置了它，Agent 的 Key 就不能访问 /admin */
    private final Set<String> adminKeys;

    public ApiKeyFilter(RouterProperties props, OpsProperties ops) {
        this.adminKeys = Set.copyOf(ops.adminKeys());
        this.keys = props.apiKeys().stream().filter(k -> k != null && !k.isBlank()).collect(java.util.stream.Collectors.toUnmodifiableSet());
    }

    @Override
    protected boolean shouldNotFilter(HttpServletRequest request) {
        String uri = request.getRequestURI();
        return !(uri.startsWith("/mcp") || uri.startsWith("/admin"));
    }

    @Override
    protected void doFilterInternal(HttpServletRequest req, HttpServletResponse resp, FilterChain chain)
            throws ServletException, IOException {
        Set<String> keys = !adminKeys.isEmpty() && req.getRequestURI().startsWith("/admin") ? adminKeys : this.keys;
        if (keys.isEmpty()) {
            req.setAttribute(PRINCIPAL_ATTR, "local:" + req.getRemoteAddr());
            chain.doFilter(req, resp);
            return;
        }
        String key = req.getHeader("X-API-Key");
        String auth = req.getHeader("Authorization");
        if (key == null && auth != null && auth.startsWith("Bearer ")) {
            key = auth.substring(7).trim();
        }
        if (key == null || !keys.contains(key)) {
            resp.setStatus(HttpServletResponse.SC_UNAUTHORIZED);
            resp.setContentType("application/json");
            resp.getWriter().write("{\"error\":\"invalid or missing API key\"}");
            return;
        }
        req.setAttribute(PRINCIPAL_ATTR, "key:" + sha256(key).substring(0, 8));
        chain.doFilter(req, resp);
    }

    private static String sha256(String s) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(s.getBytes(StandardCharsets.UTF_8)));
        }
        catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }
}
