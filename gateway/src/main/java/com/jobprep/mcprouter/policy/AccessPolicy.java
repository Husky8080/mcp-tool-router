package com.jobprep.mcprouter.policy;

import java.util.Arrays;
import java.util.Collection;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import com.jobprep.mcprouter.config.RouterProperties;
import org.springframework.stereotype.Component;

/**
 * 按调用方的工具权限（router.access）。
 * <ul>
 * <li>列出的调用方只能检索和调用匹配 servers 的上游（支持 * 通配）。检索时把允许的服务器名下推给检索服务，返回前再过滤一遍兜底。</li>
 * <li>read-only 的调用方不能调用有副作用的工具，即使用户确认了也不行（比如给 CI 机器人或只读看板用的 Key）。</li>
 * <li>没列出的调用方不受限制，和加这个功能之前的行为一致。</li>
 * </ul>
 * 调用方标识就是鉴权后的 principal，形如 key:1a2b3c4d（API Key 的 SHA-256 前 8 位，配置里不出现明文 Key）。
 */
@Component
public class AccessPolicy {

    record Rule(List<Pattern> servers, boolean readOnly) {

        boolean allows(String server) {
            return server != null && servers.stream().anyMatch(p -> p.matcher(server).matches());
        }
    }

    private final Map<String, Rule> rules;

    public AccessPolicy(RouterProperties props) {
        this.rules = props.access().stream().collect(Collectors.toUnmodifiableMap(RouterProperties.Access::caller,
                a -> new Rule(a.servers().stream().map(AccessPolicy::glob).toList(), a.readOnly()), (a, b) -> b));
    }

    static Pattern glob(String g) {
        return Pattern.compile(Arrays.stream(g.split("\\*", -1)).map(Pattern::quote).collect(Collectors.joining(".*")));
    }

    public boolean restricted(String caller) {
        return rules.containsKey(caller);
    }

    /** 允许该调用方看到的服务器名；null 表示不限制。 */
    public Set<String> allowedServers(String caller, Collection<String> all) {
        Rule r = rules.get(caller);
        if (r == null) {
            return null;
        }
        return all.stream().filter(r::allows).collect(Collectors.toCollection(LinkedHashSet::new));
    }

    public boolean canSee(String caller, String server) {
        Rule r = rules.get(caller);
        return r == null || r.allows(server);
    }

    /** 不允许调用时返回给 Agent 的原因。只按配置的规则判断，不透露没权限的服务器是否存在。 */
    public Optional<String> denyReason(String caller, String server, boolean risky) {
        Rule r = rules.get(caller);
        if (r == null) {
            return Optional.empty();
        }
        if (!r.allows(server)) {
            return Optional.of("当前调用方没有权限使用服务器 \"" + server + "\" 的工具，请用 search_tools 返回的工具。");
        }
        if (risky && r.readOnly()) {
            return Optional.of("当前调用方是只读权限，不能调用有副作用的工具（" + server + "）。");
        }
        return Optional.empty();
    }
}
