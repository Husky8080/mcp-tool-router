package com.jobprep.mcprouter.policy;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;

import com.jobprep.mcprouter.config.RouterProperties;
import com.jobprep.mcprouter.config.RouterProperties.Access;
import org.junit.jupiter.api.Test;

class AccessPolicyTest {

    private static AccessPolicy policy(List<Access> access) {
        return new AccessPolicy(new RouterProperties("http://x", 3000, "u.json", List.of(), null, null, 6000, true,
                "a.jsonl", 8, null, null, access, null));
    }

    private final AccessPolicy p = policy(List.of(
            new Access("key:ci", List.of("github*", "filesystem"), true),
            new Access("key:none", List.of(), false)));

    @Test
    void unlistedCallerIsUnrestricted() {
        assertThat(p.restricted("key:other")).isFalse();
        assertThat(p.allowedServers("key:other", List.of("a", "b"))).isNull();
        assertThat(p.denyReason("key:other", "anything", true)).isEmpty();
    }

    @Test
    void globMatchesWholeNameOnly() {
        assertThat(p.allowedServers("key:ci", List.of("github", "github-enterprise", "my-github", "filesystem", "filesystem2")))
                .containsExactly("github", "github-enterprise", "filesystem");
        assertThat(p.canSee("key:ci", "slack")).isFalse();
        assertThat(AccessPolicy.glob("a.b*").matcher("aXb").matches()).isFalse(); // 点按字面匹配
    }

    @Test
    void readOnlyCallerCannotCallRiskyToolsEvenOnAllowedServer() {
        assertThat(p.denyReason("key:ci", "github", false)).isEmpty();
        assertThat(p.denyReason("key:ci", "github", true)).get().asString().contains("只读");
        assertThat(p.denyReason("key:ci", "slack", false)).get().asString().contains("没有权限");
    }

    @Test
    void emptyAllowListMeansNothing() {
        assertThat(p.allowedServers("key:none", List.of("a", "b"))).isEmpty();
        assertThat(p.canSee("key:none", "a")).isFalse();
    }
}
