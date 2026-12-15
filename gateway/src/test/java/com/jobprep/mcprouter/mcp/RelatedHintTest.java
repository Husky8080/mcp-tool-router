package com.jobprep.mcprouter.mcp;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

import com.jobprep.mcprouter.retrieval.RetrievalClient.SearchHit;

/** call_tool 成功后附上的“同一服务器上的其他工具”提示（router.search.related-on-call）。 */
class RelatedHintTest {

    private static SearchHit hit(String server, String name, int rank) {
        return new SearchHit(server, name, "desc of " + name, Map.of("type", "object"), rank);
    }

    @Test
    void keepsOnlyOtherToolsOnSameServerUpToK() {
        List<SearchHit> hits = List.of(hit("fs", "read_file", 1), hit("fs", "write_file", 2), hit("web", "fetch", 3),
                hit("fs", "list_dir", 4), hit("fs", "move_file", 5));
        String s = ToolHandlers.relatedHint("fs", "read_file", hits, 2, Object::toString);
        assertThat(s).startsWith("[网关提示：同一服务器上还有这些工具")
                .contains("tool=write_file").contains("tool=list_dir")
                .doesNotContain("tool=read_file").doesNotContain("tool=fetch").doesNotContain("tool=move_file");
    }

    @Test
    void returnsNullWhenNothingElseOnServer() {
        assertThat(ToolHandlers.relatedHint("fs", "read_file", List.of(hit("fs", "read_file", 1)), 3, Object::toString)).isNull();
        assertThat(ToolHandlers.relatedHint("fs", "read_file", List.of(), 3, Object::toString)).isNull();
    }

    @Test
    void longDescriptionsAndSchemasAreAbbreviated() {
        SearchHit h = new SearchHit("fs", "big", "x".repeat(1000), Map.of(), 1);
        String s = ToolHandlers.relatedHint("fs", "read_file", List.of(h), 3, o -> "y".repeat(1000));
        assertThat(s.length()).isLessThan(700);
    }
}
