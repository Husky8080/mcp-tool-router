package com.jobprep.mcprouter.ops;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.Map;

import org.junit.jupiter.api.Test;

class LiveFeedTest {

    @Test
    void onlyTheRecentEventsAreKeptForReconnectingPages() {
        LiveFeed feed = new LiveFeed();
        try {
            for (int i = 1; i <= LiveFeed.KEEP + 100; i++) {
                assertThat(feed.publish(Map.of("n", i))).isEqualTo(i);
            }
            assertThat(feed.since(0)).hasSize(LiveFeed.KEEP).first().extracting(e -> e.get("id")).isEqualTo(101L);
            assertThat(feed.since(LiveFeed.KEEP + 98L)).extracting(e -> e.get("n")).containsExactly(LiveFeed.KEEP + 99, LiveFeed.KEEP + 100);
            assertThat(feed.since(LiveFeed.KEEP + 100L)).isEmpty();
        }
        finally {
            feed.stop();
        }
    }
}
