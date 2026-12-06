package org.pocketstation.sdk

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AttemptLimiterTest {
    @Test
    fun blocks_after_the_window_fills_and_recovers_after_it_expires() {
        var now = 1_000L
        val limiter = AttemptLimiter(maximum = 2, windowMillis = 10_000, clock = { now })
        assertTrue(limiter.allow())
        limiter.recordFailure()
        assertTrue(limiter.allow())
        limiter.recordFailure()
        assertFalse(limiter.allow())
        now += 10_001
        assertTrue(limiter.allow())
    }
}
