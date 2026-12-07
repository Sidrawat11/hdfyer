package com.hdfyer.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PlannerTest {
    @Test
    fun spansCoverEachRowOnceOutsideOverlapsAndKeepTheWindowSize() {
        for (window in listOf(1400, 876, 100)) {
            for (length in listOf(1, 31, 99, 100, 101, 168, 169, 455, 876, 877, 1399, 1400, 1401, 2768, 2769, 5000, 30000)) {
                val spans = Planner.spans(length, window)
                assertEquals(0, spans.first().start)
                assertEquals(length, spans.last().end)
                for (s in spans) {
                    assertTrue("window inside the page or at 0", s.window >= 0 && (s.window + window <= length || length < window))
                    assertTrue("share inside its window", s.start >= s.window && s.end <= s.window + window)
                }
                for ((a, b) in spans.zipWithNext()) assertEquals("overlap", Planner.OVERLAP, a.end - b.start)
            }
        }
    }

    @Test
    fun matchesTheDesktopPlan() {
        // hdfyer/digest/strips.py at 1400 rows: starts 0, 1368, 2736; the last anchored to the bottom (5000 - 1400)
        assertEquals(listOf(Span(0, 0, 1400), Span(1368, 1368, 2768), Span(2736, 2736, 4136), Span(3600, 4104, 5000)),
            Planner.spans(5000, 1400))
        assertEquals(listOf(Span(0, 0, 455)), Planner.spans(455, 1400))
        assertEquals(listOf(Span(0, 0, 1400)), Planner.spans(1400, 1400))
        assertEquals(listOf(Span(0, 0, 876), Span(624, 844, 1500)), Planner.spans(1500, 876))
    }

    @Test
    fun reflectIsNumpys() {
        // np.pad(np.arange(4), (0, 9), mode="reflect")[4:] = 2 1 0 1 2 3 2 1 0
        assertEquals(listOf(2, 1, 0, 1, 2, 3, 2, 1, 0), (4 until 13).map { Planner.reflect(it, 4) })
        assertEquals(listOf(1, 2, 3), (-1 downTo -3).map { Planner.reflect(it, 4) })
        assertEquals(0, Planner.reflect(7, 1))
    }
}
