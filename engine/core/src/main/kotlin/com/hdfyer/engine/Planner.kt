package com.hdfyer.engine

/**
 * One window of a fixed-size model input along one axis (rows or columns).
 * [window]: where the window starts in the page. [start] until [end]: the page rows (or columns) this window
 * contributes; its first OVERLAP of them are shared with the previous window and blended.
 */
data class Span(val window: Int, val start: Int, val end: Int)

/**
 * The desktop strip plan (hdfyer/digest/strips.py), along any axis: windows step by window - OVERLAP, the last one is
 * anchored to the far edge (it overlaps its neighbour by more, and the extra is discarded), and a page shorter than one
 * window is reflect-padded up to it. Used for rows (1400-row strips) and for columns (876-column tiles).
 */
object Planner {
    const val OVERLAP = 32

    fun spans(length: Int, window: Int, overlap: Int = OVERLAP): List<Span> {
        require(length > 0 && window > overlap) { "length $length, window $window, overlap $overlap" }
        if (length <= window) return listOf(Span(0, 0, length))
        val spans = ArrayList<Span>()
        var y = 0
        while (y + window < length) {
            spans += Span(y, y, y + window)
            y += window - overlap
        }
        spans += Span(length - window, y, length)
        return spans
    }

    /** numpy's "reflect" padding (edge not repeated) for any index, however far outside 0 until n. */
    fun reflect(i: Int, n: Int): Int {
        if (n == 1) return 0
        val period = 2 * (n - 1)
        var m = i % period
        if (m < 0) m += period
        return if (m < n) m else period - m
    }
}
