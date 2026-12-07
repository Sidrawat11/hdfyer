package com.hdfyer.engine.pixel

import com.hdfyer.engine.Finish
import com.hdfyer.engine.Planner
import com.hdfyer.engine.RgbImage
import com.hdfyer.engine.Span
import com.hdfyer.engine.Upscaler

/**
 * A page's strip plan as the tile engine runs it, and how its HD tiles are put together.
 *
 * The windows are exactly PixelEngine's (0.4.0): the same chunks for a page over 12 M pixels (chunkPlan), the same
 * 384-row strips down each chunk and tiles across at the page's width bucket. So the HD pixels are the same too.
 *
 *   band     one strip row: its windows across, run and placed side by side (Upscaler.placeTile), [start, end) of its
 *            chunk in source rows. Neighbouring bands overlap by 32 rows, blended in order (Upscaler.placeBand).
 *   tile     what the reader swaps in: one band's own rows, from where it starts to where the next band starts,
 *            cut to its chunk's own rows. Tiles cover the page once, top to bottom, with no overlap.
 *   deps     the bands a tile's final pixels need: its own, the one above (the blend at its top), and with the CPU
 *            finish on, any band within Finish.CONTEXT rows (the finish reads 7 rows either side).
 *
 * A tile is ready as soon as its deps are done; compose() then replays the stitch (and the finish) on just its rows,
 * the same arithmetic in the same order, so the tile equals those rows of the whole-page result byte for byte.
 */
class TilePlan(
    val width: Int,
    val height: Int,
    val bucket: Int,
    val stripHeight: Int,
    chunks: List<PixelEngine.Chunk>,
    /** The CPU finish runs on the stitched result (Exp 22): tiles then need Finish.CONTEXT rows of neighbours. */
    val finish: Boolean,
    val scale: Int = 2,
) {
    /** Strip row [g] (counted across chunks): rows [rs] of its chunk, whose rows are [lo, hi) of the page. */
    class Band(val g: Int, val lo: Int, val hi: Int, val rs: Span, val prevEnd: Int) {
        /** The page rows the band covers, [y0, y1). */
        val y0: Int get() = lo + rs.start
        val y1: Int get() = lo + rs.end
    }

    /** Tile [k] (= its band's g): source rows [y0, y1) of the page, in chunk [lo, hi); needs bands [deps]. */
    class Tile(val k: Int, val y0: Int, val y1: Int, val lo: Int, val hi: Int, val deps: IntArray)

    val cols: List<Span> = Planner.spans(width, bucket)
    val bands: List<Band>
    val tiles: List<Tile>
    private val tileByK = HashMap<Int, Tile>()

    init {
        val b = ArrayList<Band>()
        val t = ArrayList<Tile>()
        for (c in chunks) {
            val rows = Planner.spans(c.wb - c.wa, stripHeight)
            val g0 = b.size
            for ((r, rs) in rows.withIndex()) b += Band(g0 + r, c.wa, c.wb, rs, if (r > 0) rows[r - 1].end else -1)
            for (r in rows.indices) {
                val own0 = c.wa + rows[r].start
                val own1 = if (r + 1 < rows.size) c.wa + rows[r + 1].start else c.wb
                val y0 = maxOf(c.a, own0)
                val y1 = minOf(c.b, own1)
                if (y1 <= y0) continue                      // a strip of the chunk's cropped margin: no tile of its own
                // the output rows this tile's pixels read, chunk-local: its own, plus the finish's context
                val m = if (finish) Finish.CONTEXT else 0
                val ra = maxOf(0, (y0 - c.wa) * scale - m)
                val rb = minOf((c.wb - c.wa) * scale, (y1 - c.wa) * scale + m)
                val deps = rows.indices.filter { q -> rows[q].start * scale < rb && rows[q].end * scale > ra }.map { g0 + it }
                t += Tile(g0 + r, y0, y1, c.wa, c.wb, deps.toIntArray())
            }
        }
        bands = b
        tiles = t
        t.forEach { tileByK[it.k] = it }
    }

    fun tile(k: Int): Tile = tileByK.getValue(k)

    /** Windows in run order (band by band, tiles across in order), as PixelEngine.stripRegions lists them. */
    val windowCount: Int get() = bands.size * cols.size

    /**
     * Tile [t]'s 2x pixels from its deps' bands ([band] by g: (end - start) * scale rows of width * scale, RGB), as
     * the whole-page stitch and finish would make those rows. [runner] runs the finish's row bands.
     */
    fun compose(t: Tile, band: (g: Int) -> ByteArray, runner: (List<Runnable>) -> Unit): RgbImage {
        val outW = width * scale
        val rowBytes = outW * 3
        val segH = (t.hi - t.lo) * scale
        val y0 = (t.y0 - t.lo) * scale
        val y1 = (t.y1 - t.lo) * scale
        val m = if (finish) Finish.CONTEXT else 0
        val r0 = maxOf(0, y0 - m)
        val r1 = minOf(segH, y1 + m)
        val buf = ByteArray((r1 - r0) * rowBytes)
        // Upscaler.placeBand, band after band in order, on rows r0 until r1 only
        for (g in t.deps) {
            val bd = bands[g]
            val b0 = bd.rs.start * scale
            val bandH = (bd.rs.end - bd.rs.start) * scale
            val blendTo = if (bd.prevEnd >= 0) bd.prevEnd * scale else -1
            val ramp = if (blendTo > b0) blendTo - b0 else 0
            val data = band(g)
            for (row in maxOf(r0, b0) until minOf(r1, b0 + bandH)) {
                val by = row - b0
                val dst = (row - r0) * rowBytes
                val src = by * rowBytes
                if (by < ramp) {
                    val a = by.toDouble() / (ramp - 1)
                    for (i in 0 until rowBytes) buf[dst + i] = Upscaler.blend(buf[dst + i], data[src + i].toInt() and 0xFF, a)
                } else {
                    System.arraycopy(data, src, buf, dst, rowBytes)
                }
            }
        }
        val stitched = RgbImage(outW, r1 - r0, buf)
        return if (finish) Finish.applyRows(stitched, r0, segH, y0, y1, runner) else stitched
    }
}
