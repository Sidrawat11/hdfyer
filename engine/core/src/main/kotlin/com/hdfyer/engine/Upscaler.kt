package com.hdfyer.engine

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.Future

/** An RGB page, 3 bytes per pixel, row-major. */
class RgbImage(val width: Int, val height: Int, val data: ByteArray = ByteArray(width * height * 3))

/** A model with one fixed input shape: NHWC float RGB in [0, 1], inputHeight x inputWidth in, scale times that out. */
interface StripModel {
    val inputHeight: Int
    val inputWidth: Int
    val scale: Int
    fun run(input: FloatBuffer, output: FloatBuffer)

    // Where the last run's time went, in ms, for models that can tell (-1: unknown). run() as a whole is what the
    // stitcher times; these split it into the accelerator call itself and the CPU steps around it (INT8 models:
    // quantising the strip in, dequantising and interleaving it out), so "model time" isn't mistaken for NPU time.
    val lastInvokeMs: Long get() = -1
    val lastQuantizeMs: Long get() = -1
    val lastDequantizeMs: Long get() = -1
}

class CancelledException : Exception("cancelled")

/**
 * A StripModel whose run can be cut into its three parts, so the stitcher can overlap them across strips (see
 * Upscaler.upscalePipelined): [prepare] (CPU: the strip's floats into the model's input buffer of [slot]), [invoke]
 * (the accelerator, on the slot's buffers) and [unpack] (CPU: the slot's output buffer into floats, as run() writes
 * them). [slots] independent sets of model buffers let a strip be prepared and another unpacked while a third runs.
 * prepare and unpack each have their own scratch: one thread may prepare while another unpacks, but not two of each.
 */
interface PipelinedStripModel : StripModel {
    val slots: Int
    fun prepare(slot: Int, input: FloatBuffer)
    fun invoke(slot: Int)
    fun unpack(slot: Int, output: FloatBuffer)
}

/**
 * Strip planner + stitcher around a [StripModel]: cuts a page into fixed-size windows (Planner: strips down, tiles
 * across), runs each, and stitches the outputs back into the 2x page with the desktop's blend (hdfyer/digest/stitch.py):
 * each overlap is a linear ramp from the earlier window to the later one. Strips are blended down exactly as the desktop
 * does (truncated to uint8). Tiles, which the desktop does not have, are blended across first, into a band per strip,
 * and rounded rather than truncated, so a corner blended both ways loses no more than the desktop's one truncation. The model output is rounded to uint8 first, as the desktop does
 * for this model (round_output). Not thread-safe: one Upscaler per model, used from the model's thread. The copies
 * into and out of the model's buffers are split by rows over [runner] (the CPU pool): done serially they cost more
 * than the model itself (~0.6 s of copying per strip against ~0.58 s of GPU on the Tab S10+).
 */
class Upscaler(
    private val model: StripModel,
    private val runner: (List<Runnable>) -> Unit = { tasks -> tasks.forEach { it.run() } },
    private val parts: Int = 4,
) {
    private val inH = model.inputHeight
    private val inW = model.inputWidth
    private val s = model.scale
    private val input = ByteBuffer.allocateDirect(inH * inW * 3 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val output = ByteBuffer.allocateDirect(inH * s * inW * s * 3 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val inRows = Array(parts) { FloatArray(inW * 3) }
    private val outRows = Array(parts) { FloatArray(inW * s * 3) }
    private val colMap = IntArray(inW)

    /** Runs body(part, from, to) over 0 until n split into [parts] contiguous ranges, through the runner. */
    private inline fun split(n: Int, crossinline body: (part: Int, from: Int, to: Int) -> Unit) {
        val step = (n + parts - 1) / parts
        runner((0 until parts).mapNotNull { k ->
            val from = k * step
            val to = minOf(n, from + step)
            if (from < to) Runnable { body(k, from, to) } else null
        })
    }

    class Plan(val rows: List<Span>, val cols: List<Span>) {
        val count: Int get() = rows.size * cols.size
    }

    fun plan(width: Int, height: Int) = Plan(Planner.spans(height, inH), Planner.spans(width, inW))

    /**
     * The stitched 2x page, before the finish. [checkpoint] runs before every model run: it may block (the engine's
     * pause) or throw CancelledException to stop the page there. [onStrip] is called
     * after each with (runs done, runs in total, milliseconds for this run including its input and output copies,
     * milliseconds of those in the model itself).
     */
    fun upscale(
        img: RgbImage,
        checkpoint: () -> Unit = {},
        onStrip: (done: Int, total: Int, ms: Long, modelMs: Long) -> Unit = { _, _, _, _ -> },
    ): RgbImage {
        val plan = plan(img.width, img.height)
        val outW = img.width * s
        val page = RgbImage(outW, img.height * s)
        var done = 0
        for ((k, rs) in plan.rows.withIndex()) {
            val bandH = (rs.end - rs.start) * s
            val band = ByteArray(bandH * outW * 3)
            for ((j, cs) in plan.cols.withIndex()) {
                checkpoint()
                val t0 = System.nanoTime()
                fill(img, rs.window, cs.window)
                input.rewind()
                output.rewind()
                val m0 = System.nanoTime()
                model.run(input, output)
                val modelMs = (System.nanoTime() - m0) / 1_000_000
                placeTile(band, bandH, outW, rs, cs, if (j > 0) plan.cols[j - 1].end * s else -1)
                done++
                onStrip(done, plan.count, (System.nanoTime() - t0) / 1_000_000, modelMs)
            }
            placeBand(page, band, bandH, outW, rs.start * s, if (k > 0) plan.rows[k - 1].end * s else -1)
        }
        return page
    }

    // ---------------------------------------------------------------- the pipeline (PipelinedStripModel only)

    /** Where one strip's time went in the pipeline, in ms: preparing it (window copy + quantise), the accelerator
     *  call, and unpacking it (dequantise + interleave + placing it into the page). */
    class Stage(val prepMs: Long, val invokeMs: Long, val unpackMs: Long)

    /** A page whose accelerator work is all done: [page] completes once its last strips are unpacked, at [doneNanos]
     *  (System.nanoTime(); 0 until then): the page's own completion time, however late the caller collects it. */
    class Pipelined(val page: Future<RgbImage>, val stages: Array<Stage?>, val count: Int) {
        @Volatile var doneNanos = 0L
            internal set
    }

    // One thread each for preparing and for unpacking: the model's and this Upscaler's scratch for each side is then
    // only ever used by one thread. They still fan out over [runner] (and the model's own pool) inside.
    private val prepExec by lazy { Executors.newSingleThreadExecutor { r -> Thread(r, "hdfyer-prep").apply { isDaemon = true } } }
    private val unpackExec by lazy { Executors.newSingleThreadExecutor { r -> Thread(r, "hdfyer-unpack").apply { isDaemon = true } } }
    private var slotCounter = 0                      // caller (model) thread only: the next slot, across pages
    private var slotBusy: Array<Future<*>?>? = null  // per slot: the unpack still reading its output buffer

    /**
     * upscale(), pipelined: while the accelerator runs strip n (on the caller's thread, one call at a time), strip
     * n + 1 is prepared on the prep thread and strip n - 1 is unpacked into the page on the unpack thread. The NPU
     * then waits only for the longer of the two CPU sides, not their sum. Buffers rotate over the model's slots; a
     * slot's NPU call waits until the unpack that last read that slot's output is done.
     *
     * Same arithmetic in the same order as upscale(): strips are unpacked strictly in order on one thread, so every
     * blend sees the same earlier values, and the page is byte for byte the same.
     *
     * Returns once the last accelerator call is done (so the caller can start the next page's strips while this
     * page's last ones unpack); the page itself arrives in [Pipelined.page]. [checkpoint] runs before every
     * accelerator call (pause; CancelledException stops the page there, after letting in-flight stages finish).
     */
    fun upscalePipelined(img: RgbImage, checkpoint: () -> Unit = {}): Pipelined {
        val m = model as PipelinedStripModel
        val plan = plan(img.width, img.height)
        val outW = img.width * s
        val page = RgbImage(outW, img.height * s)
        val tiles = plan.rows.indices.flatMap { k -> plan.cols.indices.map { j -> k to j } }
        val n = tiles.size
        val busy = slotBusy ?: arrayOfNulls<Future<*>>(m.slots).also { slotBusy = it }
        val slotOf = IntArray(n) { (slotCounter + it) % m.slots }
        slotCounter = (slotCounter + n) % m.slots
        val bands = arrayOfNulls<ByteArray>(plan.rows.size)
        val prepMs = LongArray(n)
        val invokeMs = LongArray(n)
        val stages = arrayOfNulls<Stage>(n)
        val failure = java.util.concurrent.atomic.AtomicReference<Throwable?>(null)
        val submitted = ArrayList<Future<*>>()

        fun prep(i: Int): Future<*> = prepExec.submit {
            val t0 = System.nanoTime()
            val (k, j) = tiles[i]
            fill(img, plan.rows[k].window, plan.cols[j].window)
            m.prepare(slotOf[i], input)
            prepMs[i] = (System.nanoTime() - t0) / 1_000_000
        }.also { submitted += it }

        fun await(f: Future<*>) = try { f.get() } catch (e: ExecutionException) { throw e.cause ?: e }

        var nextPrep = prep(0)
        try {
            for (i in 0 until n) {
                await(nextPrep)                                   // strip i's input is in its slot
                if (i + 1 < n) nextPrep = prep(i + 1)             // ... and strip i + 1 is prepared during its run
                checkpoint()
                val slot = slotOf[i]
                busy[slot]?.let { await(it) }                     // the slot's output was unpacked
                val t0 = System.nanoTime()
                m.invoke(slot)
                invokeMs[i] = (System.nanoTime() - t0) / 1_000_000
                val (k, j) = tiles[i]
                busy[slot] = unpackExec.submit {
                    if (failure.get() != null) return@submit
                    try {
                        val u0 = System.nanoTime()
                        m.unpack(slot, output)
                        val rs = plan.rows[k]
                        val bandH = (rs.end - rs.start) * s
                        val band = bands[k] ?: ByteArray(bandH * outW * 3).also { bands[k] = it }
                        placeTile(band, bandH, outW, rs, plan.cols[j], if (j > 0) plan.cols[j - 1].end * s else -1)
                        if (j == plan.cols.lastIndex) {
                            placeBand(page, band, bandH, outW, rs.start * s, if (k > 0) plan.rows[k - 1].end * s else -1)
                            bands[k] = null
                        }
                        stages[i] = Stage(prepMs[i], invokeMs[i], (System.nanoTime() - u0) / 1_000_000)
                    } catch (e: Throwable) {
                        failure.compareAndSet(null, e)
                    }
                }.also { submitted += it }
            }
        } catch (e: Throwable) {
            // in-flight stages still use the model's buffers: let them finish before the caller may close the model
            submitted.forEach { runCatching { it.get() } }
            throw e
        }
        // queued behind every unpack of this page on the same thread: done when the page is. The task is made before
        // it is queued, and queued only once `piped` exists: a fast page used to reach `piped` before it was assigned.
        lateinit var piped: Pipelined
        val result = java.util.concurrent.FutureTask(Callable { failure.get()?.let { throw it }; piped.doneNanos = System.nanoTime(); page })
        piped = Pipelined(result, stages, n)
        unpackExec.execute(result)
        return piped
    }

    // ---------------------------------------------------------------- one window at a time (the tile engine)

    /** Whether the model can be run in its three parts (prepWindow / invokeSlot / unpackWindow). */
    val pipelined: Boolean get() = model is PipelinedStripModel

    /** The next slot in the rotation (caller thread only), as upscalePipelined() takes them. */
    fun nextSlot(): Int {
        val m = model as PipelinedStripModel
        if (slotBusy == null) slotBusy = arrayOfNulls(m.slots)
        return slotCounter.also { slotCounter = (slotCounter + 1) % m.slots }
    }

    /** On the prep thread: the window (rows [lo, hi) of [img], see fillRange) into [slot]'s input. Returns its ms. */
    fun prepWindow(slot: Int, img: RgbImage, lo: Int, hi: Int, wy: Int, wx: Int): Future<Long> = prepExec.submit(Callable {
        val t0 = System.nanoTime()
        fillRange(img, lo, hi, wy, wx)
        (model as PipelinedStripModel).prepare(slot, input)
        (System.nanoTime() - t0) / 1_000_000
    })

    /** On the caller's (model) thread: the accelerator on [slot], once the unpack that last read its output is done. */
    fun invokeSlot(slot: Int): Long {
        slotBusy!![slot]?.let { try { it.get() } catch (e: ExecutionException) { /* that window's own failure */ } }
        val t0 = System.nanoTime()
        (model as PipelinedStripModel).invoke(slot)
        return (System.nanoTime() - t0) / 1_000_000
    }

    /**
     * On the unpack thread, in call order: [slot]'s output placed into [band] (the strip row's 2x band, [bandH] rows of
     * [outW]) exactly as upscale() places it, then [done] with the unpack's ms (or [failed]).
     */
    fun unpackWindow(slot: Int, band: ByteArray, bandH: Int, outW: Int, rs: Span, cs: Span, blendTo: Int,
                     done: (unpackMs: Long) -> Unit, failed: (Throwable) -> Unit): Future<*> =
        unpackExec.submit {
            try {
                val u0 = System.nanoTime()
                (model as PipelinedStripModel).unpack(slot, output)
                placeTile(band, bandH, outW, rs, cs, blendTo)
                done((System.nanoTime() - u0) / 1_000_000)
            } catch (e: Throwable) {
                failed(e)
            }
        }.also { slotBusy!![slot] = it }

    /** Serial models: one window run and placed into its band on the caller's thread. Returns (run ms, model ms). */
    fun runWindow(img: RgbImage, lo: Int, hi: Int, rs: Span, cs: Span, band: ByteArray, bandH: Int, outW: Int, blendTo: Int): LongArray {
        val t0 = System.nanoTime()
        fillRange(img, lo, hi, rs.window, cs.window)
        input.rewind()
        output.rewind()
        val m0 = System.nanoTime()
        model.run(input, output)
        val modelMs = (System.nanoTime() - m0) / 1_000_000
        placeTile(band, bandH, outW, rs, cs, blendTo)
        return longArrayOf((System.nanoTime() - t0) / 1_000_000, modelMs)
    }

    /** Waits until every prep and unpack queued so far has run (before the model may be closed). */
    fun drain() {
        if (slotBusy == null) return
        runCatching { prepExec.submit {}.get() }
        runCatching { unpackExec.submit {}.get() }
    }

    /** Stops the pipeline's threads (the model is being closed). */
    fun close() {
        if (slotBusy != null) {
            prepExec.shutdown()
            unpackExec.shutdown()
        }
    }

    /** The window at (wy, wx), reflect-padded where it runs off the page, as floats in [0, 1]. */
    private fun fill(img: RgbImage, wy: Int, wx: Int) = fillRange(img, 0, img.height, wy, wx)

    /**
     * fill() for a window of rows [lo, hi) of [img], as if those rows were the whole image: [wy] counts from [lo],
     * and rows reflect inside [lo, hi). A chunk of a tall page, without copying it out first.
     */
    private fun fillRange(img: RgbImage, lo: Int, hi: Int, wy: Int, wx: Int) {
        val w = img.width
        val d = img.data
        for (c in 0 until inW) colMap[c] = Planner.reflect(wx + c, w) * 3
        split(inH) { part, from, to ->
            val buf = input.duplicate()
            val inRow = inRows[part]
            for (r in from until to) {
                val rowOff = (lo + Planner.reflect(wy + r, hi - lo)) * w * 3
                var o = 0
                for (c in 0 until inW) {
                    val p = rowOff + colMap[c]
                    inRow[o] = UNIT[d[p].toInt() and 0xFF]
                    inRow[o + 1] = UNIT[d[p + 1].toInt() and 0xFF]
                    inRow[o + 2] = UNIT[d[p + 2].toInt() and 0xFF]
                    o += 3
                }
                buf.position(r * inW * 3)
                buf.put(inRow)
            }
        }
        input.rewind()
    }

    /** Copies a window's output share into its strip's band; columns before [blendTo] are the overlap with the tile on the left. */
    private fun placeTile(band: ByteArray, bandH: Int, outW: Int, rs: Span, cs: Span, blendTo: Int) {
        val x0 = cs.start * s
        val tileW = (cs.end - cs.start) * s
        val srcRow0 = (rs.start - rs.window) * s
        val srcCol0 = (cs.start - cs.window) * s
        val ramp = if (blendTo > x0) blendTo - x0 else 0
        split(bandH) { part, from, to ->
            val buf = output.duplicate()
            val outRow = outRows[part]
            for (by in from until to) {
                buf.position(((srcRow0 + by) * inW * s + srcCol0) * 3)
                buf.get(outRow, 0, tileW * 3)
                var dst = (by * outW + x0) * 3
                for (bx in 0 until tileW) {
                    val i = bx * 3
                    if (bx < ramp) {
                        val a = bx.toDouble() / (ramp - 1)
                        band[dst] = blendRounded(band[dst], quantize(outRow[i]), a)
                        band[dst + 1] = blendRounded(band[dst + 1], quantize(outRow[i + 1]), a)
                        band[dst + 2] = blendRounded(band[dst + 2], quantize(outRow[i + 2]), a)
                    } else {
                        band[dst] = quantize(outRow[i]).toByte()
                        band[dst + 1] = quantize(outRow[i + 1]).toByte()
                        band[dst + 2] = quantize(outRow[i + 2]).toByte()
                    }
                    dst += 3
                }
            }
        }
    }

    /** Copies a strip's band into the page; rows before [blendTo] are the overlap with the strip above. */
    private fun placeBand(page: RgbImage, band: ByteArray, bandH: Int, outW: Int, y0: Int, blendTo: Int) {
        val rowBytes = outW * 3
        val ramp = if (blendTo > y0) blendTo - y0 else 0
        for (by in 0 until bandH) {
            val dst = (y0 + by) * rowBytes
            val src = by * rowBytes
            if (by < ramp) {
                val a = by.toDouble() / (ramp - 1)
                for (i in 0 until rowBytes) page.data[dst + i] = blend(page.data[dst + i], band[src + i].toInt() and 0xFF, a)
            } else {
                System.arraycopy(band, src, page.data, dst, rowBytes)
            }
        }
    }

    companion object {
        private val UNIT = FloatArray(256) { it / 255f }

        /** clamp(v, 0, 1) * 255, rounded half to even (torch.round on the desktop), without Math.rint's cost. */
        fun quantize(v: Float): Int {
            val x = (if (v < 0f) 0f else if (v > 1f) 1f else v) * 255f
            val r = (x + 0.5f).toInt()
            return if (r - x == 0.5f && (r and 1) == 1) r - 1 else r
        }

        /** earlier * (1 - a) + later * a in double, truncated: the desktop's _blend_overlap. */
        fun blend(earlier: Byte, later: Int, a: Double): Byte =
            ((earlier.toInt() and 0xFF) * (1 - a) + later * a).toInt().toByte()

        /** The tile blend: earlier + (later - earlier) * a, rounded (exact when the two agree). */
        fun blendRounded(earlier: Byte, later: Int, a: Double): Byte {
            val e = earlier.toInt() and 0xFF
            return Math.rint(e + (later - e) * a).toInt().toByte()
        }
    }
}
