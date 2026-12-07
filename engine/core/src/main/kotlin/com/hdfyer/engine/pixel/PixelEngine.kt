package com.hdfyer.engine.pixel

import com.hdfyer.engine.CancelledException
import com.hdfyer.engine.PipelinedStripModel
import com.hdfyer.engine.Planner
import com.hdfyer.engine.Finish
import com.hdfyer.engine.RgbImage
import com.hdfyer.engine.StripModel
import com.hdfyer.engine.Upscaler
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.util.concurrent.Executors

// The pixels-in engine: an app that has already decoded a page (for example a comic reader, with its own decoder) hands over its RGBA
// pixels and gets the finished 2x page back. Plain Kotlin, no Android: the model comes in as a StripModel and the
// output type is the caller's (the NPU engine makes Bitmaps; the JVM tests keep RgbImage), so the queue, the cache,
// pause and cancel are all unit-tested on the laptop.

/** A model ready to run, and what it runs on. [backend]: NPU / GPU / CPU. [label]: e.g. "QAT INT8 (AOT)". */
class ModelSlot(
    val model: StripModel,
    val backend: String,
    val label: String,
    private val onClose: () -> Unit = {},
) : AutoCloseable {
    override fun close() = onClose()
}

/** The page can't be upscaled at all (its width is outside the buckets, or it is too big); show the original. */
class UnsupportedPageException(message: String) : Exception(message)

data class PixelOptions(
    /** Byte limit of the cache of finished pages; a page bigger than this is never kept (recomputed if asked again). */
    val cacheBytes: Long = 384L shl 20,
    /**
     * The CPU finish (the desktop's edge-masked USM + near-black cleanup). Off = no finish step at all, the model's
     * output as is: for a model trained with the finish baked in (training/ Exp 23).
     */
    val finish: Boolean = true,
    /** Threads for the CPU work around the model: buffer copies and the finish. */
    val cpuThreads: Int = 4,
    /**
     * Largest page upscaled whole, in source pixels. The stitched and finished 2x pages are RGB byte arrays on the Java
     * heap (3 bytes x 4 pixels each per source pixel), so 12 M source pixels peak at about 290 MB while one page
     * finishes. A taller page is upscaled in vertical chunks instead (see chunkPixels), when the engine can join
     * outputs (PixelEngine's combine); otherwise it is refused as too large.
     */
    val maxSourcePixels: Long = 12_000_000,
    /**
     * Chunked pages: about this many source pixels per chunk (each chunk is run, finished and turned into the output
     * on its own, so the Java heap holds one chunk's arrays at a time: ~50 MB at 4 M), with CHUNK_MARGIN rows of
     * context above and below that are run but cropped away, so the joins don't show.
     */
    val chunkPixels: Long = 4_000_000,
    /** Largest page upscaled at all (in chunks): its finished output still has to fit the cache. */
    val maxChunkedPixels: Long = 24_000_000,
    /**
     * TileEngine: the 2x bands (strip rows, Java heap; ~3.7 MB each at 800 wide) kept for tiles still to come, at
     * most. 96 MB is ~26 bands: the lookahead's 24 tiles ahead plus their bands above.
     */
    val bandBytes: Long = 96L shl 20,
    /**
     * Overlap the CPU and the accelerator (Upscaler.upscalePipelined) for models that support it: strip n + 1 is
     * prepared and strip n - 1 unpacked while strip n runs, and the next page starts while this one's last strips
     * unpack. Same output, byte for byte. Off: the serial loop (the "before" of the measurements).
     */
    val pipeline: Boolean = true,
)

/** Where a page's time went, in milliseconds. stripMs: each model run with its copies; stripModelMs: the run alone. */
data class PageTimings(
    val queuedMs: Long,
    val convertMs: Long,
    val stripMs: List<Long>,
    val stripModelMs: List<Long>,
    /** Time held back by pause() (the reader flinging). Part of inferenceMs. */
    val pausedMs: Long,
    val inferenceMs: Long,
    val finishMs: Long,
    /** Converting the finished page to the caller's output type (Bitmaps). */
    val outputMs: Long,
    val totalMs: Long,
    /** Per strip, from the model when it can tell (StripModel.lastInvokeMs etc.; -1 otherwise): the accelerator call
     *  alone, and the CPU quantise / dequantise steps around it. stripModelMs is the three together. */
    val stripInvokeMs: List<Long> = emptyList(),
    val stripQuantizeMs: List<Long> = emptyList(),
    val stripDequantizeMs: List<Long> = emptyList(),
    /** Pipelined pages: per strip, its prepare and unpack stage (window copy + quantise, dequantise + placing). */
    val stripPrepMs: List<Long> = emptyList(),
    val stripUnpackMs: List<Long> = emptyList(),
    /** Pipelined pages: from the first accelerator call starting to the last one ending. npuMs / this = NPU busy. */
    val npuSpanMs: Long = 0,
    val npuMs: Long = 0,
    /**
     * Profiling (0.4.1): where the page's wall time went, in ms, by phase. Chunked pages: "slice" (copying a chunk's
     * rows out), "npu_span" (first to last accelerator call of each chunk), "tail_wait" (after the last call, waiting
     * for the chunk's last strips to unpack), "finish", "crop" (copying the chunk's own rows out of its 2x result),
     * "bitmap" (turning them into the output: Bitmaps), "join", and "chunks". Whole pages: "npu_span", "tail_wait",
     * "finish", "bitmap". Timing only: nothing here changes the output.
     */
    val phases: Map<String, Long> = emptyMap(),
)

class PageResult<Out : Any>(
    val key: String,
    val sourceWidth: Int,
    val sourceHeight: Int,
    val image: Out,
    val timings: PageTimings,
    /** NPU / GPU / CPU: what the model of this page's width bucket actually runs on. */
    val backend: String,
    val modelLabel: String,
    /** The model shape, "<rows>x<cols>". */
    val model: String,
    val stripsDown: Int,
    val tilesAcross: Int,
    /** Whether the CPU finish ran on this page (PixelOptions.finish); false for a finish-baked model. */
    val finishApplied: Boolean = true,
)

/**
 * Finished 2x pages from decoded RGBA pixels, one page at a time on one model thread.
 *
 * Queue: lowest priority number first, then first come; asking again for a queued or running page only changes its
 * priority. cancel() drops a queued page, or stops a running one at its next strip. pause() holds the model back at
 * the next strip boundary (the reader: while a fling runs, so its frames aren't competing); resume() lets it go on.
 * Finished pages go into a byte-capped LRU cache ([PixelOptions.cacheBytes]); cached() answers without waiting.
 *
 * Models are created lazily, on the model thread, by [slotFor] (one per width bucket), or all at once by warmUp().
 * A model that has finished pages and then fails a run (on the tablet: MediaTek's APU service restarted under us, e.g.
 * when another NPU app was killed, and every later invoke fails) is not trusted again: every model is closed,
 * [onClosed] runs, and the page is retried once on new models. A model that never finished a page isn't retried.
 */
class PixelEngine<Out : Any>(
    /** The model widths, ascending; a page runs on the smallest one >= its width (narrower pages are reflect-padded). */
    val buckets: List<Int>,
    val stripHeight: Int,
    private val slotFor: (bucketWidth: Int) -> ModelSlot,
    private val toOutput: (RgbImage) -> Out,
    private val sizeOf: (Out) -> Long,
    val options: PixelOptions = PixelOptions(),
    /**
     * Runs on the model thread after the models are closed, on close() and on a reset after a failed run (the NPU
     * engine frees LiteRT's environment there, so the next model gets a new one).
     */
    private val onClosed: () -> Unit = {},
    /** Joins the outputs of a chunked page's chunks, top to bottom; null: pages over maxSourcePixels are refused. */
    private val combine: ((List<Out>) -> Out)? = null,
) : AutoCloseable {

    // LiteRT models are used from the thread that created them, so creation and every run happen on this one thread
    private val modelExecutor = Executors.newSingleThreadExecutor { r -> Thread(r, "hdfyer-model") }
    private val modelDispatcher = modelExecutor.asCoroutineDispatcher()
    private val cpuPool = Executors.newFixedThreadPool(options.cpuThreads) { r -> Thread(r, "hdfyer-cpu") }
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    private val cache = ByteLru<PageResult<Out>>(options.cacheBytes) { sizeOf(it.image) }
    private val slots = HashMap<Int, ModelSlot>()                 // model thread only
    private val slotErrors = HashMap<Int, Throwable>()            // model thread only
    private val upscalers = HashMap<Int, Upscaler>()              // model thread only
    // at most one page finishing (its last unpacks, the finish, the output) while the next page runs its strips:
    // two pages' worth of memory, never more
    private val tailPermit = kotlinx.coroutines.sync.Semaphore(1)
    @Volatile private var finishing = 0
    private val worked = HashSet<Int>()                           // model thread only: buckets whose model finished a page

    private class Job(val key: String, val image: RgbImage, @Volatile var priority: Int, val seq: Long, val queuedAt: Long, val convertMs: Long) {
        @Volatile var cancelled = false
        val done = CompletableDeferred<PageResult<*>>()
    }

    private val lock = Any()
    private val queued = HashMap<String, Job>()
    private var running: Job? = null
    private var seq = 0L
    private val wake = Channel<Unit>(Channel.CONFLATED)
    private val pauseLock = Object()
    @Volatile private var paused = false
    @Volatile private var closed = false

    /** Pages finished (not from the cache), and running pages stopped by cancel(), since creation. */
    @Volatile var computed = 0L
        private set
    @Volatile var cancelledRunning = 0L
        private set

    /** Times every model was closed and recreated after a model that had worked failed a run. */
    @Volatile var modelResets = 0L
        private set

    init {
        require(buckets.isNotEmpty() && buckets == buckets.sorted()) { "buckets must be ascending: $buckets" }
        scope.launch { workLoop() }
    }

    // ------------------------------------------------------------------ public API

    /** Why a page of this size can't be upscaled, or null if it can. */
    fun unsupportedReason(width: Int, height: Int): String? = when {
        width <= 0 || height <= 0 -> "empty page ${width}x$height"
        width.toLong() * height > (if (combine != null) options.maxChunkedPixels else options.maxSourcePixels) ->
            "too large: ${width}x$height is over ${if (combine != null) options.maxChunkedPixels else options.maxSourcePixels} pixels"
        else -> null
    }

    /** One vertical chunk of a page: its own rows [a, b) and the rows run for it [wa, wb) (with the context margin). */
    class Chunk(val a: Int, val b: Int, val wa: Int, val wb: Int)

    /** The chunks a page is run in: one (the whole page) unless it is over maxSourcePixels and outputs can be joined. */
    fun chunks(width: Int, height: Int): List<Chunk> = chunkPlan(width, height, stripHeight, options, combine != null)

    companion object Plans {
        /** The chunks a page is run in (PixelEngine and TileEngine share it, so both run the same windows). */
        fun chunkPlan(width: Int, height: Int, stripHeight: Int, options: PixelOptions, canJoin: Boolean): List<Chunk> {
            if (!canJoin || width.toLong() * height <= options.maxSourcePixels) return listOf(Chunk(0, height, 0, height))
            val h = maxOf(stripHeight * 4, (options.chunkPixels / width).toInt())
            return (0 until height step h).map { a ->
                val b = minOf(height, a + h)
                Chunk(a, b, maxOf(0, a - CHUNK_MARGIN), minOf(height, b + CHUNK_MARGIN))
            }
        }

        private fun now() = System.currentTimeMillis()

        /** RGBA (4 bytes per pixel, rows packed) to the stitcher's RGB; alpha is dropped. */
        fun rgbaToRgb(rgba: ByteBuffer, width: Int, height: Int): RgbImage = Rgba.convert(rgba, width, height)
    }

    /**
     * Every strip the engine runs for a page, in run order (= PageTimings' per-strip lists): strip row [k] (counted
     * across chunks), tile [j], and the source region the strip contributes, its own rows [y0, y1) and columns
     * [x0, x1). A strip that only covers a chunk's cropped margin has y0 == y1 (it ran, but shows nowhere).
     * The single source of truth for anyone attributing work or content to strips (e.g. a content study across pages).
     */
    fun stripRegions(width: Int, height: Int): List<StripRegion> {
        val cols = Planner.spans(width, bucketFor(width))
        val out = ArrayList<StripRegion>()
        var k0 = 0
        for (c in chunks(width, height)) {
            val rows = Planner.spans(c.wb - c.wa, stripHeight)
            for ((r, rs) in rows.withIndex()) {
                val y0 = (rs.start + c.wa).coerceIn(c.a, c.b)
                val y1 = (rs.end + c.wa).coerceIn(c.a, c.b)
                for ((j, cs) in cols.withIndex()) out += StripRegion(k0 + r, j, y0, maxOf(y0, y1), cs.start, cs.end)
            }
            k0 += rows.size
        }
        return out
    }

    /** The model width a page of [width] runs at; a page wider than every bucket is tiled across at the widest. */
    fun bucketFor(width: Int): Int = buckets.firstOrNull { it >= width } ?: buckets.last()

    /** The finished page if it is in the cache (no waiting, no work). */
    fun cached(key: String): PageResult<Out>? = cache.get(key)

    /**
     * Queues the 2x page of [rgba] (width x height pixels, 4 bytes each, rows packed, R G B A) and returns at once
     * with its future result. The pixels are copied before this returns, so the caller may free its buffer right
     * away (the reader closes the decoder's native frame). Lower [priority] runs first (0 = on screen). Asking for a
     * page already queued or running only updates its priority. The result fails with UnsupportedPageException for a
     * page the engine can't take, and is cancelled if the page is cancelled.
     */
    fun submit(key: String, width: Int, height: Int, rgba: ByteBuffer, priority: Int = 0): Deferred<PageResult<Out>> {
        cache.get(key)?.let { return CompletableDeferred(it) }
        unsupportedReason(width, height)?.let { return CompletableDeferred<PageResult<Out>>().apply { completeExceptionally(UnsupportedPageException(it)) } }
        val job = existing(key, priority) ?: run {
            val t0 = now()
            val image = rgbaToRgb(rgba, width, height)          // outside the lock: it reads the whole page
            val convertMs = now() - t0
            synchronized(lock) {
                existing(key, priority) ?: Job(key, image, priority, seq++, now(), convertMs).also { queued[key] = it }
            }
        }
        wake.trySend(Unit)
        @Suppress("UNCHECKED_CAST")
        return job.done as Deferred<PageResult<Out>>
    }

    /** submit(), awaited: the finished page. Throws UnsupportedPageException or CancellationException. */
    suspend fun upscale(key: String, width: Int, height: Int, rgba: ByteBuffer, priority: Int = 0): PageResult<Out> =
        submit(key, width, height, rgba, priority).await()

    /** The queued or running job for [key], with its priority updated; null if there is none. */
    private fun existing(key: String, priority: Int): Job? = synchronized(lock) {
        running?.takeIf { it.key == key }?.let { it.cancelled = false; it.priority = priority; return it }
        queued[key]?.also { it.priority = priority }
    }

    /** Drops a page from the queue, or stops it at its next strip. */
    fun cancel(key: String) {
        val dropped = synchronized(lock) {
            running?.takeIf { it.key == key }?.cancelled = true
            queued.remove(key)
        }
        dropped?.done?.cancel()
    }

    /** cancel() for every queued or running page whose key is not in [keep] (the reader: after a big jump). */
    fun cancelAllExcept(keep: Collection<String>) {
        val keys = synchronized(lock) { (queued.keys + listOfNotNull(running?.key)).filter { it !in keep } }
        keys.forEach { cancel(it) }
    }

    /** Holds the model back: the strip running now finishes, no new one starts until resume(). */
    fun pause() { paused = true }

    fun resume() {
        synchronized(pauseLock) {
            paused = false
            pauseLock.notifyAll()
        }
    }

    val isPaused: Boolean get() = paused

    /** Pages queued or running. */
    fun pending(): Int = synchronized(lock) { queued.size + (if (running != null) 1 else 0) + finishing }

    /** The key of the page being upscaled now, if any. */
    fun runningKey(): String? = synchronized(lock) { running?.key }

    val cacheBytes: Long get() = cache.totalBytes
    val cacheEvictions: Long get() = cache.evictions

    /** Creates the model of every bucket now (on the model thread), so the first page doesn't wait for it. */
    suspend fun warmUp(): Map<Int, Result<ModelSlot>> = withContext(modelDispatcher) {
        buckets.associateWith { runCatching { slotOf(it) } }
    }

    /** The models created so far, by bucket width. */
    suspend fun createdSlots(): Map<Int, ModelSlot> = withContext(modelDispatcher) { HashMap(slots) }

    override fun close() {
        closed = true
        resume()
        scope.cancel()
        wake.close()
        synchronized(lock) {
            queued.values.forEach { it.done.cancel() }
            queued.clear()
            running?.cancelled = true
        }
        modelExecutor.execute {
            upscalers.values.forEach { it.close() }
            slots.values.forEach { runCatching { it.close() } }
            runCatching { onClosed() }
        }
        modelExecutor.shutdown()
        cpuPool.shutdown()
        cache.clear()
    }

    // ------------------------------------------------------------------ the pipeline

    private suspend fun workLoop() {
        while (!closed) {
            val job = synchronized(lock) {
                queued.values.minWithOrNull(compareBy<Job>({ it.priority }, { it.seq }))?.also {
                    queued.remove(it.key)
                    running = it
                }
            }
            if (job == null) {
                if (wake.receiveCatching().isClosed) return
                continue
            }
            try {
                // the accelerator part of the page; returns as soon as its last strip has run
                val tail = process(job)
                // one page finishing at a time: the next page's strips start once the previous tail is done
                tailPermit.acquire()
                synchronized(lock) { running = null; finishing++ }
                scope.launch(Dispatchers.Default) {
                    try {
                        val result = tail()
                        cache.put(job.key, result)
                        computed++
                        job.done.complete(result)
                    } catch (e: Throwable) {
                        job.done.completeExceptionally(e)
                    } finally {
                        synchronized(lock) { finishing-- }
                        tailPermit.release()
                    }
                }
            } catch (e: CancelledException) {
                aborted(job)
            } catch (e: CancellationException) {
                synchronized(lock) { running = null }
                job.done.cancel()
                throw e
            } catch (e: Throwable) {
                synchronized(lock) { running = null }
                job.done.completeExceptionally(e)
            }
        }
    }

    /** Stopped at a strip boundary: gone for good if it was cancelled, back in the queue if it was asked for again. */
    private fun aborted(job: Job) {
        val requeued = synchronized(lock) {
            running = null
            if (!job.cancelled) { queued[job.key] = job; true } else false
        }
        if (requeued) {
            wake.trySend(Unit)
        } else {
            cancelledRunning++
            job.done.cancel()
        }
    }

    /** The model of [bucket], created on first use; a bucket whose creation failed keeps failing with that error. */
    private fun slotOf(bucket: Int): ModelSlot {
        slots[bucket]?.let { return it }
        slotErrors[bucket]?.let { throw it }
        return try {
            slotFor(bucket).also { slots[bucket] = it }
        } catch (e: Throwable) {
            slotErrors[bucket] = e
            throw e
        }
    }

    /** Closes every model (they may all be bound to a dead service) so the next page creates new ones. Model thread. */
    private fun resetModels() {
        upscalers.values.forEach { it.close() }
        slots.values.forEach { runCatching { it.close() } }
        slots.clear()
        slotErrors.clear()
        upscalers.clear()
        worked.clear()
        runCatching { onClosed() }
        modelResets++
    }

    /** Blocks the model thread while paused (or until the job is cancelled); returns the time waited. */
    private fun waitWhilePaused(job: Job): Long {
        if (!paused) return 0
        val t0 = now()
        synchronized(pauseLock) {
            while (paused && !job.cancelled && !closed) pauseLock.wait(100)
        }
        return now() - t0
    }

    /**
     * The page's accelerator work, on the model thread; returns the rest of the page (the last unpacks, the finish,
     * the output) as a function the work loop runs in the background while the next page starts.
     */
    private suspend fun process(job: Job): suspend () -> PageResult<Out> {
        if (chunks(job.image.width, job.image.height).size > 1) return processChunked(job)
        val started = now()
        val img = job.image
        val bucket = bucketFor(img.width)
        val strips = ArrayList<Long>()
        val stripModel = ArrayList<Long>()
        val invoke = ArrayList<Long>()
        val quantize = ArrayList<Long>()
        val dequantize = ArrayList<Long>()
        var pausedMs = 0L
        var slot: ModelSlot? = null
        var plan: Upscaler.Plan? = null
        val t1 = now()
        val checkpoint = {
            pausedMs += waitWhilePaused(job)
            if (job.cancelled || closed) throw CancelledException()
        }
        // serial: the stitched page; pipelined: the page still unpacking, and its stage timings
        var serial: RgbImage? = null
        var piped: Upscaler.Pipelined? = null
        var npuSpan = 0L
        withContext(modelDispatcher) {
            fun attempt() {
                listOf(strips, stripModel, invoke, quantize, dequantize).forEach { it.clear() }
                val s = slotOf(bucket).also { slot = it }
                val up = upscalers.getOrPut(bucket) { Upscaler(s.model, ::runParallel) }
                plan = up.plan(img.width, img.height)
                if (options.pipeline && s.model is PipelinedStripModel) {
                    val n0 = System.nanoTime()
                    piped = up.upscalePipelined(img, checkpoint)
                    npuSpan = (System.nanoTime() - n0) / 1_000_000
                } else {
                    serial = up.upscale(img, checkpoint) { _, _, ms, modelMs ->
                        strips += ms
                        stripModel += modelMs
                        // read right after the run, on the same (model) thread: this strip's split
                        invoke += s.model.lastInvokeMs
                        quantize += s.model.lastQuantizeMs
                        dequantize += s.model.lastDequantizeMs
                    }
                }
            }
            try {
                attempt()
            } catch (e: CancelledException) {
                throw e
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                if (bucket !in worked) throw e
                resetModels()
                attempt()
            }
            worked += bucket
        }
        return tail@{
            val p = piped
            val g0 = System.nanoTime()
            val stitched = if (p != null) {
                val page = withContext(Dispatchers.IO) {
                    try { p.page.get() } catch (e: java.util.concurrent.ExecutionException) { throw e.cause ?: e }
                }
                val st = p.stages.map { it!! }
                invoke += st.map { it.invokeMs }
                // per strip, the effective time: the page's accelerator span shared over its strips
                strips += List(p.count) { npuSpan / p.count }
                stripModel += st.map { it.invokeMs }
                page
            } else serial!!
            val tailWaitMs = (System.nanoTime() - g0) / 1_000_000
            val inferenceMs = now() - t1
            val t2 = now()
            // a finish-baked model's output is already finished: no CPU step at all (not even the near-black cleanup)
            val finished = if (options.finish) Finish.apply(stitched, ::runParallel) else stitched
            val finishMs = now() - t2
            val t3 = now()
            val out = toOutput(finished)
            val outputMs = now() - t3
            val done = now()
            val st = p?.stages?.map { it!! }
            PageResult(
                job.key, img.width, img.height, out,
                PageTimings(started - job.queuedAt, job.convertMs, strips, stripModel, pausedMs, inferenceMs, finishMs, outputMs,
                    done - started, invoke, quantize, dequantize,
                    st?.map { it.prepMs } ?: emptyList(), st?.map { it.unpackMs } ?: emptyList(),
                    if (p != null) npuSpan else 0, invoke.sum(),
                    mapOf("npu_span" to npuSpan, "tail_wait" to tailWaitMs, "finish" to finishMs, "bitmap" to outputMs)),
                slot!!.backend, slot!!.label, "${stripHeight}x$bucket", plan!!.rows.size, plan!!.cols.size, options.finish,
            )
        }
    }

    /**
     * A page over maxSourcePixels: run chunk by chunk (chunks()), each through the same strip pipeline, finished,
     * cropped to its own rows and turned into the output at once, so only one chunk's arrays are ever on the heap;
     * the outputs are joined (combine) at the end. Pause, cancel and the model-reset retry work as for whole pages.
     */
    private suspend fun processChunked(job: Job): suspend () -> PageResult<Out> {
        val started = now()
        val img = job.image
        val w = img.width
        val bucket = bucketFor(w)
        val strips = ArrayList<Long>(); val stripModel = ArrayList<Long>(); val invoke = ArrayList<Long>()
        val prep = ArrayList<Long>(); val unpack = ArrayList<Long>()
        var pausedMs = 0L
        var finishMs = 0L
        var outputMs = 0L
        var npuSpan = 0L
        var rowsDown = 0
        var tiles = 0
        var slot: ModelSlot? = null
        val pieces = ArrayList<Out>()
        val phase = HashMap<String, Long>()
        fun add(name: String, n0: Long) = phase.merge(name, (System.nanoTime() - n0) / 1_000_000, Long::plus)
        val checkpoint = {
            pausedMs += waitWhilePaused(job)
            if (job.cancelled || closed) throw CancelledException()
        }
        val t1 = now()
        withContext(modelDispatcher) {
            fun attempt() {
                listOf(strips, stripModel, invoke, prep, unpack).forEach { it.clear() }
                pieces.clear(); rowsDown = 0; finishMs = 0; outputMs = 0; npuSpan = 0; phase.clear()
                val s = slotOf(bucket).also { slot = it }
                val up = upscalers.getOrPut(bucket) { Upscaler(s.model, ::runParallel) }
                for (c in chunks(img.width, img.height)) {
                    val s0 = System.nanoTime()
                    val sub = RgbImage(w, c.wb - c.wa, img.data.copyOfRange(c.wa * w * 3, c.wb * w * 3))
                    add("slice", s0)
                    phase.merge("chunks", 1, Long::plus)
                    val plan = up.plan(sub.width, sub.height)
                    rowsDown += plan.rows.size; tiles = plan.cols.size
                    val stitched = if (options.pipeline && s.model is PipelinedStripModel) {
                        val n0 = System.nanoTime()
                        val p = up.upscalePipelined(sub, checkpoint)
                        val span = (System.nanoTime() - n0) / 1_000_000
                        npuSpan += span
                        phase.merge("npu_span", span, Long::plus)
                        val g0 = System.nanoTime()
                        val page = try { p.page.get() } catch (e: java.util.concurrent.ExecutionException) { throw e.cause ?: e }
                        add("tail_wait", g0)
                        val st = p.stages.map { it!! }
                        invoke += st.map { it.invokeMs }; stripModel += st.map { it.invokeMs }
                        prep += st.map { it.prepMs }; unpack += st.map { it.unpackMs }
                        strips += List(p.count) { span / p.count }
                        page
                    } else {
                        up.upscale(sub, checkpoint) { _, _, ms, modelMs ->
                            strips += ms; stripModel += modelMs; invoke += s.model.lastInvokeMs
                        }
                    }
                    val f0 = now()
                    val finished = if (options.finish) Finish.apply(stitched, ::runParallel) else stitched
                    finishMs += now() - f0
                    phase["finish"] = finishMs
                    val o0 = now()
                    // the chunk's own rows of the 2x page; the margins were only context
                    val ow = w * 2
                    val c0 = System.nanoTime()
                    val crop = RgbImage(ow, (c.b - c.a) * 2,
                        finished.data.copyOfRange((c.a - c.wa) * 2 * ow * 3, (c.b - c.wa) * 2 * ow * 3))
                    add("crop", c0)
                    val b0 = System.nanoTime()
                    pieces += toOutput(crop)
                    add("bitmap", b0)
                    outputMs += now() - o0
                }
            }
            try {
                attempt()
            } catch (e: CancelledException) {
                throw e
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                if (bucket !in worked) throw e
                resetModels()
                attempt()
            }
            worked += bucket
        }
        val inferenceMs = now() - t1
        return tail@{
            val t3 = now()
            val j0 = System.nanoTime()
            val out = combine!!(pieces)
            add("join", j0)
            val done = now()
            PageResult(
                job.key, img.width, img.height, out,
                PageTimings(started - job.queuedAt, job.convertMs, strips, stripModel, pausedMs, inferenceMs, finishMs,
                    outputMs + (done - t3), done - started, invoke, emptyList(), emptyList(), prep, unpack, npuSpan, invoke.sum(),
                    HashMap(phase)),
                slot!!.backend, slot!!.label, "${stripHeight}x$bucket", rowsDown, tiles, options.finish,
            )
        }
    }

    private fun runParallel(tasks: List<Runnable>) {
        cpuPool.invokeAll(tasks.map { Executors.callable(it) }).forEach { it.get() }
    }

    private object Rgba {
        fun convert(rgba: ByteBuffer, width: Int, height: Int): RgbImage {
            val src = rgba.duplicate()
            src.rewind()
            require(src.remaining() >= width * height * 4) { "${src.remaining()} bytes for ${width}x$height RGBA" }
            val img = RgbImage(width, height)
            val row = ByteArray(width * 4)
            var o = 0
            for (y in 0 until height) {
                src.get(row)
                var i = 0
                for (x in 0 until width) {
                    img.data[o] = row[i]; img.data[o + 1] = row[i + 1]; img.data[o + 2] = row[i + 2]
                    o += 3
                    i += 4
                }
            }
            return img
        }
    }
}

/** One strip a page runs as (PixelEngine.stripRegions): row k, tile j, and the source region it contributes. */
data class StripRegion(val k: Int, val j: Int, val y0: Int, val y1: Int, val x0: Int, val x1: Int)

/** Rows of context run above and below each chunk of a chunked page and cropped away (the model's reach is ~22). */
const val CHUNK_MARGIN = 64
