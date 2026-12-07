package com.hdfyer.engine.pixel

import com.hdfyer.engine.CancelledException
import com.hdfyer.engine.RgbImage
import com.hdfyer.engine.Upscaler
import java.nio.ByteBuffer
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.Future

/** A tile the reader wants: tile [k] of page [key] (TilePlan.Tile.k). */
data class TileRef(val key: String, val k: Int)

/** A finished HD tile: source rows [y0, y1) of page [key], as [image] (2x). */
class TileResult<Out : Any>(
    val key: String,
    val k: Int,
    val y0: Int,
    val y1: Int,
    val image: Out,
    /** Accelerator ms of the bands run for this tile (each band counted once, by the first tile it was run for). */
    val npuMs: Long,
    /** Bands run for this tile (0: its bands were already there, e.g. from the tile above). */
    val bandsRun: Int,
    /** Putting it together (stitch, finish) and turning it into the output (Bitmap), ms. */
    val composeMs: Long,
    val outputMs: Long,
    /** From the engine first seeing it wanted to it being ready, ms. */
    val waitedMs: Long,
)

/** One strip row finished: its windows' timings, in order across ([g] = TilePlan.Band.g). For the reader's logs. */
class BandResult(val key: String, val g: Int, val invokeMs: LongArray, val prepMs: LongArray, val unpackMs: LongArray)

/**
 * HD tiles from decoded pages, one strip at a time, in the order the reader asks for them.
 *
 * The reader opens a page (its pixels, copied) and keeps a wanted list up to date: the tiles it lacks, most wanted
 * first (on screen, then ahead in the scroll direction, then just behind). The model thread always runs the next
 * window of the most wanted tile that isn't ready, whatever page it is on, so the strip nearest the reader starts
 * first, even in the middle of a page. Windows stream through one pipeline across pages: while the accelerator runs
 * a window, the next is prepared and the last is unpacked (Upscaler's three parts). A tile is put together on the
 * compose thread as soon as its bands are done (TilePlan.compose) and handed to [onTile].
 *
 * Nothing is cancelled mid-strip (a strip is ~70 ms); a tile dropped from the wanted list simply never starts.
 * Bands (the 2x strip rows, ~4 MB each, Java heap) are kept only while a wanted tile still needs them.
 * Pages are never upscaled whole and no whole-page output exists: memory is the open pages' sources plus a few bands.
 *
 * Same windows, same models and same arithmetic as PixelEngine, so a tile equals the same rows of PixelEngine's page.
 * Models: created on the model thread by [slotFor]; a model that worked and then fails an invoke (the APU service
 * restarted) gets every model recreated and the window retried, as PixelEngine does.
 */
/** Blank windows run per bucket while warming up: one per buffer slot of a three-slot model. */
private const val WARM_WINDOWS = 3

class TileEngine<Out : Any>(
    val buckets: List<Int>,
    val stripHeight: Int,
    private val slotFor: (bucketWidth: Int) -> ModelSlot,
    private val toOutput: (RgbImage) -> Out,
    val options: PixelOptions = PixelOptions(),
    private val onClosed: () -> Unit = {},
    /** A tile is ready (compose thread). */
    private val onTile: (TileResult<Out>) -> Unit,
    /** A strip row is done (unpack or model thread). */
    private val onBand: (BandResult) -> Unit = {},
    /** A page can't be upscaled (its model failed and never worked); its tiles won't come. */
    private val onPageFailed: (key: String, error: Throwable) -> Unit = { _, _ -> },
) : AutoCloseable {

    private inner class Page(val key: String, val image: RgbImage, val plan: TilePlan) {
        val cols = plan.cols.size
        val band = arrayOfNulls<ByteArray>(plan.bands.size)
        val submitted = IntArray(plan.bands.size)      // windows across handed to the model, per band
        val placed = IntArray(plan.bands.size)         // ... and placed into the band
        val done = BooleanArray(plan.bands.size)
        val invoke = Array(plan.bands.size) { LongArray(cols) }
        val prep = Array(plan.bands.size) { LongArray(cols) }
        val unpack = Array(plan.bands.size) { LongArray(cols) }
        val bandNpu = LongArray(plan.bands.size)
        val bandCharged = BooleanArray(plan.bands.size)  // its NPU time already counted for a tile
        val delivered = HashSet<Int>()                    // tiles handed out, until the reader says evicted()
        val composing = HashSet<Int>()
        val wantedSince = HashMap<Int, Long>()
        @Volatile var closed = false
    }

    /** One window on its way through the model: page, band g, tile across j. */
    private inner class Win(val page: Page, val g: Int, val j: Int, val up: Upscaler, val bucket: Int) {
        var slot = -1
        var prepped: Future<Long>? = null
    }

    private val lock = Object()
    private val pages = HashMap<String, Page>()            // under lock
    private var wanted: List<TileRef> = emptyList()        // under lock
    @Volatile private var closed = false
    @Volatile private var paused = false

    private val slots = HashMap<Int, ModelSlot>()          // model thread only
    private val slotErrors = HashMap<Int, Throwable>()     // model thread only
    private val upscalers = HashMap<Int, Upscaler>()       // model thread only
    private val worked = HashSet<Int>()                    // model thread only
    private val cpuPool = Executors.newFixedThreadPool(options.cpuThreads) { r -> Thread(r, "hdfyer-cpu").apply { isDaemon = true } }
    private val composeExec = Executors.newSingleThreadExecutor { r -> Thread(r, "hdfyer-compose").apply { isDaemon = true } }
    private val warmRequests = ArrayList<CompletableFuture<Map<Int, Result<ModelSlot>>>>()
    private val modelThread = Thread(::modelLoop, "hdfyer-model").apply { isDaemon = true; start() }

    private var pipelineWarm = false                     // model thread only

    @Volatile var modelResets = 0L
        private set
    @Volatile var windowsRun = 0L
        private set

    // ------------------------------------------------------------------ public API

    fun bucketFor(width: Int): Int = buckets.firstOrNull { it >= width } ?: buckets.last()

    fun unsupportedReason(width: Int, height: Int): String? = when {
        width <= 0 || height <= 0 -> "empty page ${width}x$height"
        width.toLong() * height > options.maxChunkedPixels -> "too large: ${width}x$height is over ${options.maxChunkedPixels} pixels"
        else -> null
    }

    /** The plan of a page of this size: its bands, tiles and their order (no work). */
    fun plan(width: Int, height: Int): TilePlan = TilePlan(width, height, bucketFor(width), stripHeight,
        PixelEngine.chunkPlan(width, height, stripHeight, options, canJoin = true), options.finish)

    /**
     * Opens page [key] from RGBA (copied before this returns). Its tiles can then be wanted. Returns the convert ms.
     * [parallel]: the RGBA -> RGB copy split by rows over the CPU pool (same bytes, ~4x faster on a tall page).
     */
    fun open(key: String, width: Int, height: Int, rgba: ByteBuffer, parallel: Boolean = false): Long {
        unsupportedReason(width, height)?.let { throw UnsupportedPageException(it) }
        val t0 = System.nanoTime()
        val img = if (parallel) rgbaToRgbParallel(rgba, width, height) else PixelEngine.rgbaToRgb(rgba, width, height)
        val ms = (System.nanoTime() - t0) / 1_000_000
        val page = Page(key, img, plan(width, height))
        synchronized(lock) {
            pages.remove(key)?.closed = true
            pages[key] = page
            lock.notifyAll()
        }
        scheduleReady()
        return ms
    }

    fun isOpen(key: String): Boolean = synchronized(lock) { pages.containsKey(key) }

    /** An open page's pixels (RGB, the engine's own copy: read only), e.g. for the reader's content statistics. */
    fun source(key: String): RgbImage? = synchronized(lock) { pages[key]?.image }

    private fun rgbaToRgbParallel(rgba: ByteBuffer, width: Int, height: Int): RgbImage {
        require(rgba.capacity() >= width * height * 4) { "${rgba.capacity()} bytes for ${width}x$height RGBA" }
        val img = RgbImage(width, height)
        val parts = options.cpuThreads.coerceAtLeast(1) * 2
        val step = (height + parts - 1) / parts
        runParallel((0 until height step step).map { y0 ->
            Runnable {
                val src = rgba.duplicate()
                val row = ByteArray(width * 4)
                val d = img.data
                for (y in y0 until minOf(height, y0 + step)) {
                    src.position(y * width * 4); src.get(row)
                    var o = y * width * 3
                    var i = 0
                    for (x in 0 until width) {
                        d[o] = row[i]; d[o + 1] = row[i + 1]; d[o + 2] = row[i + 2]
                        o += 3; i += 4
                    }
                }
            }
        })
        return img
    }

    /** The open pages' keys. */
    fun openKeys(): Set<String> = synchronized(lock) { HashSet(pages.keys) }

    /** Frees a page: its pixels and bands. A tile of it still wanted later needs open() again. */
    fun close(key: String) {
        synchronized(lock) { pages.remove(key)?.closed = true }
    }

    /**
     * The reader's tiles, most wanted first; replaces the last list. Tiles not in it are not started. Bands already
     * made stay while a tile still needs them (the next tile down needs the band above it: dropping that band when the
     * window moves on would make it twice), until the bands' bytes pass [PixelOptions.bandBytes]; then the bands of
     * tiles not wanted go first.
     */
    fun setWanted(list: List<TileRef>) {
        val now = System.currentTimeMillis()
        synchronized(lock) {
            wanted = list
            val keep = HashMap<Page, HashSet<Int>>()
            for (r in list) {
                val p = pages[r.key] ?: continue
                p.wantedSince.putIfAbsent(r.k, now)
                if (r.k in p.delivered) continue
                val t = runCatching { p.plan.tile(r.k) }.getOrNull() ?: continue
                keep.getOrPut(p) { HashSet() }.addAll(t.deps.toList())
            }
            for (p in pages.values) p.wantedSince.keys.retainAll(list.filter { it.key == p.key }.map { it.k }.toSet())
            var bytes = pages.values.sumOf { p -> p.band.sumOf { it?.size?.toLong() ?: 0L } }
            if (bytes > options.bandBytes) {
                for (p in pages.values) for (g in p.band.indices) {
                    if (bytes <= options.bandBytes) break
                    val b = p.band[g] ?: continue
                    if (keep[p]?.contains(g) == true || p.submitted[g] != p.placed[g]) continue
                    dropBand(p, g)
                    bytes -= b.size
                }
            }
            lock.notifyAll()
        }
        scheduleReady()
    }

    /** The reader dropped tile [k] of [key]: if it is wanted again, it is made again. */
    fun evicted(key: String, k: Int) {
        synchronized(lock) { pages[key]?.delivered?.remove(k) }
    }

    /** Tiles wanted and not yet handed out. */
    fun pending(): Int = synchronized(lock) { wanted.count { r -> pages[r.key]?.let { r.k !in it.delivered } ?: true } }

    fun pause() { paused = true }

    fun resume() {
        synchronized(lock) { paused = false; lock.notifyAll() }
    }

    val isPaused: Boolean get() = paused

    /** Creates every bucket's model now, on the model thread. */
    fun warmUp(): CompletableFuture<Map<Int, Result<ModelSlot>>> {
        val f = CompletableFuture<Map<Int, Result<ModelSlot>>>()
        synchronized(lock) { warmRequests += f; lock.notifyAll() }
        return f
    }

    override fun close() {
        synchronized(lock) {
            closed = true
            pages.values.forEach { it.closed = true }
            pages.clear()
            lock.notifyAll()
        }
        modelThread.join(5000)
        composeExec.shutdown()
        cpuPool.shutdown()
    }

    // ------------------------------------------------------------------ the model thread

    private fun modelLoop() {
        var next: Win? = null
        try {
            while (true) {
                val cur = next ?: pick() ?: run {
                    // nothing to run: warm one more bucket's model (never ahead of a window that is waiting)
                    if (warmOne()) return@run null
                    synchronized(lock) {
                        if (closed) return
                        if (warmRequests.isEmpty() && findLocked() == null) lock.wait(250)
                    }
                    null
                } ?: continue
                next = null
                if (closed) { abandon(cur); return }
                try {
                    if (cur.up.pipelined) {
                        if (cur.prepped == null) prepare(cur)
                        val prepMs = cur.prepped!!.get()
                        cur.page.prep[cur.g][cur.j] = prepMs
                        waitWhilePaused()
                        // the next window is prepared while this one runs (if its model has the three parts)
                        next = pick()?.also { if (it.up.pipelined) prepare(it) }
                        val ms = cur.up.invokeSlot(cur.slot)
                        windowsRun++
                        worked += cur.bucket
                        cur.page.invoke[cur.g][cur.j] = ms
                        unpack(cur)
                    } else {
                        waitWhilePaused()
                        runSerial(cur)
                        windowsRun++
                        worked += cur.bucket
                    }
                } catch (e: Throwable) {
                    val retry = next
                    next = null
                    failed(cur, retry, if (e is ExecutionException) e.cause ?: e else e)
                }
            }
        } finally {
            upscalers.values.forEach { runCatching { it.drain(); it.close() } }
            slots.values.forEach { runCatching { it.close() } }
            runCatching { onClosed() }
        }
    }

    /**
     * Model thread: the next window to run, or null, marked submitted. The most wanted tile not ready decides: the
     * first of its bands not done whose windows aren't all handed out yet gets its next window across.
     */
    private fun pick(): Win? {
        while (true) {
            val (p, g) = synchronized(lock) { findLocked() } ?: return null
            // the model (created on first use: a few hundred ms) outside the lock
            val up = upscalerFor(p.plan.bucket) ?: run { pageFailed(p, slotErrors[p.plan.bucket]!!); null } ?: continue
            synchronized(lock) {
                if (p.closed || p.done[g] || p.submitted[g] >= p.cols) return@synchronized null
                val j = p.submitted[g]++
                if (p.band[g] == null) {
                    val bd = p.plan.bands[g]
                    p.band[g] = ByteArray((bd.rs.end - bd.rs.start) * 2 * p.plan.width * 2 * 3)
                }
                Win(p, g, j, up, p.plan.bucket)
            }?.let { return it }
        }
    }

    /** Under lock: the page and band of the next window to run, without taking it. */
    private fun findLocked(): Pair<Page, Int>? {
        if (closed) return null
        for (r in wanted) {
            val p = pages[r.key] ?: continue
            if (r.k in p.delivered || r.k in p.composing) continue
            val t = runCatching { p.plan.tile(r.k) }.getOrNull() ?: continue
            for (g in t.deps) if (!p.done[g] && p.submitted[g] < p.cols) return p to g
        }
        return null
    }

    private fun upscalerFor(bucket: Int): Upscaler? {
        upscalers[bucket]?.let { return it }
        if (slotErrors.containsKey(bucket)) return null
        return try {
            val s = slots.getOrPut(bucket) { slotFor(bucket) }
            Upscaler(s.model, ::runParallel).also { upscalers[bucket] = it }
        } catch (e: Throwable) {
            slotErrors[bucket] = e
            null
        }
    }

    private fun prepare(w: Win) {
        val bd = w.page.plan.bands[w.g]
        val cs = w.page.plan.cols[w.j]
        w.slot = w.up.nextSlot()
        w.prepped = w.up.prepWindow(w.slot, w.page.image, bd.lo, bd.hi, bd.rs.window, cs.window)
    }

    private fun unpack(w: Win) {
        val p = w.page
        val plan = p.plan
        val bd = plan.bands[w.g]
        val buf = p.band[w.g] ?: return
        val blendTo = if (w.j > 0) plan.cols[w.j - 1].end * 2 else -1
        w.up.unpackWindow(w.slot, buf, (bd.rs.end - bd.rs.start) * 2, plan.width * 2, bd.rs, plan.cols[w.j], blendTo,
            done = { ms -> p.unpack[w.g][w.j] = ms; placed(w) },
            failed = { e -> failedUnpack(w, e) })
    }

    private fun runSerial(w: Win) {
        val p = w.page
        val plan = p.plan
        val bd = plan.bands[w.g]
        val buf = p.band[w.g] ?: return
        val blendTo = if (w.j > 0) plan.cols[w.j - 1].end * 2 else -1
        val ms = w.up.runWindow(p.image, bd.lo, bd.hi, bd.rs, plan.cols[w.j], buf, (bd.rs.end - bd.rs.start) * 2, plan.width * 2, blendTo)
        p.invoke[w.g][w.j] = ms[1]
        placed(w)
    }

    /** A window is in its band (unpack or model thread). The band may now be done, and tiles ready. */
    private fun placed(w: Win) {
        val p = w.page
        var bandDone = false
        synchronized(lock) {
            if (p.closed || p.band[w.g] == null) return
            p.placed[w.g]++
            if (p.placed[w.g] == p.cols) {
                p.done[w.g] = true
                p.bandNpu[w.g] = p.invoke[w.g].sum()
                bandDone = true
            }
        }
        if (bandDone) {
            onBand(BandResult(p.key, w.g, p.invoke[w.g].clone(), p.prep[w.g].clone(), p.unpack[w.g].clone()))
            scheduleReady()
        }
    }

    /** Wanted tiles whose bands are all done: composed on the compose thread. */
    private fun scheduleReady() {
        val ready = ArrayList<Pair<Page, TilePlan.Tile>>()
        synchronized(lock) {
            for (r in wanted) {
                val p = pages[r.key] ?: continue
                if (r.k in p.delivered || r.k in p.composing) continue
                val t = runCatching { p.plan.tile(r.k) }.getOrNull() ?: continue
                if (t.deps.all { p.done[it] }) {
                    p.composing += r.k
                    ready += p to t
                }
            }
        }
        for ((p, t) in ready) composeExec.execute { compose(p, t) }
    }

    private fun compose(p: Page, t: TilePlan.Tile) {
        if (p.closed) return
        val bands: Array<ByteArray?>
        var npu = 0L
        var run = 0
        synchronized(lock) {
            bands = Array(p.band.size) { g -> if (g in t.deps) p.band[g] else null }
            for (g in t.deps) if (!p.bandCharged[g]) { p.bandCharged[g] = true; npu += p.bandNpu[g]; run++ }
        }
        if (t.deps.any { bands[it] == null }) {                // dropped meanwhile: run again when wanted
            synchronized(lock) { p.composing -= t.k; for (g in t.deps) if (bands[g] == null) p.bandCharged[g] = false }
            return
        }
        val c0 = System.nanoTime()
        val img = p.plan.compose(t, { g -> bands[g]!! }, ::runParallel)
        val c1 = System.nanoTime()
        val out = toOutput(img)
        val c2 = System.nanoTime()
        val since: Long
        synchronized(lock) {
            p.composing -= t.k
            if (p.closed) return
            p.delivered += t.k
            since = p.wantedSince[t.k] ?: System.currentTimeMillis()
            // bands whose every tile is handed out: no longer needed
            for (g in t.deps) {
                val users = p.plan.tiles.filter { g in it.deps }
                if (users.all { it.k in p.delivered }) dropBand(p, g)
            }
            lock.notifyAll()
        }
        onTile(TileResult(p.key, t.k, t.y0, t.y1, out, npu, run, (c1 - c0) / 1_000_000, (c2 - c1) / 1_000_000,
            System.currentTimeMillis() - since))
    }

    /** Under lock: band g's buffer freed and its state reset (only when no window of it is in flight). */
    private fun dropBand(p: Page, g: Int) {
        if (p.submitted[g] != p.placed[g]) return
        p.band[g] = null
        p.submitted[g] = 0
        p.placed[g] = 0
        p.done[g] = false
        p.bandCharged[g] = false
    }

    // ------------------------------------------------------------------ failures

    /** An invoke (or prep) failed: on a model that had worked, every model is recreated and the windows retried. */
    private fun failed(cur: Win, pending: Win?, e: Throwable) {
        if (e is CancelledException) { abandon(cur); pending?.let(::abandon); return }
        val bucket = cur.bucket
        if (bucket in worked) {
            abandon(cur); pending?.let(::abandon)
            resetModels()
        } else {
            abandon(cur); pending?.let(::abandon)
            pageFailed(cur.page, e)
        }
    }

    private fun failedUnpack(w: Win, e: Throwable) {
        synchronized(lock) { if (!w.page.closed) dropBandForce(w.page, w.g) }
        pageFailed(w.page, e)
    }

    /** A window that won't run after all: its band is rewound to what was placed. */
    private fun abandon(w: Win) {
        runCatching { w.prepped?.get() }
        synchronized(lock) {
            val p = w.page
            if (p.submitted[w.g] > p.placed[w.g]) p.submitted[w.g] = minOf(p.submitted[w.g], w.j)
            lock.notifyAll()
        }
    }

    private fun dropBandForce(p: Page, g: Int) {
        p.band[g] = null; p.submitted[g] = 0; p.placed[g] = 0; p.done[g] = false; p.bandCharged[g] = false
    }

    private fun pageFailed(p: Page, e: Throwable) {
        synchronized(lock) { if (pages[p.key] === p) pages.remove(p.key); p.closed = true }
        runCatching { onPageFailed(p.key, e) }
    }

    /** Model thread: every model closed (they may be bound to a dead service); the next window creates new ones. */
    private fun resetModels() {
        upscalers.values.forEach { runCatching { it.drain(); it.close() } }
        slots.values.forEach { runCatching { it.close() } }
        slots.clear(); slotErrors.clear(); upscalers.clear(); worked.clear()
        runCatching { onClosed() }
        modelResets++
        // windows in flight on the old models are gone: their bands start again
        synchronized(lock) { for (p in pages.values) for (g in p.band.indices) if (!p.done[g]) dropBandForce(p, g) }
    }

    /**
     * Model thread, only when no window is waiting: creates the next bucket's model that warmUp() asked for (one per
     * call, ~240 ms each on the NPU), and completes the requests once every bucket exists. Returns whether it did
     * anything. Earlier, all buckets were created before the first window, so the first page waited for all three.
     */
    private fun warmOne(): Boolean {
        if (synchronized(lock) { warmRequests.isEmpty() }) return false
        val missing = buckets.firstOrNull { it !in upscalers && it !in slotErrors }
        if (missing != null) {
            // the pipeline's code is shared by every bucket: warming the first one is enough, and the others' working
            // buffers aren't allocated before a page of their width needs them
            upscalerFor(missing)?.let { if (!pipelineWarm) { pipelineWarm = true; runCatching { warmPipeline(it, missing) } } }
            return true
        }
        val reqs = synchronized(lock) { ArrayList(warmRequests).also { warmRequests.clear() } }
        for (f in reqs) f.complete(buckets.associateWith { b -> runCatching { slots[b] ?: throw slotErrors[b]!! } })
        return true
    }

    /**
     * A blank window through every step of a real one, on each buffer slot, then a blank tile composed and turned
     * into the output: the first real strip used to pay ~0.5 s here (threads starting, the copy and quantise
     * code being compiled), which made the first second after opening a chapter show originals.
     */
    private fun warmPipeline(up: Upscaler, bucket: Int) {
        val img = RgbImage(bucket, stripHeight)
        val rs = com.hdfyer.engine.Span(0, 0, stripHeight)
        val cs = com.hdfyer.engine.Span(0, 0, bucket)
        val band = ByteArray(stripHeight * 2 * bucket * 2 * 3)
        if (up.pipelined) {
            repeat(WARM_WINDOWS) {
                val slot = up.nextSlot()
                up.prepWindow(slot, img, 0, stripHeight, 0, 0).get()
                up.invokeSlot(slot)
                up.unpackWindow(slot, band, stripHeight * 2, bucket * 2, rs, cs, -1, done = {}, failed = {}).get()
            }
        } else {
            up.runWindow(img, 0, stripHeight, rs, cs, band, stripHeight * 2, bucket * 2, -1)
        }
        val plan = TilePlan(bucket, stripHeight, bucket, stripHeight,
            PixelEngine.chunkPlan(bucket, stripHeight, stripHeight, options, canJoin = true), options.finish)
        val tile = plan.tiles.first()
        composeExec.submit { toOutput(plan.compose(tile, { band }, ::runParallel)) }.get()
    }

    private fun waitWhilePaused() {
        synchronized(lock) { while (paused && !closed) lock.wait(250) }
    }

    private fun runParallel(tasks: List<Runnable>) {
        cpuPool.invokeAll(tasks.map { Executors.callable(it) }).forEach { it.get() }
    }
}
