package com.hdfyer.engine.pixel

import com.hdfyer.engine.RgbImage
import com.hdfyer.engine.StripModel
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.random.Random

/** Nearest-neighbour 2x, so the expected output is known exactly. [gate]: each run waits for it, to hold a page mid-way. */
private class NearestModel(override val inputHeight: Int, override val inputWidth: Int) : StripModel {
    override val scale = 2
    @Volatile var runs = 0
    @Volatile var gate: CountDownLatch? = null
    override fun run(input: FloatBuffer, output: FloatBuffer) {
        gate?.await(5, TimeUnit.SECONDS)
        runs++
        val ow = inputWidth * 2
        for (y in 0 until inputHeight * 2) for (x in 0 until ow) for (c in 0 until 3)
            output.put((y * ow + x) * 3 + c, input.get(((y / 2) * inputWidth + x / 2) * 3 + c))
    }
}

/** [NearestModel] that throws on every run while [failing], as the NPU does once its service is gone. */
private class BreakableModel private constructor(private val inner: NearestModel) : StripModel by inner {
    constructor(inputHeight: Int, inputWidth: Int) : this(NearestModel(inputHeight, inputWidth))
    @Volatile var failing = false
    override fun run(input: FloatBuffer, output: FloatBuffer) {
        if (failing) throw IllegalStateException("Failed to invoke the compiled model")
        inner.run(input, output)
    }
}

class PixelEngineTest {
    private val strip = 48                    // windows must be wider than the planner's 32-pixel overlap
    private val buckets = listOf(48, 64)
    private val models = HashMap<Int, NearestModel>()

    private fun engine(cacheBytes: Long = 1L shl 30) = PixelEngine(
        buckets, strip,
        slotFor = { w -> ModelSlot(NearestModel(strip, w).also { models[w] = it }, "CPU", "nearest") },
        toOutput = { img: RgbImage -> img },
        sizeOf = { it.data.size.toLong() },
        options = PixelOptions(cacheBytes = cacheBytes, finish = false, cpuThreads = 2),
    )

    /** RGBA with every channel in 20..255, so the finish's near-black cleanup (< 15) never touches it. */
    private fun rgba(w: Int, h: Int, seed: Int): ByteBuffer {
        val r = Random(seed)
        val b = ByteBuffer.allocateDirect(w * h * 4)
        repeat(w * h) { b.put((20 + r.nextInt(236)).toByte()); b.put((20 + r.nextInt(236)).toByte()); b.put((20 + r.nextInt(236)).toByte()); b.put(-1) }
        b.flip()
        return b
    }

    @Test fun rgbaToRgbDropsAlpha() {
        val b = ByteBuffer.wrap(byteArrayOf(1, 2, 3, 4, 5, 6, 7, 8))
        val img = PixelEngine.rgbaToRgb(b, 2, 1)
        assertEquals(listOf<Byte>(1, 2, 3, 5, 6, 7), img.data.toList())
    }

    @Test fun upscalesToNearestNeighbour2x() = runBlocking {
        engine().use { e ->
            val (w, h) = 56 to 130                             // bucket 64, several 48-row strips
            val src = rgba(w, h, 1)
            val r = e.upscale("a", w, h, src)
            val out = r.image
            assertEquals(w * 2, out.width); assertEquals(h * 2, out.height)
            assertEquals("48x64", r.model)
            var worst = 0
            for (y in 0 until h * 2) for (x in 0 until w * 2) for (c in 0 until 3) {
                val want = src.get(((y / 2) * w + x / 2) * 4 + c).toInt() and 0xFF
                worst = maxOf(worst, kotlin.math.abs(want - (out.data[(y * w * 2 + x) * 3 + c].toInt() and 0xFF)))
            }
            assertTrue("off by $worst", worst <= 1)            // overlap blends may truncate one level
            assertEquals(r.stripsDown * r.tilesAcross, r.timings.stripMs.size)
        }
    }

    @Test fun secondRequestIsACacheHit() = runBlocking {
        engine().use { e ->
            val first = e.upscale("a", 20, 20, rgba(20, 20, 2))
            val runs = models.getValue(48).runs
            val again = e.upscale("a", 20, 20, rgba(20, 20, 2))
            assertSame(first, again)
            assertSame(first, e.cached("a"))
            assertEquals(runs, models.getValue(48).runs)       // no model run for the hit
            assertEquals(1L, e.computed)
        }
    }

    @Test fun byteCapEvictsOldestAndSkipsOversize() = runBlocking {
        val page = (20 * 2) * (20 * 2) * 3L                    // one 20x20 page, finished, in bytes
        engine(cacheBytes = page * 2).use { e ->
            e.upscale("a", 20, 20, rgba(20, 20, 1))
            e.upscale("b", 20, 20, rgba(20, 20, 2))
            e.upscale("c", 20, 20, rgba(20, 20, 3))
            assertNull(e.cached("a"))                          // the least recently used went
            assertTrue(e.cached("b") != null && e.cached("c") != null)
            assertTrue(e.cacheBytes <= page * 2)
        }
        engine(cacheBytes = page - 1).use { e ->
            e.upscale("big", 20, 20, rgba(20, 20, 4))          // bigger than the whole cache: returned, not kept
            assertNull(e.cached("big"))
        }
    }

    @Test fun lowerPriorityNumberRunsFirst() = runBlocking {
        engine().use { e ->
            e.warmUp()
            val gate = CountDownLatch(1)
            models.getValue(48).gate = gate                    // hold the first page so the rest queue up
            val done = Collections.synchronizedList(ArrayList<String>())
            val first = e.submit("hold", 20, 20, rgba(20, 20, 0), 0)
            while (e.runningKey() != "hold") Thread.sleep(5)
            val later = listOf("p5" to 5, "p1" to 1, "p3" to 3).map { (k, p) -> e.submit(k, 20, 20, rgba(20, 20, p), p).also { it.invokeOnCompletion { done += k } } }
            gate.countDown()
            first.await(); later.forEach { it.await() }
            assertEquals(listOf("p1", "p3", "p5"), done.toList())
        }
    }

    @Test fun pauseHoldsTheNextStrip() = runBlocking {
        engine().use { e ->
            e.warmUp()
            e.pause()
            val d = e.submit("a", 20, 100, rgba(20, 100, 1))   // several strips
            Thread.sleep(200)
            assertFalse(d.isCompleted)
            assertEquals(0, models.getValue(48).runs)
            e.resume()
            val r = withTimeout(5000) { d.await() }
            assertTrue(r.timings.pausedMs >= 150)
        }
    }

    @Test fun cancelAllExceptStopsTheRestButKeepsTheKept() = runBlocking {
        engine().use { e ->
            e.warmUp()
            val gate = CountDownLatch(1)
            models.getValue(48).gate = gate
            val running = e.submit("run", 20, 150, rgba(20, 150, 1)) // several strips, held at the first
            while (e.runningKey() != "run") Thread.sleep(5)
            val keep = e.submit("keep", 20, 20, rgba(20, 20, 2))
            val drop = e.submit("drop", 20, 20, rgba(20, 20, 3))
            e.cancelAllExcept(listOf("keep"))
            gate.countDown()
            for (d in listOf(running, drop)) {
                try { d.await(); fail("should be cancelled") } catch (_: CancellationException) {}
            }
            assertEquals("keep", keep.await().key)
            assertEquals(1L, e.cancelledRunning)
            assertEquals(0, e.pending())
        }
    }

    /** An engine that upscales pages over [whole] source pixels in chunks of about [chunk], joining RgbImages. */
    private fun chunkedEngine(whole: Long, chunk: Long, max: Long = 1L shl 40) = PixelEngine(
        buckets, strip,
        slotFor = { w -> ModelSlot(NearestModel(strip, w).also { models[w] = it }, "CPU", "nearest") },
        toOutput = { img: RgbImage -> img },
        sizeOf = { it.data.size.toLong() },
        options = PixelOptions(finish = false, cpuThreads = 2, maxSourcePixels = whole, chunkPixels = chunk, maxChunkedPixels = max),
        combine = { pieces -> RgbImage(pieces[0].width, pieces.sumOf { it.height }, pieces.fold(ByteArray(0)) { a, p -> a + p.data }) },
    )

    @Test fun tallPagesAreUpscaledInChunks() = runBlocking {
        val (w, h) = 56 to 700
        chunkedEngine(whole = 56L * 300, chunk = 56L * 200).use { e ->
            assertNull(e.unsupportedReason(w, h))
            assertEquals(4, e.chunks(w, h).size)                 // 200-row chunks (the minimum is 4 strips: 192)
            val src = rgba(w, h, 11)
            val r = e.upscale("tall", w, h, src)
            assertEquals(w * 2, r.image.width); assertEquals(h * 2, r.image.height)
            var worst = 0
            for (y in 0 until h * 2) for (x in 0 until w * 2) for (c in 0 until 3) {
                val want = src.get(((y / 2) * w + x / 2) * 4 + c).toInt() and 0xFF
                worst = maxOf(worst, kotlin.math.abs(want - (r.image.data[(y * w * 2 + x) * 3 + c].toInt() and 0xFF)))
            }
            assertTrue("off by $worst", worst <= 1)
            // the strip plan matches the run, and the strips' own rows (as the planner's: from where a strip's own
            // part starts to its window's end) cover the page top to bottom, in order, with no gap
            val regions = e.stripRegions(w, h)
            assertEquals(r.timings.stripMs.size, regions.size)
            assertEquals(r.stripsDown * r.tilesAcross, regions.size)
            var covered = 0; var last = -1
            for (g in regions.filter { it.j == 0 && it.y1 > it.y0 }) {
                assertTrue("gap at $covered", g.y0 <= covered); assertTrue(g.y0 >= last)
                last = g.y0; covered = maxOf(covered, g.y1)
            }
            assertEquals(h, covered)
            assertTrue("margin strips", regions.any { it.y0 == it.y1 })
        }
    }

    @Test fun pagesOverTheChunkedLimitAreRefused() {
        chunkedEngine(whole = 1000, chunk = 1000, max = 56L * 700).use { e ->
            assertNull(e.unsupportedReason(56, 700))
            assertTrue(e.unsupportedReason(56, 701)!!.startsWith("too large"))
        }
        // without a way to join chunks, the whole-page limit still applies
        PixelEngine(buckets, strip, slotFor = { w -> ModelSlot(NearestModel(strip, w), "CPU", "nearest") },
            toOutput = { img: RgbImage -> img }, sizeOf = { it.data.size.toLong() },
            options = PixelOptions(finish = false, maxSourcePixels = 1000)).use { e ->
            assertTrue(e.unsupportedReason(56, 700)!!.startsWith("too large"))
            assertEquals(1, e.chunks(56, 700).size)
        }
    }

    @Test fun normalPagesKeepOneChunkAndThePlannerStrips() = runBlocking {
        engine().use { e ->
            val (w, h) = 130 to 130
            assertEquals(1, e.chunks(w, h).size)
            val r = e.upscale("n", w, h, rgba(w, h, 12))
            val regions = e.stripRegions(w, h)
            assertEquals(r.stripsDown * r.tilesAcross, regions.size)
            assertTrue(regions.all { it.y1 > it.y0 && it.x1 > it.x0 })
        }
    }

    @Test fun widePagesAreTiledAtTheWidestBucket() = runBlocking {
        engine().use { e ->
            assertNull(e.unsupportedReason(130, 10))             // wider than every bucket: tiled, not refused
            assertEquals(64, e.bucketFor(130))
            val (w, h) = 130 to 60
            val src = rgba(w, h, 5)
            val r = e.upscale("wide", w, h, src)
            assertTrue("tiles across: ${r.tilesAcross}", r.tilesAcross >= 2)
            var worst = 0
            for (y in 0 until h * 2) for (x in 0 until w * 2) for (c in 0 until 3) {
                val want = src.get(((y / 2) * w + x / 2) * 4 + c).toInt() and 0xFF
                worst = maxOf(worst, kotlin.math.abs(want - (r.image.data[(y * w * 2 + x) * 3 + c].toInt() and 0xFF)))
            }
            assertTrue("off by $worst", worst <= 1)
        }
    }

    @Test fun finishOffReturnsTheModelOutputUntouched() = runBlocking {
        // near-black input: the finish's cleanup would zero it, so an untouched output proves no finish step ran
        val dark = ByteBuffer.allocateDirect(20 * 20 * 4).apply { repeat(400) { put(8); put(9); put(10); put(-1) }; flip() }
        PixelEngine(buckets, strip, { w -> ModelSlot(NearestModel(strip, w), "CPU", "nearest") }, { img: RgbImage -> img },
            { it.data.size.toLong() }, PixelOptions(finish = false, cpuThreads = 2)).use { e ->
            val r = e.upscale("dark", 20, 20, dark)
            assertFalse(r.finishApplied)
            assertEquals(0, r.image.data.count { it.toInt() == 0 })
        }
        PixelEngine(buckets, strip, { w -> ModelSlot(NearestModel(strip, w), "CPU", "nearest") }, { img: RgbImage -> img },
            { it.data.size.toLong() }, PixelOptions(finish = true, cpuThreads = 2)).use { e ->
            val r = e.upscale("dark", 20, 20, dark)
            assertTrue(r.finishApplied)
            assertEquals(r.image.data.size, r.image.data.count { it.toInt() == 0 })   // the cleanup blacked it out
        }
    }

    @Test fun modelTimingSplitReachesThePage() = runBlocking {
        val timed = object : StripModel by NearestModel(strip, 48) {
            override val lastInvokeMs = 7L
            override val lastQuantizeMs = 3L
            override val lastDequantizeMs = 5L
        }
        PixelEngine(buckets, strip, { _ -> ModelSlot(timed, "NPU", "timed") }, { img: RgbImage -> img },
            { it.data.size.toLong() }, PixelOptions(finish = false, cpuThreads = 2)).use { e ->
            val t = e.upscale("t", 20, 100, rgba(20, 100, 1)).timings
            assertEquals(t.stripMs.size, t.stripInvokeMs.size)
            assertTrue(t.stripInvokeMs.all { it == 7L } && t.stripQuantizeMs.all { it == 3L } && t.stripDequantizeMs.all { it == 5L })
        }
    }

    /** Engine whose models can be broken; [brokenFromStart]: a new model fails from its first run. */
    private fun breakableEngine(made: MutableList<BreakableModel>, closes: MutableList<String>, brokenFromStart: Boolean = false) =
        PixelEngine(
            buckets, strip,
            slotFor = { w ->
                val n = made.size + 1
                val m = BreakableModel(strip, w).also { it.failing = brokenFromStart; made += it }
                ModelSlot(m, "NPU", "breakable #$n") { closes += "model #$n" }
            },
            toOutput = { img: RgbImage -> img },
            sizeOf = { it.data.size.toLong() },
            options = PixelOptions(finish = false, cpuThreads = 2),
            onClosed = { closes += "env" },
        )

    @Test fun modelThatWorkedAndThenFailsIsRecreatedAndThePageRetried() = runBlocking {
        val made = ArrayList<BreakableModel>()
        val closes = Collections.synchronizedList(ArrayList<String>())
        breakableEngine(made, closes).use { e ->
            e.upscale("a", 56, 100, rgba(56, 100, 1))
            made.single().failing = true                       // the service died: the old model fails from now on
            val r = e.upscale("b", 56, 100, rgba(56, 100, 2))
            assertEquals(112, r.image.width)
            assertEquals("breakable #2", r.modelLabel)
            assertEquals(1L, e.modelResets)
            assertEquals(listOf("model #1", "env"), closes.toList())
        }
    }

    @Test fun modelThatNeverWorkedIsNotRetried() = runBlocking {
        val made = ArrayList<BreakableModel>()
        val closes = Collections.synchronizedList(ArrayList<String>())
        breakableEngine(made, closes, brokenFromStart = true).use { e ->
            try { e.upscale("a", 56, 100, rgba(56, 100, 1)); fail() } catch (x: IllegalStateException) { }
            assertEquals(1, made.size)
            assertEquals(0L, e.modelResets)
            assertTrue(closes.isEmpty())
        }
    }
}
