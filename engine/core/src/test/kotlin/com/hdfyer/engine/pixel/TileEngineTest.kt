package com.hdfyer.engine.pixel

import com.hdfyer.engine.PipelinedStripModel
import com.hdfyer.engine.RgbImage
import com.hdfyer.engine.StripModel
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.util.Collections
import kotlin.random.Random

/**
 * 2x with an output that depends on where a pixel sits in its window (rows and columns), so overlapping windows
 * disagree and every blend (across and down) changes the result: a tile stitched in the wrong order or from the
 * wrong band shows. Pipelined (three parts, per-slot buffers) unless [serial].
 */
private class WindowModel(override val inputHeight: Int, override val inputWidth: Int, private val serial: Boolean = false) : PipelinedStripModel {
    override val scale = 2
    override val slots = 3
    private val n = inputHeight * inputWidth * 3
    private val slotIn = Array(slots) { FloatArray(n) }
    private val slotOut = Array(slots) { FloatArray(n * 4) }
    @Volatile var failing = false
    @Volatile var invokes = 0

    private fun compute(src: FloatArray, dst: FloatArray) {
        val ow = inputWidth * 2
        for (y in 0 until inputHeight * 2) for (x in 0 until ow) for (c in 0 until 3) {
            val v = src[((y / 2) * inputWidth + x / 2) * 3 + c]
            dst[(y * ow + x) * 3 + c] = 0.8f * v + 0.1f * y / (inputHeight * 2) + 0.05f * x / ow
        }
    }

    override fun prepare(slot: Int, input: FloatBuffer) { input.rewind(); input.get(slotIn[slot]) }
    override fun invoke(slot: Int) {
        if (failing) throw IllegalStateException("Failed to invoke the compiled model")
        invokes++
        compute(slotIn[slot], slotOut[slot])
    }
    override fun unpack(slot: Int, output: FloatBuffer) { output.rewind(); output.put(slotOut[slot]); output.rewind() }
    override fun run(input: FloatBuffer, output: FloatBuffer) {
        if (failing) throw IllegalStateException("Failed to invoke the compiled model")
        val a = FloatArray(n); input.rewind(); input.get(a)
        val b = FloatArray(n * 4); compute(a, b); output.rewind(); output.put(b); output.rewind()
        invokes++
    }
}

/** A plain StripModel (no three parts): the tile engine's serial path. */
private class SerialModel(h: Int, w: Int) : StripModel by WindowModel(h, w, serial = true)

class TileEngineTest {
    private val strip = 48
    private val buckets = listOf(48, 64)

    private fun rgba(w: Int, h: Int, seed: Int): ByteBuffer {
        val r = Random(seed)
        val b = ByteBuffer.allocateDirect(w * h * 4)
        repeat(w * h) { b.put((r.nextInt(256)).toByte()); b.put((r.nextInt(256)).toByte()); b.put((r.nextInt(256)).toByte()); b.put(-1) }
        b.flip()
        return b
    }

    private fun options(finish: Boolean, whole: Long = 1L shl 40) =
        PixelOptions(finish = finish, cpuThreads = 2, maxSourcePixels = whole, chunkPixels = 56L * 200, maxChunkedPixels = 1L shl 40)

    /** 0.4.0's page: PixelEngine, joined chunks for a tall page. */
    private fun reference(w: Int, h: Int, src: ByteBuffer, opt: PixelOptions, serial: Boolean): RgbImage = runBlocking {
        PixelEngine(buckets, strip,
            slotFor = { bw -> ModelSlot(if (serial) SerialModel(strip, bw) else WindowModel(strip, bw), "CPU", "test") },
            toOutput = { img: RgbImage -> img }, sizeOf = { it.data.size.toLong() }, options = opt,
            combine = { ps -> RgbImage(ps[0].width, ps.sumOf { it.height }, ps.fold(ByteArray(0)) { a, p -> a + p.data }) },
        ).use { it.upscale("ref", w, h, src.duplicate()).image }
    }

    private class Run(val engine: TileEngine<RgbImage>, val tiles: MutableList<TileResult<RgbImage>>, val bands: MutableList<BandResult>, val models: MutableList<WindowModel>)

    private fun tileEngine(opt: PixelOptions, serial: Boolean = false): Run {
        val tiles = Collections.synchronizedList(ArrayList<TileResult<RgbImage>>())
        val bands = Collections.synchronizedList(ArrayList<BandResult>())
        val models = Collections.synchronizedList(ArrayList<WindowModel>())
        val e = TileEngine(buckets, strip,
            slotFor = { bw -> ModelSlot(if (serial) SerialModel(strip, bw) else WindowModel(strip, bw).also { models += it }, "CPU", "test") },
            toOutput = { img: RgbImage -> img }, options = opt,
            onTile = { tiles += it }, onBand = { bands += it })
        return Run(e, tiles, bands, models)
    }

    private fun awaitTiles(r: Run, n: Int) {
        val until = System.currentTimeMillis() + 20_000
        while (r.tiles.size < n && System.currentTimeMillis() < until) Thread.sleep(5)
        assertEquals("tiles delivered", n, r.tiles.size)
    }

    /** The tiles, top to bottom, as one image. */
    private fun assemble(w: Int, h: Int, tiles: List<TileResult<RgbImage>>): RgbImage {
        val out = RgbImage(w * 2, h * 2)
        for (t in tiles) System.arraycopy(t.image.data, 0, out.data, t.y0 * 2 * w * 2 * 3, t.image.data.size)
        return out
    }

    private fun check(w: Int, h: Int, finish: Boolean, whole: Long = 1L shl 40, serial: Boolean = false, order: (List<Int>) -> List<Int> = { it }) {
        val src = rgba(w, h, w * 31 + h)
        val opt = options(finish, whole)
        val ref = reference(w, h, src, opt, serial)
        val r = tileEngine(opt, serial)
        r.engine.use { e ->
            e.open("p", w, h, src.duplicate())
            val plan = e.plan(w, h)
            e.setWanted(order(plan.tiles.map { it.k }).map { TileRef("p", it) })
            awaitTiles(r, plan.tiles.size)
            assertArrayEquals("${w}x$h finish=$finish whole=$whole serial=$serial", ref.data, assemble(w, h, r.tiles).data)
        }
    }

    @Test fun planTilesCoverThePageOnceInOrder() {
        for ((w, h, whole) in listOf(Triple(56, 700, 56L * 300), Triple(130, 300, 1L shl 40), Triple(40, 20, 1L shl 40))) {
            val r = tileEngine(options(false, whole))
            r.engine.use { e ->
                val plan = e.plan(w, h)
                var y = 0
                for (t in plan.tiles) { assertEquals(y, t.y0); assertTrue(t.y1 > t.y0); y = t.y1 }
                assertEquals(h, y)
                assertEquals(e.plan(w, h).windowCount, plan.bands.size * plan.cols.size)
            }
        }
        // the same windows as PixelEngine: as many strip rows as its stripRegions
        val pe = PixelEngine(buckets, strip, slotFor = { bw -> ModelSlot(WindowModel(strip, bw), "CPU", "t") },
            toOutput = { img: RgbImage -> img }, sizeOf = { 1L }, options = options(false, 56L * 300),
            combine = { it[0] })
        pe.use { assertEquals(it.stripRegions(56, 700).size, tileEngine(options(false, 56L * 300)).engine.use { e -> e.plan(56, 700).windowCount }) }
    }

    @Test fun tilesEqualThePageTopDown() = check(56, 300, finish = false)

    @Test fun tilesEqualThePageInAnyOrder() {
        check(56, 300, finish = false) { it.reversed() }
        check(56, 300, finish = false) { it.shuffled(Random(3)) }
    }

    @Test fun finishedTilesEqualTheFinishedPage() {
        check(56, 300, finish = true)
        check(56, 300, finish = true) { it.shuffled(Random(4)) }
    }

    @Test fun wideTiledPagesMatch() {
        check(130, 200, finish = false)
        check(130, 200, finish = true) { it.reversed() }
    }

    @Test fun chunkedTallPagesMatch040() {
        check(56, 700, finish = false, whole = 56L * 300)
        check(56, 700, finish = true, whole = 56L * 300) { it.shuffled(Random(5)) }
    }

    @Test fun serialModelsMatch() = check(56, 300, finish = true, serial = true)

    @Test fun parallelOpenGivesTheSamePixels() {
        val (w, h) = 56 to 301                                // rows that don't split evenly
        val src = rgba(w, h, 21)
        val a = tileEngine(options(false)); val b = tileEngine(options(false))
        a.engine.use { ea -> b.engine.use { eb ->
            ea.open("p", w, h, src.duplicate()); eb.open("p", w, h, src.duplicate(), parallel = true)
            assertArrayEquals(ea.source("p")!!.data, eb.source("p")!!.data)
        } }
    }

    @Test fun shortPagesMatch() = check(40, 20, finish = true)

    @Test fun pipelinedAndSerialBucketsMix() {
        // bucket 48 pipelined, bucket 64 serial (as a GPU fallback would be): windows of both, interleaved
        val tiles = Collections.synchronizedList(ArrayList<TileResult<RgbImage>>())
        TileEngine(buckets, strip,
            slotFor = { bw -> ModelSlot(if (bw == 64) SerialModel(strip, bw) else WindowModel(strip, bw), "CPU", "test") },
            toOutput = { img: RgbImage -> img }, options = options(false), onTile = { tiles += it }).use { e ->
            e.open("a", 40, 200, rgba(40, 200, 31)); e.open("b", 56, 200, rgba(56, 200, 32))
            val ta = e.plan(40, 200).tiles; val tb = e.plan(56, 200).tiles
            e.setWanted(ta.indices.flatMap { i -> listOfNotNull(ta.getOrNull(i)?.let { TileRef("a", it.k) }, tb.getOrNull(i)?.let { TileRef("b", it.k) }) })
            val until = System.currentTimeMillis() + 20_000
            while (tiles.size < ta.size + tb.size && System.currentTimeMillis() < until) Thread.sleep(5)
            assertEquals(ta.size + tb.size, tiles.size)
        }
    }

    @Test fun mostWantedTileStartsFirstEvenMidPage() {
        val (w, h) = 56 to 600
        val r = tileEngine(options(false))
        r.engine.use { e ->
            e.pause()                                         // nothing runs until the wanted list is in
            e.open("p", w, h, rgba(w, h, 9))
            val plan = e.plan(w, h)
            val mid = plan.tiles[plan.tiles.size / 2]
            e.setWanted(listOf(TileRef("p", mid.k), TileRef("p", plan.tiles[0].k)))
            e.resume()
            awaitTiles(r, 2)
            assertEquals(mid.k, r.tiles[0].k)
            assertTrue("first band run is one of the middle tile's", r.bands[0].g in mid.deps)
        }
    }

    @Test fun unwantedTilesNeverRun() {
        val (w, h) = 56 to 600
        val r = tileEngine(options(false))
        r.engine.use { e ->
            e.open("p", w, h, rgba(w, h, 10))
            val plan = e.plan(w, h)
            val t0 = plan.tiles[0]
            e.setWanted(listOf(TileRef("p", t0.k)))
            awaitTiles(r, 1)
            Thread.sleep(200)
            assertEquals(t0.deps.size.toLong() * plan.cols.size, e.windowsRun)
            assertEquals(0, e.pending())
        }
    }

    @Test fun evictedTileIsMadeAgainTheSame() {
        val (w, h) = 56 to 300
        val r = tileEngine(options(true))
        r.engine.use { e ->
            e.open("p", w, h, rgba(w, h, 11))
            val k = e.plan(w, h).tiles[2].k
            e.setWanted(listOf(TileRef("p", k)))
            awaitTiles(r, 1)
            e.evicted("p", k)
            e.close("p"); e.open("p", w, h, rgba(w, h, 11))     // its bands are gone with the page
            e.setWanted(listOf(TileRef("p", k)))
            awaitTiles(r, 2)
            assertArrayEquals(r.tiles[0].image.data, r.tiles[1].image.data)
            assertTrue(r.tiles[1].bandsRun > 0)
        }
    }

    @Test fun tilesFromTwoPagesInterleaveByWant() {
        val r = tileEngine(options(false))
        r.engine.use { e ->
            e.pause()
            e.open("a", 56, 300, rgba(56, 300, 12))
            e.open("b", 40, 300, rgba(40, 300, 13))              // another bucket: another model
            val ta = e.plan(56, 300).tiles; val tb = e.plan(40, 300).tiles
            e.setWanted(listOf(TileRef("b", tb[1].k), TileRef("a", ta[0].k), TileRef("b", tb[0].k)))
            e.resume()
            awaitTiles(r, 3)
            // the most wanted (page b's second tile) starts first: the first strip run is page b's. (Its band above
            // also completes b's first tile, which is then ready before the second.) Both pages, one pipeline.
            assertEquals("b", r.bands[0].key)
            assertTrue(r.bands[0].g in tb[1].deps)
            assertEquals(setOf("a" to ta[0].k, "b" to tb[0].k, "b" to tb[1].k), r.tiles.map { it.key to it.k }.toSet())
        }
    }

    @Test fun modelThatWorkedAndThenFailsIsRecreated() {
        val (w, h) = 56 to 300
        val src = rgba(w, h, 14)
        val ref = reference(w, h, src, options(false), serial = false)
        val r = tileEngine(options(false))
        r.engine.use { e ->
            e.open("p", w, h, src.duplicate())
            val plan = e.plan(w, h)
            e.setWanted(listOf(TileRef("p", plan.tiles[0].k)))
            awaitTiles(r, 1)
            r.models.forEach { it.failing = true }               // the APU service went away: these models are dead
            e.setWanted(plan.tiles.map { TileRef("p", it.k) })
            // the first model keeps failing; new ones (made after the reset) work
            awaitTiles(r, plan.tiles.size)
            assertEquals(1L, e.modelResets)
            assertArrayEquals(ref.data, assemble(w, h, r.tiles).data)
        }
    }

    @Test fun movingTheWindowDownMakesEachBandOnce() {
        val (w, h) = 56 to 600
        val r = tileEngine(options(false))
        r.engine.use { e ->
            e.open("p", w, h, rgba(w, h, 16))
            val tiles = e.plan(w, h).tiles
            // a window of two tiles sliding down one tile at a time, as the reader scrolls
            for (i in tiles.indices) {
                e.setWanted(tiles.subList(i, minOf(tiles.size, i + 2)).map { TileRef("p", it.k) })
                awaitTiles(r, minOf(tiles.size, i + 2))
            }
            assertEquals("each band once", e.plan(w, h).windowCount.toLong(), e.windowsRun)
        }
    }

    @Test fun warmUpCreatesEveryBucketButNotAheadOfWork() {
        val made = Collections.synchronizedList(ArrayList<Int>())
        TileEngine(buckets, strip, slotFor = { bw -> made += bw; ModelSlot(WindowModel(strip, bw), "CPU", "t") },
            toOutput = { img: RgbImage -> img }, options = options(false), onTile = {}).use { e ->
            e.pause()
            e.open("p", 56, 100, rgba(56, 100, 41))                // bucket 64
            e.setWanted(listOf(TileRef("p", e.plan(56, 100).tiles[0].k)))
            val f = e.warmUp()
            Thread.sleep(300)
            assertEquals("the waiting page's model first", 64, made.first())
            e.resume()
            assertEquals(setOf(48, 64), f.get(10, java.util.concurrent.TimeUnit.SECONDS).keys)
            assertTrue(f.get().values.all { it.isSuccess })
        }
    }

    @Test fun pauseHoldsTheNextWindow() {
        val r = tileEngine(options(false))
        r.engine.use { e ->
            e.pause()
            e.open("p", 56, 300, rgba(56, 300, 15))
            e.setWanted(e.plan(56, 300).tiles.map { TileRef("p", it.k) })
            Thread.sleep(300)
            assertEquals(0L, e.windowsRun)
            e.resume()
            awaitTiles(r, e.plan(56, 300).tiles.size)
        }
    }
}
