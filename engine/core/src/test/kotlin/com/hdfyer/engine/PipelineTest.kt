package com.hdfyer.engine

import com.hdfyer.engine.pixel.ModelSlot
import com.hdfyer.engine.pixel.PixelEngine
import com.hdfyer.engine.pixel.PixelOptions
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.util.concurrent.Executors
import kotlin.random.Random

/**
 * A stand-in for CompiledStripModel's three parts: per-slot buffers like the real one, a non-trivial output
 * (a pixel's value depends on its neighbours, so a strip landing in the wrong place or slot shows), and a small
 * delay in invoke so the stages really overlap.
 */
private class SlottedModel(override val inputHeight: Int, override val inputWidth: Int, override val slots: Int = 3) : PipelinedStripModel {
    override val scale = 2
    private val n = inputHeight * inputWidth * 3
    private val slotIn = Array(slots) { FloatArray(n) }
    private val slotOut = Array(slots) { FloatArray(n * 4) }
    private val scratchIn = FloatArray(n)
    @Volatile var invokes = 0

    override fun prepare(slot: Int, input: FloatBuffer) {
        input.rewind(); input.get(scratchIn); scratchIn.copyInto(slotIn[slot])
    }

    override fun invoke(slot: Int) {
        invokes++
        Thread.sleep(1)
        val src = slotIn[slot]; val dst = slotOut[slot]
        val ow = inputWidth * 2
        for (y in 0 until inputHeight * 2) for (x in 0 until ow) for (c in 0 until 3) {
            val a = src[((y / 2) * inputWidth + x / 2) * 3 + c]
            val b = src[((y / 2) * inputWidth + minOf(inputWidth - 1, x / 2 + 1)) * 3 + c]
            dst[(y * ow + x) * 3 + c] = 0.75f * a + 0.25f * b
        }
    }

    override fun unpack(slot: Int, output: FloatBuffer) {
        output.rewind(); output.put(slotOut[slot]); output.rewind()
    }

    override fun run(input: FloatBuffer, output: FloatBuffer) {
        prepare(0, input); invoke(0); unpack(0, output)
    }
}

class PipelineTest {
    private val pool = Executors.newFixedThreadPool(4)
    private val runner: (List<Runnable>) -> Unit = { t -> pool.invokeAll(t.map { Executors.callable(it) }).forEach { it.get() } }
    private fun page(w: Int, h: Int, seed: Int) = RgbImage(w, h, Random(seed).nextBytes(w * h * 3))

    @Test fun chunkedPipelinedPagesMatchWholePages() = runBlocking {
        val (w, h) = 60 to 900
        fun eng(whole: Long) = PixelEngine(listOf(64), 48,
            slotFor = { bw -> ModelSlot(SlottedModel(48, bw), "CPU", "slotted") },
            toOutput = { img: RgbImage -> img }, sizeOf = { it.data.size.toLong() },
            options = PixelOptions(finish = false, cpuThreads = 2, maxSourcePixels = whole, chunkPixels = 60L * 250),
            combine = { ps -> RgbImage(ps[0].width, ps.sumOf { it.height }, ps.fold(ByteArray(0)) { a, p -> a + p.data }) })
        val rgba = ByteBuffer.allocateDirect(w * h * 4).apply { put(Random(7).nextBytes(w * h * 4)); flip() }
        val whole = eng(1L shl 40).use { it.upscale("p", w, h, rgba.duplicate()) }
        val chunked = eng(60L * 300).use { e ->
            assertEquals(4, e.chunks(w, h).size)
            e.upscale("p", w, h, rgba.duplicate()).also { assertEquals(e.stripRegions(w, h).size, it.timings.stripInvokeMs.size) }
        }
        assertEquals(h * 2, chunked.image.height)
        var worst = 0
        for (i in whole.image.data.indices) worst = maxOf(worst, kotlin.math.abs((whole.image.data[i].toInt() and 0xFF) - (chunked.image.data[i].toInt() and 0xFF)))
        assertTrue("off by $worst", worst <= 1)
    }

    @Test fun pipelinedPagesAreByteIdenticalToSerial() {
        // one window, strips down only, tiles across only, both, and short pages padded up to the window
        for ((w, h) in listOf(40 to 40, 60 to 300, 150 to 70, 170 to 260, 30 to 20)) {
            val img = page(w, h, w * 7 + h)
            val serial = Upscaler(SlottedModel(64, 64), runner).upscale(img)
            val up = Upscaler(SlottedModel(64, 64), runner)
            val piped = up.upscalePipelined(img)
            assertArrayEquals("${w}x$h", serial.data, piped.page.get().data)
            assertTrue(piped.stages.all { it != null })
            // the same Upscaler again, the slot rotation now offset: still identical
            assertArrayEquals("${w}x$h again", serial.data, up.upscalePipelined(img).page.get().data)
            up.close()
        }
    }

    @Test fun cancelStopsAtAStripAndLeavesNothingRunning() {
        val model = SlottedModel(64, 64)
        val up = Upscaler(model, runner)
        var calls = 0
        try {
            up.upscalePipelined(page(60, 400, 1)) { if (++calls == 3) throw CancelledException() }
            fail("should be cancelled")
        } catch (_: CancelledException) {}
        assertEquals(2, model.invokes)                         // stopped before the third accelerator call
        // and the Upscaler still works after it, byte for byte
        val img = page(60, 300, 2)
        assertArrayEquals(Upscaler(SlottedModel(64, 64), runner).upscale(img).data, up.upscalePipelined(img).page.get().data)
        up.close()
    }

    @Test fun engineOutputIsTheSameWithAndWithoutThePipeline() = runBlocking {
        val pages = (0 until 5).map { page(60 + it * 30, 150 + it * 40, it) }
        fun engine(pipeline: Boolean) = PixelEngine(listOf(64, 96), 64,
            { w -> ModelSlot(SlottedModel(64, w), "CPU", "slotted") }, { img: RgbImage -> img }, { it.data.size.toLong() },
            PixelOptions(finish = true, cpuThreads = 2, pipeline = pipeline))
        val rgba = { img: RgbImage ->
            ByteBuffer.allocateDirect(img.width * img.height * 4).apply {
                for (i in 0 until img.width * img.height) { put(img.data[i * 3]); put(img.data[i * 3 + 1]); put(img.data[i * 3 + 2]); put(-1) }
                flip()
            }
        }
        val serial = engine(false).use { e -> pages.mapIndexed { i, p -> e.upscale("p$i", p.width, p.height, rgba(p)) }.map { it.image.data } }
        // all queued at once: pages overlap (the next starts while the previous one's last strips unpack)
        val piped = engine(true).use { e ->
            val ds = pages.mapIndexed { i, p -> e.submit("p$i", p.width, p.height, rgba(p)) }
            ds.map { it.await() }.also { r -> assertTrue(r.all { it.timings.npuMs >= 0 && it.timings.stripPrepMs.size == it.stripsDown * it.tilesAcross }) }
                .map { it.image.data }
        }
        serial.zip(piped).forEachIndexed { i, (a, b) -> assertArrayEquals("page $i", a, b) }
    }
}
