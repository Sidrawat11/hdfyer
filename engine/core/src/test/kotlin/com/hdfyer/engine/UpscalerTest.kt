package com.hdfyer.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.FloatBuffer
import kotlin.random.Random

/** A stand-in model: nearest-neighbour 2x. Whatever the plan, stitching its windows must give the NN 2x page. */
private class NearestModel(override val inputHeight: Int, override val inputWidth: Int) : StripModel {
    override val scale = 2
    var runs = 0
    override fun run(input: FloatBuffer, output: FloatBuffer) {
        runs++
        val ow = inputWidth * 2
        for (y in 0 until inputHeight * 2) for (x in 0 until ow) for (c in 0 until 3)
            output.put((y * ow + x) * 3 + c, input.get(((y / 2) * inputWidth + x / 2) * 3 + c))
    }
}

class UpscalerTest {
    private fun randomPage(w: Int, h: Int, seed: Int) = RgbImage(w, h, Random(seed).nextBytes(w * h * 3))

    private fun check(w: Int, h: Int, inH: Int, inW: Int) {
        val model = NearestModel(inH, inW)
        val up = Upscaler(model)
        val page = randomPage(w, h, w * 31 + h)
        val out = up.upscale(page)
        assertEquals(w * 2, out.width)
        assertEquals(h * 2, out.height)
        val plan = up.plan(w, h)
        assertEquals(plan.count, model.runs)
        var worst = 0
        for (y in 0 until h * 2) for (x in 0 until w * 2) for (c in 0 until 3) {
            val want = page.data[((y / 2) * w + x / 2) * 3 + c].toInt() and 0xFF
            val got = out.data[(y * w * 2 + x) * 3 + c].toInt() and 0xFF
            worst = maxOf(worst, kotlin.math.abs(want - got))
        }
        // blending two equal values can truncate one level low in double arithmetic (the desktop's numpy does too)
        assertTrue("${w}x$h with ${inW}x$inH windows: off by $worst", worst <= 1)
    }

    @Test fun shortNarrowPageIsReflectPadded() = check(70, 45, 140, 88)
    @Test fun exactlyOneWindow() = check(88, 140, 140, 88)
    @Test fun tallPageInStrips() = check(70, 500, 140, 88)
    @Test fun widePageInTiles() = check(250, 100, 140, 88)
    @Test fun wideAndTall() = check(301, 433, 140, 88)
    @Test fun realWindowOnAWidePage() = check(1500, 1700, 1400, 876)

    @Test
    fun copiesSplitOverAPoolGiveTheSameBytes() {
        val pool = java.util.concurrent.Executors.newFixedThreadPool(4)
        try {
            val runner: (List<Runnable>) -> Unit = { t -> pool.invokeAll(t.map { java.util.concurrent.Executors.callable(it) }).forEach { it.get() } }
            val page = randomPage(301, 433, 9)
            val serial = Upscaler(NearestModel(140, 88)).upscale(page)
            val pooled = Upscaler(NearestModel(140, 88), runner, parts = 3).upscale(page)
            org.junit.Assert.assertArrayEquals(serial.data, pooled.data)
        } finally {
            pool.shutdown()
        }
    }

    @Test
    fun cancelStopsBeforeTheNextRun() {
        val model = NearestModel(140, 88)
        var calls = 0
        try {
            Upscaler(model).upscale(randomPage(70, 500, 1), { if (calls++ >= 2) throw CancelledException() })
            throw AssertionError("not cancelled")
        } catch (e: CancelledException) {
            assertEquals(2, model.runs)
        }
    }

    @Test
    fun quantizeRoundsHalfToEvenAndClamps() {
        assertEquals(0, Upscaler.quantize(-0.3f))
        assertEquals(255, Upscaler.quantize(1.7f))
        assertEquals(128, Upscaler.quantize(128.5f / 255f))   // 128.5 -> 128 (even)
    }
}
