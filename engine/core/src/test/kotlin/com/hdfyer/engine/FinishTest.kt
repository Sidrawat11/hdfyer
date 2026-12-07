package com.hdfyer.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

class FinishTest {
    private val serial: (List<Runnable>) -> Unit = { tasks -> tasks.forEach { it.run() } }

    @Test
    fun kernelsMatchOpenCv() {
        // cv2.getGaussianKernel(7, 0.8, cv2.CV_32F).ravel()
        val k = Finish.gaussianKernel(0.8)
        assertEquals(7, k.size)
        val want = floatArrayOf(4.4074337e-04f, 2.1910314e-02f, 2.2831072e-01f, 4.9867645e-01f, 2.2831072e-01f, 2.1910314e-02f, 4.4074337e-04f)
        for (i in k.indices) assertEquals(want[i], k[i], 2e-6f)
    }

    @Test
    fun flatImageOnlyLosesNearBlack() {
        val img = RgbImage(300, 600)
        img.data.fill(120)
        assertArrayEquals(img.data, Finish.apply(img, serial).data)
        img.data.fill(14)
        assertTrue(Finish.apply(img, serial).data.all { it.toInt() == 0 })
    }

    @Test
    fun bandsGiveTheSameAnswerAsOneBand() {
        // bands of 256 rows with halos vs a page that fits in a single band
        val w = 97
        val tall = RgbImage(w, 700, Random(5).nextBytes(w * 700 * 3))
        val whole = Finish.apply(tall, serial)
        for (y0 in listOf(0, 200, 444)) {
            val h = 256
            val piece = RgbImage(w, h, tall.data.copyOfRange(y0 * w * 3, (y0 + h) * w * 3))
            val alone = Finish.apply(piece, serial)
            // only rows far from the piece's own (artificial) borders must agree
            for (y in 8 until h - 8) for (i in 0 until w * 3)
                assertEquals("row ${y0 + y}", whole.data[(y0 + y) * w * 3 + i], alone.data[y * w * 3 + i])
        }
    }
}
