package com.hdfyer.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Test
import java.util.concurrent.Executors
import kotlin.random.Random

/** The codec, split in parts on a thread pool, must give exactly the bytes and floats of the original loops. */
class Int8CodecTest {
    private val pool = Executors.newFixedThreadPool(4)
    private val runner: (List<Runnable>) -> Unit = { t -> pool.invokeAll(t.map { Executors.callable(it) }).forEach { it.get() } }

    @Test fun quantizeMatchesTheOriginalLoop() {
        val r = Random(1)
        // the stitcher's inputs are byte / 255 in [0, 1], plus a few out-of-range values to exercise the clamp
        val src = FloatArray(384 * 876 * 3) { if (it % 997 == 0) r.nextFloat() * 4 - 2 else (r.nextInt(256) / 255f) }
        for ((scale, zp) in listOf(1 / 255f to -128, 0.0039215689f to -128, 0.0071f to 3)) {
            val want = ByteArray(src.size)
            val inv = 1f / scale
            for (i in src.indices) {                                   // CompiledStripModel's loop before the move
                val q = Math.round(src[i] * inv) + zp
                want[i] = (if (q < -128) -128 else if (q > 127) 127 else q).toByte()
            }
            val got = ByteArray(src.size)
            Int8Codec.split(src.size, 4, runner) { a, b -> Int8Codec.quantize(src, got, scale, zp, a, b) }
            assertArrayEquals(want, got)
        }
    }

    @Test fun interleaveMatchesTheOriginalLoop() {
        val (h, w) = 384 to 876
        val q = Random(2).nextBytes(h * w * 12)
        for ((scale, zp) in listOf(0.0052f to -97, 0.0039f to 0)) {
            val want = FloatArray(h * 2 * w * 2 * 3)
            var k = 0
            val ow = w * 2
            for (y in 0 until h) for (x in 0 until w) for (i in 0 until 2) for (j in 0 until 2) {   // the original
                var o = ((2 * y + i) * ow + 2 * x + j) * 3
                for (c in 0 until 3) { want[o++] = (q[k] - zp) * scale; k++ }
            }
            val got = FloatArray(want.size)
            val table = Int8Codec.dequantizeTable(scale, zp)
            Int8Codec.split(h, 4, runner) { a, b -> Int8Codec.interleave(q, table, got, w, a, b) }
            assertArrayEquals(want, got, 0f)                           // bit for bit: delta 0
        }
    }
}
