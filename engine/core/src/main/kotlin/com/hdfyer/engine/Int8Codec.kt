package com.hdfyer.engine

/**
 * The CPU steps around an INT8 model run: quantising the strip in, and dequantising + interleaving the v2raw output
 * (12 channels per pixel -> the 2x window) out. Moved here from :engine-npu's CompiledStripModel so they can run in
 * parallel (by row ranges) and be tested on the JVM, bit for bit against the original loops.
 *
 * Why it matters: on the tablet these two loops took about 60 ms of a 122 ms strip, single-threaded, against 42 ms
 * for the NPU call itself (measured on the tablet).
 */
object Int8Codec {
    /**
     * q = clamp(Math.round(x / scale) + zeroPoint, -128, 127) for src[from until to] -> dst: the original loop
     * exactly (same float ops: x * (1 / scale), then Math.round).
     */
    fun quantize(src: FloatArray, dst: ByteArray, scale: Float, zeroPoint: Int, from: Int, to: Int) {
        val inv = 1f / scale
        for (i in from until to) {
            val q = Math.round(src[i] * inv) + zeroPoint
            dst[i] = (if (q < -128) -128 else if (q > 127) 127 else q).toByte()
        }
    }

    /** (q - zeroPoint) * scale for every int8 q, indexed by q + 128: the same float op as per element, done once. */
    fun dequantizeTable(scale: Float, zeroPoint: Int): FloatArray = FloatArray(256) { (it - 128 - zeroPoint) * scale }

    /**
     * Input rows [rowFrom, rowTo) of a v2raw INT8 output (h x w x 12, channel (i*2 + j)*3 + c of pixel (y, x) is
     * colour c of output pixel (2y + i, 2x + j)) dequantised through [table] into the 2h x 2w x 3 float window [out].
     */
    fun interleave(q: ByteArray, table: FloatArray, out: FloatArray, w: Int, rowFrom: Int, rowTo: Int) {
        val ow = w * 2
        var k = rowFrom * w * 12
        for (y in rowFrom until rowTo) for (x in 0 until w) for (i in 0 until 2) for (j in 0 until 2) {
            var o = ((2 * y + i) * ow + 2 * x + j) * 3
            for (c in 0 until 3) out[o++] = table[q[k++] + 128]
        }
    }

    /** Runs body(from, to) over 0 until n in [parts] contiguous ranges through [runner] (in parallel, or not). */
    inline fun split(n: Int, parts: Int, runner: (List<Runnable>) -> Unit, crossinline body: (Int, Int) -> Unit) {
        val step = (n + parts - 1) / parts
        runner((0 until parts).mapNotNull { k ->
            val from = k * step
            val to = minOf(n, from + step)
            if (from < to) Runnable { body(from, to) } else null
        })
    }
}
