package com.hdfyer.engine

import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * The desktop finish (hdfyer/render/finish.py), on the stitched 2x page: edge-masked unsharp mask at amount 1.0,
 * radius 0.8, then cleanup_near_black (pixels with every channel below 15 become black).
 *
 * USM: luma detail (luma minus its gaussian of radius 0.8) is added to all three channels, weighted by an edge mask:
 * the smoothstep of the edge strength (Sobel of the luma blurred by 0.7, in levels per pixel, between 6 and 30),
 * blurred by 1.0. Same kernels, borders and float32 arithmetic as the OpenCV code: gaussians of radius ceil(3 sigma)
 * with reflect-101 borders, Sobel with replicated borders, the result rounded half to even and added saturating.
 *
 * Computed in bands of 128 rows, in parallel. Each band computes its intermediates on enough extra rows (3 for the mask
 * blur, 1 for Sobel, 3 for the luma blurs) that it equals a whole-page pass exactly.
 */
object Finish {
    const val AMOUNT = 1.0f
    const val RADIUS = 0.8
    private const val LO = 6f
    private const val HI = 30f
    const val BLACK_THRESHOLD = 15
    private const val BAND = 128      // rows per task: ~8 float rows-of-intermediates each, so 4 threads stay small on wide pages

    // Luma weights for R, G, B (the desktop's LUMA is B, G, R = 0.114, 0.587, 0.299).
    private const val WR = 0.299f
    private const val WG = 0.587f
    private const val WB = 0.114f

    private val K_DETAIL = gaussianKernel(RADIUS)
    private val K_EDGE = gaussianKernel(0.7)
    private val K_MASK = gaussianKernel(1.0)

    /** cv2.getGaussianKernel(2r + 1, sigma, CV_32F) with r = max(1, ceil(3 sigma)). */
    fun gaussianKernel(sigma: Double): FloatArray {
        val r = max(1, ceil(3 * sigma).toInt())
        val n = 2 * r + 1
        val scale2X = -0.5 / (sigma * sigma)
        val k = FloatArray(n)
        var sum = 0.0
        for (i in 0 until n) {
            val x = i - (n - 1) * 0.5
            k[i] = exp(scale2X * x * x).toFloat()
            sum += k[i]
        }
        val inv = 1.0 / sum
        for (i in 0 until n) k[i] = (k[i] * inv).toFloat()
        return k
    }

    /** OpenCV's BORDER_REFLECT_101 (gfedcb|abcdefgh|gfedcba). */
    fun reflect101(i: Int, n: Int): Int {
        if (n == 1) return 0
        var j = i
        while (j < 0 || j >= n) {
            if (j < 0) j = -j
            if (j >= n) j = 2 * n - 2 - j
        }
        return j
    }

    /** The finished page. [runner] runs the band tasks (in parallel, or not) and returns when all are done. */
    fun apply(src: RgbImage, runner: (List<Runnable>) -> Unit, sharpen: Boolean = true): RgbImage {
        val out = RgbImage(src.width, src.height)
        val tasks = (0 until src.height step BAND).map { y0 ->
            Runnable { band(src, 0, src.height, out, 0, y0, min(src.height, y0 + BAND), sharpen) }
        }
        runner(tasks)
        return out
    }

    /** Extra rows above and below that rows [y0, y1) of the finish read (3 + 1 + 3: mask blur, Sobel, luma blur). */
    const val CONTEXT = 7

    /**
     * Rows [y0, y1) of the finished image, without the whole image: [src] holds rows [srcRow0, srcRow0 + src.height)
     * of an image [height] rows tall, at least rows y0 - CONTEXT until y1 + CONTEXT where the image has them. Equal,
     * byte for byte, to the same rows of apply() on the whole image (same bands of work, same borders). The tile
     * engine finishes each tile this way.
     */
    fun applyRows(src: RgbImage, srcRow0: Int, height: Int, y0: Int, y1: Int, runner: (List<Runnable>) -> Unit,
                  sharpen: Boolean = true): RgbImage {
        require(srcRow0 <= maxOf(0, y0 - CONTEXT) && srcRow0 + src.height >= minOf(height, y1 + CONTEXT)) {
            "rows $srcRow0 + ${src.height} don't cover $y0 until $y1 with context"
        }
        val out = RgbImage(src.width, y1 - y0)
        val tasks = (y0 until y1 step BAND).map { a ->
            Runnable { band(src, srcRow0, height, out, y0, a, min(y1, a + BAND), sharpen) }
        }
        runner(tasks)
        return out
    }

    /**
     * Finishes rows [y0, y1) of an image [h] rows tall. [src] holds its rows from [srcRow0]; [out] receives rows
     * from [outRow0]. (apply(): both from 0.)
     */
    private fun band(src: RgbImage, srcRow0: Int, h: Int, out: RgbImage, outRow0: Int, y0: Int, y1: Int, sharpen: Boolean) {
        val w = src.width
        val d = src.data
        if (!sharpen) {
            System.arraycopy(d, (y0 - srcRow0) * w * 3, out.data, (y0 - outRow0) * w * 3, (y1 - y0) * w * 3)
            cleanup(out.data, (y0 - outRow0) * w * 3, (y1 - outRow0) * w * 3)
            return
        }
        val ma = max(0, y0 - 3); val mb = min(h, y1 + 3)            // edge mask rows (blurred by 1.0 below)
        val ba = max(0, ma - 1); val bb = min(h, mb + 1)            // luma blurred by 0.7, the Sobel input
        val la = max(0, min(ba, y0) - 3); val lb = min(h, max(bb, y1) + 3)   // luma

        // luma, then both luma blurs' horizontal passes
        val ln = lb - la
        val luma = FloatArray(ln * w)
        for (r in 0 until ln) {
            var p = (la + r - srcRow0) * w * 3
            val o = r * w
            for (c in 0 until w) {
                val rr = (d[p].toInt() and 0xFF).toFloat()
                val gg = (d[p + 1].toInt() and 0xFF).toFloat()
                val bl = (d[p + 2].toInt() and 0xFF).toFloat()
                luma[o + c] = (bl * WB + gg * WG) + rr * WR
                p += 3
            }
        }
        val hEdge = horizontal(luma, ln, w, K_EDGE)
        val hDetail = horizontal(luma, ln, w, K_DETAIL)

        // luma blurred by 0.7 on rows ba until bb
        val yb = vertical(hEdge, la, ba, bb, w, h, K_EDGE)
        // detail = luma - its blur of radius 0.8, on rows y0 until y1
        val bn = y1 - y0
        val detail = vertical(hDetail, la, y0, y1, w, h, K_DETAIL)
        for (r in 0 until bn) {
            val o = r * w
            val lo = (y0 + r - la) * w
            for (c in 0 until w) detail[o + c] = luma[lo + c] - detail[o + c]
        }

        // edge mask on rows ma until mb: Sobel (replicated borders) -> levels per pixel -> smoothstep
        val mn = mb - ma
        val mask = FloatArray(mn * w)
        val scale = 0.125f / (HI - LO)
        val shift = LO / (HI - LO)
        for (r in 0 until mn) {
            val y = ma + r
            val up = (max(0, y - 1) - ba) * w
            val mid = (y - ba) * w
            val dn = (min(h - 1, y + 1) - ba) * w
            for (c in 0 until w) {
                val cl = max(0, c - 1)
                val cr = min(w - 1, c + 1)
                val gx = (yb[up + cr] - yb[up + cl]) + 2f * (yb[mid + cr] - yb[mid + cl]) + (yb[dn + cr] - yb[dn + cl])
                val gy = (yb[dn + cl] + 2f * yb[dn + c] + yb[dn + cr]) - (yb[up + cl] + 2f * yb[up + c] + yb[up + cr])
                var t = sqrt(gx * gx + gy * gy) * scale - shift
                t = if (t < 0f) 0f else if (t > 1f) 1f else t
                mask[r * w + c] = (t * t) * (3f - 2f * t)
            }
        }
        val weight = vertical(horizontal(mask, mn, w, K_MASK), ma, y0, y1, w, h, K_MASK)

        // out = saturate(src + rint(weight * detail)) on every channel, then the near-black cleanup
        val o = out.data
        for (r in 0 until bn) {
            var p = (y0 + r - srcRow0) * w * 3
            var q0 = (y0 + r - outRow0) * w * 3
            val q = r * w
            for (c in 0 until w) {
                val delta = Math.rint((weight[q + c] * detail[q + c] * AMOUNT).toDouble()).toInt()
                o[q0] = sat((d[p].toInt() and 0xFF) + delta)
                o[q0 + 1] = sat((d[p + 1].toInt() and 0xFF) + delta)
                o[q0 + 2] = sat((d[p + 2].toInt() and 0xFF) + delta)
                p += 3
                q0 += 3
            }
        }
        cleanup(o, (y0 - outRow0) * w * 3, (y1 - outRow0) * w * 3)
    }

    /** Pixels whose three channels are all below BLACK_THRESHOLD become pure black. */
    private fun cleanup(px: ByteArray, from: Int, to: Int) {
        var p = from
        while (p < to) {
            if ((px[p].toInt() and 0xFF) < BLACK_THRESHOLD && (px[p + 1].toInt() and 0xFF) < BLACK_THRESHOLD &&
                (px[p + 2].toInt() and 0xFF) < BLACK_THRESHOLD) {
                px[p] = 0; px[p + 1] = 0; px[p + 2] = 0
            }
            p += 3
        }
    }

    private fun sat(v: Int): Byte = (if (v < 0) 0 else if (v > 255) 255 else v).toByte()

    /** Horizontal pass of a separable filter over n rows of width w, reflect-101 at the left and right edges. */
    private fun horizontal(src: FloatArray, n: Int, w: Int, k: FloatArray): FloatArray {
        val r = k.size / 2
        val dst = FloatArray(n * w)
        val idx = IntArray(w + 2 * r) { reflect101(it - r, w) }
        for (row in 0 until n) {
            val o = row * w
            for (c in 0 until w) {
                var acc = 0f
                for (t in k.indices) acc += k[t] * src[o + idx[c + t]]
                dst[o + c] = acc
            }
        }
        return dst
    }

    /**
     * Vertical pass for page rows [from, to), reading [src] whose first row is page row [srcRow0]; rows beyond the
     * page are reflect-101'd (the band bounds above guarantee they fall inside src).
     */
    private fun vertical(src: FloatArray, srcRow0: Int, from: Int, to: Int, w: Int, h: Int, k: FloatArray): FloatArray {
        val r = k.size / 2
        val dst = FloatArray((to - from) * w)
        val rows = IntArray(k.size)
        for (y in from until to) {
            for (t in k.indices) rows[t] = (reflect101(y - r + t, h) - srcRow0) * w
            val o = (y - from) * w
            for (c in 0 until w) {
                var acc = 0f
                for (t in k.indices) acc += k[t] * src[rows[t] + c]
                dst[o + c] = acc
            }
        }
        return dst
    }
}
