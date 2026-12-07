// SPDX-License-Identifier: Apache-2.0
package com.hdfyer.demo

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.animation.AccelerateDecelerateInterpolator
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Before/after slider with pinch-zoom. Left of the slider: the input image, enlarged 2x by the platform's default
 * bitmap scaling (bilinear filtering, Paint.FILTER_BITMAP_FLAG). Right of it: HDFyer's 2x output. Both go through the
 * same zoom, so the only difference is how the 2x image was made.
 *
 * Coordinates: "content" is the 2x image's pixel grid; [zoom] is view pixels per content pixel.
 */
class CompareView(context: Context) : View(context) {
    private var before: Bitmap? = null
    private var hd: List<Bitmap> = emptyList()
    private var contentW = 0
    private var contentH = 0

    /** Slider position, 0..1 of the view's width: before is shown left of it, HD right of it. */
    var slider = 0.5f
        set(v) { field = v.coerceIn(0f, 1f); invalidate() }

    private var zoom = 1f
    private var tx = 0f
    private var ty = 0f
    private var fitted = false

    private val density = resources.displayMetrics.density
    private val bilinear = Paint(Paint.FILTER_BITMAP_FLAG)
    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; strokeWidth = 2 * density }
    private val handle = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
    private val handleEdge = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF1E2430.toInt() }
    private val label = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 15 * density; isFakeBoldText = true }
    private val labelBg = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xB0000000.toInt() }
    private val m = Matrix()
    private var animator: ValueAnimator? = null

    fun setImages(input: Bitmap?, output: List<Bitmap>, width: Int, height: Int) {
        before = input; hd = output; contentW = width; contentH = height
        fitted = false; invalidate()
    }

    val hasResult: Boolean get() = hd.isNotEmpty()

    private fun fitZoom() = if (contentW == 0 || width == 0) 1f else min(width.toFloat() / contentW, height.toFloat() / contentH)

    /** Fit the whole image in the view. */
    fun fit() {
        zoom = fitZoom(); tx = (width - contentW * zoom) / 2; ty = (height - contentH * zoom) / 2; fitted = true; invalidate()
    }

    /** Centre content point ([cx], [cy]) at [factor] times the fit-to-width zoom (tall images: fit-to-width, not to height). */
    fun zoomTo(factor: Float, cx: Float, cy: Float) {
        zoom = (if (contentW == 0) 1f else width.toFloat() / contentW) * factor; tx = width / 2f - cx * zoom; ty = height / 2f - cy * zoom; fitted = true; clamp(); invalidate()
    }

    /** Animates the slider to [to] over [ms]. */
    fun animateSlider(to: Float, ms: Long, then: () -> Unit = {}) = animate(ms, then) { t, from -> slider = from[0] + (to - from[0]) * t }

    /** Animates from the current view to the whole image fitted, over [ms]. */
    fun animateFit(ms: Long, then: () -> Unit = {}) {
        val z1 = fitZoom(); val x1 = (width - contentW * z1) / 2; val y1 = (height - contentH * z1) / 2
        animate(ms, then) { t, from ->
            zoom = from[1] + (z1 - from[1]) * t; tx = from[2] + (x1 - from[2]) * t; ty = from[3] + (y1 - from[3]) * t; invalidate()
        }
    }

    private fun animate(ms: Long, then: () -> Unit, step: (Float, FloatArray) -> Unit) {
        animator?.cancel()
        val from = floatArrayOf(slider, zoom, tx, ty)
        animator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = ms; interpolator = AccelerateDecelerateInterpolator()
            addUpdateListener { step(it.animatedValue as Float, from) }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: android.animation.Animator) { then() }
            })
            start()
        }
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) { if (!fitted || oldw == 0) fit() }

    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(0xFF101418.toInt())
        val b = before ?: return
        if (!fitted) fit()
        val split = if (hd.isEmpty()) width.toFloat() else slider * width
        m.reset(); m.postScale(zoom, zoom); m.postTranslate(tx, ty)
        // before: the input enlarged 2x with bilinear filtering, then the shared zoom
        canvas.save()
        canvas.clipRect(0f, 0f, split, height.toFloat())
        canvas.concat(m)
        canvas.scale(contentW.toFloat() / b.width, contentH.toFloat() / b.height)
        canvas.drawBitmap(b, 0f, 0f, bilinear)
        canvas.restore()
        if (hd.isEmpty()) return
        canvas.save()
        canvas.clipRect(split, 0f, width.toFloat(), height.toFloat())
        canvas.concat(m)
        var y = 0f
        for (s in hd) { canvas.drawBitmap(s, 0f, y, bilinear); y += s.height }
        canvas.restore()
        // the slider and the two labels
        canvas.drawLine(split, 0f, split, height.toFloat(), line)
        canvas.drawCircle(split, height / 2f, 18 * density, handleEdge)
        canvas.drawCircle(split, height / 2f, 15 * density, handle)
        tag(canvas, "Input (bilinear)", 12 * density, left = true, visible = split > 40 * density)
        tag(canvas, "HDFyer 2x", width - 12 * density, left = false, visible = split < width - 40 * density)
    }

    private fun tag(c: Canvas, text: String, x: Float, left: Boolean, visible: Boolean) {
        if (!visible) return
        val w = label.measureText(text); val pad = 8 * density; val top = 12 * density
        val x0 = if (left) x else x - w - 2 * pad
        c.drawRoundRect(RectF(x0, top, x0 + w + 2 * pad, top + label.textSize + 2 * pad), 6 * density, 6 * density, labelBg)
        c.drawText(text, x0 + pad, top + pad + label.textSize * 0.85f, label)
    }

    // ------------------------------------------------------------------ touch: drag the slider, or pan and pinch-zoom
    private var dragSlider = false
    private var lastX = 0f
    private var lastY = 0f
    private val scaler = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(d: ScaleGestureDetector): Boolean {
            val z = (zoom * d.scaleFactor).coerceIn(fitZoom() * 0.5f, max(fitZoom() * 12f, 8f))
            val f = z / zoom
            tx = d.focusX - (d.focusX - tx) * f; ty = d.focusY - (d.focusY - ty) * f; zoom = z
            clamp(); invalidate(); return true
        }
    })

    override fun onTouchEvent(e: MotionEvent): Boolean {
        animator?.cancel()
        scaler.onTouchEvent(e)
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                dragSlider = hd.isNotEmpty() && abs(e.x - slider * width) < 32 * density
                lastX = e.x; lastY = e.y
            }
            MotionEvent.ACTION_MOVE -> {
                if (dragSlider) slider = e.x / width
                else if (!scaler.isInProgress && e.pointerCount == 1) {
                    tx += e.x - lastX; ty += e.y - lastY; clamp(); invalidate()
                }
                lastX = e.x; lastY = e.y
            }
            MotionEvent.ACTION_POINTER_UP -> { val i = if (e.actionIndex == 0) 1 else 0; lastX = e.getX(i); lastY = e.getY(i) }
            MotionEvent.ACTION_UP -> if (!dragSlider) performClick()
        }
        return true
    }

    override fun performClick(): Boolean { super.performClick(); return true }

    /** Keep the image on screen: centred when smaller than the view, edges inside it when larger. */
    private fun clamp() {
        val w = contentW * zoom; val h = contentH * zoom
        tx = if (w <= width) (width - w) / 2 else tx.coerceIn(width - w, 0f)
        ty = if (h <= height) (height - h) / 2 else ty.coerceIn(height - h, 0f)
    }
}
