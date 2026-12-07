package com.hdfyer.npubench

import android.app.Activity
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.os.BatteryManager
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowManager
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import java.io.File

/**
 * The live status screen: a column of text blocks, a progress bar and the strip preview, redrawn 4 times a second
 * from [BenchStatus.current].
 *
 * Why polling (a Handler re-posting itself every 250 ms) instead of the bench pushing every change to the screen:
 * the bench updates the status after every strip (up to ~25 times a second on the NPU); redrawing that often would
 * cost main-thread time for no visible gain, and the bench thread never has to know the screen exists.
 */
class StatusScreen(private val activity: Activity) {
    private val handler = Handler(Looper.getMainLooper())
    private val pad = (16 * activity.resources.displayMetrics.density).toInt()

    private fun text(size: Float, mono: Boolean = true) = TextView(activity).apply {
        textSize = size
        setTextColor(Color.rgb(230, 230, 230))
        if (mono) typeface = Typeface.MONOSPACE
        setPadding(0, pad / 2, 0, pad / 2)
    }

    private val state = text(22f, mono = false).apply { setTypeface(typeface, Typeface.BOLD); setPadding(pad, pad / 2, pad, pad / 2) }
    private val backend = text(15f)
    private val model = text(15f)
    private val job = text(15f)
    private val bar = ProgressBar(activity, null, android.R.attr.progressBarStyleHorizontal).apply { max = 1000 }
    private val speed = text(15f)
    private val totals = text(15f)
    private val caption = text(13f)
    private val image = ImageView(activity).apply {
        // CENTER = draw the bitmap at its own size, no scaling: one image pixel per screen pixel (see below)
        scaleType = ImageView.ScaleType.CENTER
        adjustViewBounds = false
    }
    private val end = text(15f)

    private var showOutput = true                // the tap toggle: the 2x output or the input window
    private var shownBitmap: Bitmap? = null
    private val sensors = ThermalZones.read()    // tried once; usually not readable by an app
    // Android answers getThermalHeadroom() with NaN when asked more often than about once a second, and the screen
    // redraws 4 times a second: ask every 2 s and keep the last real answer
    private var headroom = Float.NaN
    private var headroomAt = 0L

    fun attach() {
        val column = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad * 2, pad, pad)
            setBackgroundColor(Color.rgb(18, 18, 18))
            addView(text(13f, mono = false).apply { text = "HDFyer NPU bench"; setTextColor(Color.GRAY) })
            addView(state)
            listOf(backend, model, job).forEach { addView(it) }
            addView(bar, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
            listOf(speed, totals, caption).forEach { addView(it) }
            // the preview scrolls sideways when the strip is wider than the screen, rather than being shrunk
            addView(HorizontalScrollView(activity).apply { addView(image, WRAP_CONTENT, WRAP_CONTENT) })
            addView(end)
        }
        image.setOnClickListener { showOutput = !showOutput; shownBitmap = null; refresh() }
        activity.setContentView(ScrollView(activity).apply { addView(column) })
        handler.post(tick)
    }

    fun detach() = handler.removeCallbacks(tick)

    private val tick = object : Runnable {
        override fun run() {
            refresh()
            handler.postDelayed(this, 250)
        }
    }

    private fun refresh() {
        val s = BenchStatus.current
        state.text = if (s.job.isEmpty()) s.state else "${s.state} · ${s.job}"
        state.setBackgroundColor(when (s.state) {
            "RUNNING" -> Color.rgb(25, 80, 160); "DONE" -> Color.rgb(30, 120, 60); "FAILED" -> Color.rgb(160, 40, 40)
            else -> Color.DKGRAY
        })
        // keep the screen on while something runs, so Parth Rawat can watch it without touching the tablet
        if (s.state == "RUNNING") activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        backend.text = buildString {
            append("Backend      ${s.backend.ifEmpty { "-" }}   (asked for ${s.requested.ifEmpty { "-" }})\n")
            append("Delegation   ${s.backendNote.ifEmpty { "-" }}\n")
            append("Ops          ${s.ops.ifEmpty { "-" }}\n")
            append("Compile      ${s.route.ifEmpty { "-" }}" + if (s.compileMs > 0) ", model created in ${s.compileMs} ms" else "")
        }
        model.text = "Model        ${s.model.ifEmpty { "-" }}\nStrip shape  ${s.shape.ifEmpty { "-" }}"
        val eta = s.etaMs
        job.text = buildString {
            append("Job          ${s.job.ifEmpty { "-" }}\n")
            append("Page         ${s.pageIndex} of ${s.pageCount}   ${s.pageName}\n")
            append("Strip        ${s.stripIndex} of ${s.stripCount}\n")
            append("Overall      ${s.doneUnits} of ${s.totalUnits} strips" +
                   if (s.state == "RUNNING" && eta >= 0) "   ETA ${fmt(eta)}" else "")
        }
        bar.progress = if (s.totalUnits > 0) (1000L * s.doneUnits / s.totalUnits).toInt() else 0
        speed.text = buildString {
            append("Last strip   ${s.lastModelMs} ms model · ${s.lastTotalMs} ms with copies\n")
            append("Running      median ${s.medianModelMs} ms model · ${"%.1f".format(s.stripsPerSec)} strips/s")
        }
        totals.text = buildString {
            append("Pages done   ${s.pagesDone}   failures ${s.failures}\n")
            append(deviceLine())
        }
        val bmp = if (showOutput) s.previewOut else s.previewIn
        caption.text = if (bmp == null) "Preview      (after the first strip)" else
            "Preview      ${if (showOutput) "upscaled 2x" else "original"} · ${bmp.width}x${bmp.height} px, actual size · " +
            "${s.previewCaption} · tap to show the ${if (showOutput) "original" else "upscaled"}"
        if (bmp !== shownBitmap) {
            // density = the screen's, so Android does not rescale it: 1 bitmap pixel = 1 screen pixel
            bmp?.density = activity.resources.displayMetrics.densityDpi
            image.setImageBitmap(bmp)
            shownBitmap = bmp
        }
        end.text = when (s.state) {
            "DONE", "FAILED" -> (if (s.message.isNotEmpty()) "${s.message}\n" else "") + "Results      ${s.resultsAt}"
            else -> s.message
        }
    }

    /** Battery and heat: what an app is allowed to read. */
    private fun deviceLine(): String {
        val b = activity.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))   // sticky: no receiver needed
        val level = b?.let { 100 * it.getIntExtra(BatteryManager.EXTRA_LEVEL, 0) / it.getIntExtra(BatteryManager.EXTRA_SCALE, 100) }
        val battC = b?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0)?.let { it / 10.0 }
        val pm = activity.getSystemService(PowerManager::class.java)
        if (System.currentTimeMillis() - headroomAt >= 2000) {
            headroomAt = System.currentTimeMillis()
            pm.getThermalHeadroom(10).takeIf { !it.isNaN() }?.let { headroom = it }
        }
        val zones = ThermalZones.read().takeIf { it.isNotEmpty() }?.entries?.joinToString(" ") { "${it.key} ${"%.1f".format(it.value)}°C" }
            ?: if (sensors.isEmpty()) "AP/skin: not readable from an app" else ""
        return "Battery      ${level ?: "?"}% · battery ${battC ?: "?"}°C · thermal status ${pm.currentThermalStatus}, " +
               "headroom ${if (headroom.isNaN()) "?" else "%.2f".format(headroom)}\nTemperature  $zones"
    }

    private fun fmt(ms: Long) = if (ms >= 60_000) "%d min %02d s".format(ms / 60_000, ms / 1000 % 60) else "${ms / 1000} s"
}

/**
 * The kernel's thermal zones whose type names an AP or skin sensor. On most phones and tablets SELinux keeps these
 * files from apps; then this returns nothing and the screen says so instead of showing made-up numbers.
 */
object ThermalZones {
    fun read(): Map<String, Double> = try {
        (File("/sys/class/thermal").listFiles() ?: emptyArray()).filter { it.name.startsWith("thermal_zone") }.mapNotNull { z ->
            val type = runCatching { File(z, "type").readText().trim() }.getOrNull() ?: return@mapNotNull null
            if (!Regex("(?i)skin|^ap|ap_|cpu-big|soc").containsMatchIn(type)) return@mapNotNull null
            val t = runCatching { File(z, "temp").readText().trim().toDouble() / 1000 }.getOrNull() ?: return@mapNotNull null
            type to t
        }.toMap()
    } catch (e: Exception) {
        emptyMap()
    }
}
