// SPDX-License-Identifier: Apache-2.0
package com.hdfyer.demo

import android.app.Activity
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import com.hdfyer.engine.npu.HdPage
import com.hdfyer.engine.npu.NpuEngine
import com.hdfyer.engine.npu.NpuEngineOptions
import com.hdfyer.engine.pixel.PageResult
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer

/**
 * The demo: pick an image, upscale it 2x with the HDFyer engine, compare with a slider, save the result.
 *
 * Demo mode, for screen recordings (every number shown comes from the engine run that just happened):
 *   adb shell am start -n com.hdfyer.demo/.MainActivity --es demo_image <path> --ei x <px> --ei y <px>
 * loads the image (a readable path, or a file of that name in /sdcard/Android/data/com.hdfyer.demo/files/demo/),
 * upscales it, then plays: zoomed in 3x (of the fit-to-width zoom) on input pixel (x, y) showing the input side;
 * after 1.5 s the slider sweeps across in about 2 s; hold 1 s; zoom out to the whole image; show the stats card.
 */
class MainActivity : Activity() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var compare: CompareView
    private lateinit var status: TextView
    private lateinit var stats: TextView
    private lateinit var toolbar: LinearLayout
    private lateinit var weightsPanel: LinearLayout
    private lateinit var weightsText: TextView
    private lateinit var saveButton: Button

    private var engine: NpuEngine? = null
    private var engineReady = false
    private var input: Bitmap? = null
    private var result: PageResult<HdPage>? = null
    private var inputName = "image"
    private var pendingDemo: Intent? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        buildUi()
        pendingDemo = intent.takeIf { it.hasExtra(EXTRA_IMAGE) }
        prepareWeights()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        if (intent.hasExtra(EXTRA_IMAGE)) { pendingDemo = intent; if (engineReady) runDemo() }
    }

    override fun onDestroy() {
        scope.cancel()
        engine?.close()
        super.onDestroy()
    }

    // ------------------------------------------------------------------------------------------------------- UI
    private fun buildUi() {
        val d = resources.displayMetrics.density
        fun card() = GradientDrawable().apply { setColor(0xD8161B22.toInt()); cornerRadius = 14 * d }
        val root = FrameLayout(this).apply { setBackgroundColor(0xFF101418.toInt()) }
        compare = CompareView(this)
        root.addView(compare, FrameLayout.LayoutParams(-1, -1))

        toolbar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            setPadding((12 * d).toInt(), (8 * d).toInt(), (12 * d).toInt(), (8 * d).toInt()); background = card()
        }
        val pick = Button(this).apply { text = "Pick image"; setOnClickListener { pickImage() } }
        saveButton = Button(this).apply { text = "Save result"; isEnabled = false; setOnClickListener { save() } }
        toolbar.addView(pick); toolbar.addView(saveButton)
        root.addView(toolbar, FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.END).apply {
            setMargins((16 * d).toInt(), (40 * d).toInt(), (16 * d).toInt(), 0)
        })

        status = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 18f; gravity = Gravity.CENTER; background = card()
            setPadding((24 * d).toInt(), (16 * d).toInt(), (24 * d).toInt(), (16 * d).toInt())
        }
        root.addView(status, FrameLayout.LayoutParams(-2, -2, Gravity.CENTER))

        stats = TextView(this).apply {
            setTextColor(Color.WHITE); textSize = 20f; background = card(); visibility = View.GONE
            typeface = android.graphics.Typeface.MONOSPACE
            setPadding((22 * d).toInt(), (18 * d).toInt(), (22 * d).toInt(), (18 * d).toInt())
        }
        root.addView(stats, FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM or Gravity.START).apply {
            setMargins((20 * d).toInt(), 0, 0, (48 * d).toInt())
        })

        weightsPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; gravity = Gravity.CENTER_HORIZONTAL; background = card(); visibility = View.GONE
            setPadding((24 * d).toInt(), (20 * d).toInt(), (24 * d).toInt(), (20 * d).toInt())
        }
        weightsText = TextView(this).apply { setTextColor(Color.WHITE); textSize = 16f; gravity = Gravity.CENTER }
        weightsPanel.addView(weightsText)
        weightsPanel.addView(Button(this).apply { text = "Download from GitHub (3.1 MB)"; setOnClickListener { downloadWeights() } })
        weightsPanel.addView(Button(this).apply { text = "Load from files"; setOnClickListener { pickWeightFiles() } })
        root.addView(weightsPanel, FrameLayout.LayoutParams((420 * d).toInt(), -2, Gravity.CENTER))
        setContentView(root)
        showStatus("Starting")
    }

    private fun showStatus(text: String?) {
        status.text = text ?: ""; status.visibility = if (text == null) View.GONE else View.VISIBLE
    }

    private fun immersive(on: Boolean) {
        val c = window.insetsController ?: return
        if (on) {
            c.hide(WindowInsets.Type.systemBars())
            c.systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        } else c.show(WindowInsets.Type.systemBars())
    }

    // -------------------------------------------------------------------------------------------------- weights
    private fun prepareWeights() {
        scope.launch {
            val missing = withContext(Dispatchers.IO) { Weights.importLocal(this@MainActivity); Weights.missing(this@MainActivity) }
            if (missing.isEmpty()) startEngine() else askForWeights(missing.size)
        }
    }

    private fun askForWeights(missing: Int) {
        showStatus(null)
        weightsText.text = "HDFyer needs its model weights ($missing of ${Weights.FILES.size} files missing).\n" +
            "Download them once from the project's GitHub Release ${Weights.RELEASE}, or load the .tflite files from " +
            "this device. Every file is checked against its SHA-256.\nWeights licence: CC BY-NC-SA 4.0 (non-commercial)."
        weightsPanel.visibility = View.VISIBLE
    }

    private fun downloadWeights() {
        weightsPanel.visibility = View.GONE
        scope.launch {
            try {
                withContext(Dispatchers.IO) {
                    Weights.download(this@MainActivity) { done, all -> runOnUiThread { showStatus("Downloading weights: $done / $all") } }
                }
                startEngine()
            } catch (t: Throwable) {
                Log.e(TAG, "download failed", t)
                weightsText.text = "Download failed: ${t.message}\nTry again, or load the files from this device."
                showStatus(null); weightsPanel.visibility = View.VISIBLE
            }
        }
    }

    private fun pickWeightFiles() = startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
        addCategory(Intent.CATEGORY_OPENABLE); type = "*/*"; putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
    }, REQ_WEIGHTS)

    private fun displayName(uri: Uri): String? = contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
        ?.use { c -> if (c.moveToFirst()) c.getString(0) else null }

    // --------------------------------------------------------------------------------------------------- engine
    private fun startEngine() {
        weightsPanel.visibility = View.GONE
        showStatus("Preparing the engine")
        scope.launch {
            try {
                val e = NpuEngine(this@MainActivity, NpuEngineOptions(cacheBytes = 1L shl 20, modelDir = Weights.dir(this@MainActivity)))
                engine = e
                // creates every width bucket's model now (NPU AOT first), so no upscale below waits for it
                withContext(Dispatchers.Default) { e.warmUp() }
                engineReady = true
                showStatus(if (input == null) "Pick an image to upscale" else null)
                if (pendingDemo != null) runDemo()
            } catch (t: Throwable) {
                Log.e(TAG, "engine failed", t)
                showStatus("The engine could not start: ${t.message}")
            }
        }
    }

    // ----------------------------------------------------------------------------------------------- the image
    private fun pickImage() {
        val i = if (Build.VERSION.SDK_INT >= 33) Intent(MediaStore.ACTION_PICK_IMAGES).apply { type = "image/*" }
                else Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "image/*" }
        startActivityForResult(i, REQ_IMAGE)
    }

    @Deprecated("Activity result API of the platform Activity")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK || data == null) return
        when (requestCode) {
            REQ_IMAGE -> data.data?.let { uri ->
                inputName = displayName(uri)?.substringBeforeLast('.') ?: "image"
                upscale(ImageDecoder.createSource(contentResolver, uri))
            }
            REQ_WEIGHTS -> {
                val uris = data.clipData?.let { c -> (0 until c.itemCount).map { c.getItemAt(it).uri } } ?: listOfNotNull(data.data)
                scope.launch {
                    val missing = withContext(Dispatchers.IO) {
                        Weights.importUris(this@MainActivity, uris, ::displayName); Weights.missing(this@MainActivity)
                    }
                    if (missing.isEmpty()) startEngine() else askForWeights(missing.size)
                }
            }
        }
    }

    /** Decodes [source] (transparent pixels over white: the engine takes RGB), upscales it, shows the result. */
    private suspend fun runUpscale(source: ImageDecoder.Source): Boolean {
        val e = engine ?: return false
        stats.visibility = View.GONE; saveButton.isEnabled = false
        showStatus("Upscaling")
        val bmp = withContext(Dispatchers.IO) {
            val decoded = ImageDecoder.decodeBitmap(source) { dec, _, _ -> dec.allocator = ImageDecoder.ALLOCATOR_SOFTWARE }
            val out = Bitmap.createBitmap(decoded.width, decoded.height, Bitmap.Config.ARGB_8888)
            Canvas(out).apply { drawColor(Color.WHITE); drawBitmap(decoded, 0f, 0f, null) }
            out
        }
        input = bmp
        compare.setImages(bmp, emptyList(), bmp.width * 2, bmp.height * 2)
        e.unsupportedReason(bmp.width, bmp.height)?.let { showStatus(it); return false }
        val rgba = ByteBuffer.allocateDirect(bmp.byteCount).also { bmp.copyPixelsToBuffer(it); it.rewind() }
        // the clock: from handing the decoded pixels to the engine until the finished 2x image is back
        val t0 = System.nanoTime()
        val r = e.upscale("image-$t0", bmp.width, bmp.height, rgba)
        val totalMs = (System.nanoTime() - t0) / 1e6
        result = r
        compare.setImages(bmp, r.image.strips, r.image.width, r.image.height)
        stats.text = statsText(r, totalMs)
        Log.i(TAG, "upscaled ${bmp.width}x${bmp.height}: " + stats.text.toString().replace('\n', ' '))
        showStatus(null); saveButton.isEnabled = true
        return true
    }

    private fun upscale(source: ImageDecoder.Source) {
        if (!engineReady) return
        scope.launch {
            try {
                if (runUpscale(source)) { compare.slider = 0.5f; compare.fit(); stats.visibility = View.VISIBLE }
            } catch (t: Throwable) {
                Log.e(TAG, "upscale failed", t); showStatus("Upscale failed: ${t.message}")
            }
        }
    }

    private fun statsText(r: PageResult<HdPage>, totalMs: Double): String {
        val strips = r.timings.stripMs.sorted()
        val n = strips.size
        val median = if (n == 0) 0.0 else if (n % 2 == 1) strips[n / 2].toDouble() else (strips[n / 2 - 1] + strips[n / 2]) / 2.0
        return "Total       %.0f ms\n".format(totalMs) +
            "Per strip   %.0f ms  (median, n = %d, pipelined)\n".format(median, n) +
            "Backend     ${backendName(r)}\n" +
            "Size        ${r.sourceWidth}×${r.sourceHeight} → ${r.image.width}×${r.image.height}"
    }

    /** NPU AOT / NPU JIT / GPU / CPU, as LiteRT reported where the model of this image's width actually runs. */
    private fun backendName(r: PageResult<HdPage>): String = when {
        r.backend == "NPU" && r.modelLabel.contains("(AOT)") -> "NPU AOT"
        r.backend == "NPU" && r.modelLabel.contains("on-device") -> "NPU JIT"
        r.backend == "NPU" -> "NPU"
        r.backend == "GPU" -> "GPU"
        else -> "CPU"
    }

    // --------------------------------------------------------------------------------------------------- demo mode
    private fun runDemo() {
        val i = pendingDemo ?: return
        pendingDemo = null
        val path = i.getStringExtra(EXTRA_IMAGE) ?: return
        val x = i.getIntExtra("x", -1); val y = i.getIntExtra("y", -1)
        val file = File(path).takeIf { it.canRead() } ?: File(getExternalFilesDir("demo"), File(path).name)
        if (!file.canRead()) { showStatus("Demo image not readable: $path"); return }
        inputName = file.nameWithoutExtension
        toolbar.visibility = View.GONE; immersive(true)
        // larger, higher stats card for recordings (cropped to 4:5 and watched on phones)
        stats.textSize = 30f
        stats.layoutParams = (stats.layoutParams as FrameLayout.LayoutParams).apply {
            gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            setMargins(0, 0, 0, (220 * resources.displayMetrics.density).toInt())
        }
        scope.launch {
            try {
                if (!runUpscale(ImageDecoder.createSource(file))) return@launch
                val cx = (if (x >= 0) x else input!!.width / 2) * 2f
                val cy = (if (y >= 0) y else input!!.height / 2) * 2f
                compare.slider = 1f                       // all input: the low-resolution side
                compare.zoomTo(3f, cx, cy)
                delay(1500)
                compare.animateSlider(0f, 2000) {
                    scope.launch {
                        delay(1000)
                        compare.animateFit(1400) { stats.visibility = View.VISIBLE; Log.i(TAG, "demo done") }
                    }
                }
            } catch (t: Throwable) {
                Log.e(TAG, "demo failed", t); showStatus("Demo failed: ${t.message}")
            }
        }
    }

    // -------------------------------------------------------------------------------------------------------- save
    private fun save() {
        val r = result ?: return
        saveButton.isEnabled = false
        scope.launch {
            val name = withContext(Dispatchers.IO) {
                val out = Bitmap.createBitmap(r.image.width, r.image.height, Bitmap.Config.ARGB_8888)
                Canvas(out).apply { var y = 0f; for (s in r.image.strips) { drawBitmap(s, 0f, y, null); y += s.height } }
                val fileName = "${inputName}_hdfyer2x.png"
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                    put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/HDFyer")
                }
                val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                uri?.let { u -> contentResolver.openOutputStream(u)?.use { out.compress(Bitmap.CompressFormat.PNG, 100, it) } }
                out.recycle()
                if (uri != null) "Pictures/HDFyer/$fileName" else null
            }
            showStatus(if (name != null) "Saved to $name" else "Could not save")
            saveButton.isEnabled = true
            delay(2500); if (status.text.startsWith("Saved") || status.text.startsWith("Could")) showStatus(null)
        }
    }

    companion object {
        private const val TAG = "HdfyerDemo"
        private const val EXTRA_IMAGE = "demo_image"
        private const val REQ_IMAGE = 1
        private const val REQ_WEIGHTS = 2
    }
}
