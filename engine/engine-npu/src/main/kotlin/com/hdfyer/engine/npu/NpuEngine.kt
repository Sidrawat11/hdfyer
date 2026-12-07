package com.hdfyer.engine.npu

import android.content.Context
import android.graphics.Bitmap
import android.os.PowerManager
import com.google.ai.edge.litert.Environment
import com.hdfyer.engine.RgbImage
import com.hdfyer.engine.pixel.ModelSlot
import com.hdfyer.engine.pixel.PageResult
import com.hdfyer.engine.pixel.PixelEngine
import com.hdfyer.engine.pixel.PixelOptions
import com.hdfyer.engine.pixel.StripRegion
import kotlinx.coroutines.Deferred
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap

/**
 * A finished 2x page as immutable ARGB_8888 strips of about [STRIP_BYTES] each, stacked top to bottom.
 *
 * Why Bitmaps: their pixels live in native memory, outside the app's Java heap limit (512 MB for the reader), so the
 * HD cache can hold a few hundred MB without crowding the heap. Why immutable strips: the reader draws a page as a
 * stack of strips anyway (one huge texture would exceed the GPU's limit), and an immutable bitmap is uploaded only
 * when drawn. The cache owns these bitmaps: a user must copy them, never recycle them.
 */
class HdPage(val width: Int, val height: Int, val strips: List<Bitmap>) {
    val byteCount: Long = strips.sumOf { it.allocationByteCount.toLong() }

    companion object {
        /** About the size of the strips an Android image decoder hands a reader app: each takes about as long to upload. */
        const val STRIP_BYTES = 4 * 1024 * 1024

        fun of(img: RgbImage): HdPage {
            val w = img.width
            val rows = (STRIP_BYTES / (w * 4)).coerceAtLeast(1)
            val strips = (0 until img.height step rows).map { top ->
                val n = minOf(rows, img.height - top)
                val px = IntArray(w * n)
                var p = top * w * 3
                for (i in px.indices) {
                    px[i] = (0xFF shl 24) or ((img.data[p].toInt() and 0xFF) shl 16) or
                        ((img.data[p + 1].toInt() and 0xFF) shl 8) or (img.data[p + 2].toInt() and 0xFF)
                    p += 3
                }
                // createBitmap(int[], ...) returns an immutable bitmap
                Bitmap.createBitmap(px, w, n, Bitmap.Config.ARGB_8888)
            }
            return HdPage(w, img.height, strips)
        }

        /** A chunked page's pieces, top to bottom, as one page: their strip lists joined (no pixels are copied). */
        fun join(pieces: List<HdPage>): HdPage = HdPage(pieces[0].width, pieces.sumOf { it.height }, pieces.flatMap { it.strips })
    }
}

data class NpuEngineOptions(
    /** The HD cache's byte limit (finished pages, as bitmaps). */
    val cacheBytes: Long = 384L shl 20,
    /** The CPU finish, for models that need it; a finish-baked model never gets it, whatever this says. */
    val finish: Boolean = true,
    val cpuThreads: Int = 4,
    /** Largest page upscaled whole; taller ones (up to maxChunkedPixels) are upscaled in vertical chunks. */
    val maxSourcePixels: Long = 12_000_000,
    /** Largest page upscaled at all. 24 M source pixels is a 384 MB HD page: the default cache's whole size. */
    val maxChunkedPixels: Long = 24_000_000,
    /** Which model (a reader setting). Its metadata decides whether the CPU finish runs (finish_baked). */
    val model: HdModel = HdModel.DEFAULT,
    /**
     * Where the model files are: null = the app's assets (bundled, as the bench app does), else this folder, for an
     * app that downloads the weights instead of bundling them (the demo app). Missing files skip that backend.
     */
    val modelDir: java.io.File? = null,
)

/**
 * HDFyer for an app that decodes its own pages (the reader): decoded RGBA in, finished 2x HdPage out, on the NPU
 * (or the GPU, or the CPU: BackendChain, per width bucket, reported in [backends]). The queue, cache, pause and
 * cancel are PixelEngine's (core, unit-tested on the JVM).
 *
 * Model: [NpuEngineOptions.model] (HdModel: Exp 23 with the finish baked in by default, or Exp 22 + the CPU finish),
 * QAT INT8 v2raw (its last pixel shuffle done in CompiledStripModel), 384-row strips at the width buckets
 * 720 / 800 / 876 (wider pages tiled at 876); the AOT build for MT6989 first, the on-device compile as the fallback.
 */
class NpuEngine(context: Context, val options: NpuEngineOptions = NpuEngineOptions()) : AutoCloseable {
    private val app = context.applicationContext
    private val quant = QuantTable(app)

    /** The model's metadata (models.json): its label, and whether its output is already finished. */
    val model: HdModel.Info = options.model.info(app)

    /** Whether the CPU finish runs after the model: not for a finish-baked model. */
    val finishRuns: Boolean = options.finish && !model.finishBaked
    private var env: Environment? = null                       // model thread only

    /** What each width bucket runs on, once its model exists (after warmUp() or its first page). */
    val backends: Map<Int, BackendReport> get() = reports
    private val reports = ConcurrentHashMap<Int, BackendReport>()

    /** The Android priority (nice value) of the engine's model thread, read on that thread; for the timing logs. */
    @Volatile var modelThreadPriority: Int? = null
        private set

    private val engine = PixelEngine(
        buckets = WIDTHS,
        stripHeight = STRIP,
        slotFor = ::createSlot,
        toOutput = HdPage::of,
        sizeOf = HdPage::byteCount,
        options = PixelOptions(options.cacheBytes, finishRuns, options.cpuThreads, options.maxSourcePixels,
            maxChunkedPixels = options.maxChunkedPixels),
        // the environment outlives the models, so it is freed after them, on the same thread
        onClosed = { env?.close(); env = null },
        combine = HdPage::join,
    )

    // runs on PixelEngine's model thread
    private fun createSlot(width: Int): ModelSlot {
        modelThreadPriority = android.os.Process.getThreadPriority(android.os.Process.myTid())
        val e = env ?: BackendChain.environment(app).also { env = it }
        val (model, report) = BackendChain.create(app, e, quant, STRIP, width, options.model.chain, options.modelDir)
        reports[width] = report
        return ModelSlot(model, report.backend, report.label) { model.close() }
    }

    /** Creates every bucket's model now, so the first page doesn't wait for it. Returns the reports. */
    suspend fun warmUp(): Map<Int, BackendReport> {
        engine.warmUp()
        return HashMap(reports)
    }

    fun unsupportedReason(width: Int, height: Int): String? = engine.unsupportedReason(width, height)
    fun cached(key: String): PageResult<HdPage>? = engine.cached(key)

    /** Every strip the engine runs for a page of this size, in run order (see PixelEngine.stripRegions). */
    fun stripRegions(width: Int, height: Int): List<StripRegion> = engine.stripRegions(width, height)

    /** See PixelEngine.submit: the pixels are copied before this returns. */
    fun submit(key: String, width: Int, height: Int, rgba: ByteBuffer, priority: Int = 0): Deferred<PageResult<HdPage>> =
        engine.submit(key, width, height, rgba, priority)

    suspend fun upscale(key: String, width: Int, height: Int, rgba: ByteBuffer, priority: Int = 0): PageResult<HdPage> =
        engine.upscale(key, width, height, rgba, priority)

    fun pause() = engine.pause()
    fun resume() = engine.resume()
    val isPaused: Boolean get() = engine.isPaused
    fun cancel(key: String) = engine.cancel(key)
    fun cancelAllExcept(keep: Collection<String>) = engine.cancelAllExcept(keep)
    fun pending(): Int = engine.pending()
    fun runningKey(): String? = engine.runningKey()
    val cacheBytes: Long get() = engine.cacheBytes
    val cacheEvictions: Long get() = engine.cacheEvictions
    val computed: Long get() = engine.computed
    val cancelledRunning: Long get() = engine.cancelledRunning
    /** Times the models were recreated after a run failed on a model that had worked (APU service restart). */
    val modelResets: Long get() = engine.modelResets

    /** The device's thermal status now: NONE, LIGHT, MODERATE, SEVERE, CRITICAL, EMERGENCY or SHUTDOWN. */
    fun thermalStatus(): String = thermalName(app.getSystemService(PowerManager::class.java)?.currentThermalStatus ?: -1)

    override fun close() = engine.close()

    companion object {
        /** The model widths (pages run at the smallest one >= their width) and the strip height. */
        val WIDTHS = listOf(720, 800, 876)
        const val STRIP = 384

        fun thermalName(status: Int) = when (status) {
            PowerManager.THERMAL_STATUS_NONE -> "NONE"
            PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT"
            PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE"
            PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE"
            PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL"
            PowerManager.THERMAL_STATUS_EMERGENCY -> "EMERGENCY"
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "SHUTDOWN"
            else -> "UNKNOWN"
        }
    }
}
