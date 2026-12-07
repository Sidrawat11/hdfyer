package com.hdfyer.engine.npu

import android.content.Context
import android.graphics.Bitmap
import android.os.PowerManager
import com.google.ai.edge.litert.Environment
import com.hdfyer.engine.RgbImage
import com.hdfyer.engine.pixel.BandResult
import com.hdfyer.engine.pixel.ModelSlot
import com.hdfyer.engine.pixel.PixelOptions
import com.hdfyer.engine.pixel.TileEngine
import com.hdfyer.engine.pixel.TilePlan
import com.hdfyer.engine.pixel.TileRef
import com.hdfyer.engine.pixel.TileResult
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap

/**
 * HDFyer for a reader that swaps HD in strip by strip (0.5.0): decoded RGBA pages in, finished 2x tiles out as
 * immutable ARGB Bitmaps (TileEngine, core). Same models, backends and pixels as [NpuEngine]; no HD cache and no
 * whole-page output: the reader keeps the tiles it wants and drops them by distance.
 *
 * [onTile] / [onBand] / [onPageFailed] run on the engine's own threads; post to the main thread before touching views.
 */
class NpuTileEngine(
    context: Context,
    val options: NpuEngineOptions = NpuEngineOptions(),
    /** Faster tiles: one RGB -> RGBA pass and one native copy into the Bitmap (same pixels as tileBitmap). */
    val fastBitmaps: Boolean = false,
    /** Faster opening: the RGBA -> RGB copy split over the CPU threads (same bytes). */
    val parallelOpen: Boolean = false,
    onTile: (TileResult<Bitmap>) -> Unit,
    onBand: (BandResult) -> Unit = {},
    onPageFailed: (key: String, error: Throwable) -> Unit = { _, _ -> },
) : AutoCloseable {
    private val app = context.applicationContext
    private val quant = QuantTable(app)
    val model: HdModel.Info = options.model.info(app)
    val finishRuns: Boolean = options.finish && !model.finishBaked
    private var env: Environment? = null                       // model thread only
    private val reports = ConcurrentHashMap<Int, BackendReport>()

    /** What each width bucket runs on, once its model exists. */
    val backends: Map<Int, BackendReport> get() = reports

    @Volatile var modelThreadPriority: Int? = null
        private set

    private val engine = TileEngine(
        buckets = NpuEngine.WIDTHS,
        stripHeight = NpuEngine.STRIP,
        slotFor = ::createSlot,
        toOutput = if (fastBitmaps) ::tileBitmapFast else ::tileBitmap,
        options = PixelOptions(options.cacheBytes, finishRuns, options.cpuThreads, options.maxSourcePixels,
            maxChunkedPixels = options.maxChunkedPixels),
        onClosed = { env?.close(); env = null },
        onTile = onTile,
        onBand = onBand,
        onPageFailed = onPageFailed,
    )

    private fun createSlot(width: Int): ModelSlot {
        modelThreadPriority = android.os.Process.getThreadPriority(android.os.Process.myTid())
        val e = env ?: BackendChain.environment(app).also { env = it }
        val (model, report) = BackendChain.create(app, e, quant, NpuEngine.STRIP, width, options.model.chain, options.modelDir)
        reports[width] = report
        return ModelSlot(model, report.backend, report.label) { model.close() }
    }

    fun warmUp(): Map<Int, BackendReport> {
        engine.warmUp().get()
        return HashMap(reports)
    }

    fun unsupportedReason(width: Int, height: Int): String? = engine.unsupportedReason(width, height)
    fun plan(width: Int, height: Int): TilePlan = engine.plan(width, height)
    /** Copies the page's pixels; returns the RGBA -> RGB conversion's ms. */
    fun open(key: String, width: Int, height: Int, rgba: ByteBuffer): Long = engine.open(key, width, height, rgba, parallelOpen)
    /** An open page's RGB pixels (the engine's own copy: read only). */
    fun source(key: String): RgbImage? = engine.source(key)
    fun isOpen(key: String) = engine.isOpen(key)
    fun openKeys(): Set<String> = engine.openKeys()
    fun close(key: String) = engine.close(key)
    fun setWanted(list: List<TileRef>) = engine.setWanted(list)
    fun evicted(key: String, k: Int) = engine.evicted(key, k)
    fun pending(): Int = engine.pending()
    fun pause() = engine.pause()
    fun resume() = engine.resume()
    val isPaused: Boolean get() = engine.isPaused
    val modelResets: Long get() = engine.modelResets
    val windowsRun: Long get() = engine.windowsRun

    fun thermalStatus(): String = NpuEngine.thermalName(app.getSystemService(PowerManager::class.java)?.currentThermalStatus ?: -1)

    override fun close() = engine.close()

    companion object {
        /**
         * One tile as one immutable ARGB_8888 Bitmap (~4.5 MB for an 800-wide page's 352-row tile). Its pixels live in
         * native memory, outside the Java heap.
         */
        fun tileBitmap(img: RgbImage): Bitmap {
            val n = img.width * img.height
            val px = IntArray(n)
            val d = img.data
            var p = 0
            for (i in 0 until n) {
                px[i] = (0xFF shl 24) or ((d[p].toInt() and 0xFF) shl 16) or ((d[p + 1].toInt() and 0xFF) shl 8) or (d[p + 2].toInt() and 0xFF)
                p += 3
            }
            return Bitmap.createBitmap(px, img.width, img.height, Bitmap.Config.ARGB_8888)
        }

        // the compose thread's RGBA staging buffer (native memory), grown as needed and reused
        private val staging = ThreadLocal<ByteBuffer>()

        /**
         * tileBitmap() without the IntArray: ARGB_8888 keeps its pixels as R, G, B, A bytes, so the tile's RGB goes
         * once into an RGBA buffer, and copyPixelsFromBuffer copies that in one native memcpy. Alpha is 255, so
         * premultiplying changes nothing: the same pixels as tileBitmap(). The Bitmap is mutable but never changed
         * (a mutable bitmap is uploaded once, like an immutable one, while its contents don't change).
         */
        fun tileBitmapFast(img: RgbImage): Bitmap {
            val n = img.width * img.height
            var buf = staging.get()
            if (buf == null || buf.capacity() < n * 4) buf = ByteBuffer.allocateDirect(n * 4).also { staging.set(it) }
            buf.clear()
            val d = img.data
            val row = ByteArray(img.width * 4)
            var p = 0
            for (y in 0 until img.height) {
                var o = 0
                for (x in 0 until img.width) {
                    row[o] = d[p]; row[o + 1] = d[p + 1]; row[o + 2] = d[p + 2]; row[o + 3] = -1
                    o += 4; p += 3
                }
                buf.put(row)
            }
            buf.flip()
            val bmp = Bitmap.createBitmap(img.width, img.height, Bitmap.Config.ARGB_8888)
            bmp.copyPixelsFromBuffer(buf)
            return bmp
        }
    }
}
