package com.hdfyer.npubench

import com.hdfyer.engine.npu.CompiledStripModel
import com.hdfyer.engine.npu.ModelCreateException
import com.hdfyer.engine.npu.QuantTable
import com.hdfyer.engine.npu.Variant
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.PowerManager
import android.util.Log
import com.hdfyer.engine.Planner
import com.hdfyer.engine.RgbImage
import com.hdfyer.engine.Upscaler
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

const val TAG = "NpuBench"
val WIDTHS = listOf(720, 800, 876)          // the engine's width buckets
const val STRIP = 384                       // the engine's strip height

fun thermalStatus(context: Context): Int = context.getSystemService(PowerManager::class.java).currentThermalStatus

fun benchDir(context: Context, sub: String) = File(context.filesDir, "npubench/$sub").apply { mkdirs() }

/**
 * Creates a model of [variant] at [height] x [width]. A failed creation shows what LiteRT logged about it on the status
 * screen (backend, why, route) before the error goes on to the caller, as before the model code moved to :engine-npu.
 */
fun createModel(context: Context, env: com.google.ai.edge.litert.Environment, variant: Variant, height: Int, width: Int,
                quant: QuantTable): CompiledStripModel = try {
    CompiledStripModel(context, env, variant, height, width, quant.forVariant(variant, height, width))
} catch (e: ModelCreateException) {
    val d = e.delegation
    BenchStatus.update { copy(backend = d.backend, backendNote = d.note, route = d.route) }
    throw e.cause ?: e
}

/** Copies what LiteRT did with a freshly created model (Delegation) into the status screen. */
fun showModel(m: CompiledStripModel) = BenchStatus.update {
    copy(model = BenchStatus.modelLabel(m.variant), shape = "${m.inputHeight}x${m.inputWidth}",
         requested = m.variant.accelerators.joinToString("+") { it.name }, backend = m.delegation.backend,
         backendNote = m.delegation.note, ops = m.delegation.ops, route = m.delegation.route, compileMs = m.createMs)
}

/** The preview is rebuilt at most once a second: it costs ~1.5 M pixel conversions, which would slow the run. */
class PreviewThrottle {
    private var last = 0L
    fun maybe(m: CompiledStripModel, caption: String) {
        val now = System.currentTimeMillis()
        if (now - last < 1000) return
        last = now
        val (inp, out) = m.preview()
        BenchStatus.update { copy(previewIn = inp, previewOut = out, previewCaption = caption) }
    }
}

/** Logs one result line ("NpuBench: result {...}") and appends it to files/npubench/results.jsonl. */
fun report(context: Context, kind: String, o: JSONObject) {
    o.put("kind", kind).put("thermal", thermalStatus(context)).put("time", System.currentTimeMillis())
    Log.i(TAG, "result $o")
    File(benchDir(context, ""), "results.jsonl").appendText("$o\n")
}

/**
 * Per-strip latency of one variant at the engine's shapes (384 x 720/800/876): create the model (on-device compile
 * for INT8_JIT, load for AOT), 3 warm-up runs, then [runs] timed runs of CompiledModel.run alone.
 */
fun latency(context: Context, variant: Variant, runs: Int) {
    val env = CompiledStripModel.environment(context)
    Log.i(TAG, "available accelerators: ${env.getAvailableAccelerators()}")
    val quant = QuantTable(context)
    val perShape = 3 + runs                                // 3 warm-up runs + the timed ones
    BenchStatus.update { copy(model = BenchStatus.modelLabel(variant), pageCount = WIDTHS.size, stripCount = perShape,
                              totalUnits = WIDTHS.size * perShape) }
    val speed = SpeedMeter()
    val preview = PreviewThrottle()
    for ((i, w) in WIDTHS.withIndex()) {
        val o = JSONObject().put("variant", variant.name).put("shape", "${STRIP}x$w")
        // in a latency run a "page" is one shape and its "strips" are the runs on random input
        BenchStatus.update { copy(pageIndex = i + 1, pageName = "shape ${STRIP}x$w", stripIndex = 0) }
        try {
            createModel(context, env, variant, STRIP, w, quant).use { m ->
                showModel(m)
                o.put("asset", m.asset).put("create_ms", m.createMs)
                val input = java.nio.ByteBuffer.allocateDirect(STRIP * w * 3 * 4).order(java.nio.ByteOrder.nativeOrder()).asFloatBuffer()
                val output = java.nio.ByteBuffer.allocateDirect(STRIP * 2 * w * 2 * 3 * 4).order(java.nio.ByteOrder.nativeOrder()).asFloatBuffer()
                val rng = java.util.Random(1)
                for (i in 0 until input.capacity()) input.put(i, rng.nextFloat())
                var k = 0
                fun tick(model: Long, wall: Long, warmup: Boolean) {
                    k++
                    if (!warmup) speed.add(model)
                    BenchStatus.update { copy(stripIndex = k, doneUnits = doneUnits + 1, lastModelMs = model, lastTotalMs = wall,
                                              stripsPerSec = speed.perSecond, medianModelMs = speed.median) }
                    preview.maybe(m, "random input, ${STRIP}x$w, run $k")
                }
                val warm = (0 until 3).map {
                    val t0 = System.nanoTime(); m.run(input, output)
                    tick(m.lastRunMs, (System.nanoTime() - t0) / 1_000_000, true); m.lastRunMs
                }
                val times = ArrayList<Long>()
                val walls = ArrayList<Long>()
                val quant = ArrayList<Long>()
                val dequant = ArrayList<Long>()
                repeat(runs) {
                    val t0 = System.nanoTime()
                    m.run(input, output)
                    walls += (System.nanoTime() - t0) / 1_000_000
                    times += m.lastRunMs
                    // the CPU steps around the NPU call, as the reader's engine logs them (CompiledStripModel's split)
                    quant += m.lastQuantizeMs
                    dequant += m.lastDequantizeMs
                    tick(m.lastRunMs, walls.last(), false)
                }
                val sorted = times.sorted()
                o.put("ok", true).put("warmup_ms", JSONArray(warm)).put("run_ms", JSONArray(times))
                    .put("run_ms_median", sorted[sorted.size / 2]).put("run_ms_p90", sorted[(sorted.size * 9) / 10])
                    .put("run_ms_min", sorted.first()).put("with_io_ms_median", walls.sorted()[walls.size / 2])
                    .put("quantize_ms_median", quant.sorted()[quant.size / 2]).put("dequantize_ms_median", dequant.sorted()[dequant.size / 2])
                    .put("thread_priority", android.os.Process.getThreadPriority(android.os.Process.myTid()))
            }
        } catch (t: Throwable) {
            Log.e(TAG, "${variant.name} ${STRIP}x$w failed", t)
            o.put("ok", false).put("error", "${t.javaClass.simpleName}: ${t.message}")
            BenchStatus.update { copy(failures = failures + 1, doneUnits = i * perShape + perShape, message = "${STRIP}x$w: ${t.message}") }
        }
        if (o.optBoolean("ok")) BenchStatus.update { copy(pagesDone = pagesDone + 1) }
        report(context, "latency", o)
    }
    env.close()
}

/**
 * Test pages through core's strip planner and stitcher, exactly as the engine cuts them (384-row strips, smallest
 * width bucket >= the page): files/npubench/pages/in/<name>.png -> files/npubench/pages/<variant>/<name>.pre.rgb
 * (the stitched 2x page before the finish, raw RGB), plus a result line per page with its strip times.
 */
fun pages(context: Context, variant: Variant, limit: Int = 0, pipeline: Boolean = false, repeat: Int = 1, tag: String = ""): File {
    val inDir = File(benchDir(context, "pages"), "in")
    // a limited (check) or tagged run writes to its own folder, so it never replaces a full run's pages
    val outDir = File(benchDir(context, "pages"), variant.name.lowercase() + (if (limit > 0) "_first$limit" else "") + tag)
        .apply { deleteRecursively(); mkdirs() }
    val inputs = (inDir.listFiles { f -> f.name.endsWith(".png") }?.sortedBy { it.name } ?: emptyList())
        .let { if (limit > 0) it.take(limit) else it }
    // the strip count of every page, from its size alone (image header + the engine's planner), so the progress bar
    // and the ETA cover the whole job from the start
    val stripsOf = inputs.map { f ->
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(f.path, o)
        val bucket = WIDTHS.firstOrNull { it >= o.outWidth } ?: WIDTHS.last()
        Planner.spans(o.outHeight, STRIP).size * Planner.spans(o.outWidth, bucket).size
    }
    BenchStatus.update { copy(model = BenchStatus.modelLabel(variant), pageCount = inputs.size * repeat, totalUnits = stripsOf.sum() * repeat) }
    val speed = SpeedMeter()
    val preview = PreviewThrottle()
    val env = CompiledStripModel.environment(context)
    val quant = QuantTable(context)
    val pool = Executors.newFixedThreadPool(4)
    val runner: (List<Runnable>) -> Unit = { t -> pool.invokeAll(t.map { Executors.callable(it) }).forEach { it.get() } }
    val models = HashMap<Int, CompiledStripModel>()
    val upscalers = HashMap<Int, Upscaler>()
    // pipelined: a page's result is collected only after the next page has started (as the engine overlaps pages)
    var pending: (() -> Unit)? = null
    val runStart = System.currentTimeMillis()
    var runStrips = 0
    var runNpuMs = 0L
    try {
        for (pass in 0 until repeat) for ((i, f) in inputs.withIndex()) {
            val name = f.name.removeSuffix(".png")
            BenchStatus.update { copy(pageIndex = pass * inputs.size + i + 1, pageName = name, stripIndex = 0, stripCount = stripsOf[i],
                                      doneUnits = stripsOf.sum() * pass + stripsOf.take(i).sum()) }
            // one failing page is recorded and the run goes on with the next
            try {
                val img = decode(f)
                val w = WIDTHS.firstOrNull { it >= img.width } ?: WIDTHS.last()
                val m = models.getOrPut(w) { createModel(context, env, variant, STRIP, w, quant) }
                showModel(m)
                val up = upscalers.getOrPut(w) { Upscaler(m, runner) }
                val t0 = System.currentTimeMillis()
                val t0n = System.nanoTime()
                val o = JSONObject().put("variant", variant.name).put("name", name).put("width", img.width)
                    .put("height", img.height).put("model", "${STRIP}x$w").put("pipeline", pipeline).put("pass", pass)
                if (pipeline) {
                    val piped = up.upscalePipelined(img)
                    val npuDoneMs = System.currentTimeMillis() - t0
                    pending?.invoke()                                  // the previous page finishes while this one ran
                    pending = {
                        val pre = piped.page.get()
                        val st = piped.stages.map { it!! }
                        // the page's own completion (not when this loop got round to collecting it)
                        val upscaleMs = (piped.doneNanos - t0n) / 1_000_000
                        val npuMs = st.sumOf { it.invokeMs }
                        runStrips += st.size; runNpuMs += npuMs
                        speed.add(st.map { it.invokeMs }.sorted()[st.size / 2])
                        if (pass == 0) File(outDir, "$name.pre.rgb").writeBytes(pre.data)
                        report(context, "page", o.put("strips", st.size).put("upscale_ms", upscaleMs).put("npu_span_ms", npuDoneMs)
                            .put("npu_ms", npuMs).put("npu_busy", npuMs.toDouble() / npuDoneMs.coerceAtLeast(1))
                            .put("invoke_ms", JSONArray(st.map { it.invokeMs })).put("prep_ms", JSONArray(st.map { it.prepMs }))
                            .put("unpack_ms", JSONArray(st.map { it.unpackMs })))
                        BenchStatus.update { copy(pagesDone = pagesDone + 1, doneUnits = doneUnits + st.size, lastModelMs = npuMs / st.size,
                                                  lastTotalMs = upscaleMs / st.size, stripsPerSec = speed.perSecond, medianModelMs = speed.median) }
                    }
                } else {
                    val strip = JSONArray()
                    val model = JSONArray()
                    var npuMs = 0L
                    // onStrip runs after every model run: (strips done, strips in the page, ms with copies, ms in the model)
                    val pre = up.upscale(img) { done, total, ms, _ ->
                        strip.put(ms); model.put(m.lastRunMs); npuMs += m.lastRunMs
                        speed.add(m.lastRunMs)
                        BenchStatus.update { copy(stripIndex = done, stripCount = total, doneUnits = doneUnits + 1,
                                                  lastModelMs = m.lastRunMs, lastTotalMs = ms, stripsPerSec = speed.perSecond,
                                                  medianModelMs = speed.median) }
                        preview.maybe(m, "$name, strip $done of $total (${STRIP}x$w)")
                    }
                    val upscaleMs = System.currentTimeMillis() - t0
                    runStrips += strip.length(); runNpuMs += npuMs
                    if (pass == 0) File(outDir, "$name.pre.rgb").writeBytes(pre.data)
                    report(context, "page", o.put("strips", strip.length()).put("strip_ms", strip).put("model_ms", model)
                        .put("upscale_ms", upscaleMs).put("npu_ms", npuMs).put("npu_busy", npuMs.toDouble() / upscaleMs.coerceAtLeast(1)))
                    BenchStatus.update { copy(pagesDone = pagesDone + 1) }
                }
            } catch (t: Throwable) {
                Log.e(TAG, "pages ${variant.name} $name failed", t)
                report(context, "page_error", JSONObject().put("variant", variant.name).put("name", name)
                    .put("error", "${t.javaClass.simpleName}: ${t.message}"))
                BenchStatus.update { copy(failures = failures + 1, message = "$name: ${t.javaClass.simpleName}: ${t.message}") }
            }
        }
        pending?.invoke()
        val wall = System.currentTimeMillis() - runStart
        // the whole run: effective ms per strip and how much of the time the NPU was working
        report(context, "pages_run", JSONObject().put("variant", variant.name).put("pipeline", pipeline).put("repeat", repeat)
            .put("pages", inputs.size * repeat).put("strips", runStrips).put("wall_ms", wall).put("npu_ms", runNpuMs)
            .put("ms_per_strip", wall.toDouble() / runStrips.coerceAtLeast(1)).put("npu_busy", runNpuMs.toDouble() / wall.coerceAtLeast(1)))
    } finally {
        upscalers.values.forEach { it.close() }
        models.values.forEach { it.close() }
        env.close()
        pool.shutdown()
    }
    return outDir
}

fun decode(f: File): RgbImage {
    val bmp = BitmapFactory.decodeFile(f.path, BitmapFactory.Options().apply {
        inPreferredConfig = Bitmap.Config.ARGB_8888; inScaled = false
    })
    val img = RgbImage(bmp.width, bmp.height)
    val row = IntArray(bmp.width)
    for (y in 0 until bmp.height) {
        bmp.getPixels(row, 0, bmp.width, 0, y, bmp.width, 1)
        var p = y * bmp.width * 3
        for (v in row) {
            img.data[p] = (v shr 16).toByte(); img.data[p + 1] = (v shr 8).toByte(); img.data[p + 2] = v.toByte()
            p += 3
        }
    }
    bmp.recycle()
    return img
}
