package com.hdfyer.engine.npu

import android.content.Context
import android.graphics.Bitmap
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.hdfyer.engine.Int8Codec
import com.hdfyer.engine.PipelinedStripModel
import com.hdfyer.engine.StripModel
import java.util.concurrent.Executors
import java.nio.FloatBuffer

/**
 * core's StripModel on LiteRT 2.x's CompiledModel. INT8 models: the [0, 1] input is quantised with the model's own
 * scale and zero point, the output dequantised, so the stitcher sees floats as with the FP16 models.
 * RAW_ variants: the model's h x w x 12 output is interleaved into the 2h x 2w x 3 page window in the same loop
 * (channel (i*2 + j)*3 + c of pixel (y, x) is colour c of output pixel (2y + i, 2x + j)).
 * [lastRunMs]: the CompiledModel.run call alone; the quantise/copy around it is not included.
 */
class CompiledStripModel(
    context: Context,
    env: Environment,
    val variant: Variant,
    override val inputHeight: Int,
    override val inputWidth: Int,
    quant: Pair<Quant, Quant>?,
    /** Where the .tflite files are: null = the app's assets (bundled), else this folder (e.g. downloaded weights). */
    modelDir: java.io.File? = null,
) : PipelinedStripModel, AutoCloseable {
    override val scale = 2
    // Three sets of model buffers: one strip being prepared, one running on the accelerator, one being unpacked
    // (Upscaler.upscalePipelined). Only these native buffers are per slot; the CPU scratch of prepare (inFloats,
    // inBytes) and of unpack (outFloats) is used by one thread each.
    override val slots = SLOTS
    val asset = variant.asset(inputHeight, inputWidth)
    val createMs: Long
    var lastRunMs = 0L
        private set
    // StripModel's split of the last run (see run()): lastRunMs is the accelerator call itself
    override val lastInvokeMs: Long get() = lastRunMs
    override var lastQuantizeMs = 0L
        private set
    override var lastDequantizeMs = 0L
        private set
    /** What LiteRT actually did with this model (backend, ops, compile route), read from its own log. */
    val delegation: Delegation

    private val model: CompiledModel
    private val inQ = quant?.first
    private val outQ = quant?.second
    private val slotInputs: List<List<com.google.ai.edge.litert.TensorBuffer>>
    private val slotOutputs: List<List<com.google.ai.edge.litert.TensorBuffer>>
    private val inFloats = FloatArray(inputHeight * inputWidth * 3)
    private val inBytes = ByteArray(inFloats.size)
    private val outFloats = FloatArray(inputHeight * 2 * inputWidth * 2 * 3)
    private var lastFloatOut: FloatArray? = null     // the FP16 non-raw path hands back its own array
    // The quantise/dequantise loops cost more than the NPU call when run on one thread (~60 ms against ~42 ms per
    // 384x876 strip on the tablet), so they are split by rows over a few threads of their own (daemon: they never
    // keep the process alive). Same arithmetic as before: Int8Codec, tested bit for bit on the JVM.
    private val pool = Executors.newFixedThreadPool(PARTS) { r -> Thread(r, "hdfyer-int8").apply { isDaemon = true } }
    private val runner: (List<Runnable>) -> Unit = { t -> pool.invokeAll(t.map { Executors.callable(it) }).forEach { it.get() } }
    private val outTable = outQ?.let { Int8Codec.dequantizeTable(it.scale, it.zeroPoint) }

    init {
        val t0 = System.nanoTime()
        val options = CompiledModel.Options(variant.accelerators)
        if (Accelerator.GPU in variant.accelerators) {
            options.gpuOptions = CompiledModel.GpuOptions(precision = CompiledModel.GpuOptions.Precision.FP16)
        }
        // the marker lets Delegation read only what LiteRT logged while creating THIS model
        val marker = DelegationLog.mark(asset)
        model = try {
            if (modelDir == null) CompiledModel.create(context.assets, asset, options, env)
            else {
                val file = java.io.File(modelDir, asset)
                if (!file.isFile) throw java.io.FileNotFoundException("${file.path} is missing")
                CompiledModel.create(file.absolutePath, options, env)
            }
        } catch (t: Throwable) {
            // the caller decides what to show or try next; the exception says what LiteRT logged
            throw ModelCreateException(DelegationLog.read(context, marker, variant, asset, t), t)
        }
        createMs = (System.nanoTime() - t0) / 1_000_000
        delegation = DelegationLog.read(context, marker, variant, asset)
        slotInputs = List(SLOTS) { model.createInputBuffers() }
        slotOutputs = List(SLOTS) { model.createOutputBuffers() }
    }

    /** One strip, start to end, on slot 0: prepare, invoke, unpack (the serial path; npubench's latency runs). */
    override fun run(input: FloatBuffer, output: FloatBuffer) {
        prepare(0, input)
        invoke(0)
        unpack(0, output)
    }

    /** CPU: the strip's [0, 1] floats quantised (INT8 models) into [slot]'s input buffer. */
    override fun prepare(slot: Int, input: FloatBuffer) {
        val tq = System.nanoTime()
        input.rewind()
        input.get(inFloats)
        if (inQ != null) {
            Int8Codec.split(inFloats.size, PARTS, runner) { a, b -> Int8Codec.quantize(inFloats, inBytes, inQ.scale, inQ.zeroPoint, a, b) }
            slotInputs[slot][0].writeInt8(inBytes)
        } else {
            slotInputs[slot][0].writeFloat(inFloats)
        }
        lastQuantizeMs = (System.nanoTime() - tq) / 1_000_000
    }

    /** The accelerator, on [slot]'s buffers. One call at a time (the caller's model thread). */
    override fun invoke(slot: Int) {
        val t0 = System.nanoTime()
        model.run(slotInputs[slot], slotOutputs[slot])
        lastRunMs = (System.nanoTime() - t0) / 1_000_000
    }

    /** CPU: [slot]'s output dequantised (INT8) and, for v2raw, interleaved into the 2x window, into [output]. */
    override fun unpack(slot: Int, output: FloatBuffer) {
        val t1 = System.nanoTime()
        val out = slotOutputs[slot][0]
        if (variant.raw) {
            val ow = inputWidth * 2
            if (outQ != null) {
                val q = out.readInt8()
                val table = outTable!!
                Int8Codec.split(inputHeight, PARTS, runner) { a, b -> Int8Codec.interleave(q, table, outFloats, inputWidth, a, b) }
            } else {
                val f = out.readFloat()
                interleave(ow) { k -> f[k] }
            }
            output.rewind()
            output.put(outFloats)
        } else if (outQ != null) {
            val q = out.readInt8()
            for (i in q.indices) outFloats[i] = (q[i] - outQ.zeroPoint) * outQ.scale
            output.rewind()
            output.put(outFloats, 0, q.size)
        } else {
            val f = out.readFloat()
            lastFloatOut = f
            output.rewind()
            output.put(f)
        }
        output.rewind()
        lastDequantizeMs = (System.nanoTime() - t1) / 1_000_000
    }

    /**
     * The last strip as two bitmaps: the input window and the model's 2x output, each at its own pixel size.
     * Built from the float arrays this model already holds, so it costs no extra model run; the caller decides how
     * often (it is not free: about 1.5 M pixels for a 384x800 strip).
     */
    fun preview(): Pair<Bitmap, Bitmap> {
        val out = if (!variant.raw && outQ == null) lastFloatOut ?: outFloats else outFloats
        return toBitmap(inFloats, inputWidth, inputHeight) to toBitmap(out, inputWidth * 2, inputHeight * 2)
    }

    private fun toBitmap(f: FloatArray, w: Int, h: Int): Bitmap {
        val px = IntArray(w * h)
        fun c(v: Float) = (if (v < 0f) 0 else if (v > 1f) 255 else Math.round(v * 255f))
        for (i in px.indices) {
            px[i] = (0xFF shl 24) or (c(f[i * 3]) shl 16) or (c(f[i * 3 + 1]) shl 8) or c(f[i * 3 + 2])
        }
        return Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
    }

    private inline fun interleave(ow: Int, value: (Int) -> Float) {
        var k = 0
        for (y in 0 until inputHeight) for (x in 0 until inputWidth) for (i in 0 until 2) for (j in 0 until 2) {
            var o = ((2 * y + i) * ow + 2 * x + j) * 3
            for (c in 0 until 3) outFloats[o++] = value(k++)
        }
    }

    override fun close() {
        pool.shutdown()
        slotInputs.flatten().forEach { it.close() }
        slotOutputs.flatten().forEach { it.close() }
        model.close()
    }

    companion object {
        /** Threads for the quantise/dequantise loops (the tablet has 8 cores; the stitcher's copies use 4 more). */
        const val PARTS = 4

        /** Buffer sets for the pipeline: prepare, run and unpack each hold one. */
        const val SLOTS = 3

        /** The LiteRT environment with MediaTek's dispatch and compiler-plugin libraries (bundled, in nativeLibraryDir). */
        fun environment(context: Context): Environment {
            val dir = context.applicationInfo.nativeLibraryDir
            return Environment.create(context, mapOf(
                Environment.Option.DispatchLibraryDir to dir,
                Environment.Option.CompilerPluginLibraryDir to dir,
            ))
        }
    }
}

/** CompiledModel.create failed; [delegation] has what LiteRT logged about it (the backend chain records it as the reason). */
class ModelCreateException(val delegation: Delegation, cause: Throwable) :
    Exception("${cause.javaClass.simpleName}: ${cause.message}", cause)
