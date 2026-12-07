package com.hdfyer.engine.npu

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import org.json.JSONObject

/**
 * One model configuration: which asset, on which accelerator. The asset names follow export/:
 *   int8_jit   <base>_int8.tflite                        NPU, compiled on the device when the model is created
 *   int8_aot   <base>_int8_MediaTek_MT6989.tflite        NPU, compiled ahead of time (export/compile_npu.py)
 *   fp16_aot   <base>_fp16_MediaTek_MT6989.tflite        NPU, FP16 (reference)
 *   int8_cpu   <base>_int8.tflite                        CPU (the INT8 model without the NPU: quantisation alone)
 *   fp16_gpu   <base>_fp16.tflite                        GPU through LiteRT 2.x's accelerator (FP16)
 * <base> is hdfyer-2x-s-r2_<rows>x<cols>_v2. The RAW_ variants use the v2raw export instead: the same network without
 * its final DEPTH_TO_SPACE (which MediaTek's compiler leaves to the CPU), whose 12 output channels are interleaved
 * into the 2x output in CompiledStripModel.
 *
 * The RAW_QATFIN_ / RAW_QATQR_ variants are what the reader runs (HdModel's backend chains).
 */
enum class Variant(
    val suffix: String,
    val accelerators: Set<Accelerator>,
    val quantized: Boolean,
    val raw: Boolean = false,
    val model: String = "hdfyer-2x-s-r2",      // hdfyer-2x-s-qat: the QAT fine-tune (training/ Exp 22)
) {
    INT8_JIT("_int8", setOf(Accelerator.NPU), true),
    INT8_AOT("_int8_MediaTek_MT6989", setOf(Accelerator.NPU), true),
    FP16_AOT("_fp16_MediaTek_MT6989", setOf(Accelerator.NPU), false),
    INT8_CPU("_int8", setOf(Accelerator.CPU), true),
    FP16_GPU("_fp16", setOf(Accelerator.GPU), false),
    RAW_INT8_JIT("_int8", setOf(Accelerator.NPU), true, raw = true),
    RAW_INT8_AOT("_int8_MediaTek_MT6989", setOf(Accelerator.NPU), true, raw = true),
    RAW_FP16_AOT("_fp16_MediaTek_MT6989", setOf(Accelerator.NPU), false, raw = true),
    RAW_INT8_CPU("_int8", setOf(Accelerator.CPU), true, raw = true),
    // The reader's models (HdModel), each as NPU AOT -> NPU on-device compile -> GPU FP16 -> CPU INT8. The INT8 ones
    // are the QAT-range exports ("-qr": quantised with the activation ranges the QAT trained with, training/ Exp 23's
    // export fix); the FP16 ones have no activation quantisation, so the plain export serves. The old freshly
    // calibrated QAT INT8 exports are gone: worse on every exam style.
    // Exp 23: the finish baked into the model
    RAW_QATFIN_INT8_AOT("_int8_MediaTek_MT6989", setOf(Accelerator.NPU), true, raw = true, model = "hdfyer-2x-s-qatfin-qr"),
    RAW_QATFIN_INT8_JIT("_int8", setOf(Accelerator.NPU), true, raw = true, model = "hdfyer-2x-s-qatfin-qr"),
    RAW_QATFIN_FP16_GPU("_fp16", setOf(Accelerator.GPU), false, raw = true, model = "hdfyer-2x-s-qatfin"),
    RAW_QATFIN_INT8_CPU("_int8", setOf(Accelerator.CPU), true, raw = true, model = "hdfyer-2x-s-qatfin-qr"),
    // Exp 22: the QAT model that needs the CPU finish after it
    RAW_QATQR_INT8_AOT("_int8_MediaTek_MT6989", setOf(Accelerator.NPU), true, raw = true, model = "hdfyer-2x-s-qat-qr"),
    RAW_QATQR_INT8_JIT("_int8", setOf(Accelerator.NPU), true, raw = true, model = "hdfyer-2x-s-qat-qr"),
    RAW_QAT_FP16_GPU("_fp16", setOf(Accelerator.GPU), false, raw = true, model = "hdfyer-2x-s-qat"),
    RAW_QATQR_INT8_CPU("_int8", setOf(Accelerator.CPU), true, raw = true, model = "hdfyer-2x-s-qat-qr");

    val base: String get() = if (raw) "v2raw" else "v2"
    fun asset(height: Int, width: Int) = "${model}_${height}x${width}_$base$suffix.tflite"

    /** The accelerator this variant is meant to run on: NPU, GPU or CPU. */
    val wanted: String get() = accelerators.first().name

    companion object {
        fun of(name: String) = valueOf(name.uppercase())
    }
}

/** Scale and zero point of an INT8 tensor: real = (q - zeroPoint) * scale. */
data class Quant(val scale: Float, val zeroPoint: Int)

/** The input/output quantisation of each INT8 model, from export/'s int8_manifest.json (bundled as an asset). */
class QuantTable(context: Context) {
    private val files = JSONObject(context.assets.open("int8_manifest.json").bufferedReader().readText()).getJSONObject("files")

    fun of(height: Int, width: Int, base: String = "v2", model: String = "hdfyer-2x-s-r2"): Pair<Quant, Quant> {
        val f = files.getJSONObject("${model}_${height}x${width}_${base}_int8.tflite")
        val i = f.getJSONObject("input")
        val o = f.getJSONObject("output")
        return Quant(i.getDouble("scale").toFloat(), i.getInt("zero_point")) to Quant(o.getDouble("scale").toFloat(), o.getInt("zero_point"))
    }

    /** The quantisation [variant] needs at this shape, or null for a float model. */
    fun forVariant(variant: Variant, height: Int, width: Int): Pair<Quant, Quant>? =
        if (variant.quantized) of(height, width, variant.base, variant.model) else null
}
