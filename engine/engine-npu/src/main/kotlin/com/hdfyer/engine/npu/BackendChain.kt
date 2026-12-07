package com.hdfyer.engine.npu

import android.content.Context
import android.util.Log
import com.google.ai.edge.litert.Environment

/**
 * What one width bucket ended up running on, and why. [backend]: NPU / GPU / CPU, as LiteRT itself reported it
 * (Delegation). [skipped]: one line per earlier choice that didn't work, e.g.
 *   "RAW_QATFIN_INT8_AOT (NPU): creating the model failed: ..."  or  "... asked for NPU, got CPU".
 */
data class BackendReport(
    val bucket: Int,
    val variant: Variant,
    val asset: String,
    val backend: String,
    val route: String,
    val ops: String,
    val createMs: Long,
    val skipped: List<String>,
) {
    /** "QAT INT8 (AOT)", "QAT INT8 (on-device compile)", "QAT FP16", for the status chip and the log. */
    val label: String
        get() = (if (variant.quantized) "QAT INT8" else "QAT FP16") + when {
            route.startsWith("AOT") -> " (AOT)"
            route.startsWith("on-device") -> " (on-device compile)"
            else -> ""
        }
}

/**
 * The reader's backend order for one model shape: NPU first (the ahead-of-time compiled model, then the plain INT8
 * model compiled on the device), then the GPU (the QAT weights as FP16), then the CPU (the INT8 model on LiteRT's CPU
 * kernels). A choice counts only if LiteRT says it actually took the graph where asked: CompiledModel may accept an
 * NPU request and quietly run on the CPU, which Delegation catches from LiteRT's log.
 */
object BackendChain {
    private const val TAG = "HdfyerNpu"

    /** The first model of [order] that runs where it was asked, with the report of how it got there. */
    fun create(
        context: Context,
        env: Environment,
        quant: QuantTable,
        height: Int,
        width: Int,
        order: List<Variant> = HdModel.DEFAULT.chain,
        modelDir: java.io.File? = null,
    ): Pair<CompiledStripModel, BackendReport> {
        val skipped = ArrayList<String>()
        for ((i, variant) in order.withIndex()) {
            val last = i == order.lastIndex
            val model = try {
                CompiledStripModel(context, env, variant, height, width, quant.forVariant(variant, height, width), modelDir)
            } catch (e: ModelCreateException) {
                skipped += "${variant.name} (${variant.wanted}): ${e.delegation.note}"
                continue
            } catch (e: Throwable) {
                // e.g. the asset is missing, or the quantisation table has no entry for it
                skipped += "${variant.name} (${variant.wanted}): ${e.javaClass.simpleName}: ${e.message}"
                continue
            }
            val d = model.delegation
            if (d.backend != variant.wanted && !last) {
                skipped += "${variant.name}: asked for ${variant.wanted}, got ${d.backend} (${d.note})"
                model.close()
                continue
            }
            val report = BackendReport(width, variant, model.asset, d.backend, d.route, d.ops, model.createMs, skipped.toList())
            Log.i(TAG, "backend ${height}x$width: ${report.backend} ${report.label} in ${report.createMs} ms" +
                (if (skipped.isEmpty()) "" else "; skipped: " + skipped.joinToString(" | ")))
            return model to report
        }
        throw IllegalStateException("no backend for ${height}x$width: " + skipped.joinToString(" | "))
    }

    /** LiteRT's environment with MediaTek's dispatch and compiler-plugin libraries (from the app's nativeLibraryDir). */
    fun environment(context: Context): Environment = CompiledStripModel.environment(context)
}
