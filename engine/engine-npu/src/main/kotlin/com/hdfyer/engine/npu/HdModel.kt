package com.hdfyer.engine.npu

import android.content.Context
import org.json.JSONObject

/**
 * The model the reader runs, chosen by a setting. Each has its backend chain (NPU AOT -> NPU on-device compile ->
 * GPU FP16 -> CPU INT8) and its metadata from the bundled models.json: a label, and finish_baked, which tells the
 * engine whether to run the CPU finish after the model.
 *   EXP23  trained toward the finished teacher (training/ Exp 23): finish_baked, no CPU finish. The default.
 *   EXP22  the earlier QAT model: the CPU finish runs after it.
 */
enum class HdModel(val id: String, val chain: List<Variant>) {
    EXP23("exp23", listOf(Variant.RAW_QATFIN_INT8_AOT, Variant.RAW_QATFIN_INT8_JIT, Variant.RAW_QATFIN_FP16_GPU, Variant.RAW_QATFIN_INT8_CPU)),
    EXP22("exp22", listOf(Variant.RAW_QATQR_INT8_AOT, Variant.RAW_QATQR_INT8_JIT, Variant.RAW_QAT_FP16_GPU, Variant.RAW_QATQR_INT8_CPU));

    /** What models.json says about this model. Fails loudly if the file and the chain disagree on the asset names. */
    class Info(val label: String, val finishBaked: Boolean, val source: String)

    fun info(context: Context): Info {
        val all = JSONObject(context.assets.open("models.json").bufferedReader().readText())
        val o = all.optJSONObject(id) ?: error("models.json has no entry \"$id\"")
        val int8 = o.getString("int8")
        val fp16 = o.getString("fp16")
        for (v in chain) {
            val want = if (v.quantized) int8 else fp16
            check(v.model == want) { "$id: ${v.name} uses ${v.model}, models.json says $want" }
        }
        return Info(o.getString("label"), o.getBoolean("finish_baked"), o.optString("source"))
    }

    companion object {
        val DEFAULT = EXP23
        fun of(id: String?): HdModel = entries.firstOrNull { it.id == id } ?: DEFAULT
    }
}
