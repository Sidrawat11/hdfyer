package com.hdfyer.npubench

import com.hdfyer.engine.npu.Variant
import android.graphics.Bitmap
import java.util.concurrent.atomic.AtomicReference

/**
 * What the status screen shows, as one immutable snapshot.
 *
 * Why a snapshot: the bench runs on its own thread and the screen redraws on the main thread. If both touched the
 * same mutable fields, the screen could read a half-updated state (say, the new page number with the old strip
 * count). Instead the bench builds a whole new [Status] with copy(...) and swaps it in atomically; the screen just
 * reads whatever snapshot is current. Nothing here is a label made up by the screen: every field is set by the code
 * that did the work (see the call sites in Bench.kt and LoadService.kt, and :engine-npu's CompiledStripModel).
 */
data class Status(
    val state: String = "IDLE",                 // IDLE, RUNNING, DONE, FAILED
    val job: String = "",                       // "latency", "test pages", "battery load"
    val model: String = "",                     // e.g. "hdfyer-2x-s QAT INT8 (v2raw)"
    val shape: String = "",                     // the strip shape in use, e.g. "384x800"
    // backend: what LiteRT actually did, read from its log after the model was created (:engine-npu's Delegation.kt)
    val requested: String = "",                 // the accelerators asked for, e.g. "NPU"
    val backend: String = "",                   // the one that took the graph: NPU / GPU / CPU
    val backendNote: String = "",               // the delegate, or why it fell back
    val ops: String = "",                       // e.g. "74/74 ops, 1 partition (compiled on the device)"
    val route: String = "",                     // AOT / on-device / -
    val compileMs: Long = 0,                    // model creation: the on-device compile, or the AOT load
    // progress
    val pageIndex: Int = 0, val pageCount: Int = 0, val pageName: String = "",
    val stripIndex: Int = 0, val stripCount: Int = 0,
    val doneUnits: Int = 0, val totalUnits: Int = 0,   // strips over the whole job, for the bar and the ETA
    val startedAt: Long = 0,
    // speed
    val lastModelMs: Long = 0, val lastTotalMs: Long = 0, val stripsPerSec: Double = 0.0, val medianModelMs: Long = 0,
    // totals
    val pagesDone: Int = 0, val failures: Int = 0,
    // preview: the last finished strip, input window and its 2x output, at their own pixel sizes
    val previewIn: Bitmap? = null, val previewOut: Bitmap? = null, val previewCaption: String = "",
    // the end
    val message: String = "",
    val resultsAt: String = "",
) {
    /** Time left, from the average wall time per strip so far (copies, stitching and saving included). -1 = unknown. */
    val etaMs: Long
        get() {
            if (doneUnits == 0 || totalUnits == 0 || startedAt == 0L) return -1
            val perUnit = (System.currentTimeMillis() - startedAt).toDouble() / doneUnits
            return ((totalUnits - doneUnits) * perUnit).toLong()
        }
}

object BenchStatus {
    private val ref = AtomicReference(Status())

    val current: Status get() = ref.get()

    /** Replace the snapshot with a changed copy: BenchStatus.update { copy(stripIndex = 3) }. */
    fun update(change: Status.() -> Status) {
        while (true) {
            val old = ref.get()
            if (ref.compareAndSet(old, old.change())) return   // retried only if another thread swapped in between
        }
    }

    fun start(job: String) = ref.set(Status(state = "RUNNING", job = job, startedAt = System.currentTimeMillis()))

    /** A readable model name from the variant: which weights, which precision, which export. */
    fun modelLabel(v: Variant): String {
        val weights = when (v.model) {
            "hdfyer-2x-s-qat" -> "hdfyer-2x-s QAT"
            "hdfyer-2x-s-r2" -> "hdfyer-2x-s r2"
            else -> v.model
        }
        val precision = if (v.quantized) "INT8" else "FP16"
        return "$weights $precision (${v.base})"
    }
}

/**
 * Speed figures over the job. The median is kept over every strip (it is the number the reports use); strips/s over
 * the last few seconds only, so it reacts when the device heats up and slows down.
 */
class SpeedMeter {
    private val modelMs = ArrayList<Long>()
    private val finishedAt = ArrayDeque<Long>()

    fun add(model: Long) {
        modelMs += model
        val now = System.currentTimeMillis()
        finishedAt.addLast(now)
        while (finishedAt.size > 2 && now - finishedAt.first() > 5000) finishedAt.removeFirst()
    }

    val median: Long get() = if (modelMs.isEmpty()) 0 else modelMs.sorted()[modelMs.size / 2]

    val perSecond: Double
        get() {
            if (finishedAt.size < 2) return 0.0
            val span = finishedAt.last() - finishedAt.first()
            return if (span <= 0) 0.0 else (finishedAt.size - 1) * 1000.0 / span
        }
}
