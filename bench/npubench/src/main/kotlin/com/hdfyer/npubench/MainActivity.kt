package com.hdfyer.npubench

import com.hdfyer.engine.npu.Variant
import android.app.Activity
import android.os.Bundle
import android.util.Log
import kotlin.concurrent.thread

/**
 * Runs one bench job from the launch intent, off the main thread, and shows its live status (StatusScreen). When the
 * job ends it logs "NpuBench: done" (bench/run_latency.sh waits for it) and the screen shows DONE or FAILED with where
 * the results were written:
 *   --es mode latency --es variant int8_aot [--es runs 30]
 *   --es mode pages   --es variant int8_aot [--es limit 3] [--es pipeline true] [--es repeat 3] [--es outdir after]
 *                                                            (test pages pushed to files/npubench/pages/in/)
 * Opened without a job (e.g. while LoadService runs a battery load), it shows whatever is running.
 * Variants: see Variant (int8_aot, raw_qat_int8_aot, ...).
 */
class MainActivity : Activity() {
    private lateinit var screen: StatusScreen

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        screen = StatusScreen(this).also { it.attach() }
        val mode = intent.getStringExtra("mode")
        val variant = intent.getStringExtra("variant")?.let { Variant.of(it) }
        if (mode == null || variant == null) {
            if (BenchStatus.current.state == "IDLE") {
                BenchStatus.update { copy(message = "Start a job with --es mode latency|pages --es variant <variant>") }
            }
            return
        }
        BenchStatus.start(if (mode == "pages") "test pages" else mode)
        val results = filesDir.resolve("npubench").path
        thread(name = "npubench") {
            val t0 = System.currentTimeMillis()
            var error: Throwable? = null
            var where = "$results/results.jsonl"
            try {
                when (mode) {
                    "latency" -> latency(this, variant, intent.getStringExtra("runs")?.toInt() ?: 30)
                    // pipeline: the engine 0.3.0 strip pipeline (default off: the serial loop); repeat: passes over the
                    // pages (a sustained load); outdir: a suffix for the output folder (before/after runs side by side)
                    "pages" -> where += " and " + pages(this, variant, intent.getStringExtra("limit")?.toInt() ?: 0,
                        intent.getStringExtra("pipeline") == "true", intent.getStringExtra("repeat")?.toInt() ?: 1,
                        intent.getStringExtra("outdir")?.let { "_$it" } ?: "").path
                }
            } catch (t: Throwable) {
                Log.e(TAG, "$mode ${variant.name} failed", t)
                error = t
            }
            Log.i(TAG, "done mode=$mode variant=${variant.name} ms=${System.currentTimeMillis() - t0}")
            // FAILED if the job threw or any page/shape failed; the results line says where to look either way
            BenchStatus.update {
                copy(state = if (error != null || failures > 0) "FAILED" else "DONE",
                     message = error?.let { "${it.javaClass.simpleName}: ${it.message}" } ?: message,
                     resultsAt = "on the device: $where (bench/run_latency.sh pulls them) · " +
                                 "${(System.currentTimeMillis() - t0) / 1000} s")
            }
        }
    }

    override fun onDestroy() {
        screen.detach()
        super.onDestroy()
    }
}
