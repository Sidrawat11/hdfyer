package com.hdfyer.engine.npu

import android.content.Context
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import org.json.JSONObject

/**
 * Which backend LiteRT actually used for a model, read from what LiteRT itself logged while creating it.
 *
 * Why the log: the CompiledModel API takes a wish list of accelerators but does not say which one took the graph.
 * LiteRT does log it, in this app's own logcat (an app may always read its own process's log):
 *   "Replacing 1 out of 1 node(s) with delegate (DispatchDelegate) node, yielding 1 partitions"   (who took the graph)
 *   "Partitioned subgraph<0>, selected 74 ops, from a total of 74 ops. resulted in 1 partitions"   (on-device compile)
 * We write a unique marker line just before creating the model and parse only what comes after it, so lines from an
 * earlier model never count.
 *
 * On-device compiles are cached by LiteRT itself (it logs "NPU JIT compilation caching enabled with cache dir: <app
 * cache>"), and a later run loads the cached result ("Flatbuffer model initialized from cached model") without logging
 * the op count again. So the count is remembered (SharedPreferences, per model file) from the run that actually
 * compiled it on this device, and shown with that origin on cache loads.
 *
 * An ahead-of-time compiled model arrives already compiled: the device only sees one dispatch node and cannot know how
 * many ops are inside it. For those the op count comes from the compile report written on the laptop
 * (export/compile_npu.py, bundled as the asset compile_report.json), and the screen says so.
 */
data class Delegation(
    val backend: String,        // NPU / GPU / CPU
    val note: String,           // the delegate, or why the wish list was not met
    val ops: String,            // "74/74 ops, 1 partition (...)", or "" when unknown
    val route: String,          // AOT / on-device / -
)

object DelegationLog {
    private const val TAG = "HdfyerNpu"
    private var seq = 0

    /** Logs a marker; pass the returned id to [read] after the model is created. */
    fun mark(asset: String): String {
        val id = "create-begin-${++seq}-${System.nanoTime()}"
        Log.i(TAG, "$id $asset")
        return id
    }

    fun read(context: Context, markerId: String, variant: Variant, asset: String, error: Throwable? = null): Delegation {
        val text = try {
            ProcessBuilder("logcat", "-d", "-v", "raw", "--pid=${android.os.Process.myPid()}")
                .redirectErrorStream(true).start().inputStream.bufferedReader().use { it.readText() }
        } catch (e: Exception) {
            ""
        }
        val after = text.substringAfterLast(markerId, "")
        val replacing = Regex("""Replacing (\d+) out of (\d+) node\(s\) with delegate \((\w+)\)""").findAll(after).lastOrNull()
        val partition = Regex("""selected (\d+) ops, from a total of (\d+) ops\. resulted in (\d+) partitions""").findAll(after).lastOrNull()
        val wanted = variant.accelerators.joinToString("+") { it.name }
        val route = when {
            Accelerator.NPU !in variant.accelerators -> "-"
            asset.contains("_MediaTek_") -> "AOT"
            else -> "on-device"
        }
        if (error != null) {
            return Delegation("none", "creating the model failed: ${error.javaClass.simpleName}: ${error.message}", "", route)
        }
        val delegate = replacing?.groupValues?.get(3)
        val backend = when {
            delegate == null -> "CPU"                                         // nothing delegated: LiteRT's CPU kernels
            delegate.contains("Dispatch") -> "NPU"
            delegate.contains("Gpu", ignoreCase = true) || delegate.contains("Drift") || delegate.contains("ClGl") -> "GPU"
            delegate.contains("XNNPack", ignoreCase = true) -> "CPU"
            else -> delegate
        }
        val nodes = replacing?.let { "${it.groupValues[1]}/${it.groupValues[2]} nodes on $delegate" } ?: "no delegate took the graph"
        val asked = if (wanted.contains(backend)) "" else {
            // the wish list was not met: show the first error-looking line LiteRT logged after the marker, if any
            val why = after.lines().firstOrNull { Regex("(?i)error|failed|not supported|unsupported").containsMatchIn(it) }?.trim()
            " · asked for $wanted, got $backend" + (why?.let { ": $it" } ?: "")
        }
        val fromCache = after.contains("initialized from cached model")
        val prefs = context.getSharedPreferences("npu_ops", Context.MODE_PRIVATE)
        val ops = when {
            partition != null -> {
                val counted = "${partition.groupValues[1]}/${partition.groupValues[2]} ops, ${partition.groupValues[3]} partition" +
                    (if (partition.groupValues[3] == "1") "" else "s")
                prefs.edit().putString(asset, "$counted (compiled on this device ${java.text.SimpleDateFormat("MM-dd HH:mm").format(java.util.Date())})").apply()
                "$counted (compiled on the device now)"
            }
            fromCache -> prefs.getString(asset, null)?.let { "$it, loaded from LiteRT's cache" }
                ?: "compiled on an earlier run, loaded from LiteRT's cache; op count not logged on a cache load"
            route == "AOT" -> aotReport(context, asset)
            else -> ""
        }
        val routeShown = if (route == "on-device" && fromCache) "on-device (cached compile)" else route
        return Delegation(backend, nodes + asked, ops, routeShown)
    }

    /** "74/74 ops, 1 partition (AOT compile report, laptop)" from the bundled compile report, if it has this model. */
    private fun aotReport(context: Context, asset: String): String = try {
        val report = JSONObject(context.assets.open("compile_report.json").bufferedReader().readText())
        var found = ""
        for (key in report.keys()) {
            val outputs = report.getJSONObject(key).optJSONArray("outputs") ?: continue
            for (i in 0 until outputs.length()) {
                val o = outputs.getJSONObject(i)
                if (o.getString("file") == asset) {
                    val m = Regex("""(\d+) / (\d+) ops offloaded to (\d+) partitions""").find(o.getString("partition_stats"))
                    if (m != null) found = "${m.groupValues[1]}/${m.groupValues[2]} ops, ${m.groupValues[3]} partition" +
                        (if (m.groupValues[3] == "1") "" else "s") + " (AOT compile report, laptop)"
                }
            }
        }
        found.ifEmpty { "op count not in the bundled compile report" }
    } catch (e: Exception) {
        "no compile report bundled"
    }
}
