package com.hdfyer.npubench

import com.hdfyer.engine.npu.CompiledStripModel
import com.hdfyer.engine.npu.QuantTable
import com.hdfyer.engine.npu.Variant
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.BatteryManager
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread

/**
 * A background inference load, for measuring its effect on the reader (scroll test) and on battery and temperature:
 * one model of [variant] at 384x800 runs strip after strip on a fixed random input, at most [rate] strips a second
 * (0 = flat out), until the service is stopped. Every 5 s it logs a "load" line: strips done, battery current and
 * level, thermal status and headroom. variant "idle": no model, the same samples (the baseline of a battery run).
 *
 *   am start-foreground-service -n com.hdfyer.npubench/.LoadService --es variant int8_aot --es rate 0
 *   am stopservice -n com.hdfyer.npubench/.LoadService
 */
class LoadService : Service() {
    @Volatile private var running = false
    private var worker: Thread? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel("load", "Bench load", NotificationManager.IMPORTANCE_LOW))
        val n = Notification.Builder(this, "load").setContentTitle("HDFyer NPU bench: inference load")
            .setSmallIcon(android.R.drawable.ic_media_play).build()
        startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        if (running) return START_NOT_STICKY
        val name = intent?.getStringExtra("variant") ?: "raw_int8_aot"
        val rate = intent?.getStringExtra("rate")?.toDouble() ?: 0.0
        running = true
        worker = thread(name = "npubench-load") { if (name == "idle") idle() else loop(Variant.of(name), rate) }
        return START_NOT_STICKY
    }

    private fun sample(o: JSONObject): JSONObject {
        val battery = getSystemService(BatteryManager::class.java)
        return o.put("current_ua", battery.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW))
            .put("level", battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY))
            .put("charge_uah", battery.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER))
            .put("headroom_10s", getSystemService(PowerManager::class.java).getThermalHeadroom(10).toDouble())
    }

    private fun idle() {
        val start = System.currentTimeMillis()
        BenchStatus.start("battery load (idle: no model)")
        report(this, "load_start", JSONObject().put("variant", "IDLE"))
        while (running) {
            Thread.sleep(5000)
            report(this, "load", sample(JSONObject().put("variant", "IDLE").put("strips", 0).put("elapsed_ms", System.currentTimeMillis() - start)))
        }
        report(this, "load_end", JSONObject().put("variant", "IDLE").put("strips", 0).put("elapsed_ms", System.currentTimeMillis() - start)
            .put("model_ms_total", 0))
        BenchStatus.update { copy(state = "DONE", resultsAt = "on the tablet: ${filesDir}/npubench/results.jsonl (load lines)") }
    }

    private fun loop(variant: Variant, rate: Double) {
        val w = 800
        // the same status the bench screen shows: open the app during a scroll or battery test to watch the load
        BenchStatus.start("battery load" + if (rate > 0) " ($rate strips/s)" else " (flat out)")
        BenchStatus.update { copy(model = BenchStatus.modelLabel(variant)) }
        val speed = SpeedMeter()
        val env = CompiledStripModel.environment(this)
        try {
            createModel(this, env, variant, STRIP, w, QuantTable(this)).use { m ->
                showModel(m)
                val input = ByteBuffer.allocateDirect(STRIP * w * 3 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
                val output = ByteBuffer.allocateDirect(STRIP * 2 * w * 2 * 3 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
                val rng = java.util.Random(1)
                for (i in 0 until input.capacity()) input.put(i, rng.nextFloat())
                var strips = 0L
                var runMs = 0L
                val start = System.currentTimeMillis()
                var lastLog = start
                report(this, "load_start", JSONObject().put("variant", variant.name).put("rate", rate).put("create_ms", m.createMs))
                while (running) {
                    val t0 = System.currentTimeMillis()
                    m.run(input, output)
                    strips++
                    runMs += m.lastRunMs
                    speed.add(m.lastRunMs)
                    // a load has no end of its own: the strip count goes up, with no total and no ETA
                    BenchStatus.update { copy(stripIndex = strips.toInt(), lastModelMs = m.lastRunMs,
                                              lastTotalMs = System.currentTimeMillis() - t0, stripsPerSec = speed.perSecond,
                                              medianModelMs = speed.median) }
                    val now = System.currentTimeMillis()
                    if (now - lastLog >= 5000) {
                        report(this, "load", sample(JSONObject().put("variant", variant.name).put("strips", strips)
                            .put("elapsed_ms", now - start).put("model_ms_total", runMs)))
                        lastLog = now
                    }
                    if (rate > 0) {
                        val wait = (1000 / rate).toLong() - (System.currentTimeMillis() - t0)
                        if (wait > 0) Thread.sleep(wait)
                    }
                }
                report(this, "load_end", JSONObject().put("variant", variant.name).put("strips", strips)
                    .put("elapsed_ms", System.currentTimeMillis() - start).put("model_ms_total", runMs))
                BenchStatus.update { copy(state = "DONE", resultsAt = "on the tablet: ${filesDir}/npubench/results.jsonl (load lines)") }
            }
        } catch (t: Throwable) {
            Log.e(TAG, "load ${variant.name} failed", t)
            report(this, "load_error", JSONObject().put("variant", variant.name).put("error", "${t.javaClass.simpleName}: ${t.message}"))
            BenchStatus.update { copy(state = "FAILED", failures = failures + 1, message = "${t.javaClass.simpleName}: ${t.message}",
                                      resultsAt = "on the tablet: ${filesDir}/npubench/results.jsonl") }
        } finally {
            env.close()
        }
    }

    override fun onDestroy() {
        running = false
        worker?.join(5000)
        super.onDestroy()
    }
}
