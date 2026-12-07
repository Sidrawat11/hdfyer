// SPDX-License-Identifier: Apache-2.0
package com.hdfyer.demo

import android.content.Context
import android.net.Uri
import java.io.File
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * The model weights. The app bundles none: they are downloaded once from the GitHub Release (the app's only network
 * use) or loaded from local files, and every file is checked against its SHA-256 below before the engine sees it.
 *
 * Where they live: [dir] (app-private storage). Local files are taken from [importDir]
 * (/sdcard/Android/data/com.hdfyer.demo/files/weights/, e.g. `adb push`) or picked with the system file picker.
 * Licence of the weights: CC BY-NC-SA 4.0 (weights/LICENSE.md in the repository).
 */
object Weights {
    const val RELEASE = "v0.1.0"
    private const val BASE = "https://github.com/Sidrawat11/hdfyer/releases/download/$RELEASE/"

    /** The six INT8 model files the engine's backend chain uses (weights/MANIFEST.json), with their SHA-256. */
    val FILES: Map<String, String> = linkedMapOf(
        "hdfyer-2x-s-qatfin-qr_384x720_v2raw_int8.tflite" to "bb33ea2b1b3a2b1ce1eba9211469254ca936e7590db4781e3806339f3ed7df4a",
        "hdfyer-2x-s-qatfin-qr_384x720_v2raw_int8_MediaTek_MT6989.tflite" to "55bc589e0e53632263a8fabf4123f29f551a1ca93b3985f9034909b4a9088067",
        "hdfyer-2x-s-qatfin-qr_384x800_v2raw_int8.tflite" to "dce6e7d9db16099ad4a50b1e92d7bccc95d229c9e1fb818787ee6d98318a1f41",
        "hdfyer-2x-s-qatfin-qr_384x800_v2raw_int8_MediaTek_MT6989.tflite" to "492d5a6a918d37c5a33e683196de9573363be20c5ead62f28ae7c555c67db908",
        "hdfyer-2x-s-qatfin-qr_384x876_v2raw_int8.tflite" to "5625acbba8a14dbf3249f2ec8c0ddb00d3e6cec69ffbfdd08848cb2410135b33",
        "hdfyer-2x-s-qatfin-qr_384x876_v2raw_int8_MediaTek_MT6989.tflite" to "b79a548b4e74838f6fe2ea1b01017007dbbf06557c97efc322c0d66d2458e1dd",
    )

    fun dir(context: Context): File = File(context.filesDir, "weights").apply { mkdirs() }
    fun importDir(context: Context): File? = context.getExternalFilesDir("weights")

    /** The files that are missing or don't match their hash (empty: ready). */
    fun missing(context: Context): List<String> =
        FILES.filter { (name, sha) -> File(dir(context), name).let { !it.isFile || sha256(it.inputStream()) != sha } }.keys.toList()

    /** Takes any verified files found in [importDir]. Returns how many were taken. */
    fun importLocal(context: Context): Int {
        val src = importDir(context) ?: return 0
        var n = 0
        for (name in missing(context)) {
            val f = File(src, name)
            if (f.isFile && install(context, name, f.inputStream())) n++
        }
        return n
    }

    /** Files chosen with the system picker: each is matched to a model file by its name and verified. */
    fun importUris(context: Context, uris: List<Uri>, nameOf: (Uri) -> String?): Int =
        uris.count { uri ->
            val name = nameOf(uri) ?: return@count false
            name in FILES && context.contentResolver.openInputStream(uri)?.let { install(context, name, it) } == true
        }

    /** Downloads every missing file from the release. [progress]: (files done, files to do). Throws on failure. */
    fun download(context: Context, progress: (Int, Int) -> Unit) {
        val todo = missing(context)
        todo.forEachIndexed { i, name ->
            progress(i, todo.size)
            var url = URL(BASE + name)
            var conn: HttpURLConnection
            var hops = 0
            while (true) {                      // GitHub answers with a redirect to its download host
                conn = (url.openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = false; connectTimeout = 15_000; readTimeout = 30_000
                }
                val code = conn.responseCode
                if (code in 300..399 && hops++ < 5) {
                    url = URL(url, conn.getHeaderField("Location")); conn.disconnect(); continue
                }
                if (code != 200) throw IllegalStateException("$name: HTTP $code")
                break
            }
            conn.inputStream.use { if (!install(context, name, it)) throw IllegalStateException("$name: SHA-256 mismatch") }
            conn.disconnect()
        }
        progress(todo.size, todo.size)
    }

    /** Copies [input] to a temporary file, checks its hash, and only then gives it its real name. */
    private fun install(context: Context, name: String, input: InputStream): Boolean {
        val tmp = File(dir(context), "$name.part")
        val md = MessageDigest.getInstance("SHA-256")
        input.use { inp -> tmp.outputStream().use { out ->
            val buf = ByteArray(1 shl 16)
            while (true) { val r = inp.read(buf); if (r < 0) break; md.update(buf, 0, r); out.write(buf, 0, r) }
        } }
        val ok = hex(md.digest()) == FILES[name]
        if (ok) tmp.renameTo(File(dir(context), name)) else tmp.delete()
        return ok
    }

    private fun sha256(input: InputStream): String {
        val md = MessageDigest.getInstance("SHA-256")
        input.use { val buf = ByteArray(1 shl 16); while (true) { val r = it.read(buf); if (r < 0) break; md.update(buf, 0, r) } }
        return hex(md.digest())
    }

    private fun hex(b: ByteArray) = b.joinToString("") { "%02x".format(it) }
}
