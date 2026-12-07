# Plug HDFyer into your app

HDFyer is an Android library (`engine/`, published as `com.hdfyer:engine-npu`) that upscales images 2x on the
device. It is aimed at apps that show low-resolution images people look at closely: comic and webtoon readers, image
viewers, galleries. This page covers the public API, the input the model expects, threading, the backend chain and
memory. The demo app (`demo-app/`, one screen) is the complete working example.

## Add it

1. **The library.** Either include the engine as a composite build, as the demo app and the bench app do
   (`includeBuild("../engine")` in `settings.gradle.kts`, then `implementation("com.hdfyer:engine-npu")`), or publish
   it (`cd engine && ./gradlew publish` writes a local Maven repository to `engine/build/hdfyer-maven`, or to
   `$HDFYER_MAVEN`) and depend on `com.hdfyer:engine-npu:0.5.1`.
2. **App settings.** `minSdk` 31 or higher; `packaging { jniLibs { useLegacyPackaging = true } }` (LiteRT loads
   MediaTek's dispatch library by path from `nativeLibraryDir`); `androidResources { noCompress += "tflite" }` if you
   bundle the models; `kotlinx-coroutines-android` (the API returns `Deferred`). The demo app's
   `app/build.gradle.kts` has all of it.
3. **The models.** Six INT8 files (three widths, each as a generic `.tflite` and as one compiled ahead of time for
   MT6989), licensed CC BY-NC-SA 4.0 (non-commercial; see `weights/LICENSE.md`). Bundle them as assets
   (`weights/fetch_weights.sh`, then `weights/install_assets.sh`), or download them at run time and pass their folder
   as `NpuEngineOptions(modelDir = ...)`, as the demo app does (`Weights.kt`: download from the GitHub Release, SHA-256
   check of every file before use).

## The public API

Two engines share the same models, strips and arithmetic.

**`NpuEngine`: whole images.** Give it decoded pixels, get the finished 2x image back.

```kotlin
// create: once, e.g. in a ViewModel or a long-lived object; it owns a model thread and native buffers
val engine = NpuEngine(context, NpuEngineOptions(modelDir = weightsDir))
engine.warmUp()                       // suspend: creates every width's model now (NPU AOT first), so the
                                      // first image doesn't wait for it; returns what each width runs on

// submit an image: RGBA_8888 bytes (Bitmap.copyPixelsToBuffer of an ARGB_8888 bitmap), copied before submit returns
val rgba = ByteBuffer.allocateDirect(bmp.byteCount).also { bmp.copyPixelsToBuffer(it); it.rewind() }
engine.unsupportedReason(bmp.width, bmp.height)?.let { /* too large: show the original */ }
val job: Deferred<PageResult<HdPage>> = engine.submit("page-42", bmp.width, bmp.height, rgba, priority = 0)

// receive: HdPage is the 2x image as immutable ARGB_8888 bitmap strips, top to bottom
val result = job.await()
result.image.strips.forEach { /* draw it, stacked */ }
result.backend                        // "NPU", "GPU" or "CPU", as LiteRT reported it
result.timings.stripMs                // per strip, ms

// cancel: a queued image is dropped; a running one stops at its next strip boundary
engine.cancel("page-42")
engine.cancelAllExcept(setOf("page-41", "page-43"))   // e.g. after a big jump

// release: frees the models, the LiteRT environment and the cache
engine.close()
```

Also: `upscale()` (submit + await), `pause()` / `resume()` (hold the model thread at the next strip, e.g. while the
user flings, so the GPU fallback never competes with drawing frames), `cached(key)`, `stripRegions(w, h)` (which
strips an image will run, in order), `backends`, `thermalStatus()`.

The engine's cache owns the returned bitmaps: draw them or copy them, never recycle them. Keys identify images in the
cache, so use a new key for changed pixels.

**`NpuTileEngine`: HD tiles while the user scrolls.** For long scrolling content (webtoon pages, long screenshots),
where waiting for whole images wastes time on rows nobody is looking at.

```kotlin
val tiles = NpuTileEngine(context, NpuEngineOptions(modelDir = weightsDir),
    onTile = { t -> mainHandler.post { showTile(t.key, t.k, t.y0, t.y1, t.image) } },     // engine threads: post
    onPageFailed = { key, error -> mainHandler.post { showOriginal(key) } })
tiles.warmUp()                             // blocking: call it off the main thread
tiles.open("page-42", w, h, rgba)          // copies the pixels; returns the bytes it keeps
val plan = tiles.plan(w, h)                // its tiles: source rows [y0, y1) each
tiles.setWanted(listOf(TileRef("page-42", 0), TileRef("page-42", 1)))   // most wanted first; replaces the last list
tiles.evicted("page-42", 0)                // you dropped a tile: it is made again if wanted again
tiles.close("page-42")                     // frees the page's pixels and bands
tiles.close()                              // releases everything
```

Cancellation here is the wanted list: a tile no longer in it is never started, and a strip already on the accelerator
finishes. Keep the list in reading order: on screen first, then a little ahead in the scroll direction, then just
behind.

## The input contract

What the model sees, if you want to run the `.tflite` files yourself (the engine does all of this for you):

- **Pixels**: RGB, 8 bits per channel. Alpha is ignored, so composite transparent images onto a background first.
  In the model: float in [0, 1], quantised to INT8 with the input scale and zero point from `int8_manifest.json`.
- **Strips**: fixed windows of 384 rows at one of three widths, 720, 800 or 876 (the models have static shapes).
  An image runs at the smallest width that covers it; a wider image is tiled across at 876.
- **Overlap**: 32 px between neighbouring windows, down and across. The last window is anchored to the far edge. The
  overlaps of the 2x outputs are blended linearly.
- **Padding**: an image smaller than a window is reflect-padded to the window size, and the padding is cropped off
  the output.
- **Output**: 12 channels per input pixel (the network without its final pixel shuffle, which MediaTek's NPU compiler
  would leave on the CPU). Channel `(i*2 + j)*3 + c` of input pixel `(y, x)` is colour `c` of output pixel
  `(2y + i, 2x + j)`. The app does this shuffle (`Int8Codec.interleave`), dequantising with the output scale and zero
  point.
- `demo/tools/upscale_inputs.py` is a short Python version of the whole contract, using LiteRT's interpreter on a
  desktop CPU.

## Threading and lifecycle

- **Create** an engine once and keep it while images are on screen: creating the models costs a few hundred
  milliseconds the first time in a process. `warmUp()` does that work up front.
- **One model thread** runs the accelerator. Preparing the next strip and unpacking the last one run on their own
  threads at the same time (a three-stage pipeline), and quantise/dequantise are split over 4 CPU threads.
- **`submit` is thread-safe** and returns immediately. Results complete on the engine's threads: switch to the main
  thread before touching views (`await()` inside a main-thread coroutine does that for you).
- **`NpuTileEngine` callbacks** run on engine threads: post to the main thread.
- **Release** with `close()` when the screen goes away (for example in `onDestroy`).
- **If the NPU service restarts** under the app (it can, when another app crashes it), the engine recreates its
  models and retries the strip.

## The backend chain

At model creation, per width, the engine tries these in order and keeps the first one that LiteRT confirms runs where
it was asked. LiteRT can accept an NPU request and quietly run on the CPU, so the engine checks LiteRT's own log.

1. **NPU, compiled ahead of time** for MT6989 (`*_int8_MediaTek_MT6989.tflite`): no compiling on the device.
2. **NPU, compiled on the device** (`*_int8.tflite`), for other MediaTek chips that LiteRT's NPU runtime supports. The
   first creation compiles, so it takes longer.
3. **GPU, FP16** (`hdfyer-2x-s-qatfin_*_fp16.tflite`). Not published in release v0.1.0, so without it this step is
   skipped.
4. **CPU, INT8** (the generic `*_int8.tflite` on LiteRT's CPU kernels): works everywhere, slowly.

`engine.backends` (or each result's `backend` and `modelLabel`) says what was chosen and why earlier steps were
skipped. The demo app shows it as NPU AOT, NPU JIT, GPU or CPU.

## Memory

The engine's own limits (`NpuEngineOptions`):
- `cacheBytes` (384 MB by default): finished images kept as bitmaps; the least recently used go first. An image
  bigger than the cache is returned but not kept. Set it to what your app can spare. The demo app uses 1 MB, because
  it holds its one result itself.
- `maxSourcePixels` (12 M): larger images are upscaled in vertical chunks, so working memory stays bounded.
- `maxChunkedPixels` (24 M): larger images are refused, and `unsupportedReason` says so. The 2x result of 24 M source
  pixels is already a 384 MB bitmap.

What an app around it should add:
- **A memory budget for decoding.** Every image you hand over exists three times for a moment: your decoded bitmap,
  the RGBA buffer, and the engine's RGB copy. Reserve those bytes from a fixed budget before decoding. When the budget
  is full, make an image wait (or skip HD for it) instead of decoding everything ahead at once. Catch
  `OutOfMemoryError` around your own decode and show the original.
- **A tile budget.** With `NpuTileEngine`, keep HD tiles under a byte limit and evict the tile furthest from the
  screen first, never one on screen; tell the engine with `evicted()`.
- **Route by size before decoding.** Read the image's width from its header.
  - Narrower than the view: upscale it.
  - At least as wide as the view: upscaling usually adds nothing you can see, because the screen already shows it at
    or below its own resolution. Skip it, or check it (next point).
  - At least twice the view width: skip.
- **A band test for "big but soft" images.** Some images are large but soft (already upscaled once, or blurry
  scans), and they do benefit. A cheap test:
  1. Decode a few thin horizontal bands of the image (region decoding).
  2. Shrink each band by the ratio between image width and view width, then enlarge it back.
  3. Compare with the original band (PSNR).

  If the round trip loses almost nothing (above about 40 dB), the image has no detail finer than the screen can show,
  so skip it. Otherwise shrink it to the width of its real detail and upscale that. Cache the answer per image.

## Minimal example

```kotlin
class Upscaled(context: Context, weights: File) {
    private val engine = NpuEngine(context, NpuEngineOptions(modelDir = weights))
    suspend fun start() = engine.warmUp()

    /** The 2x image as one bitmap (for small images; for large ones, draw result.image.strips instead). */
    suspend fun upscale(input: Bitmap): Bitmap? {
        engine.unsupportedReason(input.width, input.height)?.let { return null }
        val rgba = ByteBuffer.allocateDirect(input.byteCount).also { input.copyPixelsToBuffer(it); it.rewind() }
        val page = engine.upscale("img-${System.nanoTime()}", input.width, input.height, rgba).image
        return Bitmap.createBitmap(page.width, page.height, Bitmap.Config.ARGB_8888).also { out ->
            var y = 0f
            Canvas(out).apply { page.strips.forEach { drawBitmap(it, 0f, y, null); y += it.height } }
        }
    }

    fun close() = engine.close()
}
```

The input bitmap must be `ARGB_8888` in software memory (decode with `ImageDecoder` and `ALLOCATOR_SOFTWARE`), with
transparent areas already composited onto a background. `demo-app/` is the full example: weights download and
verification, the photo picker, the before/after slider, the stats card and saving the result.
