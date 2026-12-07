# :engine-npu, the NPU engine as a library

LiteRT 2.3's `CompiledModel` on the MediaTek NPU (APU 790 on the Dimensity 9300+), with GPU and CPU fallbacks. The
bench app (`../bench`) and the demo app (`../demo-app`) both use it, so the bench numbers describe what an app runs.

| File | What it does |
|---|---|
| `Variant.kt` | Every model configuration (asset name + accelerator), e.g. `RAW_QATFIN_INT8_AOT`, plus `QuantTable` (each INT8 model's scale and zero point, from `int8_manifest.json`). |
| `CompiledStripModel.kt` | One model shape on `CompiledModel`: quantises the strip in, runs it, dequantises and does the v2raw pixel shuffle (12 channels to 2x2x3) out. A failed creation throws `ModelCreateException` with LiteRT's own explanation. |
| `Delegation.kt` | Reads LiteRT's log to find out which backend really took the graph (`CompiledModel` doesn't say). |
| `BackendChain.kt` | The backend order per width bucket: NPU AOT, then NPU on-device compile, then GPU (FP16), then CPU (INT8). A choice counts only if LiteRT says the graph runs where asked. `BackendReport` records what ran and why earlier choices didn't. |
| `HdModel.kt` | The models an app can pick (`models.json`). |
| `NpuEngine.kt` | Whole pages: decoded RGBA in, finished 2x page (immutable Bitmap strips) out. The queue, priorities, pause/resume, cancel and the byte-capped cache are `:core`'s `PixelEngine`. |
| `NpuTileEngine.kt` | Tile by tile (engine 0.5): `:core`'s `TileEngine` on the NPU, with tiles as Bitmaps. For apps that show HD tile by tile while the user scrolls. |

**Models.** The `.tflite` files are not in the source tree; the JSON metadata the engine reads (`int8_manifest.json`,
`compile_report.json`, `models.json`) is, in `src/main/assets/`. Two ways to give the engine its models:
- **Bundled** (the bench app): `../weights/fetch_weights.sh`, then `../weights/install_assets.sh` copies them into
  `src/main/assets/` (gitignored, stored uncompressed).
- **From a folder** (the demo app): `NpuEngineOptions(modelDir = ...)` loads them from files, for an app that
  downloads the weights instead of bundling them.

A missing model is reported by `BackendChain` and that backend is skipped.

**An app using it must** extract native libraries (`packaging.jniLibs.useLegacyPackaging = true`, because LiteRT
loads MediaTek's dispatch library by path from `nativeLibraryDir`), keep `.tflite` uncompressed
(`androidResources.noCompress += "tflite"`), and have minSdk 31 or higher.
