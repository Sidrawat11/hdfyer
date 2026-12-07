# HDFyer

HDFyer is a half-megabyte 2x upscaler for low-resolution comic and webtoon pages and other images, running entirely on
a phone or tablet's NPU. It is a small SPAN-S network, distilled from a large upscaler and trained with quantisation in
the loop so that its 8-bit version loses nothing measurable, wrapped in an Android library that cuts images into
strips, keeps the NPU busy and stitches the result. This repository has the engine library, a one-screen demo app, the
benchmark app, the training, export and quantisation scripts, the measured results and the model card.

![Demo: a sprite sheet published at low resolution, zoomed in; the slider sweeps from the input to HDFyer's 2x output](demo/hdfyer_demo.gif)

*"Mascot Run" sprite sheets by bevouliin.com (CC0 1.0, via OpenGameArt). Image published at low resolution, upscaled
2x on the tablet's NPU in the demo app.*

## Licensing

- **Code**: Apache-2.0 (`LICENSE`).
- **Model weights**: CC BY-NC-SA 4.0, **non-commercial** (`weights/LICENSE.md`). They are assets of the GitHub
  Release, not part of the git history.
- **Demo images**: each under its own licence, listed in `demo/ATTRIBUTION.md`.

## How it works

```mermaid
flowchart LR
    A["Image<br/>(decoded RGBA)"] --> B["Plan<br/>384-row strips at width 720 / 800 / 876,<br/>32-px overlaps, reflect padding"]
    B --> C["Prepare (CPU)<br/>RGB to INT8"]
    C --> D["NPU<br/>SPAN-S, INT8,<br/>compiled for MT6989"]
    D --> E["Unpack (CPU)<br/>INT8 to float,<br/>2x pixel shuffle"]
    E --> F["Stitch<br/>linear blend of overlaps"]
    F --> G["2x image<br/>(bitmap strips)"]
    D -. "if the NPU is unavailable" .-> H["NPU compiled on the device,<br/>then GPU FP16, then CPU INT8"]
```

The three middle stages run as a pipeline: while the NPU runs one strip, the next is being prepared and the last
unpacked. The backend chain picks, per width, the first of NPU (compiled ahead of time), NPU (compiled on the device),
GPU and CPU that LiteRT confirms is really running where it was asked.

## Results

Measured on a Samsung Galaxy Tab S10+ (MediaTek MT6989, Dimensity 9300+), LiteRT 2.3.0. Every number is in
[`results/`](results/) with its source.

| | |
|---|---|
| **Model** | SPAN-S, 410,700 parameters (folded); 559 KB as an INT8 file compiled for MT6989. Initialised from IllustrationJaNai V3 (SPAN-S), distilled toward 4x-UltraSharp. |
| **Speed** | 79 ms per 384 × 800 strip on the NPU (median of 300 runs): 2.5× faster than the GPU in FP16, about 12× faster than the CPU in INT8. All 74 operations run on the NPU, in one partition. |
| **Heat** | No throttling over 30 minutes on the NPU. The GPU throttles within 2 minutes. |
| **Energy** | 0.66 J per page on the NPU (benchmark: 150 test pages, 3.6 strips per page on average). About 6–8× less than the GPU, which measured 3.9–5.5 J per page (the two measurement methods disagree, hence the range), and about 15× less than the CPU (about 10 J). |
| **Quality** | The QAT INT8 model shows no measurable quality loss against FP32 on the evaluation protocol. |
| **Tall pages** | An 800 × 16,000-px page completes in about 2 s on the NPU (engine level, generated page). |
| **Battery, in a reading app** | At a fast scripted reading pace, HDFyer adds about 1 W: about 22 % of the tablet's total drain reading forward, 35 % with back-and-forth scrolling (which recomputes pages). The screen and the rest of the system are about 59 %. The NPU itself is about 0.57 W; the CPU-side work around it is the largest share. Drain at a real reading pace was **not measured**. |

**The trade-off, honestly.** The shipped model's sharper finish was chosen by eye. On closeness metrics, LPIPS
included, the earlier unsharpened model scores higher. On soft painted art HDFyer is roughly level with bicubic; on
grainy, textured art bicubic scores better. Details: [MODEL_CARD.md](MODEL_CARD.md).

## Demo figures

Demo inputs are images published at low resolution. Most have no high-resolution original, so they are compared with
bicubic visually and with no-reference metrics; the quantitative results come from the benchmark above.

![Zen of Python comic crop: input, bicubic, HDFyer](demo/figures/comic_zen_of_python.webp)
"The Zen of Python illustrated" by Karlisson M. Bezerra (Hacktoon), CC BY 4.0, via Wikimedia Commons. Image published
at low resolution, upscaled 2x.

![Mascot Run sprite sheet crop: input, bicubic, HDFyer](demo/figures/illustration_mascot_run.webp)
"Mascot Run" sprite sheets by bevouliin.com, CC0 1.0, via OpenGameArt. Image published at low resolution, upscaled 2x.

![Bristol sign crop: input, bicubic, HDFyer](demo/figures/photo_bristol_sign.webp)
"Attractions listed on a sign near the NW end of Bath Road, Bristol" by Jaggery, CC BY-SA 2.0, via Wikimedia Commons.
Image published at low resolution, upscaled 2x. This comparison is licensed CC BY-SA 2.0.

![Typewriter keys crop: input, bicubic, HDFyer — bicubic looks better here](demo/figures/photo_typewriter_bicubic_wins.webp)
"Typewriter" by April Killingsworth, CC BY 2.0, via Wikimedia Commons. Image published at low resolution, upscaled 2x.
**Here bicubic wins**: the sharpening draws halos around bright edges on a dark background.

More figures, the scores for all 29 images, the JPEG-artefact notes and how the video was made:
[demo/README.md](demo/README.md).

## Build and run

Requirements: JDK 17+, the Android SDK (platform 36), and for the device an arm64 Android 12+ phone or tablet. The
NPU path needs a MediaTek MT6989; elsewhere the engine falls back as described above.

**The engine** (`engine/`):

```bash
cd engine
./gradlew :core:test                      # the engine's JVM unit tests
./gradlew :engine-npu:assembleRelease     # the Android library (AAR)
./gradlew publish                         # optional: com.hdfyer:engine-core / engine-npu to build/hdfyer-maven
```

**The demo app** (`demo-app/`): pick an image, upscale it, compare with a before/after slider, save the result.

```bash
cd demo-app
./gradlew :app:assembleRelease            # signed if keystore.properties (gitignored) or $HDFYER_KEYSTORE_PROPERTIES is set
adb install -r app/build/outputs/apk/release/app-release.apk
```

- **Weights**: on first launch the app offers to download them from this repository's GitHub Release (its only
  network use), or to load the `.tflite` files from the device. Every file is checked against its SHA-256 before use.
  Files placed in `/sdcard/Android/data/com.hdfyer.demo/files/weights/` (e.g. with `adb push`) are picked up on launch.
- **The comparison**: the left side of the slider is the input with the platform's default (bilinear) scaling; the
  right side is HDFyer's 2x output.
- **The stats card**: total time, per-strip median with the strip count n, and the backend (NPU AOT, NPU JIT, GPU or
  CPU), all from the run that just happened.
- **Demo mode**, for screen recordings:
  `adb shell am start -n com.hdfyer.demo/.MainActivity --es demo_image <path> --ei x <px> --ei y <px>`. The image is
  read from `<path>` if the app can read it, else from the file of that name in
  `/sdcard/Android/data/com.hdfyer.demo/files/demo/`.

**The benchmark app** (`bench/`):

```bash
weights/fetch_weights.sh                  # the INT8 models from the GitHub Release, checksums verified
weights/install_assets.sh                 # copies them into the engine's assets
cd bench && ./gradlew :npubench:assembleDebug
adb install -r npubench/build/outputs/apk/debug/npubench-debug.apk
./run_latency.sh                          # per-strip latency at 384 x 720 / 800 / 876, random input
```

**Training and export** (`training/`): distillation, QAT and the export to LiteRT and ONNX; see
[training/README.md](training/README.md).

## Read more

- [docs/integration.md](docs/integration.md): plug HDFyer into your app (API, input contract, threading, backends,
  memory).
- [MODEL_CARD.md](MODEL_CARD.md): the model, how it was trained, metrics and limitations.
- [results/](results/): every measured number, with its source.
- [demo/](demo/): figures, scores, attribution and the licence re-check.
- [DECISIONS.md](DECISIONS.md): how this repository was put together.

## Credits

- **IllustrationJaNai V3** (2x SPAN-S) by the-database
  ([release](https://github.com/the-database/MangaJaNai/releases/tag/3.0.0)), CC BY-NC 4.0: the starting weights.
- **4x-UltraSharp** by Kim2091 ([page](https://huggingface.co/Kim2091/UltraSharp)), CC BY-NC-SA 4.0: the teacher.
- **SPAN**: Wan et al., CVPR Workshops 2024; implementation from spandrel (MIT).
- Demo images: see [demo/ATTRIBUTION.md](demo/ATTRIBUTION.md).
