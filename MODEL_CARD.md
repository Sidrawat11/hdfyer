# Model card: HDFyer 2x (`hdfyer-2x-s-qatfin-qr`)

A small 2x super-resolution model for comic and webtoon pages and other low-resolution images, built to run on a phone
or tablet NPU. Every number here is in `results/`, with its source.

## At a glance

| | |
|---|---|
| Task | 2x upscaling of RGB images |
| Architecture | SPAN-S (Swift Parameter-free Attention Network, small: 48 channels), 2x |
| Parameters | 410,700 once its re-parameterised layers are folded (2,221,140 as trained) |
| Shipped format | INT8 (weights per channel, activations per tensor), quantisation-aware trained, LiteRT `.tflite`; 559 KB compiled for MediaTek MT6989, 484 KB generic |
| Input | 384-row strips at widths 720 / 800 / 876, RGB in [0, 1] (see `docs/integration.md`, "The input contract") |
| NPU coverage | All 74 operations on the NPU, in one partition |
| Licence | CC BY-NC-SA 4.0, non-commercial (`weights/LICENSE.md`) |

## How it was made

1. **Starting point**: the public IllustrationJaNai V3 2x SPAN-S weights (`2x_IllustrationJaNai_V3detail_SPAN_S_40k`,
   by the-database).
2. **Distillation** (`training/train/distill.py`): trained to reproduce 4x-UltraSharp (by Kim2091), whose output was
   halved to 2x with Lanczos.
   - Loss: L1 + 0.5 × edge-L1, where edge-L1 is the L1 difference of brightness gradients, so that softened lines
     cost more than plain L1 makes them.
   - Optimiser: AdamW, learning rate 2e-4, 500-step warm-up, then cosine decay; batch 32 of random 96-px crops;
     60,000 steps; bf16.
   - Data: 548 comic and webtoon pages (no page images are published).
3. **Quantisation-aware training** (`training/train/qat.py`): two QAT fine-tunes for INT8, the second toward the
   teacher's output with a sharpening finish applied (edge-masked unsharp mask and near-black cleanup), so that the
   model produces the finished look itself. The QAT loss is the distillation loss plus 0.2 × L1 against a reference
   (the earlier model's output with the same finish), which keeps it close to the distilled model. It copies the
   INT8 recipe the exporter uses (`ai_edge_quantizer` `static_wi8_ai8`).
4. **Export** (`training/export/`): folded, the final pixel shuffle moved out of the network (MediaTek's compiler
   would leave it on the CPU), exported to LiteRT, quantised with the activation ranges the QAT learned, and compiled
   ahead of time for MT6989. An FP32 ONNX export (dynamic size, pixel shuffle inside) is in the release for other
   runtimes.

## Evaluation

All numbers are on a Samsung Galaxy Tab S10+ (MediaTek MT6989, Dimensity 9300+) unless noted.

**Speed** (`results/strip_latency.csv`, `results/sustained.csv`):
- 79 ms per 384 × 800 strip on the NPU (median of 300 runs): 2.5× faster than the GPU in FP16 (199 ms) and about 12×
  faster than the CPU in INT8 (942 ms).
- 30 minutes of back-to-back strips on the NPU showed no throttling. The GPU throttled within 2 minutes.
- An 800 × 16,000-px generated page completes in about 2 s on the NPU, engine level (`results/tall_page.csv`).

**Energy** (`results/energy_per_page.csv`): 0.66 J per page above idle on the NPU, over the 150 test pages
(3.6 strips per page on average). The GPU in FP16 used 3.9–5.5 J per page (the two measurement methods disagree, so
both ends are given): about 6–8× more. The CPU used about 10 J: about 15× more.

**Quality** (`results/quality.csv`, `results/quality_per_set.csv`). Protocol: 150 test pages from five series never
used in training; each page shrunk 2x by area averaging, then upscaled back and compared with the original. PSNR on
RGB, SSIM on grey, LPIPS (AlexNet).
- **QAT INT8 against FP32**: no measurable loss (PSNR 28.69 dB INT8 against 28.37 dB FP32; SSIM 0.9264 against
  0.9262; LPIPS 0.1108 against 0.1182).
- **Against bicubic** (29.90 dB, SSIM 0.9463, LPIPS 0.1090): bicubic scores higher on PSNR and SSIM, as it usually
  does on a shrink-and-enlarge test. On LPIPS the model is about level with bicubic overall: better on clean line art
  and gradients, roughly level on soft painted art, and clearly worse on grainy, textured art (set D, LPIPS 0.319
  against bicubic's 0.224).
- **The trade-off, honestly**: the shipped model's sharper finish was chosen by eye. On closeness metrics, LPIPS
  included, the earlier unsharpened model scores higher (PSNR 30.61 dB, LPIPS 0.0978 in FP32). The test rewards
  closeness to the original page; the finish deliberately sharpens beyond it.
- **Demo images** (`demo/scores.csv`): openly licensed images published at low resolution, without a high-resolution
  original for most, scored with no-reference estimates only. See `demo/README.md`.

**In a reading app** (`results/battery_reading.csv`), at a fast scripted reading pace: HDFyer adds about 1 W, about
22 % of the tablet's total drain reading forward (35 % with back-and-forth scrolling, which recomputes pages). The
screen and the rest of the system are about 59 % of the drain. The NPU itself is about 0.57 W; the CPU-side work
around it is the largest share of HDFyer's cost. Drain at a real reading pace was not measured.

## Intended use

- Non-commercial use only (CC BY-NC-SA 4.0: the upstream models are CC BY-NC 4.0 and CC BY-NC-SA 4.0).
- Upscaling low-resolution comic, webtoon and illustration pages, and other images, for viewing on a device: comic
  and webtoon readers, image viewers, galleries.
- Not for: anything where invented detail could mislead (forensics, medical or document evidence, identifying
  people). Like every super-resolution model, it makes plausible detail, not recovered detail.

## Limitations

- **Grain and texture are smoothed.** It was trained to minimise average pixel error, which rewards a safe average
  over fine random grain; grainy, textured art loses texture and scores worse than bicubic.
- **Sharpening artefacts.** The baked-in finish can overshoot on photos: halos around bright edges on dark
  backgrounds, exaggerated texture on rough surfaces, and amplified banding in smooth gradients of compressed JPEGs
  (see `demo/README.md`).
- **Trained on comics and webtoons.** Photos were not in the training data.
- **Fixed shapes.** The `.tflite` files take 384-row strips at three widths only; the engine does the cutting and
  stitching. The ONNX export takes any size.
- **NPU portability.** The ahead-of-time files are for MediaTek MT6989. Other MediaTek chips may compile the generic
  file on the device; other chips fall back to the CPU (or the GPU, with an FP16 file not in this release).

## Training data

548 comic and webtoon pages from three series, for training only; evaluation used 150 pages from five other series,
which share no series or chapter with the training set. The pages are not published, and neither are their titles or
sources. The teacher model's outputs were made from these pages; no test page was used for training or calibration.
(One design step, choosing the sharpening finish, looked at 20 pages, 11 of which are test pages; every quality number
was also computed without those 11 pages, with the same conclusions: `results/quality.csv`, "139" columns.)

## Credits

- **IllustrationJaNai V3** (2x SPAN-S) by the-database: https://github.com/the-database/MangaJaNai/releases/tag/3.0.0,
  CC BY-NC 4.0 (the licence of the author's repository).
- **4x-UltraSharp** by Kim2091: https://huggingface.co/Kim2091/UltraSharp, CC BY-NC-SA 4.0 (as its model page states).
- **SPAN**: Wan et al., "Swift Parameter-free Attention Network for Efficient Super-Resolution", CVPR Workshops 2024;
  implementation from spandrel (MIT).
