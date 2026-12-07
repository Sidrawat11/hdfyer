# Decisions

How this repository was put together, what is in it, what was taken out, and where every public number comes from.
Written for Parth Rawat, who reviews it, publishes the release and makes the repository public.

## December 2026: the public-face update

The repository was first assembled in November 2026 from the private working repositories. In December it was turned
into the repository a public post links to: the NPU engine, a minimal demo app, the bench, the training and export
scripts, results and docs, and no reader.

### What is in it

| Folder | What | Notes |
|---|---|---|
| `engine/` | The Android library: `:core` (JVM: planner, stitcher, INT8 codec, finish, `PixelEngine`, `TileEngine`) and `:engine-npu` (LiteRT 2.3 `CompiledModel`, the backend chain, `NpuEngine`, `NpuTileEngine`) | One addition: `NpuEngineOptions.modelDir`, so an app can load the models from a folder (downloaded weights) instead of its assets. Comments that described a particular reader app were made generic. The JSON metadata the engine reads (`int8_manifest.json`, `compile_report.json`, `models.json`) is now committed in its assets folder; the `.tflite` files are not. |
| `demo-app/` | New: one screen, Kotlin, depends only on the engine | See "The demo app" below. |
| `bench/` | The NPU bench app, unchanged apart from its README | |
| `training/` | Distillation, QAT, export | New: `export/export_onnx.py` (FP32 ONNX through the same `torch.onnx` exporter the existing ONNX route uses). |
| `weights/` | `LICENSE.md`, `MANIFEST.json` (SHA-256 of every model file), `fetch_weights.sh`, `install_assets.sh`, `compile_report.json` | **No model files.** They are assets of the release. |
| `results/` | Rebuilt: 10 small CSV tables, each row naming its source | The old tables (milestone reports, many about a reader) and charts were removed. |
| `demo/` | Figures, the README GIF, scores, attribution, the licence re-check, and the scripts that made them | Raw recordings and rendered videos stay local (`demo/video/`, gitignored); the videos go to the release. |
| `docs/integration.md` | Rewritten: "Plug HDFyer into your app" | |
| `MODEL_CARD.md` | New | |

### What was taken out, and why

- **Everything about a reader**: the `reader-module/` folder (the module written for a third-party reader app), its `NOTICE`, the
  reader-side integration guide, `docs/writeup.md` and `docs/journey.md` (both told the story through reader
  milestones), and every results table measured in a reader. Reader statistics stay private; the only reader-derived
  figures left are the approved battery figures (`results/battery_reading.csv`), described without naming the app.
- **The model files from the tree**: weights are released, not committed (`git rm --cached`; they are still in the
  three older commits, see "History" below).
- **Old headline claims** about first-HD latency and battery share are gone from every file: the battery one was an
  estimate that a later measurement contradicted, and the latency one only holds under a narrow definition.

### The demo app

- **One screen**: pick an image (the system photo picker), upscale it 2x with the engine, compare with a before/after
  slider with pinch-zoom, and save the result to `Pictures/HDFyer/`.
- **The stats card**:
  - Total time, from handing the decoded image to the engine until the 2x image is back.
  - Per-strip median with the strip count n. In the engine's pipelined mode this is the page's NPU span divided by its
    strips, so the card says "pipelined".
  - Backend: NPU AOT / NPU JIT / GPU / CPU, from what LiteRT reported for the image's width.
- **"Before"** is the input drawn 2x with the platform's default bitmap filtering (bilinear), as the brief asked; the
  README says so.
- **Weights**: none bundled.
  - Downloaded on request from `https://github.com/Sidrawat11/hdfyer/releases/download/v0.1.0/<file>`, or loaded from
    files (system file picker, or `adb push` into the app's external files folder).
  - Every file is checked against the SHA-256 in `Weights.kt` (copied from `weights/MANIFEST.json`) before it gets its
    real name.
- **No network** other than that download: the only permission is `INTERNET`, and the only network code is
  `Weights.download` (checked by grep: no other `URL`, `HttpURLConnection`, socket or analytics library). No images
  are bundled.
- **Demo mode**: `--es demo_image <path> --ei x --ei y`, as specified.
  - The "3x zoom" is 3x the fit-to-width zoom. Fit-to-screen would barely zoom into a tall comic.
  - The app cannot read `/sdcard/Pictures/` without a media permission, and I did not add one. Demo mode therefore
    falls back to a file of the same name in the app's own `files/demo/` folder. The demo images were copied to both
    places.
- **Release signing**: a new key, made for this app and kept outside every repository
  (`%LOCALAPPDATA%\hdfyer-keys\demo-release.jks`, passwords in `keystore.properties` next to it). Without that file the
  release build is unsigned. Parth Rawat should back the key up: updates to an installed APK need the same key.
- **Release APK**: built at `demo-app/app/build/outputs/apk/release/app-release.apk`; no `.tflite` inside (checked).

### Demo images

- **Source**: 30 images from a research bot (`lowres/` on the desktop data drive, outside every repository), treated
  as untrusted data. All 30 are real PNG/JPEG (magic bytes and a full decode), 500–900 px wide, and match their
  sidecar SHA-256.
- **Licences**: re-checked on each evidence page (`demo/licence_check.md`): 29 kept, 1 dropped (filed under "Fan art"
  on Commons).
- **Not used as showcase images**, as the brief asked: the Gunston Street comic, the three Mimi & Eunice strips, and
  any second Wikipe-tan image (none of the Wikipe-tan images was chosen). The neon sign photo is tagged "With
  trademark" on Commons, so it is used for scores only.
- **Showcase**:
  - Comic: "The Zen of Python illustrated" (CC BY 4.0). The brief preferred it, and it holds up: crisper lettering.
  - Illustration: "Mascot Run" (CC0). Clean sprites and lettering, and a CC0 image is the simplest licence for the
    GIF.
  - Photo with readable text: the Bristol attractions sign (CC BY-SA 2.0). This was the clearest win among the
    photos. The CC BY and public-domain photos with text were worse with HDFyer (the damaged sign smears) or mixed (the
    NASA city lights turn painterly). Because of this choice, the video is CC BY-SA 4.0.
  - Two more figures: "Dead Ends" (CC BY-SA 3.0), and the typewriter photo (CC BY 2.0), which is the case where
    bicubic wins.
- **Scoring**:
  - HDFyer outputs come from the shipped INT8 QAT `.tflite` through LiteRT's CPU interpreter on the laptop, with the
    engine's strip contract ported to Python (`demo/tools/upscale_inputs.py`).
  - Scores: pyiqa 0.1.17, MUSIQ and NIQE, labelled as no-reference estimates.
  - The Montreal full-reference score was computed as asked, but its low-resolution copy differs from the published
    original in content (added labels, framing, tone). The table says so rather than treating it as a quality result.

### The video

- **Recording**: on the tablet over USB adb with `screenrecord` (20 Mbit/s, native 1752 × 2800: the encoder took the
  full size), airplane mode and Do Not Disturb on, notifications cleared (Parth Rawat's brief), restored afterwards. Wi-Fi and
  Bluetooth came back on with airplane mode off, as they were.
- **Backend**: every shot ran on NPU AOT (the app log and the card agree), so no re-recording was needed for that.
  Shots 2–4 were re-recorded twice for other reasons: first with a stronger zoom (fit-to-width), then with a larger
  stats card that stays inside a 4:5 crop.
- **Shot 1** (quick settings): Parth Rawat's account picture in the panel header is blurred.
- **Edit**: 29.2 s, 1080 × 1350 and 1920 × 1080, H.264 yuv420p with faststart. Captions and the final card are as
  the brief worded them. The captions say "NPU · 340 ms", "NPU · 188 ms" and "NPU · 187 ms": each is the "Total" line
  of the stats card shown in the same clip (the app's log has the same numbers).
- **Side labels**: the app's own "Input (bilinear)" / "HDFyer 2x" labels sit at the top of the screen, outside the
  4:5 crop. So the edit burns in "Before" (bottom left) and "After · HDFyer" (bottom right), in both exports and the
  README GIF.
  - Which side is which was checked in the app: `CompareView` draws the input left of the slider and HDFyer right of
    it. The slider sweeps from the right edge to the left.
  - Each label shows only while its own side fills that corner. The times come from the app's animation (2 s,
    accelerate-decelerate) and a start time measured in each clip. A mid-sweep frame checks it: the slider is at half
    width 1.0 s after the sweep starts.
  - The labels sit below the stats card and away from the zoom point, at the centre of the frame.

### Number-to-source map

Every number in `README.md`, `MODEL_CARD.md`, `demo/README.md` and the video captions. The two sources are kept
outside the repository: `factsheet.md` (and its `bench.jsonl`) and `battery/summary.md`. `results/*.csv` transcribe
them row by row.

| Number | Where | Source |
|---|---|---|
| 410,700 parameters (folded); 2,221,140 as trained | README, model card | factsheet Q6; `results/model.csv`; the ONNX export counts 410,700 |
| 559 KB compiled for MT6989; 484 KB generic | README, model card | factsheet Q6; `weights/MANIFEST.json` |
| 74 operations, one partition | README, model card | factsheet Q15; `weights/compile_report.json` |
| 79 ms per 384 × 800 strip, p50 of 300 runs | README, model card | factsheet Q12 (79.2 ms) |
| 2.5× faster than GPU FP16 (199 ms); about 12× faster than CPU INT8 (942 ms) | README, model card | factsheet Q12: 198.6 / 79.2 = 2.5; 941.7 / 79.2 = 11.9 |
| No throttling over 30 min; GPU throttles within 2 min | README, model card | factsheet Q17 |
| 0.66 J per page; 150 test pages; 3.6 strips per page | README, model card, video | factsheet Q28, Q12 |
| GPU 3.9–5.5 J per page; 6–8× | README, model card | factsheet Q28: 5.53 J by current × voltage; 3.9 J by the charge counter (1,740 J − 2.91 W × 199 s idle = 1,161 J over 300 pages). 3.9 / 0.66 = 5.9; 5.53 / 0.66 = 8.4 |
| CPU about 10 J; about 15× | README, model card | factsheet Q28: 10.28 J; 10.28 / 0.66 = 15.6 |
| No measurable quality loss, QAT INT8 against FP32 (28.69 against 28.37 dB; 0.9264 against 0.9262; LPIPS 0.1108 against 0.1182) | README, model card | factsheet Q9 |
| Bicubic 29.90 dB, SSIM 0.9463, LPIPS 0.1090; set D 0.319 against 0.224; r2 30.61 dB, LPIPS 0.0978 | model card | factsheet Q9, Q10 |
| 800 × 16,000-px page in about 2 s | README, model card | factsheet Q13 (2.02 s p50, engine level) |
| about 1 W, 22 %, 35 %, 59 %, 0.57 W | README, model card | battery summary (E − B = 1.05 W, 22 %; item 3, 35 %; item 1, 59 %; item 3a, 0.57 W; CPU-side items 3b + 3d) |
| 548 pages, three series; 150 pages, five series; 20 pages, 11 of them test pages; 139 | model card | factsheet Q3, Q7 |
| Training settings (2e-4, 500 steps, batch 32, 96 px, 60,000 steps, L1 + 0.5 edge-L1, + 0.2 L1 in QAT) | model card | factsheet Q7; `training/train/distill.py`, `qat.py` |
| Demo scores, sizes, licence counts (29 kept, 1 dropped) | `demo/README.md` | `demo/scores.csv`, `demo/licence_check.md` |
| Montreal 15.6 dB check; block-grid measure | `demo/README.md` | computed here (laptop), described in place |
| 340 / 188 / 187 ms | video captions | each clip's own stats card |

Model-card training facts and the loss were checked against the code: `distill.py` is L1 + 0.5 × edge-L1 (brightness
gradients), AdamW (betas 0.9, 0.99, no weight decay). `qat.py` adds 0.2 × L1 against the reference. The brief's
"L1 + 0.5 edge-L1, AdamW" matches distillation; the QAT term is an addition, and the model card says so.

### Judgement calls

1. **History.** The three November commits contain the reader module, the reader-derived results tables and charts,
   the six model files and the old claims. This update removes them from the tree only. Parth Rawat decides whether to rewrite
   history before going public (recommended; see the report).
2. **Upstream licences.** Each credit states the licence on the model's own page (see "Upstream licences" below):
   IllustrationJaNai V3 is CC BY-NC 4.0 and 4x-UltraSharp is CC BY-NC-SA 4.0. The weights stay CC BY-NC-SA 4.0,
   which satisfies both.
3. **The GPU FP16 file is not released.** The brief's release list has the compiled INT8, generic INT8 and FP32 ONNX
   files, so the backend chain's GPU step is skipped when the weights come from the release. `docs/integration.md`
   says so.
4. **FP32 ONNX.** An ONNX export path already existed: `export_tflite.py`'s onnx2tf route calls `torch.onnx.export`.
   `export_onnx.py` reuses it with dynamic height and width. Checked with onnxruntime 1.32 against PyTorch: largest
   difference 8.6e-6 on a 384 × 800 strip.
5. **Commit identity**: `Parth Rawat <63117288+Sidrawat11@users.noreply.github.com>`, set in this repository's local config.

## Upstream licences (checked 6 December 2026)

| Model | Where | What it states |
|---|---|---|
| IllustrationJaNai V3 (2x SPAN-S) | the author's repository, https://github.com/the-database/MangaJaNai/blob/main/LICENSE | "Attribution-NonCommercial 4.0 International" (CC BY-NC 4.0). The file read CC BY-NC-SA 4.0 when it was created (July 2023) and was changed to CC BY-NC 4.0 on 12 June 2024. The V3 release (https://github.com/the-database/MangaJaNai/releases/tag/3.0.0, November 2025) came after the change and its notes state no other licence. |
| IllustrationJaNai V3 | OpenModelDB | No V3 entry; its IllustrationJaNai entries are V1 models (CC-BY-NC-SA-4.0, from before the change). |
| 4x-UltraSharp | the author's model page, https://huggingface.co/Kim2091/UltraSharp | "License: CC BY-NC-SA 4.0" (metadata `cc-by-nc-sa-4.0`) |
| 4x-UltraSharp | OpenModelDB, https://openmodeldb.info/models/4x-UltraSharp | CC-BY-NC-SA-4.0 |

Neither states ND or an unclear licence. Parth Rawat had confirmed CC BY-NC-SA 4.0 for IllustrationJaNai V3; the author's own
page is what the files now follow. Updated: `weights/LICENSE.md`, `MODEL_CARD.md`, `README.md`, `NOTICE`,
`weights/MANIFEST.json`, and the release notes.

## Checks

The results of the checks run before committing and pushing are in the commit message of the update and in the report
to Parth Rawat: the scrub check (`scripts/check_clean.sh --history --require-blocklist`), gitleaks 8.30.1 over the whole
history, the engine's JVM tests, and the release APK build.

## History of this file

The November 2026 version of this file (the first assembly, its scrub results and number map for the old README)
is in git history at commit `fe2930f`.

## Getting ready to go public (Phase A, 6 December 2026; all reversible)

- **Backups**: `git clone --mirror` of both GitHub repositories and both local working copies, in
  `~/hdfyer-archive/2026-12-06/` (outside every repository). `git fsck --full` passed on all four.
- **Signing key**: the demo release key exists at `%LOCALAPPDATA%\hdfyer-keys\demo-release.jks` (alias `hdfyer-demo`,
  PKCS12). SHA-256 certificate fingerprint:
  `EC:C0:31:86:09:C9:F1:B1:F8:DD:CF:56:3D:FC:23:A6:32:89:BA:75:0A:21:3E:F9:3A:35:A5:B3:CF:6A:3D:E6`. Not moved or
  copied.
- **Upstream licences**: re-checked on each model's own page. See "Upstream licences" above; IllustrationJaNai V3 is
  now credited as CC BY-NC 4.0.
- **Video labels**: "Before" / "After · HDFyer" burned into both exports and the README GIF (see "The video"). The
  draft release's videos and `SHA256SUMS.txt` were replaced, and every asset was re-downloaded and checked against it.
- **Squash, prepared locally**: one commit, "Initial public release", whose tree is exactly this repository's `main`
  at the time. The scrub check over its history found 0 hits, and gitleaks found no leaks. No tag exists. The draft
  release v0.1.0 targets the branch `main`, not a commit: a draft creates its tag only when it is published.
- **Phase B** (deleting and recreating repositories) waits for Parth Rawat.

## Phase B (6 December 2026, after Parth Rawat's "go B")

- The old private repository was renamed `Sidrawat11/hdfyer-archive`; it stays private and still holds the old
  history and the old draft release. A new private `Sidrawat11/hdfyer` was created and this single commit pushed as
  `main`.
- Draft release v0.1.0 was recreated on the new repository: all 11 assets were downloaded from the old draft, checked
  against `SHA256SUMS.txt`, uploaded, downloaded again from the new draft and checked again (10 of 10 OK). The notes
  are the same. It is still a draft and targets `main`.
- The six model files the demo app downloads (`demo-app/.../Weights.kt`, base
  `https://github.com/Sidrawat11/hdfyer/releases/download/v0.1.0/`) are all assets of that release, and their SHA-256
  match the app's. A draft's download URLs only work once it is published.
- The old local working copy was moved to `~/hdfyer-archive/2026-12-06/hdfyer-working-copy`; the new repository was
  cloned in its place, with the commit identity, the scrub-check hooks and the gitignored local files (raw clips,
  model files) restored.
- The commit was amended to add this section, so the repository still has one commit.

## Phase C and the author's name (6 December 2026)

- **Release published**: v0.1.0 was published as the latest release on the public repository. Logged out (plain
  `curl`, no token):
  - The latest-release API returned v0.1.0 with 11 assets.
  - All 11 download URLs returned 200, and all 10 files matched `SHA256SUMS.txt`.
- **Weights download test on the tablet**: passed.
  - The installed demo app is a release build, so `run-as` cannot reach its private files. Instead, only the demo app
    was uninstalled, and the APK downloaded from the public release was installed.
  - On first launch it reported 6 of 6 model files missing; its local import folder was empty.
  - "Download from GitHub" fetched them: Android counted 3,301,006 bytes received by the app (the six files are
    3,129,600 bytes).
  - All six passed the SHA-256 check (the engine only starts when they do). Every width ran on NPU AOT.
  - A test upscale on the downloaded weights: 700×2400 → 1400×4800, total 357 ms, NPU AOT.
- **Name**: the author is Parth Rawat. "Sid" was replaced with "Parth Rawat" in every file and in the commit identity
  (`Parth Rawat <63117288+Sidrawat11@users.noreply.github.com>`).
  - The single commit was recreated with that identity, and `main` and the tag `v0.1.0` were force-pushed to it.
  - The release's assets did not change.
  - The name was removed from the scrub check's private personal-term list.
