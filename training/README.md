# Training, export and the desktop pipeline

Everything that produced the model (its files are GitHub Release assets; see `../weights/`). No data, weights or paths to anyone's files ship here: every
input is a command-line argument or an environment variable.

| Path | What |
|---|---|
| `hdfyer/` | The desktop pipeline (CBZ chapters in, 2x CBZ out): `digest/` strips, stitching, the model loader, TensorRT FP16 engines and the per-GPU batch profile; `render/` the finish (edge-masked unsharp mask + near-black cleanup) and packaging; `ingest/` reading ahead. `main.py` is its command line. |
| `train/distill.py` | Exp 16: distil 4x-UltraSharp into a 2x SPAN S (teacher, bank, train, eval stages). |
| `train/finish_targets.py` | Exp 23 prep: the teacher pages after the finish, the targets of a finish-baked model. |
| `train/qat.py` | Exp 22 and Exp 23: quantisation-aware INT8 fine-tuning that mirrors `ai_edge_quantizer`'s `static_wi8_ai8`. |
| `cloud/qat_job.py` | `qat.py`'s train + score stages on a rented GPU (`../tools/vastrun`). |
| `export/` | LiteRT export (`export_tflite.py`, the `v2raw` graph for the NPU), INT8 quantisation (`quantize_int8.py`, with `--ranges-from` a QAT checkpoint), the QAT-range mapping (`qat_ranges.py`), MediaTek AOT compile (`compile_npu.py`), numerics and op checks (`check_tflite.py`), FP32 ONNX (`export_onnx.py`). |
| `tests/` | The desktop pipeline's tests and a training smoke test. None need a GPU, weights or data. |

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128   # or the CPU wheel
pip install -r requirements.txt
pip install -r requirements-export.txt        # only for export/
python -m tests.run_all                       # about 20 s on a laptop CPU
```

## Environment

| Variable | Meaning | Default |
|---|---|---|
| `HDFYER_DATA` | the data folder (layout below) | `training/data` |
| `HDFYER_WEIGHTS` | the distilled FP model (`r2`), for QAT, export and the desktop pipeline | `training/models/hdfyer-2x-s-r2.pth` |
| `HDFYER_MODELS_OUT` | where `export/` writes `.tflite` files and manifests | `training/outputs/models` |
| `HDFYER_TEST_CBZ` | optional: a chapter for the real-page round-trip test | none (skipped) |

## Data layout

```
$HDFYER_DATA/
  distill/train/   low-resolution comic and webtoon pages for training (PNG/JPEG/WebP); 548 for the shipped model
  distill/test/    held-out pages from other chapters; 30 for the shipped model
  pages/train/     calibration pages for a post-training INT8 export (not needed with --ranges-from)
  pages/test/      pages whose crops check each export's numerics
```

The teacher (`4x-UltraSharp.pth`) and the starting weights (`2x_IllustrationJaNai_V3detail_SPAN_S_40k`) are published
models; download them yourself and pass their paths. Both are licensed non-commercially (see `../weights/LICENSE.md`).

## The recipe behind `weights/`

```bash
# Exp 16: distillation (run 2: 548 pages, 60k steps, L1 + 0.5 x edge loss)
python train/distill.py all --data $HDFYER_DATA/distill --out runs/exp16 --steps 60000 --edge-weight 0.5 \
    --teacher models/4x-UltraSharp.pth --init models/2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16.safetensors
# Exp 22: QAT INT8 from the distilled model
python train/qat.py bank --recipe exp22 --pages $HDFYER_DATA/distill --teacher runs/exp16/teacher --out runs/exp22
python train/qat.py all  --recipe exp22 --bank runs/exp22/bank --out runs/exp22/run --final runs/exp22
# Exp 23: QAT toward the finished teacher, starting from Exp 22's best (45 min on an RTX 5090 in the real run)
python train/qat.py bank --recipe exp23 --pages $HDFYER_DATA/distill --teacher runs/exp16/teacher --out runs/exp23
python train/qat.py all  --recipe exp23 --bank runs/exp23/bank --out runs/exp23/run --init runs/exp22/qat_best.pt --final runs/exp23
# export: FP32 v2raw at the three widths, INT8 with the trained activation ranges, AOT for MT6989
python export/export_tflite.py --variants v2raw --shapes 384x720 384x800 384x876 \
    --folded-state runs/exp23/qat_best.pt --name hdfyer-2x-s-qatfin
python export/quantize_int8.py --variant v2raw --name hdfyer-2x-s-qatfin --int8-name hdfyer-2x-s-qatfin-qr \
    --ranges-from runs/exp23/qat_best.pt
python export/compile_npu.py --variant v2raw --name hdfyer-2x-s-qatfin-qr
# FP32 ONNX of the same weights (dynamic size, pixel shuffle inside), for other runtimes
python export/export_onnx.py --folded-state runs/exp23/qat_best.pt --out hdfyer-2x-s-qatfin_fp32.onnx
```

Notes on reproducing it:
- The real Exp 22 run computed its reference (r2's own FP16 output) on the fly during training; `qat.py --recipe
  exp22` precomputes it into the bank instead, as Exp 23 always did. The two agree except at patch borders.
- Run QAT export jobs under a memory cap. Keeping every FP32 intermediate of a full-size strip (LiteRT's
  preserve-all-tensors) needs more than 8 GB.
- The desktop pipeline's `main.py --input <chapters> --output <dir>` runs the FP16 model (`HDFYER_WEIGHTS`) with
  TensorRT if installed; the FP16 weights are not published here.
