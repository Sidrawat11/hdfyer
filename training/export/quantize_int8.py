"""NPU export, step 2: INT8 post-training quantisation of the v2 model, for the MediaTek NPU.

    python export/quantize_int8.py                       # 384x720, 384x800, 384x876 (the app's strips and buckets)
    python export/quantize_int8.py --shapes 384x800 --pages 100
    python export/quantize_int8.py --variant v2raw   # the v2 model without its final DEPTH_TO_SPACE (12-channel output)

Input: the v2 FP32 .tflite of each shape (export_tflite.py --variants v2 --shapes ...): NHWC RGB float in [0, 1].
Recipe: ai_edge_quantizer's static_wi8_ai8 (int8 weights, int8 activations, min/max calibration). It quantises the
model's input and output too: both are INT8 tensors with their own scale and zero point (recorded in the manifest);
the caller quantises [0, 1] pixels in and dequantises the output. Calibration runs in the
quantizer's profiler-based mode: its default (keep every intermediate tensor) needs more than 13 GB at 384x876.

Calibration: ~100 TRAINING pages only ($HDFYER_DATA/pages/train/, a seeded sample; never the test pages). Each page
gives one window of the model's shape at a seeded random position; a page narrower than
the window is reflect-padded across, as the engine pads it. The same pages and positions are used for every shape.

Sanity check on this machine (LiteRT CPU): INT8 vs the FP32 model on 5 test-page crops of the shape, after rounding to
0-255 (evaluation only; test pages are never used for calibration).

Writes $HDFYER_MODELS_OUT/hdfyer-2x-s-r2_<shape>_v2_int8.tflite and int8_manifest.json (calibration pages listed by
file name).

QAT models (training/train/qat.py, Exp 22/23): --ranges-from <qat_best.pt> skips the calibration and quantises with the activation
ranges the model was trained against (qat_ranges.py: the checkpoint's 72 fake-quant ranges as the quantiser's own
calibration result, mapped tensor by tensor and checked). Same recipe otherwise. --int8-name writes those under another
prefix, so a freshly calibrated export of the same FP32 model is kept alongside:
    python export/quantize_int8.py --variant v2raw --name hdfyer-2x-s-qatfin --int8-name hdfyer-2x-s-qatfin-qr \
        --ranges-from runs/exp23/qat_best.pt
"""
import argparse, json, random, sys, time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

NAME = "hdfyer-2x-s-r2"


def calibration_pages(n, seed):
    """n training pages chosen with a seeded shuffle. Returns [(folder, file name, RGB image)]."""
    rng = random.Random(seed)
    files = config.page_files(config.TRAIN_PAGES)
    if not files:
        raise SystemExit(f"no calibration pages in {config.TRAIN_PAGES} (set HDFYER_DATA, or use --ranges-from)")
    pages = []
    for p in sorted(rng.sample(files, min(n, len(files)))):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            pages.append(("train", p.name, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return pages


def window(img, h, w, ry, rx):
    """The h x w window at relative position (ry, rx) in [0, 1); reflect-padded where the page is smaller."""
    ph, pw = img.shape[:2]
    if ph < h or pw < w:
        img = np.pad(img, ((0, max(0, h - ph)), (0, max(0, w - pw)), (0, 0)), mode="reflect")
        ph, pw = img.shape[:2]
    y = int(ry * (ph - h + 1))
    x = int(rx * (pw - w + 1))
    return img[y:y + h, x:x + w]


def check_crops(h, w, n=5):
    """Evaluation crops (held-out test pages): the h x w window with the most edges on n pages."""
    out = []
    for _, img in config.read_pages(config.TEST_PAGES):
        if img.shape[0] < h or img.shape[1] < w:
            continue
        edges = cv2.boxFilter((cv2.Canny(img, 60, 150) > 0).astype(np.float32), -1, (w, h), normalize=True)
        valid = edges[h // 2:img.shape[0] - h + h // 2 + 1, w // 2:img.shape[1] - w + w // 2 + 1]
        y, x = np.unravel_index(valid.argmax(), valid.shape)
        out.append(cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2RGB))
        if len(out) == n:
            break
    return out


def io_params(path):
    """(input dtype, scale, zero point), (output ...) of a model; scale 0 for float tensors."""
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(path))
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    return [(d["dtype"].__name__, *d["quantization"]) for d in (i, o)]


def run(path, x):
    """Runs a float [0, 1] NHWC input through a float or quantised model; returns float output."""
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(path), num_threads=8)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    if i["dtype"] != np.float32:
        scale, zp = i["quantization"]
        info = np.iinfo(i["dtype"])
        x = np.clip(np.rint(x / scale) + zp, info.min, info.max).astype(i["dtype"])
    it.set_tensor(i["index"], x)
    it.invoke()
    y = it.get_tensor(o["index"])
    if o["dtype"] != np.float32:
        scale, zp = o["quantization"]
        y = (y.astype(np.float32) - zp) * scale
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["384x720", "384x800", "384x876"])
    ap.add_argument("--pages", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--chunk", type=int, default=10, help="calibration samples per calibrate() call (progress, memory)")
    ap.add_argument("--variant", default="v2", choices=["v2", "v2raw"])
    ap.add_argument("--name", default=NAME, help="file name prefix of the FP32 model to quantise (e.g. hdfyer-2x-s-qat)")
    ap.add_argument("--ranges-from", help="a QAT checkpoint (qat_best.pt): quantise with its trained activation ranges, no calibration")
    ap.add_argument("--int8-name", help="file name prefix of the INT8 model (default: --name)")
    a = ap.parse_args()
    from ai_edge_quantizer import quantizer, recipe
    from ai_edge_quantizer.calibrator import CalibrationMode

    if a.ranges_from:
        from qat_ranges import calibration_from_qat, check_params
        pages, positions = [], []
        print(f"activation ranges from {a.ranges_from} (QAT), no calibration")
    else:
        pages = calibration_pages(a.pages, a.seed)
        rng = np.random.default_rng(a.seed)
        positions = rng.random((len(pages), 2))
        print(f"{len(pages)} calibration pages from {config.TRAIN_PAGES}")
    manifest = {"recipe": "ai_edge_quantizer static_wi8_ai8 (MIN_MAX_UNIFORM_QUANT), float I/O", "seed": a.seed,
                "calibration_pages": [f"{s}:{e}" for s, e, _ in pages], "files": {}}
    for tag in a.shapes:
        h, w = (int(v) for v in tag.split("x"))
        fp32 = config.MODELS_OUT / f"{a.name}_{tag}_{a.variant}_fp32.tflite"
        int8 = config.MODELS_OUT / f"{a.int8_name or a.name}_{tag}_{a.variant}_int8.tflite"
        t0 = time.time()
        qt = quantizer.Quantizer(str(fp32))
        qt.load_quantization_recipe(recipe.static_wi8_ai8())
        ranges = None
        if a.ranges_from:
            # the quantiser's own input: a calibration result, here built from the QAT ranges (every tensor, checked)
            result, ranges = calibration_from_qat(fp32, a.ranges_from)
        else:
            samples = [{"args_0": (window(img, h, w, *pos).astype(np.float32) / 255)[None]} for (_, _, img), pos in zip(pages, positions)]
            result = None
            for i in tqdm(range(0, len(samples), a.chunk), desc=f"calibrate {tag}", unit="chunk"):
                result = qt.calibrate({"serving_default": samples[i:i + a.chunk]}, previous_calibration_result=result,
                                      num_threads=1, mode=CalibrationMode.CALIBRATION_PROFILER_BASED)
        qt.quantize(result).export_model(str(int8), overwrite=True)
        t_q = time.time() - t0
        if ranges:
            worst_scale, worst_zp, unquantised = check_params(int8, ranges)
            print(f"  {int8.name}: {len(ranges)} activation ranges from QAT; exported vs fake-quant formula: "
                  f"worst scale diff {worst_scale:.2e}, worst zero-point diff {worst_zp}; float tensors: {len(unquantised)}")
            if worst_scale > 1e-4 or worst_zp > 1:
                raise SystemExit(f"{int8.name}: exported quantisation does not match the QAT ranges")
        # sanity: INT8 vs FP32 on CPU, rounded to 0-255
        diffs = []
        for crop in tqdm(check_crops(h, w), desc=f"check {tag}", unit="crop"):
            x = (crop.astype(np.float32) / 255)[None]
            ref = np.rint(np.clip(run(fp32, x), 0, 1) * 255)
            got = np.rint(np.clip(run(int8, x), 0, 1) * 255)       # (v2raw: both 12-channel, compared as such)
            mse = float(np.mean((ref - got) ** 2))
            diffs.append({"max": int(np.abs(ref - got).max()), "mean": float(np.abs(ref - got).mean()),
                          "psnr_vs_fp32": float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else 99.0})
        (idt, isc, izp), (odt, osc, ozp) = io_params(int8)
        manifest["files"][int8.name] = {"from": fp32.name, "bytes": int8.stat().st_size, "quantize_s": round(t_q, 1),
                                        "input": {"dtype": idt, "scale": isc, "zero_point": izp},
                                        "output": {"dtype": odt, "scale": osc, "zero_point": ozp},
                                        "cpu_check_vs_fp32": diffs,
                                        **({"activation_ranges": f"QAT: {Path(a.ranges_from).name}"} if a.ranges_from else {})}
        print(f"  {int8.name}: {int8.stat().st_size / 1e6:.2f} MB in {t_q:.0f} s; vs FP32 on CPU: "
              f"PSNR {np.mean([d['psnr_vs_fp32'] for d in diffs]):.2f} dB, mean |d| {np.mean([d['mean'] for d in diffs]):.2f}, "
              f"max {max(d['max'] for d in diffs)}")
    path = config.MODELS_OUT / "int8_manifest.json"
    if path.exists():                       # keep the other variant's entries
        old = json.load(open(path))
        old["files"].update(manifest["files"])
        manifest["files"] = old["files"]
    json.dump(manifest, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
