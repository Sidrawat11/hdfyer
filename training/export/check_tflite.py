"""Phase 0, steps 2 and 3: numerics and op inventory of the exported .tflite files (CPU, on this machine).

Numerics: each .tflite on LiteRT's CPU interpreter vs the same folded network in PyTorch FP32 (CPU), on 5 test-page
crops per shape ($HDFYER_DATA/pages/test/); outputs clamped and rounded to 0-255 as production does. Pass = no pixel
differs by more than 1 level. Each crop is the part of its page with the most edges (where errors would show).

Ops: every op type in each graph, flagged against the LiteRT GPU delegate's supported ops (GPU_OPS below; the
device run in bench/ is the final word: benchmark_model prints how many nodes the delegate took). Also, per file:
any TRANSPOSE ops, and the batch size of every activation tensor (each op's outputs). For the _v2 files, which were
built to have neither, a TRANSPOSE or an activation with batch != 1 is a FAIL.

NCHW and NHWC files are both handled: the layout is read from the input tensor's shape (3 channels last = NHWC).

    python export/check_tflite.py                  -> outputs/models/check.json, printed table
    python export/check_tflite.py --variants v2    -> only the _v2 files (check.json keeps the others' entries)
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from export_tflite import SHAPES, VARIANTS, load_model, NAME, parse_shapes  # noqa: E402

# Ops the LiteRT GPU delegate (OpenCL/OpenGL, tflite/delegates/gpu/common/model_builder.cc) can take, by builtin name.
GPU_OPS = {
    "ABS", "ADD", "AVERAGE_POOL_2D", "BATCH_MATMUL", "CAST", "CONCATENATION", "CONV_2D", "COS", "CUMSUM", "DENSIFY",
    "DEPTH_TO_SPACE", "DEPTHWISE_CONV_2D", "DEQUANTIZE", "DIV", "ELU", "EQUAL", "EXP", "FLOOR", "FLOOR_DIV",
    "FLOOR_MOD", "FULLY_CONNECTED", "GATHER", "GREATER", "GREATER_EQUAL", "HARD_SWISH", "LEAKY_RELU", "LESS",
    "LESS_EQUAL", "LOG", "LOGICAL_AND", "LOGISTIC", "MAX_POOL_2D", "MAXIMUM", "MEAN", "MINIMUM", "MIRROR_PAD", "MUL",
    "NEG", "NOT_EQUAL", "ONE_HOT", "PACK", "PAD", "PADV2", "POW", "PRELU", "QUANTIZE", "REDUCE_MAX", "REDUCE_MIN",
    "REDUCE_PROD", "RELU", "RELU_N1_TO_1", "RELU6", "RESHAPE", "RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR", "RSQRT",
    "SELECT_V2", "SIN", "SLICE", "SOFTMAX", "SPACE_TO_DEPTH", "SPLIT", "SPLIT_V", "SQRT", "SQUARE",
    "SQUARED_DIFFERENCE", "STRIDED_SLICE", "SUB", "SUM", "TANH", "TILE", "TRANSPOSE", "TRANSPOSE_CONV",
}


def test_pages():
    """The held-out test pages ($HDFYER_DATA/pages/test/)."""
    yield from config.read_pages(config.TEST_PAGES)


def densest_crop(img, h, w):
    e = (cv2.Canny(img, 60, 150) > 0).astype(np.float32)
    d = cv2.boxFilter(e, -1, (w, h), normalize=True, borderType=cv2.BORDER_CONSTANT)
    H, W = e.shape
    valid = d[h // 2:H - (h - h // 2) + 1, w // 2:W - (w - w // 2) + 1]
    y, x = np.unravel_index(valid.argmax(), valid.shape)
    return img[y:y + h, x:x + w], (int(x), int(y))


def crops_for(tag, shapes=SHAPES):
    _, _, h, w = shapes[tag]
    out = []
    # the 5 pages (at least h x w) whose densest h x w window has the most edges, one crop each
    cands = [(Path(n).stem, *densest_crop(img, h, w)) for n, img in test_pages() if img.shape[0] >= h and img.shape[1] >= w]
    cands.sort(key=lambda t: -cv2.Canny(t[1], 60, 150).mean())
    out = cands[:5]
    if not out:
        raise SystemExit(f"no test page of at least {w}x{h} in {config.TEST_PAGES} (set HDFYER_DATA)")
    return out


def to_input(img, nhwc=False):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return np.ascontiguousarray(rgb[None] if nhwc else rgb.transpose(2, 0, 1)[None])


def to_u8(y, nhwc=False):
    y = y[0].transpose(2, 0, 1) if nhwc else y[0]          # always compared as CHW
    return np.rint(np.clip(y, 0, 1) * 255).astype(np.uint8)


def ops_of(path):
    """Op counts, plus the batch sizes of all rank-4 activation tensors (the outputs of every op but DEQUANTIZE)."""
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(path))
    counts, batches = {}, set()
    shapes = {t["index"]: t["shape"] for t in it.get_tensor_details()}
    for op in it._get_ops_details():
        counts[op["op_name"]] = counts.get(op["op_name"], 0) + 1
        if op["op_name"] != "DEQUANTIZE":      # DEQUANTIZE outputs are FP16 weights cast back (OHWI), not activations
            batches.update(int(shapes[i][0]) for i in op["outputs"] if len(shapes[i]) == 4)
    return counts, sorted(batches)


def main():
    import torch
    from ai_edge_litert.interpreter import Interpreter
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", choices=[v.lstrip("_") or "plain" for v in VARIANTS],
                    default=[v.lstrip("_") or "plain" for v in VARIANTS])
    ap.add_argument("--shapes", nargs="+", help="HxW input shapes instead of the defaults (as export_tflite.py)")
    a = ap.parse_args()
    variants = [v for v in VARIANTS if (v.lstrip("_") or "plain") in a.variants]
    shapes = parse_shapes(a.shapes)
    torch.set_grad_enabled(False)
    model, _ = load_model()
    old = config.MODELS_OUT / "check.json"
    report = json.load(open(old)) if old.exists() else {}
    for k in ("crops", "numerics", "ops"):
        report.setdefault(k, {})
    for tag in shapes:
        crops = crops_for(tag, shapes)
        report["crops"][tag] = [{"crop": c[0], "xy": c[2]} for c in crops]
        refs = [to_u8(model(torch.from_numpy(to_input(c[1]))).numpy()) for c in crops]
        for var, prec in [(v, p) for v in variants for p in ("fp32", "fp16")]:
            path = config.MODELS_OUT / f"{NAME}_{tag}{var}_{prec}.tflite"
            counts, batches = ops_of(path)
            layout_ok = var != "_v2" or ("TRANSPOSE" not in counts and batches == [1])
            report["ops"][path.name] = {"ops": counts, "not_on_gpu_delegate": sorted(set(counts) - GPU_OPS),
                                        "activation_batch_sizes": batches, "layout_ok": layout_ok}
            it = Interpreter(model_path=str(path), num_threads=8)
            it.allocate_tensors()
            inp, outp = it.get_input_details()[0], it.get_output_details()[0]
            nhwc = int(inp["shape"][-1]) == 3
            rows = []
            for (name, img, xy), ref in zip(crops, refs):
                it.set_tensor(inp["index"], to_input(img, nhwc))
                it.invoke()
                d = np.abs(to_u8(it.get_tensor(outp["index"]), nhwc).astype(np.int16) - ref)
                rows.append({"crop": name, "max": int(d.max()), "over_1": float((d > 1).mean()), "mean": float(d.mean())})
            worst = max(r["max"] for r in rows)
            report["numerics"][path.name] = {"input": [int(v) for v in inp["shape"]], "output": [int(v) for v in outp["shape"]], "pass": worst <= 1,
                                             "layout": "NHWC" if nhwc else "NCHW", "max_diff": worst, "crops": rows}
            print(f"{path.name:44s} in {[int(v) for v in inp['shape']]} out {[int(v) for v in outp['shape']]}  max diff {worst} "
                  f"({'PASS' if worst <= 1 else 'FAIL'}), mean {np.mean([r['mean'] for r in rows]):.4f}, "
                  f">1: {max(r['over_1'] for r in rows):.2e}")
    print()
    for name, o in report["ops"].items():
        if not any(name == f"{NAME}_{t}{v}_{p}.tflite" for t in shapes for v in variants for p in ("fp32", "fp16")):
            continue
        print(f"{name:44s} " + ", ".join(f"{k} x{v}" for k, v in sorted(o["ops"].items()))
              + f"  | not on the GPU delegate: {o['not_on_gpu_delegate'] or 'none'}"
              + f" | activation batch: {o['activation_batch_sizes']}" + ("" if o["layout_ok"] else "  FAIL (v2 layout)"))
    json.dump(report, open(config.MODELS_OUT / "check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
