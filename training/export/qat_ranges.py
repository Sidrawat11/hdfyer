"""The activation ranges a QAT checkpoint was trained with, as an ai_edge_quantizer calibration result, so the INT8
model is exported with exactly those ranges instead of a fresh post-training calibration (Exp 23).

Why: quantize_int8.py calibrates min/max on 100 pages. A QAT model (training/train/qat.py, Exp 22 and 23) was trained
against its own fake-quant ranges (qat_best.pt "act_ranges"), and a fresh calibration lands elsewhere: Exp 23's INT8
model was 34.4-34.7 dB from its own FP32 that way.

How the quantiser takes ranges: Quantizer.quantize(calibration_result) accepts any calibration result, a dict
{tensor name: {"min": array, "max": array}} with one entry per activation tensor (the model input and every op
output: 72 tensors for v2raw). This builds that dict instead of calling calibrate(). Everything else is the same
static_wi8_ai8 recipe: int8 per-channel symmetric weights, int8 asymmetric per-tensor activations.

The mapping, fake-quant point -> TFLite tensor, is structural and checked, never guessed:
  - The QAT graph (train/qat.py build_qat, the exact graph that was trained) numbers its fake-quant points fq_0..
    fq_71 in topological order: the input, then the output of each conv, sigmoid, mul, sub, add and cat.
  - The TFLite v2raw graph lists the input, then its ops in topological order: CONV_2D, LOGISTIC, MUL, SUB, ADD,
    CONCATENATION (71 ops).
  - They are paired in order, and every pair must agree on the op kind and the channel count (fx shapes from a tiny
    64x64 trace; TFLite shapes from the model). Any count, kind or channel mismatch raises: no tensor is ever left
    without a range or given a neighbour's.
  - Sigmoid points are fixed in QAT (scale 1/256, zero point -128, TFLite's LOGISTIC int8 output); they get [0, 1],
    and the quantiser's LOGISTIC rule sets 1/256 / -128 (checked after export by check_params).

    from qat_ranges import calibration_from_qat
    result, mapping = calibration_from_qat(fp32_tflite, qat_best_pt)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# fx node -> the TFLite op it becomes
KIND = {"conv": "CONV_2D", "sigmoid": "LOGISTIC", "mul": "MUL", "sub": "SUB", "add": "ADD", "cat": "CONCATENATION"}


def qat_points(qat_best):
    """[(fq name, kind, channels, (lo, hi), fixed)] in the QAT graph's order, from train/qat.py build_qat."""
    import operator
    import torch
    import torch.nn as nn
    from torch.fx.passes.shape_prop import ShapeProp
    sys.path.insert(0, str(config.TRAINING_ROOT / "train"))
    import qat as Q                                     # the QAT graph exactly as trained (training/train/qat.py)
    st = torch.load(qat_best, map_location="cpu")
    gm = Q.build_qat(Q.load_r2(str(config.WEIGHTS), "cpu"))
    missing, unexpected = gm.load_state_dict(st["folded_state"], strict=False)
    assert not unexpected and all(k.startswith("fq_") for k in missing), (unexpected, missing)
    Q.set_mode(gm, calibrating=False, enabled=False)
    ShapeProp(gm).propagate(torch.rand(1, 3, 64, 64))  # shapes only: a tiny input, nothing large in memory
    kind_of = {torch.sigmoid: "sigmoid", "sigmoid": "sigmoid", torch.mul: "mul", operator.mul: "mul", "mul": "mul",
               torch.add: "add", operator.add: "add", "add": "add", torch.sub: "sub", operator.sub: "sub", "sub": "sub",
               torch.cat: "cat"}
    points = []
    for node in gm.graph.nodes:
        if node.op != "call_module" or not node.target.startswith("fq_"):
            continue
        src = node.args[0]
        if src.op == "placeholder":
            kind = "input"
        elif src.op == "call_module" and isinstance(gm.get_submodule(src.target), nn.Conv2d):
            kind = "conv"
        elif src.op in ("call_function", "call_method") and src.target in kind_of:
            kind = kind_of[src.target]
        else:
            raise ValueError(f"{node.target}: unexpected producer {src.op} {src.target}")
        fq = gm.get_submodule(node.target)
        lo, hi = st["act_ranges"][node.target]
        points.append((node.target, kind, int(src.meta["tensor_meta"].shape[1]), (lo, hi), bool(fq.fixed)))
    names = [p[0] for p in points]
    assert names == [f"fq_{i}" for i in range(len(points))], "fake-quant points not numbered in graph order"
    assert set(names) == set(st["act_ranges"]), "act_ranges and the graph disagree on the fake-quant points"
    return points


def tflite_tensors(fp32_tflite):
    """[(tensor name, kind, channels)]: the input, then every op's output, in the graph's order (no inference run)."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    it = Interpreter(model_path=str(fp32_tflite), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    det = {t["index"]: t for t in it.get_tensor_details()}
    inp = it.get_input_details()[0]
    out = [(inp["name"], "input", int(inp["shape"][-1]))]
    for op in it._get_ops_details():
        assert len(op["outputs"]) == 1, op
        t = det[op["outputs"][0]]
        out.append((t["name"], op["op_name"], int(t["shape"][-1])))
    return out


def calibration_from_qat(fp32_tflite, qat_best):
    """(calibration result for Quantizer.quantize, mapping rows). Raises on any mismatch."""
    points, tensors = qat_points(qat_best), tflite_tensors(fp32_tflite)
    if len(points) != len(tensors):
        raise ValueError(f"{len(points)} fake-quant points but {len(tensors)} activation tensors in {Path(fp32_tflite).name}")
    result, rows = {}, []
    for (fq, kind, ch, (lo, hi), fixed), (name, op, tch) in zip(points, tensors):
        want = "input" if kind == "input" else KIND[kind]
        if op != want or ch != tch:
            raise ValueError(f"{fq} ({kind}, {ch} ch) does not line up with {op} {name} ({tch} ch)")
        if fixed:
            lo, hi = 0.0, 1.0                   # TFLite's LOGISTIC int8 output; the quantiser sets 1/256, -128
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError(f"{fq}: no usable range ({lo}, {hi})")
        # the fake quant always includes 0 in the range (fq_tensor clamps lo <= 0 <= hi); so does the quantiser
        result[name] = {"min": np.array([min(lo, 0.0)], np.float32), "max": np.array([max(hi, 0.0)], np.float32)}
        rows.append({"fq": fq, "kind": kind, "op": op, "channels": ch, "tensor": name, "min": float(min(lo, 0.0)),
                     "max": float(max(hi, 0.0)), "fixed": fixed})
    if len(result) != len(tensors):
        raise ValueError("two fake-quant points mapped onto one tensor")
    return result, rows


def check_params(int8_tflite, rows):
    """After export: every activation tensor's scale and zero point vs the fake quant's own formula
    (scale = (hi - lo) / 255, zp = round(-128 - lo / scale)); sigmoid outputs must be 1/256, -128.
    Returns the worst relative scale difference and the largest zero-point difference."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    it = Interpreter(model_path=str(int8_tflite), experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    by_name = {t["name"]: t for t in it.get_tensor_details()}
    worst_scale, worst_zp, missing = 0.0, 0, []
    for r in rows:
        t = by_name.get(r["tensor"])
        if t is None or not t["quantization_parameters"]["scales"].size:
            missing.append(r["tensor"])           # e.g. the float input/output the recipe keeps in float
            continue
        s, z = float(t["quantization_parameters"]["scales"][0]), int(t["quantization_parameters"]["zero_points"][0])
        if r["fixed"]:
            ws, wz = 1 / 256, -128
        else:
            ws = (r["max"] - r["min"]) / 255
            wz = int(np.clip(np.round(-128 - r["min"] / ws), -128, 127))
        worst_scale = max(worst_scale, abs(s - ws) / ws)
        worst_zp = max(worst_zp, abs(z - wz))
    return worst_scale, worst_zp, missing
