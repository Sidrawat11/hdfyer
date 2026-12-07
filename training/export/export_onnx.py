# SPDX-License-Identifier: Apache-2.0
"""Export the folded HDFyer model to FP32 ONNX, with the same loading as export_tflite.py (spandrel, folded, the QAT
weights loaded on top) and the same torch.onnx exporter its ONNX route uses. Unlike the .tflite files this one has
dynamic height and width, NCHW, RGB float in [0, 1], and keeps the 2x pixel shuffle inside the graph.

    HDFYER_WEIGHTS=<r2 .pth> python training/export/export_onnx.py --folded-state <qat_best.pt> --out <file.onnx>
"""
import argparse, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from export_tflite import load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folded-state", required=True, help="the QAT checkpoint (training/train/qat.py qat_best.pt)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    config.check()
    model, folded = load_model(a.folded_state)
    x = torch.rand(1, 3, 64, 96)
    torch.onnx.export(model, (x,), a.out, opset_version=17, input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height2x", 3: "width2x"}},
                      dynamo=False)
    import numpy as np
    import onnx
    torch.manual_seed(0)
    probe = torch.rand(1, 3, 384, 800)
    with torch.no_grad():
        ref = model(probe)
    np.save(Path(a.out).with_suffix(".probe_in.npy"), probe.numpy()); np.save(Path(a.out).with_suffix(".probe_out.npy"), ref.numpy())
    n = sum(int(np.prod(t.dims)) for t in onnx.load(a.out).graph.initializer)   # what the graph holds (folded)
    sha = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    print(json.dumps({"file": Path(a.out).name, "bytes": Path(a.out).stat().st_size, "sha256": sha,
                      "parameters": n, "folded_convolutions": folded, "output_for_384x800": list(ref.shape)}))


if __name__ == "__main__":
    main()
