"""NPU export, step 3: ahead-of-time compilation for the Dimensity 9300 NPU (MediaTek MT6989), on this machine.

    python export/compile_npu.py                         # the INT8 models of quantize_int8.py, 384x720/800/876
    python export/compile_npu.py --precision fp16        # the same for the FP16 models, as a reference point

Uses LiteRT's AOT compiler (ai_edge_litert.aot, 2.3.0) with MediaTek's NeuroPilot SDK (ai-edge-litert-sdk-mediatek
2.3.0) for target MT6989. Records per model: whether it compiled, the compile time, the partition stats (which ops
went to the NPU and which stayed on the CPU) and the compiler's own messages on failure.
Writes outputs/models/npu_aot/<name>_MediaTek_MT6989.tflite (as named by LiteRT) and npu_aot/compile_report.json.
"""
import argparse, json, sys, time, traceback
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

NAME = "hdfyer-2x-s-r2"


def ops_of(path):
    from ai_edge_litert.interpreter import Interpreter
    counts = {}
    for op in Interpreter(model_path=str(path))._get_ops_details():
        counts[op["op_name"]] = counts.get(op["op_name"], 0) + 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["384x720", "384x800", "384x876"])
    ap.add_argument("--precision", default="int8", choices=["int8", "fp16", "fp32"])
    ap.add_argument("--variant", default="v2", choices=["v2", "v2raw"])
    ap.add_argument("--name", default=NAME, help="file name prefix (e.g. hdfyer-2x-s-qat)")
    a = ap.parse_args()
    from ai_edge_litert.aot import aot_compile as aot
    from ai_edge_litert.aot.vendors.mediatek import target as mtk

    out_dir = config.MODELS_OUT / "npu_aot"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "compile_report.json"
    report = json.load(open(report_path)) if report_path.exists() else {}
    target = mtk.Target(mtk.SocModel.MT6989)
    for tag in tqdm(a.shapes, desc=f"AOT {a.precision} -> MT6989", unit="model"):
        src = config.MODELS_OUT / f"{a.name}_{tag}_{a.variant}_{a.precision}.tflite"
        entry = {"source": src.name, "source_ops": ops_of(src), "target": "MediaTek MT6989"}
        t0 = time.time()
        try:
            result = aot.aot_compile(str(src), output_dir=str(out_dir), target=target, keep_going=True)
            entry["compile_s"] = round(time.time() - t0, 1)
            entry["report"] = result.compilation_report()
            entry["failed_backends"] = [(str(b.target_id), str(err)) for b, err in result.failed_backends]
            entry["outputs"] = []
            for backend, model in result.models_with_backend:
                path = out_dir / f"{src.stem}{backend.target_id_suffix}.tflite"
                model.save(path, export_only=True)
                entry["outputs"].append({"file": path.name, "bytes": path.stat().st_size,
                                         "partition_stats": str(model.partition_stats), "ops": ops_of(path)})
            entry["ok"] = bool(entry["outputs"]) and not entry["failed_backends"]
        except Exception as e:
            entry.update(ok=False, compile_s=round(time.time() - t0, 1), error=f"{type(e).__name__}: {e}",
                         traceback=traceback.format_exc())
        report[f"{a.name}_{tag}_{a.variant}_{a.precision}"] = entry
        status = "OK" if entry["ok"] else "FAILED"
        tqdm.write(f"{src.name}: {status} in {entry['compile_s']} s")
        for o in entry.get("outputs", []):
            tqdm.write(f"   -> {o['file']} ({o['bytes'] / 1e6:.2f} MB), ops {o['ops']}\n      {o['partition_stats']}")
        for b, err in entry.get("failed_backends", []):
            tqdm.write(f"   backend {b} failed: {err[:2000]}")
        if "error" in entry:
            tqdm.write("   " + entry["error"][:2000])
        json.dump(report, open(report_path, "w"), indent=1)


if __name__ == "__main__":
    main()
