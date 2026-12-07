# SPDX-License-Identifier: Apache-2.0
"""Score the demo upscales (see upscale_inputs.py). Run in an environment with pyiqa.

No-reference estimates (most demo inputs have no high-resolution original): MUSIQ (KonIQ, higher = better) and NIQE
(lower = better), on the bicubic and the HDFyer output of every image. For an image with a larger original
(--reference id=path), also the full-reference scores of each output against it: PSNR (RGB), SSIM (pyiqa default:
luma), LPIPS (AlexNet, lower = better).

    python demo/tools/score.py --up <dir> --ids <id> ... [--reference 30_montreal-at-night-iss=<original.jpg>] --csv demo/scores.csv
"""
import argparse, csv, importlib.metadata as md, json
from pathlib import Path

import numpy as np
import torch
import pyiqa
from PIL import Image


def tensor(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(a).permute(2, 0, 1)[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--reference", action="append", default=[])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--meta", help="write versions and settings here (JSON)")
    a = ap.parse_args()
    torch.set_num_threads(8)
    up = Path(a.up)
    info = json.loads((up / "upscale.json").read_text())["images"]
    refs = dict(r.split("=", 1) for r in a.reference)
    nr = {"musiq": pyiqa.create_metric("musiq", device="cpu"), "niqe": pyiqa.create_metric("niqe", device="cpu")}
    fr = {"psnr": pyiqa.create_metric("psnr", device="cpu"), "ssim": pyiqa.create_metric("ssim", device="cpu"),
          "lpips": pyiqa.create_metric("lpips", device="cpu")}
    rows = []
    for i in a.ids:
        r = {"id": i, "category": info[i]["category"], "input_w": info[i]["width"], "input_h": info[i]["height"]}
        for m in ("bicubic", "hdfyer"):
            t = tensor(up / f"{i}.{m}.png")
            with torch.no_grad():
                for k, f in nr.items():
                    r[f"{k}_{m}"] = round(float(f(t)), 3)
                if i in refs:
                    ref = tensor(refs[i])
                    for k, f in fr.items():
                        r[f"{k}_{m}"] = round(float(f(t, ref)), 4)
        print(r, flush=True)
        rows.append(r)
    cols = ["id", "category", "input_w", "input_h", "musiq_bicubic", "musiq_hdfyer", "niqe_bicubic", "niqe_hdfyer",
            "psnr_bicubic", "psnr_hdfyer", "ssim_bicubic", "ssim_hdfyer", "lpips_bicubic", "lpips_hdfyer"]
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    if a.meta:
        Path(a.meta).write_text(json.dumps({"pyiqa": pyiqa.__version__, "torch": torch.__version__,
                                            "metrics": {"musiq": "pyiqa 'musiq' (KonIQ-10k weights), higher is better",
                                                        "niqe": "pyiqa 'niqe', lower is better",
                                                        "psnr": "pyiqa 'psnr' on RGB", "ssim": "pyiqa 'ssim' (luma)",
                                                        "lpips": "pyiqa 'lpips' (AlexNet, v0.1), lower is better"},
                                            "versions": {p: md.version(p) for p in ("pyiqa", "torch", "numpy", "pillow")}}, indent=1))


if __name__ == "__main__":
    main()
