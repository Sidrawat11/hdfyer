# SPDX-License-Identifier: Apache-2.0
"""Upscale every demo input 2x two ways, on this machine's CPU: bicubic (OpenCV INTER_CUBIC) and HDFyer (the shipped
INT8 QAT model, the generic .tflite through LiteRT's CPU interpreter, cut into strips and stitched exactly as the
engine does: 384-row windows stepping 352, width buckets 720/800/876, 32-px overlaps blended linearly, reflect padding,
the 12-channel output pixel-shuffled here).

    python demo/tools/upscale_inputs.py --inputs <folder of A/ B/ C/ images> --models <folder of the .tflite files> --out <dir>

Inputs are used as published: no resize. Transparent images are composited on white first (the engine takes RGB).
Writes <out>/<id>.input.png, <id>.bicubic.png, <id>.hdfyer.png and <out>/upscale.json (sizes, seconds, model hashes).
"""
import argparse, hashlib, json, time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

STRIP, OVERLAP, WIDTHS = 384, 32, (720, 800, 876)
MODEL = "hdfyer-2x-s-qatfin-qr_384x{w}_v2raw_int8.tflite"


def spans(length, window, overlap=OVERLAP):
    if length <= window:
        return [(0, 0, length)]
    out, y = [], 0
    while y + window < length:
        out.append((y, y, y + window)); y += window - overlap
    out.append((length - window, y, length))
    return out


def reflect(idx, n):
    if n == 1:
        return np.zeros_like(idx)
    period = 2 * (n - 1)
    m = np.mod(idx, period)
    return np.where(m < n, m, period - m)


class Model:
    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter
        self.it = Interpreter(model_path=str(path), num_threads=8)
        self.it.allocate_tensors()
        self.i, self.o = self.it.get_input_details()[0], self.it.get_output_details()[0]
        _, self.h, self.w, _ = self.i["shape"]

    def run(self, x):
        """x: float32 HxWx3 in [0, 1] -> float 2Hx2Wx3 (before clamping)."""
        scale, zp = self.i["quantization"]
        q = np.clip(np.floor(x / scale + 0.5) + zp, -128, 127).astype(self.i["dtype"])
        self.it.set_tensor(self.i["index"], q[None])
        self.it.invoke()
        y = self.it.get_tensor(self.o["index"])[0]
        scale, zp = self.o["quantization"]
        y = (y.astype(np.float32) - zp) * np.float32(scale)
        h, w = y.shape[:2]                                    # (h, w, (i*2+j)*3+c) -> (2h, 2w, 3)
        return y.reshape(h, w, 2, 2, 3).transpose(0, 2, 1, 3, 4).reshape(h * 2, w * 2, 3)


def upscale(models, img):
    """img: HxWx3 uint8 RGB -> 2Hx2Wx3 uint8, with the bucket model for the image width (wider: tiled at 876)."""
    h, w = img.shape[:2]
    m = models[next((bw for bw in WIDTHS if bw >= w), WIDTHS[-1])]
    rows, cols = spans(h, m.h), spans(w, m.w)
    page = np.zeros((h * 2, w * 2, 3), np.uint8)
    strips = 0
    for k, (rwin, rs, re) in enumerate(rows):
        band = np.zeros(((re - rs) * 2, w * 2, 3), np.uint8)
        ry = reflect(np.arange(rwin, rwin + m.h), h)
        for j, (cwin, cs, ce) in enumerate(cols):
            cx = reflect(np.arange(cwin, cwin + m.w), w)
            y = m.run(img[ry][:, cx].astype(np.float32) / np.float32(255)); strips += 1
            y = y[(rs - rwin) * 2:(re - rwin) * 2, (cs - cwin) * 2:(ce - cwin) * 2]
            v = np.rint(np.clip(y, 0, 1) * np.float32(255)).astype(np.int32)
            x0 = cs * 2
            ramp = cols[j - 1][2] * 2 - x0 if j > 0 else 0
            if ramp > 0:
                a = (np.arange(ramp) / (ramp - 1))[None, :, None]
                e = band[:, x0:x0 + ramp].astype(np.float64)
                band[:, x0:x0 + ramp] = np.rint(e + (v[:, :ramp] - e) * a).astype(np.uint8)
                band[:, x0 + ramp:ce * 2] = v[:, ramp:].astype(np.uint8)
            else:
                band[:, x0:ce * 2] = v.astype(np.uint8)
        y0 = rs * 2
        ramp = rows[k - 1][2] * 2 - y0 if k > 0 else 0
        if ramp > 0:
            a = (np.arange(ramp) / (ramp - 1))[:, None, None]
            page[y0:y0 + ramp] = (page[y0:y0 + ramp].astype(np.float64) * (1 - a) + band[:ramp] * a).astype(np.uint8)
            page[y0 + ramp:re * 2] = band[ramp:]
        else:
            page[y0:re * 2] = band
    return page, strips


def load_rgb(path):
    im = Image.open(path)
    im.load()
    if im.mode in ("RGBA", "LA", "P") and ("transparency" in im.info or im.mode in ("RGBA", "LA")):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB"))


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", help="image ids (file stems) to do; default all")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    models = {w: Model(Path(a.models) / MODEL.format(w=w)) for w in WIDTHS}
    files = sorted(p for p in Path(a.inputs).glob("[ABC]/*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    rec = {"models": {MODEL.format(w=w): sha256(Path(a.models) / MODEL.format(w=w)) for w in WIDTHS},
           "bicubic": f"OpenCV {cv2.__version__} INTER_CUBIC", "images": {}}
    for f in files:
        if a.only and f.stem not in a.only:
            continue
        img = load_rgb(f)
        h, w = img.shape[:2]
        t = time.time(); bic = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC); tb = time.time() - t
        t = time.time(); hd, n = upscale(models, img); th = time.time() - t
        for tag, arr in (("input", img), ("bicubic", bic), ("hdfyer", hd)):
            Image.fromarray(arr).save(out / f"{f.stem}.{tag}.png")
        rec["images"][f.stem] = {"category": f.parent.name, "source_file": f.name, "width": w, "height": h,
                                 "strips": n, "hdfyer_cpu_s": round(th, 2), "bicubic_s": round(tb, 4)}
        print(f.stem, w, h, n, f"{th:.1f}s", flush=True)
    (out / "upscale.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
