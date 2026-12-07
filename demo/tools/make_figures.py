# SPDX-License-Identifier: Apache-2.0
"""The README's comparison figures: the same crop three ways, side by side and labelled. Input as published
(enlarged 2x with nearest-neighbour, so its pixels show), bicubic 2x, HDFyer 2x. WebP, no metadata.

    python demo/tools/make_figures.py --up <upscale_inputs.py output dir> --out demo/figures
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
# id, crop in input pixels (x, y, w, h), output name
FIGURES = [
    ("05_zen-of-python", (520, 335, 170, 110), "comic_zen_of_python"),
    ("07_dead-ends-strip", (200, 300, 220, 122), "comic_dead_ends"),
    ("18_oga-mascot-run", (470, 220, 200, 150), "illustration_mascot_run"),
    ("21_bath-road-attractions-sign", (40, 50, 160, 130), "photo_bristol_sign"),
    ("27_typewriter-keys", (380, 120, 200, 120), "photo_typewriter_bicubic_wins"),
]
LABELS = ("Input (as published)", "Bicubic 2x", "HDFyer 2x")


def figure(up: Path, i: str, box, scale=2):
    x, y, w, h = box
    inp = Image.open(up / f"{i}.input.png").convert("RGB").crop((x, y, x + w, y + h)).resize((w * 2, h * 2), Image.NEAREST)
    bic = Image.open(up / f"{i}.bicubic.png").convert("RGB").crop((2 * x, 2 * y, 2 * (x + w), 2 * (y + h)))
    hd = Image.open(up / f"{i}.hdfyer.png").convert("RGB").crop((2 * x, 2 * y, 2 * (x + w), 2 * (y + h)))
    pw, ph = w * 2, h * 2
    gap, bar = 6, 34
    out = Image.new("RGB", (3 * pw + 2 * gap, ph + bar), (16, 20, 24))
    d = ImageDraw.Draw(out)
    f = ImageFont.truetype(FONT, 17)
    for k, (im, lab) in enumerate(zip((inp, bic, hd), LABELS)):
        x0 = k * (pw + gap)
        out.paste(im, (x0, bar))
        d.text((x0 + 8, 8), lab, font=f, fill=(255, 255, 255))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for i, box, name in FIGURES:
        im = figure(Path(a.up), i, box)
        p = out / f"{name}.webp"
        q = 90
        while True:
            im.save(p, "WEBP", quality=q, method=6)          # PIL writes no EXIF/XMP unless given
            if p.stat().st_size < 300_000 or q <= 60:
                break
            q -= 5
        print(p.name, im.size, p.stat().st_size, "q", q)


if __name__ == "__main__":
    main()
