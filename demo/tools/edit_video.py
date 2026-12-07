# SPDX-License-Identifier: Apache-2.0
"""Cut the demo video from the screen recordings (adb shell screenrecord, 1752 x 2800 portrait) with ffmpeg.

    python demo/tools/edit_video.py --raw demo/video/raw --out demo/video --edl demo/tools/video_edl.json

The edit list (JSON) names each segment: source clip, start/end seconds, crop (x, y, w, h in recording pixels, 4:5),
an optional hold of the last frame, and its caption. Every live number in a caption is copied from the stats card
shown in the same clip; the edit list says which. Writes hdfyer_4x5.mp4 (1080 x 1350), hdfyer_16x9.mp4
(1920 x 1080), both H.264 yuv420p with faststart, and hdfyer_sweep.gif (one slider sweep, for the README).
"""
import argparse, json, math, subprocess, tempfile
from pathlib import Path

import imageio_ffmpeg
from PIL import ImageFont

FF = imageio_ffmpeg.get_ffmpeg_exe()
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BG = "0x101418"
FPS = 30


def run(args):
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def text_file(tmp: Path, name: str, text: str) -> str:
    p = tmp / f"{name}.txt"
    p.write_text(text)
    return str(p)


def caption(tmp, name, text, size, x, y, box=True):
    f = text_file(tmp, name, text)
    b = f":box=1:boxcolor=black@0.72:boxborderw={size // 2}" if box else ""
    return f"drawtext=fontfile={FONT}:textfile={f}:expansion=none:fontsize={size}:fontcolor=white:line_spacing={size // 3}:x={x}:y={y}{b}"


SCREEN_W = 1752          # the recording's width: the slider runs across all of it
SWEEP_S = 2.0            # the demo app's slider sweep (MainActivity.runDemo: animateSlider(0f, 2000))
LABEL_BEFORE, LABEL_AFTER = "Before", "After · HDFyer"


def slider_cross(sweep_start: float, v: float) -> float:
    """Source time at which the slider (1 -> 0 over SWEEP_S with Android's AccelerateDecelerateInterpolator,
    p(u) = cos((u + 1) pi) / 2 + 0.5, slider = 1 - p) passes the fraction v of the screen width."""
    v = min(max(v, 0.0), 1.0)
    return sweep_start + SWEEP_S * (1 - math.acos(1 - 2 * v) / math.pi)


def labels(tmp, name, seg, crop_x, crop_w, frame_w, frame_h, size, t0):
    """drawtext filters for the two side labels, each shown only while its side of the slider fills that corner:
    "Before" (the input, left of the slider) bottom-left until the slider has passed it; "After · HDFyer" (right of
    the slider) bottom-right once the slider has passed it. Times are output times (source time - t0)."""
    if seg.get("sweep_start") is None:
        return []
    f = ImageFont.truetype(FONT, size)
    pad, margin = size // 2, int(size * 0.8)
    wb, wa = f.getlength(LABEL_BEFORE) + 2 * pad, f.getlength(LABEL_AFTER) + 2 * pad
    k = crop_w / frame_w                                     # recording pixels per frame pixel
    before_right = (crop_x + (margin + wb) * k) / SCREEN_W   # slider must stay right of this
    after_left = (crop_x + (frame_w - margin - wa) * k) / SCREEN_W   # slider must be left of this
    tb = slider_cross(seg["sweep_start"], before_right) - t0
    ta = slider_cross(seg["sweep_start"], after_left) - t0
    y = frame_h - margin - size - 2 * pad
    out = []
    for txt, x, en, key in ((LABEL_BEFORE, f"{margin + pad}", f"lt(t,{tb:.3f})", "b"),
                            (LABEL_AFTER, f"w-text_w-{margin + pad}", f"gte(t,{ta:.3f})", "a")):
        tf = text_file(tmp, f"{name}_{key}", txt)
        out.append(f"drawtext=fontfile={FONT}:textfile={tf}:expansion=none:fontsize={size}:fontcolor=white:"
                   f"box=1:boxcolor=black@0.8:boxborderw={pad}:x={x}:y={y + pad}:enable='{en}'")
    return out


def segment(tmp, i, seg, raw: Path, layout: str) -> Path:
    out = tmp / f"{layout}_{i:02d}.mp4"
    if seg.get("card"):
        dur = seg["duration"]
        w, h = (1080, 1350) if layout == "4x5" else (1920, 1080)
        lines = seg["card"]
        filters = []
        y0 = h * 0.30
        for k, (txt, size) in enumerate(lines):
            size = size if layout == "4x5" else int(size * 1.1)
            filters.append(caption(tmp, f"{layout}_{i}_{k}", txt, size, "(w-text_w)/2", f"{int(y0)}", box=False))
            y0 += size * (2.2 if k == 0 else 1.6)
        run(["-f", "lavfi", "-i", f"color=c={BG}:s={w}x{h}:r={FPS}:d={dur}", "-vf", ",".join(filters),
             "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(out)])
        return out
    x, y, w, h = seg["crop"]
    base = f"fps={FPS},crop={w}:{h}:{x}:{y},scale=1080:1350:flags=lanczos,setsar=1"
    if seg.get("hold"):
        # the recording's last frame (the stats card) has no duration of its own: hold it before resampling
        base = f"tpad=stop_mode=clone:stop_duration={seg['hold']}," + base
    if seg.get("blur"):              # (x, y, w, h) in the 1080 x 1350 frame: covers anything personal
        bx, by, bw, bh = seg["blur"]
        base = f"{base},split[a][b];[b]crop={bw}:{bh}:{bx}:{by},boxblur=25[c];[a][c]overlay={bx}:{by}"
    lab = labels(tmp, f"{layout}{i}", seg, x, w, 1080, 1350, 46, seg["start"])
    if lab:
        base += "," + ",".join(lab)
    cap = seg.get("caption", "")
    if layout == "4x5":
        vf = base + ("," + caption(tmp, f"c{i}", cap, 50, "(w-text_w)/2", "70") if cap else "")
    else:
        # the portrait panel on the left, the caption large on the right
        vf = (f"{base},scale=864:1080[p];color=c={BG}:s=1920x1080:r={FPS}[bg];[bg][p]overlay=110:0:shortest=1"
              + ("," + caption(tmp, f"w{i}", cap.replace(" · ", "\n").replace(". ", ".\n"), 56, "1020", "(h-text_h)/2", box=False) if cap else ""))
    run(["-ss", str(seg["start"]), "-to", str(seg["end"]), "-i", str(raw / seg["clip"]), "-filter_complex", vf,
         "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(FPS), str(out)])
    return out


def concat(tmp, parts, out: Path):
    lst = tmp / f"{out.stem}.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    run(["-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264", "-crf", "18", "-preset", "slow",
         "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart", "-map_metadata", "-1", str(out)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--edl", required=True)
    ap.add_argument("--gif", help="where to write the README GIF (default: <out>/hdfyer_sweep.gif)")
    a = ap.parse_args()
    edl = json.loads(Path(a.edl).read_text())
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for layout, name in (("4x5", "hdfyer_4x5.mp4"), ("16x9", "hdfyer_16x9.mp4")):
            parts = [segment(tmp, i, s, raw, layout) for i, s in enumerate(edl["segments"])]
            concat(tmp, parts, out / name)
        g = edl["gif"]
        x, y, w, h = g["crop"]
        gif = Path(a.gif) if a.gif else out / "hdfyer_sweep.gif"
        lab = labels(tmp, "gif", g, x, w, w, h, 96, g["start"])
        vf = (f"fps=15,crop={w}:{h}:{x}:{y}," + "".join(l + "," for l in lab) + f"scale={g['width']}:-1:flags=lanczos,"
              f"tpad=stop_mode=clone:stop_duration={g.get('hold', 1)},split[s0][s1];[s0]palettegen=max_colors=128[p];"
              f"[s1][p]paletteuse=dither=sierra2_4a")
        run(["-ss", str(g["start"]), "-to", str(g["end"]), "-i", str(raw / g["clip"]), "-filter_complex", vf,
             "-loop", "0", str(gif)])
    for p in (out / "hdfyer_4x5.mp4", out / "hdfyer_16x9.mp4", gif):
        print(p, p.stat().st_size)


if __name__ == "__main__":
    main()
