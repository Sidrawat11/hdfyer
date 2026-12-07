"""Exp 23, step 1: the finished teacher, the training targets of a QAT run with the finish baked into the model.

Applies the exact Exp 21 finish, the desktop pipeline's own code (hdfyer.render.finish: sharpen(amount=SHARPEN_AMOUNT,
radius=SHARPEN_RADIUS) then cleanup_near_black(15), no encode), to every teacher page in --src (recursively), and
writes lossless PNGs with the same relative paths under --dst, plus manifest.json there: the settings, the sha256 of
the finish code and of this script, and every output's sha256. Resumable: a page whose output exists is skipped
(writes are atomic). Use it on TRAINING teacher pages only; qat.py's bank finishes the test pages itself.

    python train/finish_targets.py --src runs/exp16/teacher/train --dst runs/exp16/teacher-finished/train
"""
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import cv2
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))       # training/
sys.path.insert(0, ROOT)
from hdfyer.render import finish  # noqa: E402

THRESHOLD = 15            # cleanup_near_black's default, as the pipeline calls it


def finished(img):
    """The Exp 21 finish exactly as the desktop pipeline applies it (hdfyer.render.finish.finish_page minus the encode)."""
    return finish.cleanup_near_black(finish.sharpen(img, amount=finish.SHARPEN_AMOUNT, radius=finish.SHARPEN_RADIUS),
                                     THRESHOLD)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def work(job):
    src, dst = job
    cv2.setNumThreads(1)                       # the processes are the parallelism, as the pipeline's finishing workers
    if not os.path.exists(dst):
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        assert img is not None, src
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        ok, buf = cv2.imencode(".png", finished(img))
        assert ok, src
        with open(dst + ".tmp", "wb") as f:
            f.write(buf.tobytes())
        os.replace(dst + ".tmp", dst)
    return dst, sha256_file(dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="teacher pages (2x PNG), searched recursively")
    ap.add_argument("--dst", required=True, help="where the finished pages go (same relative paths)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    srcs = sorted(os.path.join(d, f) for d, _, fs in os.walk(a.src) for f in fs if f.lower().endswith(".png"))
    if not srcs:
        sys.exit(f"no PNG pages under {a.src}")
    jobs = [(s, os.path.join(a.dst, os.path.relpath(s, a.src))) for s in srcs]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for dst, h in tqdm(ex.map(work, jobs, chunksize=2), total=len(jobs), desc="finishing teacher pages", unit="page"):
            rows.append({"output": os.path.relpath(dst, a.dst), "sha256": h})
    manifest = {
        "purpose": "Exp 23 targets: the Exp 21 finish baked into the teacher (QAT with the finish in the model)",
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "finish": {"function": "hdfyer.render.finish.sharpen then cleanup_near_black",
                   "sharpen": {"amount": finish.SHARPEN_AMOUNT, "radius": finish.SHARPEN_RADIUS, "lo": 6.0, "hi": 30.0},
                   "cleanup_near_black": {"threshold": THRESHOLD}, "opencv": cv2.__version__, "opencv_threads": 1},
        "code_sha256": {"hdfyer/render/finish.py": sha256_file(os.path.join(ROOT, "hdfyer/render/finish.py")),
                        "train/finish_targets.py": sha256_file(os.path.abspath(__file__))},
        "format": "PNG, lossless (cv2.imencode defaults), BGR 8-bit, same size as the source (2x)",
        "pages": len(rows), "seconds": round(time.time() - t0), "files": rows,
    }
    os.makedirs(a.dst, exist_ok=True)
    with open(os.path.join(a.dst, "manifest.json.tmp"), "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(os.path.join(a.dst, "manifest.json.tmp"), os.path.join(a.dst, "manifest.json"))
    print(f"{len(rows)} pages -> {a.dst} in {manifest['seconds']} s")


if __name__ == "__main__":
    main()
