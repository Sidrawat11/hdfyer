"""train/qat.py's train + score stages on a rented GPU (Vast.ai), as a vastrun job (../tools/vastrun).

    python cloud/qat_job.py --dry-run                   # plan only; rents nothing
    python cloud/qat_job.py --smoke                     # small bank, 3 min of training, 3 test pages
    python cloud/qat_job.py --auto --gpus RTX_5090 --max-usd 3 --max-hours 4 --train-minutes 45 \
        --recipe exp23 --bank runs/exp23/bank --init runs/exp22/qat_best.pt

Uploads the bank built locally (qat.py bank: input, target and reference patches; the test pages with their
references), the r2 weights, the starting checkpoint (exp23) and qat.py. On the host: train (checkpoints every
5 min), score every checkpoint's fake-quant INT8 model on the test pages against the reference, keep the best.
Downloads qat_best.pt, scores.json, train_log.jsonl and qat.log into --out.

Exp 23's real run: an RTX 5090, 45 minutes of training (39,242 steps), $0.73 in all (results/training_runs.csv).
Renting, spend caps, host rotation, transfers, the live view and destroying the instance are vastrun's
(tools/vastrun/README.md). The Vast API key stays in vastai's own config, outside this repository.
"""
import argparse, os, shlex, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))                       # training/
sys.path.insert(0, os.path.normpath(os.path.join(ROOT, "..", "tools", "vastrun")))
import vastrun
from vastrun import vast

# What the job adds to the image (spandrel and what it needs beyond the image's torch, torchvision and numpy;
# installed with --no-deps, see vastrun.vast.install_packages).
BASE_PACKAGES = ("spandrel==0.4.2", "einops", "safetensors", "typing_extensions", "opencv-python-headless", "tqdm")
REMOTE = "/workspace/q"
DELIVERABLES = ("qat_best.pt", "scores.json", "train_log.jsonl", "qat.log")


class QatJob(vastrun.Job):
    name, unit, work_phase = "hdfyer-qat-finish", "files", "train"
    fetch = DELIVERABLES
    packages = BASE_PACKAGES

    def __init__(self, a):
        self.a = a
        self.remote_dir = REMOTE

    def outputs(self):
        return list(DELIVERABLES)

    def preflight(self, todo, out):
        bank = self.a.bank
        for f in ("train_lr.npy", "train_hr.npy", "train_ref.npy"):
            if not os.path.exists(os.path.join(bank, f)):
                sys.exit(f"no {bank}/{f}: run python train/qat.py bank first")
        if self.a.recipe == "exp23" and not os.path.exists(self.a.init):
            sys.exit(f"no {self.a.init}: Exp 23 starts from Exp 22's best checkpoint (--init)")
        if not os.path.exists(self.a.weights):
            sys.exit(f"no {self.a.weights}: the r2 weights (--weights or HDFYER_WEIGHTS)")
        n = len([f for f in os.listdir(os.path.join(bank, "test")) if f.endswith("_ref.png")])
        if n == 0:
            sys.exit(f"no test pages in {bank}/test")

    def estimate_bytes(self, todo):
        return 20 << 20      # the best checkpoint (~2 MB) and logs

    def uploads(self, todo):
        BANK = self.a.bank
        files = {"code/qat.py": os.path.join(ROOT, "train", "qat.py"), "models/r2.pth": self.a.weights}
        if self.a.recipe == "exp23":
            files["models/init_qat.pt"] = self.a.init
        test = os.path.join(BANK, "test")
        names = sorted(os.listdir(test))
        if self.a.smoke:
            keep = {f"{k:02d}" for k in range(3)}
            names = [n for n in names if n[:2] in keep]
            tmp = tempfile.mkdtemp(prefix="qat-smoke-")
            for f in ("train_lr", "train_hr", "train_ref"):        # the first 20 pages' patches
                arr = np.load(os.path.join(BANK, f + ".npy"), mmap_mode="r")[:20 * 40]
                np.save(os.path.join(tmp, f + ".npy"), arr)
                files[f"bank/{f}.npy"] = os.path.join(tmp, f + ".npy")
        else:
            for f in ("train_lr", "train_hr", "train_ref"):
                files[f"bank/{f}.npy"] = os.path.join(BANK, f + ".npy")
        files.update({f"bank/test/{n}": os.path.join(test, n) for n in names})
        return files

    def command(self, python, todo):
        a = self.a
        args = [f"{self.remote_dir}/code/qat.py", "all", "--recipe", a.recipe, "--bank", "bank", "--out", "run", "--final", "out",
                "--weights", "models/r2.pth", "--progress", "progress.json", "--copy-log", "worker.log",
                "--lr", str(a.lr), "--r2-weight", str(a.r2_weight), "--batch", str(a.batch),
                "--ckpt-minutes", str(a.ckpt_minutes)]
        if a.recipe == "exp23":
            args += ["--init", "models/init_qat.pt"]
        if a.smoke:
            args += ["--steps", "300", "--train-minutes", "3", "--calib-batches", "10", "--ckpt-minutes", "1"]
        else:
            args += ["--steps", str(a.steps), "--train-minutes", str(a.train_minutes)]
        return f"PYTHONUNBUFFERED=1 {shlex.quote(python)} " + " ".join(shlex.quote(x) for x in args) + " > worker.log 2>&1"

    def describe(self, prog):
        if not prog:
            return "Starting…"
        ph, d, t = prog.get("phase", ""), prog.get("done", 0), prog.get("total", 0)
        if ph == "training":
            return f"QAT step {d}/{t}"
        if ph.startswith("scoring"):
            return f"Scoring checkpoints: page {d}/{t}"
        return ph


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    vastrun.add_arguments(ap, gpus="RTX_5090", max_dph=1.5, max_usd=3.0, max_hours=4.0, image=vast.DEFAULT_IMAGE)
    ap.add_argument("--train-minutes", type=float, default=120)
    ap.add_argument("--steps", type=int, default=20000, help="upper bound; the worker fits the schedule to --train-minutes")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--r2-weight", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ckpt-minutes", type=float, default=5)
    ap.add_argument("--recipe", choices=["exp22", "exp23"], default="exp23")
    ap.add_argument("--bank", default="runs/exp23/bank")
    ap.add_argument("--init", default="runs/exp22/qat_best.pt", help="exp23: Exp 22's best QAT checkpoint")
    ap.add_argument("--weights", default=os.environ.get("HDFYER_WEIGHTS", "models/hdfyer-2x-s-r2.pth"))
    a = ap.parse_args()
    out = a.out or ("runs/cloud-smoke" if a.smoke else f"runs/{a.recipe}-cloud")
    return vastrun.run(QatJob(a), a, out)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
