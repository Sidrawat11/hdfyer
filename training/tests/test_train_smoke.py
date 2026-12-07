"""Training smoke test: every training and export script imports, and the distillation and QAT loops each run two
optimiser steps on dummy tensors (random patches, a randomly initialised SPAN S). No data, no weights, no GPU.

    python -m tests.test_train_smoke          (from training/; about a minute on a laptop CPU)

It proves the plumbing: the model builds and folds, the losses and the fake quantisation run forwards and backwards,
checkpoints are written, and scoring picks a best checkpoint in the format the INT8 export reads. It says nothing
about quality.
"""

import argparse
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["EXP16_DEVICE"] = "cpu"          # distill.py reads it at import
import numpy as np
import torch
import cv2

ROOT = Path(__file__).resolve().parent.parent                       # training/
for sub in ("", "train", "export", "cloud"):
    sys.path.insert(0, str(ROOT / sub))

SCRIPTS = ["distill", "qat", "finish_targets", "config", "export_tflite", "quantize_int8", "qat_ranges", "compile_npu",
           "check_tflite"]


def tiny_span(path: Path) -> None:
    """A randomly initialised SPAN S 2x (48 channels: the shipped architecture), saved as a spandrel-loadable .pth."""
    from spandrel.architectures.SPAN import SPAN
    torch.manual_seed(0)
    model = SPAN(num_in_ch=3, num_out_ch=3, feature_channels=48, upscale=2, norm=False)   # as r2: no input normalisation
    torch.save(model.state_dict(), path)


def dummy_bank(folder: Path, n: int, ps: int, with_ref: bool, with_cat: bool) -> None:
    """Random uint8 patches in the bank's layout: <split>_lr (ps x ps), _hr and _ref (2ps x 2ps), _cat."""
    rng = np.random.default_rng(0)
    folder.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", n), ("val", n // 2)) if with_cat else (("train", n),):
        np.save(folder / f"{split}_lr.npy", rng.integers(0, 256, (count, ps, ps, 3), dtype=np.uint8))
        np.save(folder / f"{split}_hr.npy", rng.integers(0, 256, (count, 2 * ps, 2 * ps, 3), dtype=np.uint8))
        if with_ref:
            np.save(folder / f"{split}_ref.npy", rng.integers(0, 256, (count, 2 * ps, 2 * ps, 3), dtype=np.uint8))
        if with_cat:
            np.save(folder / f"{split}_cat.npy", rng.integers(0, 3, count).astype(np.uint8))


def check_imports() -> list[tuple[str, bool]]:
    out = []
    for name in SCRIPTS:
        try:
            importlib.import_module(name)
            out.append((f"import {name}", True))
        except Exception as e:                          # noqa: BLE001 - report every failing import
            print(f"  import {name}: {type(e).__name__}: {e}")
            out.append((f"import {name}", False))
    for name in ("hdfyer.pipeline", "hdfyer.digest.model", "hdfyer.digest.engine", "hdfyer.render.finish"):
        try:
            importlib.import_module(name)
            out.append((f"import {name}", True))
        except Exception as e:                          # noqa: BLE001
            print(f"  import {name}: {type(e).__name__}: {e}")
            out.append((f"import {name}", False))
    return out


def check_distill(tmp: Path) -> list[tuple[str, bool]]:
    import distill
    init = tmp / "init.pth"
    tiny_span(init)
    run = tmp / "distill"
    dummy_bank(run / "bank", n=8, ps=distill.PS, with_ref=False, with_cat=True)
    a = argparse.Namespace(out=str(run), init=str(init), steps=2, batch=2, lr=2e-4, edge_weight=0.5, val_every=1, bf16=False)
    distill.stage_train(a)
    log = [json.loads(l) for l in open(run / "train_log.jsonl")]
    steps = [r["step"] for r in log]
    return [("distill: 2 steps ran and validated", steps == [0, 1, 2]),
            ("distill: losses are finite", all(np.isfinite(r["val_l1_levels"]) for r in log)),
            ("distill: final.pth written", (run / "ckpt" / "final.pth").exists())]


def check_qat(tmp: Path) -> list[tuple[str, bool]]:
    import qat
    init = tmp / "init.pth"
    if not init.exists():
        tiny_span(init)
    bank = tmp / "qat_bank"
    dummy_bank(bank, n=8, ps=qat.PS, with_ref=True, with_cat=False)
    test = bank / "test"
    test.mkdir()
    rng = np.random.default_rng(1)
    cv2.imwrite(str(test / "00_lr.png"), rng.integers(0, 256, (40, 48, 3), dtype=np.uint8))       # dummy tensors as PNG
    for kind in ("teacher", "ref"):
        cv2.imwrite(str(test / f"00_{kind}.png"), rng.integers(0, 256, (80, 96, 3), dtype=np.uint8))
    out = tmp / "qat_run"
    a = argparse.Namespace(bank=str(bank), out=str(out), weights=str(init), init="", recalibrate=False, smoke_pages=0,
                           patches_per_page=40, steps=2, batch=2, lr=2e-5, edge_weight=0.5, r2_weight=0.2, calib_batches=1,
                           log_every=1, ckpt_minutes=60, train_minutes=0, progress="", cpu=True, score_pages=0, final="",
                           recipe="exp23", copy_log="")
    gm = qat.stage_train(a)
    n_fq = len(qat.act_fqs(gm))
    scores = qat.stage_score(a)
    best = torch.load(out / "qat_best.pt", map_location="cpu")
    return [("qat: 72 activation fake-quant points (the export's mapping expects 72)", n_fq == 72),
            ("qat: 2 steps ran, checkpoints at step 0 and 2", sorted(c["step"] for c in scores["checkpoints"]) == [0, 2]),
            ("qat: qat_best.pt has folded weights and 72 activation ranges",
             "folded_state" in best and len(best["act_ranges"]) == 72),
            ("qat: scores are finite", all(np.isfinite(c["psnr_vs_r2_finished"]) for c in scores["checkpoints"]))]


def check_finish() -> list[tuple[str, bool]]:
    import finish_targets
    img = np.random.default_rng(2).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    img[:16] = 5                                               # a near-black band: cleaned to pure black
    out = finish_targets.finished(img)
    return [("finish: same shape and dtype", out.shape == img.shape and out.dtype == np.uint8),
            ("finish: near-black cleaned to black", int(out[:12].max()) == 0)]


def checks() -> list[tuple[str, bool]]:
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        return check_imports() + check_finish() + check_distill(tmp) + check_qat(tmp)


def main() -> int:
    results = checks()
    failed = [name for name, ok in results if not ok]
    for name, ok in results:
        print(f"  {'OK  ' if ok else 'FAIL'} {name}")
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
