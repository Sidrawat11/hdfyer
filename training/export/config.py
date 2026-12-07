"""Where the export scripts find things. Nothing here points at a particular machine: every path comes from an
environment variable, with a default inside training/.

    HDFYER_WEIGHTS     the 2x SPAN S checkpoint to export (spandrel-loadable .pth)   default training/models/hdfyer-2x-s-r2.pth
    HDFYER_DATA        the data folder (see training/README.md, "Data layout")      default training/data
                       calibration pages: $HDFYER_DATA/pages/train/   check crops: $HDFYER_DATA/pages/test/
    HDFYER_MODELS_OUT  where .tflite files and manifests are written                default training/outputs/models
"""
import os
from pathlib import Path

import cv2

TRAINING_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = Path(os.environ.get("HDFYER_WEIGHTS", TRAINING_ROOT / "models" / "hdfyer-2x-s-r2.pth"))
DATA = Path(os.environ.get("HDFYER_DATA", TRAINING_ROOT / "data"))
TRAIN_PAGES = DATA / "pages" / "train"     # calibration only ever reads training pages
TEST_PAGES = DATA / "pages" / "test"       # numerics checks read held-out pages, never used for calibration
MODELS_OUT = Path(os.environ.get("HDFYER_MODELS_OUT", TRAINING_ROOT / "outputs" / "models"))
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")


def page_files(folder: Path) -> list[Path]:
    """The image files of a page folder, in name order."""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT) if folder.is_dir() else []


def read_pages(folder: Path):
    """Yields (name, BGR image) for every decodable page in a folder, in name order."""
    for p in page_files(folder):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            yield p.name, img


def check():
    """Fails early, with the variable to set, if the weights are not where config says."""
    if not WEIGHTS.exists():
        raise SystemExit(f"not found: {WEIGHTS}. Set HDFYER_WEIGHTS to the checkpoint to export.")
