"""Data loading for NASA C-MAPSS turbofan degradation data.

Same loader as the setup cell of every notebook (notebooks are self-contained
so they also run on Kaggle / in Colab). Kept here for local reuse.
"""
import hashlib
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

NASA_ZIP_URL = ("https://phm-datasets.s3.amazonaws.com/NASA/"
                "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip")
TRAIN_FD001_SHA256 = "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8"
COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
RUL_CAP = 125


def _find_train(root):
    """Directory under root that holds train_FD001.txt (recursive)."""
    root = Path(root)
    if (root / "train_FD001.txt").exists():
        return root
    hits = sorted(root.rglob("train_FD001.txt"))
    return hits[0].parent if hits else None


def _unzip_to(zip_path, tag):
    """Extract a zip into a writable folder (cwd/data/<tag>) and return the
    directory holding train_FD001.txt, or None. Handles a nested data zip
    (the NASA archive nests CMAPSSData.zip one folder deep)."""
    dest = Path.cwd() / "data" / tag
    found = _find_train(dest)
    if found:
        return found
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    found = _find_train(dest)
    if found:
        return found
    for inner in sorted(dest.rglob("*.zip")):
        with zipfile.ZipFile(inner) as zf:
            zf.extractall(dest / "inner")
        found = _find_train(dest / "inner")
        if found:
            return found
    return None


def find_data_dir():
    candidates = []
    if os.environ.get("TURBOFAN_DATA"):
        candidates.append(Path(os.environ["TURBOFAN_DATA"]))
    candidates += [
        Path("/kaggle/input/datasets/behrad3d/nasa-cmaps"),
        Path("/kaggle/input/nasa-cmaps"),
        Path.cwd() / "data" / "cmapss",
        Path.cwd().parent / "data" / "cmapss",
        Path.cwd() / "data",
        Path.cwd().parent / "data",
        Path("/home/hatch/workspace/turbofan-rul/data/cmapss"),
    ]
    for cand in candidates:
        if not cand.exists():
            continue
        found = _find_train(cand)
        if found:
            return found
        for z in sorted(cand.glob("*.zip")) + sorted(cand.glob("*/*.zip")):
            found = _unzip_to(z, "cmapss_unzipped")
            if found:
                return found
    dl = Path.cwd() / "data" / "cmapss_download"
    dl.mkdir(parents=True, exist_ok=True)
    zip_path = dl / "cmapss.zip"
    if not zip_path.exists():
        print("Downloading NASA C-MAPSS archive ...")
        urllib.request.urlretrieve(NASA_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dl)
    found = _find_train(dl)
    if found is None:
        inner = sorted(dl.rglob("CMAPSSData.zip"))
        if inner:
            found = _unzip_to(inner[0], "cmapss")
    if found is None:
        raise FileNotFoundError("train_FD001.txt not found in the NASA archive")
    h = hashlib.sha256((found / "train_FD001.txt").read_bytes()).hexdigest()
    assert h == TRAIN_FD001_SHA256, f"train_FD001.txt sha256 mismatch: {h}"
    print("Downloaded archive verified (train_FD001.txt sha256 matches).")
    return found


def load_subset(fd, data_dir=None):
    """Load one subset. Returns (train_df, test_df, test_rul)."""
    d = Path(data_dir) if data_dir else find_data_dir()
    train = pd.read_csv(d / f"train_{fd}.txt", sep=r"\s+", header=None, names=COLUMNS)
    test = pd.read_csv(d / f"test_{fd}.txt", sep=r"\s+", header=None, names=COLUMNS)
    rul = pd.read_csv(d / f"RUL_{fd}.txt", sep=r"\s+", header=None, names=["rul"])
    return train, test, rul["rul"]


def add_rul(train):
    """True RUL for training trajectories (they run to failure)."""
    train = train.copy()
    max_cycle = train.groupby("unit")["cycle"].transform("max")
    train["rul"] = max_cycle - train["cycle"]
    return train


def clip_rul(rul, cap=RUL_CAP):
    """Piecewise-linear RUL cap: healthy engines all look the same."""
    return np.minimum(rul, cap)
