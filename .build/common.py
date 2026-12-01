"""Shared builders for the turbofan-rul notebooks.

Each notebook is self-contained (it runs on Kaggle, in Colab, or locally
without the repository) so the data-loader block is injected verbatim into
every notebook's setup cell. The same loader also lives in src/load_data.py
for local reuse.
"""
import nbformat as nbf

LOADER_CODE = '''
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
RUL_CAP = 125  # piecewise-linear RUL cap, standard in the C-MAPSS literature


def _find_train(root):
    """Directory under root that holds train_FD001.txt (recursive)."""
    root = Path(root)
    if (root / "train_FD001.txt").exists():
        return root
    hits = sorted(root.rglob("train_FD001.txt"))
    return hits[0].parent if hits else None


def _unzip_to(zip_path, tag):
    """Extract a zip into a writable folder (cwd/data/<tag>) and return the
    directory holding train_FD001.txt, or None. The Kaggle input mount is
    read-only, so extraction always goes to the working directory. The NASA
    archive nests its data zip one folder deep, so a nested zip is extracted
    as well."""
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
    """Locate the C-MAPSS txt files.

    Order: explicit TURBOFAN_DATA env var, Kaggle input mount, local
    data/cmapss next to the notebook or the repo root, then download the
    NASA zip and verify it. The Kaggle mirror ships the files inside a zip
    and the NASA archive nests its zip one folder deep, so every step
    searches recursively. Returns a Path holding train_FD001.txt etc.
    """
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
    # Fall back to downloading the NASA archive (public domain data).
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
    train = pd.read_csv(d / f"train_{fd}.txt", sep=r"\\s+", header=None, names=COLUMNS)
    test = pd.read_csv(d / f"test_{fd}.txt", sep=r"\\s+", header=None, names=COLUMNS)
    rul = pd.read_csv(d / f"RUL_{fd}.txt", sep=r"\\s+", header=None, names=["rul"])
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
'''

SETUP_NOTE = (
    "Setup: imports, the data loader, and the RUL definition. The loader first "
    "looks for the files on the Kaggle input mount (`behrad3d/nasa-cmaps`) or in "
    "a local `data/` folder; if it finds neither, it downloads the NASA archive "
    "and verifies its SHA-256. No data files are committed to the repository."
)


def new_notebook(title):
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    }
    nb.cells.append(nbf.v4.new_markdown_cell(f"# {title}"))
    return nb


def md(nb, text):
    nb.cells.append(nbf.v4.new_markdown_cell(text))


def code(nb, text):
    nb.cells.append(nbf.v4.new_code_cell(text))


def setup_cell(nb):
    md(nb, "## Setup\n\n" + SETUP_NOTE)
    code(nb, LOADER_CODE.strip() + "\n\nDATA_DIR = find_data_dir()\nprint('Data dir:', DATA_DIR)")
