# Data

The data files are **not** committed to this repository. Download them from
the NASA Prognostics Data Repository — no login required:

- Direct download (12.4 MB zip):
  https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip
- Repository page:
  https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- Kaggle mirror (same files): https://www.kaggle.com/datasets/behrad3d/nasa-cmaps

Unzip `CMAPSSData.zip` from the archive into this folder so it contains
`train_FD001.txt` … `train_FD004.txt`, `test_FD001.txt` … `test_FD004.txt`,
`RUL_FD001.txt` … `RUL_FD004.txt` and `readme.txt`. The notebooks find the
files automatically; if they cannot, they download and verify the archive
themselves (SHA-256 of `train_FD001.txt`:
`963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8`).

## Verified contents (checked 2026-11-30 from the downloaded files)

| Subset | Train engines | Train rows | Test engines | Test rows | Conditions | Fault modes |
|--------|--------------:|-----------:|-------------:|----------:|------------|-------------|
| FD001 | 100 | 20,631 | 100 | 13,096 | 1 (sea level) | HPC degradation |
| FD002 | 260 | 53,759 | 259 | 33,991 | 6 | HPC degradation |
| FD003 | 100 | 24,720 | 100 | 16,596 | 1 (sea level) | HPC + fan degradation |
| FD004 | 249 | 61,249 | 248 | 41,214 | 6 | HPC + fan degradation |

Note: the bundled `readme.txt` swaps the FD004 train/test counts (248/249);
the files themselves contain 249 training and 248 test engines.

## License

US-government work (NASA), public domain. The Kaggle mirror is marked CC0.
Please cite Saxena & Goebel (2008) — see `docs/REFERENCES.md`.
