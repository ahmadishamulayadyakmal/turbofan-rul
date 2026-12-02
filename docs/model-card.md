# Model card — Turbofan RUL

## What this is

A regression model that predicts the **Remaining Useful Life (RUL)** of a
turbofan engine, in cycles, from its sensor history and operating settings.
Intended use: condition-based maintenance scheduling — deciding *when* an
engine should be serviced before it fails. Not a safety-critical
certification tool; a decision-support model evaluated on simulated data.

## Data

NASA C-MAPSS Turbofan Engine Degradation Simulation (Saxena & Goebel 2008),
NASA Prognostics Data Repository. US-government work, public domain.
160,359 training rows (709 engines) and 108,897 test rows (707 engines),
four subsets:

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|--------|--------------:|-------------:|---------------------:|-------------|
| FD001 | 100 | 100 | 1 (sea level) | HPC degradation |
| FD002 | 260 | 259 | 6 | HPC degradation |
| FD003 | 100 | 100 | 1 (sea level) | HPC + fan degradation |
| FD004 | 249 | 248 | 6 | HPC + fan degradation |

Each row: engine id, cycle, 3 operating settings, 21 sensor readings.
Training trajectories run to failure; test trajectories are truncated and
the true RUL at the last observed cycle is given in `RUL_FD00X.txt`.
SHA-256 of `train_FD001.txt` verified against the published value
(`963b5e…d2de0f8`). No missing values. Note: the bundled readme swaps the
FD004 train/test engine counts (248/249); the files contain 249 train and
248 test engines.

## Models

- **Baseline (Notebook 02):** window-30 rolling statistics (mean/std/min/max
  + current values) over the non-constant sensors plus operating settings;
  HistGradientBoosting / LightGBM / XGBoost. RUL capped at 125 cycles
  (piecewise-linear, standard in the C-MAPSS literature).
- **Sequence model (Notebook 03):** 2-layer LSTM (hidden 64, dropout 0.2),
  window 30 stride 1, Adam lr 1e-3, batch 256; 50/30/50/30 epochs for
  FD001–FD004. Sensors standardised **per operating regime** (regime =
  rounded operating settings, train-defined; 1 regime on FD001/FD003, 6 on
  FD002/FD004) — without this the LSTM collapses to the mean RUL on the
  multi-regime subsets. Canonical run is Kaggle T4 v2 (2026-12-02, ~120 s);
  a Colab T4 run of the same code (2026-11-30) gave 16.44 / 27.94 / 16.07 /
  28.08. Short test engines (< 30 cycles) are zero-padded so every engine
  gets a prediction.

## Evaluation (headline — official test, last cycle; Kaggle)

| Subset | Baseline (best) | LSTM | Baseline bias | LSTM bias |
|--------|----------------:|-----:|--------------:|----------:|
| FD001 | 17.99 (XGBoost) | 16.44 | +2.10 | −1.78 |
| FD002 | 31.12 (XGBoost) | 28.79 | −8.22 | −9.37 |
| FD003 | 18.22 (XGBoost) | 16.07 | +2.73 | −1.02 |
| FD004 | 30.56 (XGBoost) | 28.25 | −6.54 | −6.48 |

RMSE in cycles; bias = mean(predicted − true). "Baseline bias" is the bias
of the best-baseline model for that subset (XGBoost on all four subsets on
Kaggle). Per-model Kaggle bias: HistGB +1.47 / −8.48 / +3.36 / −6.53,
LightGBM +1.88 / −8.67 / +3.26 / −6.99, XGBoost +2.10 / −8.22 / +2.73 /
−6.54 (FD001–FD004). Full tables (MAE, per-model RMSE, PHM08 asymmetric
score, leave-engines-out CV) are in Notebook 04; the Kaggle session files
are in `outputs/kaggle/`.

**Validation method.** Model selection by 5-fold GroupKFold-by-engine on
FD001 (Kaggle: HistGB 17.89, LightGBM 17.84, XGBoost 17.83; local run:
18.66 / 18.56 / 18.14 — the local-vs-Kaggle gap is a scikit-learn version
difference, identical code and data). The official number is the Kaggle
one, 17.89 for HistGB. An earlier Notebook 04 value of 18.52 came from
different HistGB hyperparameters (200 iterations, lr 0.05); Notebook 04
now uses Notebook 02's exact configuration (150 / 0.08) and asserts its
test RMSE matches Notebook 02's saved table. A random row split on the
same data gives RMSE 4.58 on Kaggle (4.62 locally) — a ~75% flatter error
caused by leakage from neighbouring cycles of the same engine — and is
never used as a headline number.

**Run-to-run variability.** The first Kaggle run of Notebook 03 (v1,
2026-11-29) collapsed to near-mean predictions on FD002/FD004 (test RMSE
53.78 / 54.55, validation RMSE ≈ 41.8, the target's own standard
deviation). The v2 re-run from the same code converged properly (28.79 /
28.25). LSTM training on the multi-regime subsets is sensitive to the run
(GPU nondeterminism); v2 is the canonical Kaggle run, v1 is superseded
and documented, not hidden.

## Limitations

- FD002/FD004 (six operating conditions) are much harder (RMSE ~28–31 vs
  ~16–18); raw sensor–RUL correlation collapses there because the
  operating regime dominates the sensor values. The models systematically
  under-predict RUL on those subsets (bias −6.5 to −9.4 cycles per model,
  Kaggle).
- Simulated data: sensor noise and fault evolution come from the C-MAPSS
  simulator, not from a real fleet; transfer to real engines is untested.
- Several sensors are constant within a subset (FD001: s1, s5, s10, s16, s18,
  s19) and are dropped; the model cannot use information those channels
  would carry on other engine types.
- RUL is capped at 125 cycles for training; predictions above the cap are
  not meaningful. This shows up directly in the failure analysis (Kaggle
  v2 predictions): LSTM error on true RUL 100+ is RMSE 37.2 with bias
  −26.6 (all 10 worst predictions are FD002/FD004 engines with true RUL
  151–195, predicted 52–114). The model is most accurate near failure
  (RUL 0–25: RMSE 5.9) and conservative far from it.

## Reproducibility

- Notebooks 01–02 verified locally (executed, 0 errors) and reproduced on
  Kaggle CPU (NB02 session 2026-11-29, COMPLETE); Notebook 03 executed in
  full on Colab T4 (executed notebook in the repo, 0 errors), smoke-verified
  locally, and re-run on Kaggle T4 as v2 (COMPLETE 2026-12-02, the
  canonical run); Notebook 04's new baseline cross-check verified locally
  on FD001 (GroupKFold 18.66 reproduced, assert passed) and the full
  notebook executed end-to-end on Kaggle CPU as v3 (COMPLETE 2026-12-02,
  reads dataset v2).
- Dataset `ahmadishamul/turbofan-rul-outputs` v2 (2026-12-02) holds the
  Kaggle session outputs (`02_baseline_results.csv` from the NB02 session,
  `03_lstm_test_predictions.csv` from the NB03 v2 session); v1 mistakenly
  stored local/Colab tables. Copies in this repo: `outputs/kaggle/`.
- The `outputs/` CSVs at repo root are the Kaggle v2 session tables
  (canonical, matching the headline numbers in this card):
  `03_lstm_test_predictions.csv` from the NB03 v2 session and
  `04_honest_evaluation.csv` from the NB04 v3 session (synced 2026-12-02).
  `02_baseline_results.csv` at root is still the local/Colab-run table; its
  Kaggle-session copy is in `outputs/kaggle/`. The superseded local tables
  are preserved in git history (commit 7cda077f).
- Data download: `data/README.md`. Requirements: `requirements.txt`
  (includes `jupyter` and `nbconvert`).
