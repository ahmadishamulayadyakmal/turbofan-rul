Moved to https://github.com/ahmadishamulayadyakmal/industrial-ml-benchmarks/tree/main/turbofan

# Turbofan RUL — Predicting Remaining Useful Life of Jet Engines

When should a jet engine be serviced before it fails? This project predicts
the **Remaining Useful Life (RUL)** of turbofan engines from sensor data, so
maintenance can be scheduled on condition instead of on a fixed calendar.

Data: NASA C-MAPSS Turbofan Engine Degradation Simulation (Saxena & Goebel
2008) — run-to-failure sensor histories of 709 training and 707 test
engines across four subsets (FD001–FD004). US-government work, public domain.
See [`data/README.md`](data/README.md) for the download and
[`docs/REFERENCES.md`](docs/REFERENCES.md) for the citation.

## Headline results (honest evaluation)

The headline metric is the official test set, predicted at each engine's
last observed cycle, plus leave-engines-out (GroupKFold-by-engine)
validation. Random-split numbers are shown only to demonstrate the leakage —
never as the headline.

**Canonical environment: Kaggle.** The headline numbers below are the
Kaggle runs (Notebook 02 session 2026-11-29, Notebook 03 v2 and Notebook 04
v3, 2026-12-02). The same code run locally / on Colab gives slightly
different numbers (see "Local and Colab runs" below) — same conclusions,
different decimals. Notebook 04 asserts that its retrained baseline matches
Notebook 02's saved table in the same environment, so the two baseline
tables cannot drift apart again.

| Subset | Conditions | Best baseline (gradient boosting) | LSTM |
|--------|-----------:|----------------------------------:|-----:|
| FD001 | 1, HPC fault | **17.99** RMSE (XGBoost) | **16.44** |
| FD002 | 6, HPC fault | **31.12** RMSE (XGBoost) | **28.79** |
| FD003 | 1, HPC + fan fault | **18.22** RMSE (XGBoost) | **16.07** |
| FD004 | 6, HPC + fan fault | **30.56** RMSE (XGBoost) | **28.25** |

RMSE in cycles. Full per-model tables, bias, MAE, and the PHM08 asymmetric
score are in Notebook 04; the model card is in
[`docs/model-card.md`](docs/model-card.md).

Three findings matter more than the raw numbers:

1. **Random-split evaluation is leakage, not skill.** On FD001 a random
   row split gives RMSE 4.58 cycles on Kaggle (4.62 locally); grouping by
   engine gives 17.89 (18.66 locally) — the random number flatters the
   error by ~75% because neighbouring cycles of the same engine leak the
   answer.
2. **Operating conditions dominate.** FD002/FD004 (six regimes) score ~31
   vs ~18 on FD001/FD003, and raw sensor–RUL correlation collapses there
   (best |r| ≈ 0.08 vs 0.70 on FD001): the sensor value is set by the
   regime, not by degradation. Models must see the operating settings.
3. **The models under-predict RUL on multi-regime subsets** — bias per
   model, Kaggle (mean predicted − true, cycles): FD002 HistGB −8.48,
   LightGBM −8.67, XGBoost −8.22, LSTM −9.37; FD004 HistGB −6.53,
   LightGBM −6.99, XGBoost −6.54, LSTM −6.48. They call failure too early
   when the regime varies. FD001/FD003 bias is small (HistGB +1.47 /
   +3.36; LSTM −1.78 / −1.02).
4. **The biggest errors are on long remaining life.** LSTM error by
   true-RUL bin (Kaggle v2 predictions): 0–25 cycles RMSE 5.9, 100+ cycles
   RMSE 37.2 (bias −26.6). Training targets are capped at 125 cycles, so
   the model rarely predicts above ~125 — accurate near failure,
   conservative far from it. The PHM08 asymmetric score agrees with RMSE
   on every subset (LSTM wins all four: e.g. FD002 PHM08 16,285 vs
   44,598 for the HistGB baseline).

## Local and Colab runs (same code, second environment)

- **Baseline, local run (2026-11-30):** best test RMSE per subset FD001
  17.85 (HistGB), FD002 31.12 (XGBoost), FD003 17.97 (LightGBM), FD004
  30.56 (XGBoost); GroupKFold FD001 HistGB 18.66 (Kaggle: 17.89).
  The local-vs-Kaggle gap is an environment difference (scikit-learn
  version), not a code difference — identical code, identical data.
- **LSTM, Colab T4 run (2026-11-30):** test RMSE 16.44 / 27.94 / 16.07 /
  28.08; bias −1.78 / −8.37 / −1.02 / −7.31. Close to the Kaggle v2
  numbers (28.79 / 28.25 on FD002/FD004).
- **Run-to-run variability (Kaggle NB03 v1, 2026-11-29):** the first
  Kaggle run of the same fixed Notebook 03 collapsed to near-mean
  predictions on FD002/FD004 (test RMSE 53.78 / 54.55, validation RMSE
  ≈ 41.8 — the target's own standard deviation). The v2 re-run from the
  same code converged properly (28.79 / 28.25). LSTM training on the
  multi-regime subsets is sensitive to the run (GPU nondeterminism); v2
  is the canonical Kaggle run and v1 is superseded, not hidden — both
  session logs are on record.

## GroupKFold reconciliation

Three different FD001 HistGB GroupKFold numbers circulated in earlier
versions of this repo; here is what each one was:

- **18.66** — Notebook 02, local run (scikit-learn 1.9.1). Still the
  local number; reproduced by Notebook 04's local run.
- **18.52** — old Notebook 04, local run with *different* HistGB
  hyperparameters (200 iterations, lr 0.05 instead of Notebook 02's
  150 / 0.08). Superseded: Notebook 04 now uses Notebook 02's exact
  configuration and asserts agreement with its table.
- **17.89** — Notebook 02, Kaggle session (and Notebook 04 v3 on Kaggle).
  **This is the official number**: same code, same data, Kaggle
  environment — the canonical environment for this project's headline.

## Notebooks

| Notebook | What it does |
|----------|--------------|
| [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Subset inventory, operating conditions, constant sensors, RUL distributions, sensor–RUL correlation. |
| [`02_baseline.ipynb`](notebooks/02_baseline.ipynb) | Window-30 rolling features + HistGB / LightGBM / XGBoost; model selection by GroupKFold-by-engine; official-test evaluation; random-split leakage demo. |
| [`03_lstm.ipynb`](notebooks/03_lstm.ipynb) | 2-layer LSTM on windowed sequences (PyTorch); sensors standardised per operating regime (the step that makes it work on FD002/FD004 — see the notebook's Findings); saves test predictions to `outputs/`. Canonical run is Kaggle T4 v2; a Colab T4 run of the same code is recorded above. |
| [`04_honest_evaluation.ipynb`](notebooks/04_honest_evaluation.ipynb) | Headline comparison (baseline vs LSTM), leave-engines-out CV per subset, PHM08 asymmetric score, failure analysis. Retrains the baseline with Notebook 02's exact configuration and asserts the test RMSE matches Notebook 02's saved table. |

Each notebook is self-contained: it finds the data on the Kaggle input
mount (`behrad3d/nasa-cmaps`) or in a local `data/` folder, and otherwise
downloads the NASA archive and verifies its SHA-256. No data files are
committed to this repository.

## Kaggle

Canonical kernels (all private, user `ahmadishamul`):

- 01 EDA: https://www.kaggle.com/code/ahmadishamul/turbofan-rul-01-exploratory-data-analysis
- 02 baseline: https://www.kaggle.com/code/ahmadishamul/turbofan-rul-02-gradient-boosting-baseline — CPU, COMPLETE (session 2026-11-29)
- 03 LSTM (GPU): https://www.kaggle.com/code/ahmadishamul/turbofan-rul-03-lstm-fixed-windows — **v2 COMPLETE 2026-12-02** (the canonical LSTM run; ~120 s T4)
- 04 honest evaluation: https://www.kaggle.com/code/ahmadishamul/turbofan-rul-04-honest-evaluation-v2 — **v3 COMPLETE 2026-12-02** (CPU; reads dataset v2)
- Dataset `turbofan-rul-outputs` (v2, 2026-12-02): https://www.kaggle.com/datasets/ahmadishamul/turbofan-rul-outputs — both files are **Kaggle session outputs**, not local files: `02_baseline_results.csv` from the NB02 session, `03_lstm_test_predictions.csv` from the NB03 v2 session. v1 mistakenly stored the local/Colab tables. Session copies are also kept in this repo under `outputs/kaggle/`.

Superseded kernels (kept on Kaggle; do not use — deletion via the API is
not possible):

- `02-gradient-boosting-baseline-turbofan-rul` — duplicate Notebook 02,
  FAILED (FileNotFoundError: the dataset was not mounted; the loader at
  the time only looked under `/kaggle/input/<slug>/`). The canonical
  slug is `turbofan-rul-02-gradient-boosting-baseline`; the current
  loader checks `/kaggle/input/datasets/<owner>/<slug>/` first.
- `turbofan-rul-03-lstm-sequence-model` — old Notebook 03, FAILED
  (ValueError: prediction/ground-truth shape mismatch, 253 vs 259 rows
  on FD002 — short test engines got no prediction). Fixed by
  zero-padding short engines in `fixed-windows`; superseded by it.
- NB03 v1 (`fixed-windows`, 2026-11-29) — ran to completion but collapsed
  to near-mean predictions on FD002/FD004 (53.78 / 54.55); superseded by
  v2 (28.79 / 28.25). See "Run-to-run variability" above.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# download the data (see data/README.md) or let the notebooks download it
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb
```

Notebook 03 trains on GPU by default; set `TURBOFAN_SMOKE=1` for a fast
2-epoch FD001-only smoke run on CPU.

## Licence

Code: MIT. Data: NASA C-MAPSS, public domain (US-government work).
