# Turbofan RUL — Predicting Remaining Useful Life of Jet Engines

When should a jet engine be serviced before it fails? This project predicts
the **Remaining Useful Life (RUL)** of turbofan engines from sensor data, so
maintenance can be scheduled on condition instead of on a fixed calendar.

Data: NASA C-MAPSS Turbofan Engine Degradation Simulation (Saxena & Goebel
2008) — run-to-failure sensor histories of 708 training and 707 test
engines across four subsets (FD001–FD004). US-government work, public domain.
See [`data/README.md`](data/README.md) for the download and
[`docs/REFERENCES.md`](docs/REFERENCES.md) for the citation.

## Headline results (honest evaluation)

The headline metric is the official test set, predicted at each engine's
last observed cycle, plus leave-engines-out (GroupKFold-by-engine)
validation. Random-split numbers are shown only to demonstrate the leakage —
never as the headline.

| Subset | Conditions | Best baseline (gradient boosting) | LSTM |
|--------|-----------:|----------------------------------:|-----:|
| FD001 | 1, HPC fault | **17.85** RMSE (HistGB) | **16.44** |
| FD002 | 6, HPC fault | **31.12** RMSE (XGBoost) | **27.94** |
| FD003 | 1, HPC + fan fault | **17.97** RMSE (LightGBM) | **16.07** |
| FD004 | 6, HPC + fan fault | **30.56** RMSE (XGBoost) | **28.08** |

RMSE in cycles. Full per-model tables, bias, MAE, and the PHM08 asymmetric
score are in Notebook 04; the model card is in
[`docs/model-card.md`](docs/model-card.md).

Three findings matter more than the raw numbers:

1. **Random-split evaluation is leakage, not skill.** On FD001 a random
   row split gives RMSE 4.62 cycles; grouping by engine gives 18.66 — the
   random number flatters the error by 75% because neighbouring cycles of
   the same engine leak the answer.
2. **Operating conditions dominate.** FD002/FD004 (six regimes) score ~31
   vs ~18 on FD001/FD003, and raw sensor–RUL correlation collapses there
   (best |r| ≈ 0.08 vs 0.70 on FD001): the sensor value is set by the
   regime, not by degradation. Models must see the operating settings.
3. **The models under-predict RUL on multi-regime subsets** (bias −8.3 on
   FD002, −6.4 on FD004): they call failure too early when the regime
   varies. FD001/FD003 bias is small (+1.7 / +2.9).
4. **The biggest errors are on long remaining life.** LSTM error by
   true-RUL bin: 0–25 cycles RMSE 5.4, 100+ cycles RMSE 36.3 (bias −26.1).
   Training targets are capped at 125 cycles, so the model rarely predicts
   above ~125 — accurate near failure, conservative far from it. The
   PHM08 asymmetric score agrees with RMSE on every subset (LSTM wins
   all four).

## Notebooks

| Notebook | What it does |
|----------|--------------|
| [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Subset inventory, operating conditions, constant sensors, RUL distributions, sensor–RUL correlation. |
| [`02_baseline.ipynb`](notebooks/02_baseline.ipynb) | Window-30 rolling features + HistGB / LightGBM / XGBoost; model selection by GroupKFold-by-engine; official-test evaluation; random-split leakage demo. |
| [`03_lstm.ipynb`](notebooks/03_lstm.ipynb) | 2-layer LSTM on windowed sequences (PyTorch), trained on Colab T4; sensors standardised per operating regime (the step that makes it work on FD002/FD004 — see the notebook's Findings); saves test predictions to `outputs/`. |
| [`04_honest_evaluation.ipynb`](notebooks/04_honest_evaluation.ipynb) | Headline comparison (baseline vs LSTM), leave-engines-out CV per subset, PHM08 asymmetric score, failure analysis. |

Each notebook is self-contained: it finds the data on the Kaggle input
mount (`behrad3d/nasa-cmaps`) or in a local `data/` folder, and otherwise
downloads the NASA archive and verifies its SHA-256. No data files are
committed to this repository.

## Kaggle

- 01 EDA: https://www.kaggle.com/code/ahmadishamul/turbofan-rul-01-exploratory-data-analysis
- 02 baseline: https://www.kaggle.com/code/ahmadishamul/turbofan-rul-02-gradient-boosting-baseline
- 03 LSTM (GPU): https://www.kaggle.com/code/ahmadishamul/turbofan-rul-03-lstm-fixed-windows — pushed; the Kaggle GPU queue did not pick it up during this build (sessions waited for a worker), so the LSTM was trained on a Colab T4 instead (same code, same data, ~0.4 compute units) and the Kaggle run stands as a pending reproduction.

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
