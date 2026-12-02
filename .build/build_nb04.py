"""Build notebooks/04_honest_evaluation.ipynb — grouped validation, head-to-head."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import code, md, new_notebook, setup_cell
import nbformat as nbf

nb = new_notebook("04 — Honest Evaluation: Leave-Engines-Out, Baseline vs LSTM")

md(nb, """## Case

A model that has seen an engine's own history will always look good on that
engine. The only number that matters for maintenance is the error on engines
the model has **never seen**. This notebook is the headline evaluation:

- **Leave-engines-out:** 5-fold GroupKFold by engine on the training data.
- **Official test:** RUL at the last cycle of each test engine, ground truth
  from `RUL_FD00X.txt`.
- **Head-to-head:** the gradient-boosting baseline (Notebook 02) vs the LSTM
  (Notebook 03), same protocol, same subsets.
- **PHM08 score:** the asymmetric score from the original PHM08 competition —
  predicting failure *late* (overestimating RUL) is penalised more than
  predicting it early, because a late prediction means a missed maintenance
  window.

Random-split numbers are shown once more, only as a reminder of the gap.""")

setup_cell(nb)

md(nb, "## 1. Shared feature builder (same as Notebook 02)")
code(nb, '''from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

WINDOW = 30


def non_constant_sensors(train, tol=1e-6):
    sensors = [f"s{i}" for i in range(1, 22)]
    std = train[sensors].std()
    return [s for s in sensors if std[s] > tol]


def build_features(df, sensors, window=WINDOW):
    df = df.sort_values(["unit", "cycle"]).copy()
    feats = [df[["unit", "cycle"]].copy()]
    rolled = (
        df.groupby("unit")[sensors]
        .rolling(window, min_periods=1)
        .agg(["mean", "std", "min", "max"])
    )
    rolled.columns = [f"{s}_{stat}" for s, stat in rolled.columns]
    rolled = rolled.reset_index(level=0, drop=True).reset_index(drop=True)
    feats.append(rolled)
    feats.append(df[sensors].reset_index(drop=True).add_suffix("_now"))
    feats.append(df[["op1", "op2", "op3"]].reset_index(drop=True))
    return pd.concat(feats, axis=1).fillna(0.0)


def phm08_score(err):
    """Asymmetric PHM08 score; err = predicted - true RUL. Lower is better."""
    err = np.asarray(err, dtype=float)
    return float(np.sum(np.where(err < 0, np.exp(-err / 13.0) - 1,
                                 np.exp(err / 10.0) - 1)))


def rmse_mae(err):
    err = np.asarray(err, dtype=float)
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))''')

md(nb, "## 2. Baseline, leave-engines-out (train) + official test")
code(nb, '''baseline_rows = []
for fd in SUBSETS:
    tr, te, rul = load_subset(fd, DATA_DIR)
    tr = add_rul(tr)
    sensors = non_constant_sensors(tr)
    Xtr = build_features(tr, sensors)
    ytr = clip_rul(tr["rul"].values)
    groups = tr["unit"].values
    # SAME HistGB configuration as Notebook 02 (150 iterations, lr 0.08):
    # Notebook 04 used to retrain with different hyperparameters (200/0.05),
    # which is why its baseline table disagreed with 02_baseline_results.csv.
    # With identical hyperparameters the two tables must agree in the same
    # environment; the cross-check below asserts it.
    model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08,
                                          max_leaf_nodes=63, random_state=0)
    cv_pred = cross_val_predict(model, Xtr.drop(columns=["unit", "cycle"]), ytr,
                                groups=groups, cv=GroupKFold(5), n_jobs=1)
    cv_rmse, cv_mae = rmse_mae(cv_pred - ytr)
    Xte = build_features(te, sensors)
    model.fit(Xtr.drop(columns=["unit", "cycle"]), ytr)
    last_idx = te.groupby("unit")["cycle"].idxmax()
    # Positional indexing: test rows are in file order and Xte preserves it,
    # and te's index is a RangeIndex, so labels are positions.
    pred_all = model.predict(Xte.drop(columns=["unit", "cycle"]))
    pred_last = np.clip(pred_all[last_idx.values], 0, None)
    err = pred_last - rul.values
    t_rmse, t_mae = rmse_mae(err)
    baseline_rows.append({
        "subset": fd, "model": "HistGB baseline",
        "leave-engines-out RMSE (train)": round(cv_rmse, 2),
        "test RMSE": round(t_rmse, 2), "test MAE": round(t_mae, 2),
        "test PHM08 score": round(phm08_score(err), 1),
    })
    print(f"{fd} baseline: leave-engines-out RMSE={cv_rmse:.2f} | "
          f"test RMSE={t_rmse:.2f} MAE={t_mae:.2f} PHM08={phm08_score(err):.1f}")
base = pd.DataFrame(baseline_rows)
# Cross-check against Notebook 02's saved baseline table (same environment,
# same HistGB configuration, so test RMSE must match). On Kaggle this reads
# the session-output file from the turbofan-rul-outputs dataset (v2); locally
# it reads outputs/02_baseline_results.csv.
from pathlib import Path as _P2
cands02 = [_P2("02_baseline_results.csv"),
           _P2("outputs/02_baseline_results.csv"),
           _P2("../outputs/02_baseline_results.csv"),
           _P2("/kaggle/input/datasets/ahmadishamul/turbofan-rul-outputs/02_baseline_results.csv"),
           _P2("/kaggle/input/turbofan-rul-outputs/02_baseline_results.csv")]
p02 = next((c for c in cands02 if c.exists()), None)
assert p02 is not None, "02_baseline_results.csv not found (run Notebook 02 first)"
nb02 = pd.read_csv(p02)
print("Baseline table loaded from", p02)
for _, r in base.iterrows():
    ref = nb02[(nb02["subset"] == r["subset"]) & (nb02["model"] == "HistGB")]["rmse"].iloc[0]
    assert abs(r["test RMSE"] - ref) < 0.05, (r["subset"], r["test RMSE"], ref)
print("Baseline test RMSE matches Notebook 02's table (HistGB, within 0.05).")
base''')

md(nb, "## 3. LSTM test predictions (from Notebook 03)")
code(nb, '''from pathlib import Path as _P
cands = [_P("03_lstm_test_predictions.csv"),
         _P("outputs/03_lstm_test_predictions.csv"),
         _P("../outputs/03_lstm_test_predictions.csv"),
         _P("/kaggle/input/datasets/ahmadishamul/turbofan-rul-outputs/03_lstm_test_predictions.csv"),
         _P("/kaggle/input/turbofan-rul-outputs/03_lstm_test_predictions.csv")]
lstm_path = next((c for c in cands if c.exists()), None)
assert lstm_path is not None, ("Run Notebook 03 first — "
    "03_lstm_test_predictions.csv not found in cwd or outputs/.")
lstm = pd.read_csv(lstm_path)
print("LSTM predictions loaded from", lstm_path, "— rows:", len(lstm))
lstm_rows = []
for fd in SUBSETS:
    sub = lstm[lstm["subset"] == fd]
    if len(sub) == 0:
        print(f"{fd}: no LSTM predictions (smoke run?) — skipped")
        continue
    err = sub["pred_rul"].values - sub["true_rul"].values
    t_rmse, t_mae = rmse_mae(err)
    lstm_rows.append({
        "subset": fd, "model": "LSTM",
        "leave-engines-out RMSE (train)": np.nan,
        "test RMSE": round(t_rmse, 2), "test MAE": round(t_mae, 2),
        "test PHM08 score": round(phm08_score(err), 1),
    })
    print(f"{fd} LSTM: test RMSE={t_rmse:.2f} MAE={t_mae:.2f} PHM08={phm08_score(err):.1f}")
lstm_tab = pd.DataFrame(lstm_rows)
lstm_tab''')

md(nb, "## 4. Head-to-head (headline table)")
code(nb, '''head = pd.concat([base, lstm_tab], ignore_index=True)
head = head.sort_values(["subset", "model"])
head.to_csv("04_honest_evaluation.csv", index=False)
head''')

md(nb, """## 5. Failure analysis: where do the errors live?

Two questions: does the model fail early in life (when RUL is large and the
engine still looks healthy) or late (near failure, when it matters most)?
And on FD002/FD004, does error depend on operating condition?""")

code(nb, '''import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

lstm["err"] = lstm["pred_rul"] - lstm["true_rul"]
lstm["rul_bin"] = pd.cut(lstm["true_rul"], bins=[0, 25, 50, 100, 200],
                         labels=["0–25", "25–50", "50–100", "100+"])
print("LSTM absolute error by true-RUL bin (cycles):")
print(lstm.groupby("rul_bin", observed=True)["err"].agg(
    ["count", lambda s: round(np.sqrt(np.mean(s ** 2)), 1),
     lambda s: round(s.mean(), 1)]).rename(
    columns={"<lambda_0>": "RMSE", "<lambda_1>": "bias"}))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].scatter(lstm["true_rul"], lstm["pred_rul"], s=8, alpha=0.5)
axes[0].plot([0, 200], [0, 200], "r--", lw=1)
axes[0].set_xlabel("True RUL (cycles)")
axes[0].set_ylabel("Predicted RUL (cycles)")
axes[0].set_title("LSTM: predicted vs true RUL (all subsets)")
worst = lstm.reindex(lstm["err"].abs().sort_values(ascending=False).index).head(10)
print("\\nWorst 10 LSTM predictions:")
print(worst[["subset", "unit", "true_rul", "pred_rul", "err"]].round(1).to_string(index=False))
axes[1].bar(worst["subset"].astype(str) + " #" + worst["unit"].astype(str),
            worst["err"].values)
axes[1].set_ylabel("Error (pred − true, cycles)")
axes[1].set_title("Worst 10 LSTM errors")
plt.setp(axes[1].get_xticklabels(), rotation=45, ha="right")
plt.tight_layout()
plt.savefig("04_failure_analysis.png", dpi=120)
plt.show()''')

md(nb, """## 6. The random-split gap, once more

For the record: the same HistGB model evaluated with a random row split on
FD001 training data (Notebook 02) against the grouped number above. The gap
is the leakage premium — the reason no headline in this project uses a
random split.""")

code(nb, '''print("See Notebook 02, section 3 for the random-split comparison.")
print("Headline protocol of this project: leave-engines-out + official test set.")''')

md(nb, """## Findings

- **Headline (official test, last cycle; Kaggle v3, 2026-12-02): the LSTM
  beats the gradient-boosting baseline on all four subsets** — RMSE 16.44
  vs 18.27 (FD001), 28.79 vs 31.24 (FD002), 16.07 vs 18.56 (FD003), 28.25
  vs 31.49 (FD004); MAE and the PHM08 asymmetric score agree on every
  subset (e.g. FD002 PHM08 16,285 vs 44,598). The comparison in the table
  is against the HistGB baseline retrained here; against the best baseline
  per subset (XGBoost, Notebook 02) the LSTM still wins all four
  (17.99 / 31.12 / 18.22 / 30.56).
- **FD002/FD004 remain harder than FD001/FD003 under both models**
  (RMSE ~28–31 vs ~16–18). Operating regime matters more than model class
  here — and both models under-predict RUL there (Kaggle bias: LSTM −9.4 /
  −6.5, HistGB −8.5 / −6.5 on FD002/FD004).
- **The biggest errors are on long remaining life.** LSTM error by true-RUL
  bin (Kaggle v2 predictions): 0–25 cycles RMSE 5.9, 25–50 RMSE 8.5,
  50–100 RMSE 21.1, 100+ RMSE 37.2 with bias −26.6. All 10 worst
  predictions are FD002/FD004 engines with true RUL 151–195, predicted
  52–114. Cause: training targets are
  capped at 125 cycles (piecewise-linear RUL), so the model rarely predicts
  above ~125 — it is accurate near failure, which is where a missed
  prediction is operationally dangerous, and conservative far from failure.
- **Read the two RMSE columns on different scales.** Leave-engines-out RMSE
  is computed on training engines with the *capped* RUL target (max 125);
  test RMSE uses the *true* RUL (up to 195). That is why the baseline's
  grouped CV (21.2 on FD002) looks better than its test RMSE (31.2): the
  capped target has less variance to explain. The honest comparison is
  test-vs-test, same target.
- Random-split numbers are not repeated here (see Notebook 02, section 3):
  they flatter the error by 75% and are never the headline.
- **Baseline consistency.** This notebook retrains the baseline with
  Notebook 02's exact HistGB configuration (150 iterations, lr 0.08) and
  asserts its test RMSE matches `02_baseline_results.csv` — on Kaggle it
  reads that file from the `turbofan-rul-outputs` dataset (v2, session
  outputs). The old Notebook 04 used different hyperparameters (200 /
  0.05, GroupKFold FD001 18.52); the official GroupKFold FD001 is now
  17.89 on Kaggle (18.66 locally — a scikit-learn version difference,
  same code).""")

out = Path(__file__).parent.parent / "notebooks" / "04_honest_evaluation.ipynb"
nbf.write(nb, out)
print("wrote", out)
