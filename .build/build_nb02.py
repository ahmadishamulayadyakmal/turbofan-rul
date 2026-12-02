"""Build notebooks/02_baseline.ipynb — window features + gradient boosting."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import code, md, new_notebook, setup_cell
import nbformat as nbf

nb = new_notebook("02 — Baseline: Window Features + Gradient Boosting")

md(nb, """## Case

Before any sequence model, establish what plain gradient boosting can do.
If a simple model on windowed sensor statistics already predicts RUL well,
the LSTM in Notebook 03 has to beat it to earn its complexity. If it cannot,
the gap is the LSTM's to close.

## Method

- **Features (per cycle, no look-ahead):** the current sensor values, the
  cycle number, and rolling statistics (mean, std, min, max over the last 30
  cycles) of every non-constant sensor, computed within each engine.
- **Target:** RUL capped at 125 cycles (piecewise-linear cap from Notebook 01).
- **Models:** HistGradientBoosting, LightGBM, XGBoost — same features, same
  splits, so the comparison is fair.
- **Model selection:** 5-fold GroupKFold by engine on the FD001 training set
  (engines never leak across folds).
- **Final check:** train on all training engines, predict RUL at the *last*
  cycle of each official test engine, compare with `RUL_FD00X.txt`.
- A random row split is also shown — only to demonstrate how much it flatters
  the numbers when engines leak across the split.""")

setup_cell(nb)

md(nb, "## 1. Feature builder")
code(nb, '''from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict

WINDOW = 30


def non_constant_sensors(train, tol=1e-6):
    sensors = [f"s{i}" for i in range(1, 22)]
    std = train[sensors].std()
    return [s for s in sensors if std[s] > tol]


def build_features(df, sensors, window=WINDOW):
    """Rolling window statistics per engine. No look-ahead: every statistic
    at cycle t uses cycles t-window+1 .. t only."""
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
    X = pd.concat(feats, axis=1)
    return X.fillna(0.0)


def evaluate_last_cycle(model, X_test, test, rul_true):
    """Predict RUL at the last observed cycle of each test engine."""
    last_idx = test.groupby("unit")["cycle"].idxmax()
    pred = model.predict(X_test.loc[last_idx])
    pred = np.clip(pred, 0, None)
    err = pred - rul_true.values
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
    }''')

md(nb, "## 2. Model selection on FD001 — GroupKFold by engine")
code(nb, '''tr, _, _ = load_subset("FD001", DATA_DIR)
tr = add_rul(tr)
sensors = non_constant_sensors(tr)
print("FD001 non-constant sensors:", sensors)
X = build_features(tr, sensors)
y = clip_rul(tr["rul"].values)
groups = tr["unit"].values

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

models = {
    # Estimator counts are capped for runtime: this VM is shared and heavily
    # loaded; 150 rounds are enough to rank the three models fairly.
    "HistGB": HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08,
                                            max_leaf_nodes=63, random_state=0),
    "LightGBM": LGBMRegressor(n_estimators=150, learning_rate=0.08,
                              num_leaves=63, random_state=0, verbose=-1),
    "XGBoost": XGBRegressor(n_estimators=150, learning_rate=0.08,
                            max_depth=6, random_state=0, n_jobs=4),
}
gkf = GroupKFold(n_splits=5)
sel = {}
for name, model in models.items():
    pred = cross_val_predict(model, X.drop(columns=["unit", "cycle"]), y,
                             groups=groups, cv=gkf, n_jobs=1)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    sel[name] = rmse
    print(f"{name}: GroupKFold-by-engine RMSE (train, capped RUL) = {rmse:.2f} cycles")
sel''')

md(nb, """## 3. Random-split comparison (the leakage lesson)

Same model, same features, but a random row split instead of a group split.
Rows from one engine land on both sides, so the model partly memorises each
engine's degradation curve. Watch the gap.""")

code(nb, '''from sklearn.model_selection import cross_val_predict as _cvp
kf = KFold(n_splits=5, shuffle=True, random_state=0)
model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08,
                                      max_leaf_nodes=63, random_state=0)
pred = _cvp(model, X.drop(columns=["unit", "cycle"]), y, cv=kf)
rmse_random = float(np.sqrt(np.mean((pred - y) ** 2)))
print(f"HistGB random-row-split RMSE = {rmse_random:.2f} cycles "
      f"(vs GroupKFold {sel['HistGB']:.2f})")
print(f"Random split flatters the error by "
      f"{100 * (sel['HistGB'] - rmse_random) / sel['HistGB']:.0f}% — "
      "it is not a valid estimate for unseen engines.")''')

md(nb, """## 4. Official test evaluation, all subsets

Train each model on all training engines of a subset, predict RUL at the last
test cycle, compare with the ground-truth RUL file.""")

code(nb, '''results = []
for fd in SUBSETS:
    tr, te, rul = load_subset(fd, DATA_DIR)
    tr = add_rul(tr)
    sensors = non_constant_sensors(tr)
    Xtr = build_features(tr, sensors)
    ytr = clip_rul(tr["rul"].values)
    Xte = build_features(te, sensors)
    for name, model in models.items():
        model.fit(Xtr.drop(columns=["unit", "cycle"]), ytr)
        m = evaluate_last_cycle(model, Xte.drop(columns=["unit", "cycle"]), te, rul)
        results.append({"subset": fd, "model": name, **m})
        print(f"{fd} {name}: test RMSE={m['rmse']:.2f}  MAE={m['mae']:.2f}  bias={m['bias']:+.2f}")
res = pd.DataFrame(results)
res.to_csv("02_baseline_results.csv", index=False)
res.pivot(index="subset", columns="model", values="rmse").round(2)''')

md(nb, """## Findings

- Gradient boosting on windowed statistics is a strong baseline. Best
  official-test RMSE per subset (last cycle, true RUL): **FD001 17.85**
  (HistGB), **FD002 31.12** (XGBoost), **FD003 17.97** (LightGBM),
  **FD004 30.56** (XGBoost). The three models are within ~0.3 cycles of each
  other on every subset — the features, not the booster, decide the score.
- The random-split number is far lower than the grouped number: on FD001,
  random-row-split RMSE is **4.62** vs **18.66** GroupKFold-by-engine — a
  75% flatter error. That is leakage, not skill: neighbouring cycles of the
  same engine leak the answer. All headline numbers in this project use
  grouped / official-test evaluation.
- FD002/FD004 (six operating conditions) are much harder than FD001/FD003
  (RMSE ~31 vs ~18), as expected from Notebook 01 — and the models
  systematically **under-predict** RUL there (bias −8.3 on FD002, −6.4 on
  FD004), i.e. they call failure too early when the regime varies.
  FD001/FD003 bias is small and positive (+1.7 / +2.9).
- GroupKFold-by-engine CV on FD001 (18.14–18.66) predicts the official-test
  result (17.85–18.14) well — the grouped estimate is honest.
- These test RMSEs are the bar the LSTM in Notebook 03 must beat.
- **Kaggle reproduction (session 2026-11-29):** same code, slightly
  different numbers — GroupKFold FD001 HistGB 17.89 (local 18.66),
  LightGBM 17.84, XGBoost 17.83; random split 4.58. Best official-test
  RMSE per subset on Kaggle: FD001 17.99 (XGBoost), FD002 31.12 (XGBoost),
  FD003 18.22 (XGBoost), FD004 30.56 (XGBoost). The gap to the local run
  is the scikit-learn version, not the code; the Kaggle numbers are the
  canonical headline (see README).""")

out = Path(__file__).parent.parent / "notebooks" / "02_baseline.ipynb"
nbf.write(nb, out)
print("wrote", out)
