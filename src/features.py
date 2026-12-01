"""Feature builders shared by Notebooks 02 and 04 (local reuse).

The notebooks are self-contained and carry their own copy of these
functions so they run on Kaggle / in Colab without the repository.
"""
import numpy as np
import pandas as pd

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
    return pd.concat(feats, axis=1).fillna(0.0)


def phm08_score(err):
    """Asymmetric PHM08 score; err = predicted - true RUL. Lower is better."""
    err = np.asarray(err, dtype=float)
    return float(np.sum(np.where(err < 0, np.exp(-err / 13.0) - 1,
                                 np.exp(err / 10.0) - 1)))


def rmse_mae(err):
    err = np.asarray(err, dtype=float)
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))
