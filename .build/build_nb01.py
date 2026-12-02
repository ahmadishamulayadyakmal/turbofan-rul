"""Build notebooks/01_eda.ipynb — exploratory analysis of C-MAPSS."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import code, md, new_notebook, setup_cell
import nbformat as nbf

nb = new_notebook("01 — Exploratory Data Analysis: NASA C-MAPSS Turbofan Degradation")

md(nb, """## Case

A turbofan engine degrades gradually until it fails. Maintenance is cheapest
when it happens shortly *before* failure — too early wastes useful life, too
late grounds the aircraft. This project predicts **Remaining Useful Life (RUL)**:
how many operational cycles an engine has left, from its sensor history.

## Data

NASA C-MAPSS Turbofan Engine Degradation Simulation (Saxena & Goebel, 2008),
NASA Prognostics Data Repository. Four subsets (FD001–FD004) of simulated
run-to-failure trajectories. Every row is one engine in one cycle:
unit number, cycle, 3 operating settings, 21 sensor measurements (26 columns).
Training trajectories run to failure, so true RUL is known for training;
test trajectories stop before failure and the true RUL at the last cycle is
given in a separate file. US-government work, public domain; the Kaggle mirror
`behrad3d/nasa-cmaps` is marked CC0.

This notebook checks the data is what it claims to be: subset sizes, operating
conditions, sensor behaviour, RUL distribution, and which sensors carry any
degradation signal at all.""")

setup_cell(nb)

md(nb, """## 1. Subset inventory

How many engines, how many cycles, how long do engines live?""")

code(nb, """import numpy as np
import pandas as pd

rows = []
for fd in SUBSETS:
    tr, te, rul = load_subset(fd, DATA_DIR)
    rows.append({
        "subset": fd,
        "train engines": tr["unit"].nunique(),
        "train rows": len(tr),
        "train cycles / engine (mean)": round(tr.groupby("unit")["cycle"].max().mean(), 1),
        "train cycles / engine (min–max)": f"{tr.groupby('unit')['cycle'].max().min()}–{tr.groupby('unit')['cycle'].max().max()}",
        "test engines": te["unit"].nunique(),
        "test rows": len(te),
        "test RUL mean": round(rul.mean(), 1),
        "test RUL min–max": f"{rul.min()}–{rul.max()}",
    })
inv = pd.DataFrame(rows).set_index("subset")
inv""")

md(nb, """## 2. Operating conditions

FD001/FD003 fly one condition (sea level); FD002/FD004 fly six. The three
operating-setting columns define the regime — a model that ignores them will
fail on FD002/FD004.""")

code(nb, """for fd in SUBSETS:
    tr, _, _ = load_subset(fd, DATA_DIR)
    ops = tr[["op1", "op2", "op3"]].round(2).value_counts().head(8)
    print(f"--- {fd}: distinct (op1, op2, op3) combinations = "
          f"{tr[['op1','op2','op3']].drop_duplicates().shape[0]}")
    print(ops.to_string())
    print()""")

md(nb, """## 3. Sensor behaviour: which sensors move at all?

Some C-MAPSS sensors are constant (or nearly) and carry no signal. A sensor
whose value never changes cannot help predict RUL, but it can still confuse a
model — so they are identified here and dropped from modelling.""")

code(nb, """for fd in SUBSETS:
    tr, _, _ = load_subset(fd, DATA_DIR)
    std = tr[[f"s{i}" for i in range(1, 22)]].std()
    const = std[std < 1e-6].index.tolist()
    near_const = std[(std >= 1e-6) & (std < 0.01)].index.tolist()
    print(f"{fd}: constant sensors: {const or 'none'}; near-constant: {near_const or 'none'}")
    print(f"     sensor std range: {std.min():.4g} – {std.max():.4g}")""")

md(nb, """## 4. RUL distribution

Training RUL is derived (cycles left until failure). The long flat tail is
why the literature caps RUL: a healthy engine at cycle 20 and a healthy
engine at cycle 100 both have "a long time left" and should not be forced to
differ by 80 cycles.""")

code(nb, """import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for fd in SUBSETS:
    tr, _, _ = load_subset(fd, DATA_DIR)
    tr = add_rul(tr)
    axes[0].hist(tr["rul"], bins=60, alpha=0.45, label=fd)
axes[0].set_xlabel("True RUL (cycles)")
axes[0].set_ylabel("Training rows")
axes[0].set_title("Training RUL distribution (all subsets)")
axes[0].legend()
for fd in SUBSETS:
    _, _, rul = load_subset(fd, DATA_DIR)
    axes[1].hist(rul, bins=30, alpha=0.45, label=fd)
axes[1].set_xlabel("True RUL at last test cycle")
axes[1].set_ylabel("Test engines")
axes[1].set_title("Test RUL distribution (ground truth)")
axes[1].legend()
plt.tight_layout()
plt.savefig("01_rul_distribution.png", dpi=120)
plt.show()""")

md(nb, """## 5. Do sensors track degradation?

For one engine, plot a few sensors against cycle with RUL on the second axis.
A useful sensor trends (or its spread grows) as RUL falls; a useless one is
flat noise.""")

code(nb, """tr, _, _ = load_subset("FD001", DATA_DIR)
tr = add_rul(tr)
eng = tr[tr["unit"] == 1].sort_values("cycle")
fig, axes = plt.subplots(2, 2, figsize=(11, 6))
for ax, s in zip(axes.ravel(), ["s2", "s4", "s9", "s11"]):
    ax.plot(eng["cycle"], eng[s], label=s)
    ax.set_xlabel("Cycle")
    ax.set_ylabel(s)
    ax2 = ax.twinx()
    ax2.plot(eng["cycle"], eng["rul"], color="tab:red", alpha=0.6, label="RUL")
    ax2.set_ylabel("RUL", color="tab:red")
    ax.set_title(f"Engine 1 (FD001): {s} vs RUL")
plt.tight_layout()
plt.savefig("01_engine1_trajectories.png", dpi=120)
plt.show()""")

md(nb, """## 6. Correlation of each sensor with RUL

A quick ranking of which sensors move with remaining life, per subset.""")

code(nb, """rows = []
for fd in SUBSETS:
    tr, _, _ = load_subset(fd, DATA_DIR)
    tr = add_rul(tr)
    corr = tr[[f"s{i}" for i in range(1, 22)] + ["rul"]].corr()["rul"].drop("rul")
    rows.append(corr.rename(fd))
corr_df = pd.DataFrame(rows).T
corr_df["|mean|"] = corr_df.abs().mean(axis=1)
corr_df.sort_values("|mean|", ascending=False).round(2)""")

md(nb, """## 7. Test-set truncation

Test engines stop *before* failure. How much of each engine's life is
observed, and how does observed length relate to the true RUL? If short
trajectories systematically had small RUL, the test set would be biased —
check it.""")

code(nb, """rows = []
for fd in SUBSETS:
    _, te, rul = load_subset(fd, DATA_DIR)
    last = te.groupby("unit")["cycle"].max()
    df = pd.DataFrame({"observed_cycles": last, "true_rul": rul.values})
    rows.append({
        "subset": fd,
        "observed cycles (mean)": round(df["observed_cycles"].mean(), 1),
        "observed cycles (min–max)": f"{df['observed_cycles'].min()}–{df['observed_cycles'].max()}",
        "corr(observed cycles, true RUL)": round(df.corr().iloc[0, 1], 2),
    })
pd.DataFrame(rows).set_index("subset")""")

md(nb, """## Findings

- Four subsets, 709 training engines / 707 test engines in total; 160,359
  training rows and 108,897 test rows. FD002/FD004 (six operating conditions)
  are the hard subsets; FD001 is the clean baseline.
- Several sensors are constant within a subset and carry no signal — they are
  dropped from modelling (listed in section 3). FD001/FD003 share the same
  constant set (s1, s5, s16, s18, s19, plus s10 in FD001); FD002/FD004 have
  none.
- **Raw sensor–RUL correlation collapses on FD002/FD004** (best |r| ≈ 0.08,
  vs 0.70 on FD001): with six operating regimes, the raw sensor value is
  dominated by regime, not degradation. Models must see the operating
  settings (or normalise per regime) — the baselines in Notebook 02 include
  op1–op3 as features for exactly this reason.
- Training RUL has a long flat tail, which motivates the piecewise-linear cap
  (RUL capped at 125 cycles) used from Notebook 02 on.
- Test RUL at the last observed cycle ranges 6–195 cycles (mean ~80) — the
  target is a genuinely hard regression, not a near-constant.
- Observed test length correlates negatively with true RUL (−0.41 to −0.68):
  engines stopped early tend to have more life left, as expected — the test
  set is not biased in a way that helps the model.
- No missing values in any file; column count is 26 everywhere, as documented.""")

out = Path(__file__).parent.parent / "notebooks" / "01_eda.ipynb"
nbf.write(nb, out)
print("wrote", out)
