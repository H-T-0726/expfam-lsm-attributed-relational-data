"""EXPLORATORY (not pre-specified; written after A2 results were seen).

A2's pre-specified contrasts are within a Y condition. This script describes the
across-Y comparison P vs Gm (signal-matched: w^2 E[A'']/phi = 0.0144 in both).
Datasets differ across Y conditions (independent seeds), so the comparison is
UNPAIRED: dataset-level means (2 inits averaged), Welch 95% CI of the difference.
Output (write-once): formal_main_20261207/a2/exploratory/across_y.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "expfam" / "results" / "formal_main_20261207" / "a2"


def main():
    df = pd.read_csv(D / "run" / "per_fit.csv")
    df = df[df.status == "OK"].copy()
    df["x_family"] = df.series.str.split("-").str[1]
    ds = df.groupby(["ycond", "x_family", "k_true", "arm", "dataset_id"]).rmse_c_mean.mean().reset_index()
    rows = []
    for (xf, kt, arm), g in ds.groupby(["x_family", "k_true", "arm"]):
        p = g[g.ycond == "P"].rmse_c_mean.to_numpy()
        m = g[g.ycond == "Gm"].rmse_c_mean.to_numpy()
        if len(p) < 2 or len(m) < 2:
            continue
        diff = p.mean() - m.mean()
        se = np.sqrt(p.var(ddof=1) / len(p) + m.var(ddof=1) / len(m))
        dof = se ** 4 / ((p.var(ddof=1) / len(p)) ** 2 / (len(p) - 1) + (m.var(ddof=1) / len(m)) ** 2 / (len(m) - 1))
        q = stats.t.ppf(0.975, dof)
        rows.append({"x_family": xf, "k_true": kt, "arm": arm, "n_P": len(p), "n_Gm": len(m),
                     "mean_P": p.mean(), "mean_Gm": m.mean(), "diff_P_minus_Gm": diff,
                     "welch_lo": diff - q * se, "welch_hi": diff + q * se})
    out = D / "exploratory"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "across_y.csv", index=False, mode="x")
    print(pd.DataFrame(rows).round(4).to_string())


if __name__ == "__main__":
    main()
