"""AF9 exploratory (NOT pre-registered) descriptive diagnostics of the D validation scores.

Written after the main analysis was inspected. Purely descriptive; it changes no primary or
secondary result. Reads main/candidate_scores_validation.csv and main/family_selection.csv and writes
main/exploratory/validation_score_distribution.csv, validation_margin_vs_q_margin.csv,
validation_gain_summary.csv and hardq_errors_on_support_only_state{,_summary}.csv.
Note: the q01..min statistics are over fold-level per-entry MEANS, not over single entries.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SD = ROOT / "expfam" / "results" / "auto_family_z_recovery" / "af9_refit_validation_20261201" / "main"


def main() -> int:
    out = SD / "exploratory"
    out.mkdir(exist_ok=True)
    c = pd.read_csv(SD / "candidate_scores_validation.csv")
    c = c[c.status == "OK"].copy()
    c["lpd_per_entry"] = c.sum_lpd / c.n_entries
    g = c.groupby(["regime", "true_model", "candidate"]).lpd_per_entry
    dist = pd.DataFrame({
        "n_column_folds": g.size(),
        "mean": g.mean(), "median": g.median(), "sd": g.std(),
        "q01": g.quantile(0.01), "q99": g.quantile(0.99), "min": g.min(),
    }).reset_index()
    dist.to_csv(out / "validation_score_distribution.csv", index=False)

    # per column (summed over folds): validation lpd difference (true-family minus other family) per entry
    s = (c.groupby(["regime", "cell", "column", "true_model", "candidate"])
         .agg(sum_lpd=("sum_lpd", "sum"), n=("n_entries", "sum"), k=("fold", "nunique")).reset_index())
    s = s[s.k == 3]
    w = s.pivot_table(index=["regime", "cell", "column", "true_model"], columns="candidate",
                      values=["sum_lpd", "n"]).reset_index()
    w.columns = ["_".join([x for x in col if x]) for col in w.columns]
    other = np.where(w.true_model == "poisson", w.sum_lpd_cmp_nu2p0, w.sum_lpd_poisson)
    own = np.where(w.true_model == "poisson", w.sum_lpd_poisson, w.sum_lpd_cmp_nu2p0)
    w["val_gain_true_minus_other"] = own - other
    w["val_gain_per_entry"] = w.val_gain_true_minus_other / w.n_poisson
    fs = pd.read_csv(SD / "family_selection.csv")
    hq = fs[fs.method == "hard_q"][["cell", "column", "signed_margin", "correct"]].rename(
        columns={"signed_margin": "hardq_signed_margin", "correct": "hardq_correct"})
    w = w.merge(hq, on=["cell", "column"], how="left")
    w.to_csv(out / "validation_margin_vs_q_margin.csv", index=False)
    g2 = w.groupby(["regime", "true_model"])
    summ = pd.DataFrame({
        "n_columns": g2.size(),
        "frac_val_gain_positive": g2.val_gain_true_minus_other.apply(lambda v: float((v > 0).mean())),
        "median_val_gain_total": g2.val_gain_true_minus_other.median(),
        "median_val_gain_per_entry": g2.val_gain_per_entry.median(),
        "iqr_val_gain_total": g2.val_gain_true_minus_other.apply(lambda v: float(v.quantile(.75) - v.quantile(.25))),
    }).reset_index()
    summ.to_csv(out / "validation_gain_summary.csv", index=False)
    # Hard-Q wrong columns classified on the SUPPORT-ONLY state (audit W1): the hard_q-refit state already
    # carries the wrong family as incumbent, so its classification cannot tell what triggered the error.
    rq = pd.read_csv(SD / "rq1_column_summary.csv")
    so = rq[rq.state == "support_only"].copy()
    so["so_class"] = np.select(
        [so.status != "OK", so.systematic_error.astype(str) == "True", so.mc_unstable.astype(str) == "True",
         so.pooled_correct.astype(str) == "True"],
        ["not_ok", "systematic_error", "mc_unstable", "stable_correct"], default="pooled_wrong_within_2se")
    hq2 = fs[fs.method == "hard_q"][["cell", "regime", "column", "true_model", "correct", "n_changes"]]
    lk = hq2.merge(so[["cell", "column", "so_class", "e5", "pooled_margin", "pooled_jk_se"]],
                   on=["cell", "column"], how="left")
    lk.to_csv(out / "hardq_errors_on_support_only_state.csv", index=False)
    tab = (lk.groupby(["regime", "true_model", "correct", "so_class"]).size()
           .rename("columns").reset_index())
    tab.to_csv(out / "hardq_errors_on_support_only_state_summary.csv", index=False)
    print(tab.to_string())
    print(dist.round(3).to_string())
    print(summ.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
