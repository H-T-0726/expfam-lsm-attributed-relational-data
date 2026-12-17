"""Figures for FORMAL-ROBUST (2026-12-07), generated only from committed CSVs.

Usage: python tools/research_audit/plot_formal_robust.py EXP [EXP ...]     EXP in B2 C2R NS
Reads <exp>/run/per_fit.csv and analysis/*.csv (analyze_formal_robust.py); writes PNGs to
formal_robust_20261207/figures/ (write-once).  Unit of every point = one dataset (mean of the two inits).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "expfam" / "results" / "formal_robust_20261207"
FIG = OUT / "figures"
AN = OUT / "analysis"
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / name
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def _dotci(ax, con, labels, title):
    for i, lab in enumerate(labels):
        r = con[con.contrast == lab].iloc[0]
        y = len(labels) - 1 - i
        ax.plot([r.t_lo, r.t_hi], [y, y], color=INK, lw=2)
        ax.scatter([r["mean"]], [y], s=36, color=C1, zorder=3, edgecolors="white", linewidths=1.5)
        if "pred_mean" in r and np.isfinite(r.get("pred_mean", np.nan)):
            ax.scatter([r.pred_mean], [y], s=30, marker="D", color=C2, zorder=3, edgecolors="white", linewidths=1)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1])
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    ax.set_xlabel("paired difference in RMSE(Z) (negative = first arm better)")


def fig_b2():
    con = pd.read_csv(AN / "b2_contrasts.csv")
    labs = ["MA-COR - P10", "MA-COR - G10", "MA-COR - B10", "MB-COR - P10", "MB-COR - G10", "MB-COR - B10",
            "MA-COR - MB-COR", "MA-FG - MA-COR", "MB-FG - MB-COR", "YO - MA-COR"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, kt in zip(axes, (3, 7)):
        _dotci(ax, con[con.k_true == kt], labs, f"B2, K_TRUE = {kt}: mean and t 95% CI (10 datasets)")
    axes[0].scatter([], [], color=C1, label="observed mean")
    axes[0].scatter([], [], color=C2, marker="D", label="information predictor (true parameters)")
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    _save(fig, "b2_contrasts.png")
    s = pd.read_csv(AN / "b2_arm_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    order = ["P10", "G10", "B10", "MA-COR", "MB-COR", "MA-FG", "MB-FG", "YO"]
    for ax, kt in zip(axes, (3, 7)):
        g = s[s.k_true == kt].set_index("arm").reindex(order)
        x = np.arange(len(order))
        ax.scatter(x, g["mean"], s=36, color=C1, zorder=3, label="observed (mean of 10 datasets)")
        ax.scatter(x, g["pred_rmse"], s=30, marker="D", color=C2, zorder=3, label="predictor")
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=30)
        ax.set_title(f"B2, K_TRUE = {kt}: RMSE(Z) by arm (10 columns each)", loc="left", fontsize=9)
        ax.set_ylabel("centred Procrustes RMSE(Z)")
    axes[0].legend(frameon=False, fontsize=8)
    _save(fig, "b2_arms.png")


def fig_c2r():
    sel = pd.read_csv(AN / "c2r_selection.csv")
    sel = sel[sel.criterion == "C_Q"]
    cols = {"COR-MU": C1, "W-MU": C3, "COR-M0": C4, "W-M0": C2}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, s in zip(axes, ("A", "C")):
        for arm, col in cols.items():
            for ds, g in sel[(sel.series == s) & (sel.arm == arm)].groupby("dataset_id"):
                g = g.sort_values("iter")
                ax.plot(g["iter"], g.gap_plus1, color=col, alpha=0.8, marker="o", ms=4,
                        label=arm if ds.endswith("KT3-r0") else None)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_xticks([10, 40, 80])
        ax.set_xlabel("EM iteration")
        ax.set_ylabel("C_Q(K_TRUE+1) - C_Q(K_TRUE)  (> 0: K_TRUE preferred)")
        ax.set_title(f"C2R series {s}: gap per dataset (2-init mean)", loc="left", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    _save(fig, "c2r_gap_trajectory.png")


def fig_ns():
    s = pd.read_csv(AN / "ns_arm_summary.csv")
    b2 = pd.read_csv(AN / "b2_arm_summary.csv").replace({"arm": {"P10": "P10-COR"}})
    b2 = b2[b2.arm.isin(["P10-COR", "MA-COR", "MA-FG", "YO"])].assign(n=150)
    s = pd.concat([s, b2[s.columns.intersection(b2.columns)]], ignore_index=True)
    cols = {"P10-COR": C1, "P10-FG": C3, "MA-COR": C4, "MA-FG": C2, "YO": INK2}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, kt in zip(axes, (3, 7)):
        for arm, col in cols.items():
            g = s[(s.k_true == kt) & (s.arm == arm)].sort_values("n")
            ax.plot(g.n, g["mean"], marker="o", ms=5, color=col, label=arm)
        ax.set_xscale("log")
        ax.set_xticks([75, 150, 300])
        ax.set_xticklabels(["75", "150 (B2)", "300"])
        ax.set_xlabel("n (nodes)")
        ax.set_ylabel("centred Procrustes RMSE(Z)")
        ax.set_title(f"NS, K_TRUE = {kt} (n = 150 from B2: other datasets)", loc="left", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    _save(fig, "ns_rmse_by_n.png")


if __name__ == "__main__":
    for e in sys.argv[1:]:
        {"B2": fig_b2, "C2R": fig_c2r, "NS": fig_ns}[e]()
