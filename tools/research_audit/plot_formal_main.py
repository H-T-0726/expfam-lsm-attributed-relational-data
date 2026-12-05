"""Figures for FORMAL-MAIN (2026-12-07), generated only from committed CSVs.

Usage: python tools/research_audit/plot_formal_main.py EXP [EXP ...]

Reads <exp>/run/per_fit.csv and <exp>/analysis/*.csv written by
analyze_formal_main.py; writes PNGs to formal_main_20261207/figures/ (write-once:
an existing file is never overwritten). Unit of every point = one dataset
(mean of the two inits); inits are not independent samples.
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
OUT = ROOT / "expfam" / "results" / "formal_main_20261207"
FIG = OUT / "figures"

# reference categorical palette (dataviz skill), first slots only
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 2,
})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / name
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def _paired(df, keys, arm_a, arm_b, metric):
    g = df.groupby(keys + ["dataset_id", "arm"])[metric].mean().unstack("arm")
    g = g.dropna(subset=[arm_a, arm_b])
    return (g[arm_a] - g[arm_b]).rename("diff").reset_index()


def _dotci(ax, rows, ylabels, title, xlabel):
    """rows: list of (diffs ndarray, ci_lo, ci_hi, color)."""
    for i, (d, lo, hi, col) in enumerate(rows):
        y = len(rows) - 1 - i
        jitter = (np.arange(len(d)) - (len(d) - 1) / 2) * 0.03
        ax.scatter(d, y + jitter, s=14, color=col, alpha=0.55, linewidths=0)
        ax.plot([lo, hi], [y, y], color=INK, lw=2)
        ax.scatter([d.mean()], [y], s=40, color=INK, zorder=3,
                   edgecolors="white", linewidths=1.5)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(list(reversed(ylabels)))
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def fig_a1():
    d = OUT / "a1"
    pf = pd.read_csv(d / "run" / "per_fit.csv")
    ct = pd.read_csv(d / "analysis" / "contrasts.csv")
    pf = pf[pf.status == "OK"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=False)
    for ax, mu_on in zip(axes, [False, True]):
        rows, labels = [], []
        for s, arm in [("PB", "FG"), ("BB", "FG"), ("O", "F0")]:
            for k in (3, 7):
                sub = pf[(pf.series == s) & (pf.mu_on == mu_on) & (pf.k_true == k)]
                pr = _paired(sub, [], arm, "F1", "rmse_c_mean")
                c = ct[(ct.series == s) & (ct.mu_on == mu_on) & (ct.k_true == k)
                       & (ct.contrast == f"{arm} - F1")].iloc[0]
                col = {"PB": C1, "BB": C2, "O": C3}[s]
                rows.append((pr["diff"].to_numpy(), c.t_lo, c.t_hi, col))
                labels.append(f"{s} K={k}: {arm}−F1")
        _dotci(ax, rows, labels,
               f"true μ {'≠ 0' if mu_on else '= 0'}",
               "paired diff in Procrustes RMSE of Z (>0: F1 better)")
    fig.suptitle("A1: X-distribution specification and intercept "
                 "(dots = datasets, bar = 95% t-CI)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    _save(fig, "a1_paired_rmse.png")


FIGS = {"A1": fig_a1}

if __name__ == "__main__":
    for e in sys.argv[1:]:
        FIGS[e.upper()]()
