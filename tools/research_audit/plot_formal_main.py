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


def fig_c2():
    """Selected K per dataset (strip), per series x K_TRUE; formal C_Q / C_Lap
    for the correct and wrong X family, and the frozen no-mu C_Q selection."""
    sel = pd.read_csv(OUT / "c2" / "analysis" / "selection.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
    for i, kt in enumerate((3, 7)):
        for j, (s, a, b) in enumerate((("A", "A-COR", "A-W1"), ("C", "C-COR", "C-W3"))):
            ax = axes[i, j]
            cols = []
            for arm, lab in ((a, "correct X"), (b, "wrong X")):
                sub = sel[(sel.arm == arm) & (sel.k_true == kt)]
                cols.append((f"{lab}\nC_Q (μ)", sub.C_Q_selected, C1))
                if sub.C_Lap_selected.notna().any():
                    cols.append((f"{lab}\nC_Lap (μ)", sub.C_Lap_selected, C3))
                cols.append((f"{lab}\nC_Q (no μ, frozen)", sub.no_mu_frozen_C_Q_selected, C2))
            for x, (lab, v, col) in enumerate(cols):
                v = pd.to_numeric(v, errors="coerce").dropna().to_numpy()
                # stack identical values so every dataset is visible
                for kv in np.unique(v):
                    n = int((v == kv).sum())
                    off = (np.arange(n) - (n - 1) / 2) * 0.06
                    ax.scatter(x + off, np.full(n, kv), s=16, color=col, linewidths=0)
            ax.axhline(kt, color=INK2, lw=1, ls="--")
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels([c[0] for c in cols], fontsize=7)
            ax.set_yticks(range(1, 11))
            ax.set_title(f"series {s}, K_TRUE = {kt} (dashed)", loc="left", fontsize=10)
            ax.grid(axis="x", visible=False)
            if j == 0:
                ax.set_ylabel("selected K (one dot per dataset)")
    fig.suptitle("C2: K selection under the formal model vs the frozen no-μ model",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    _save(fig, "c2_selected_k.png")


def _contrast_fig(exp, metric, groups, title, fname, xlabel):
    """groups: list of (filter dict on contrasts.csv, label, color)."""
    d = OUT / exp
    pf = pd.read_csv(d / "run" / "per_fit.csv")
    pf = pf[pf.status == "OK"]
    ct = pd.read_csv(d / "analysis" / "contrasts.csv")
    ct = ct[ct.metric == metric] if "metric" in ct else ct
    panels = sorted({g[0].get("k_true") for g in groups})
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 0.42 * len(groups) / len(panels) + 1.8),
                             squeeze=False)
    for ax, kt in zip(axes[0], panels):
        rows, labels = [], []
        for flt, lab, col in groups:
            if flt.get("k_true") != kt:
                continue
            c = ct
            for k, v in flt.items():
                c = c[c[k] == v]
            c = c.iloc[0]
            a, b = [s.strip() for s in c.contrast.split(" - ")]
            sub = pf[pf.k_true == kt]
            for k, v in flt.items():
                if k in ("k_true", "contrast"):
                    continue
                if k == "x_family":
                    sub = sub[sub.series.str.split("-").str[1] == v]
                else:
                    sub = sub[sub[k] == v]
            pr = _paired(sub, [], a, b, metric)
            rows.append((pr["diff"].to_numpy(), c.t_lo, c.t_hi, col))
            labels.append(lab)
        _dotci(ax, rows, labels, f"K_TRUE = {kt}", xlabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    _save(fig, fname)


def fig_b1():
    groups = []
    for kt in (3, 7):
        for a, b, col in (("S_M10", "S_B10", C1), ("S_M10", "S_P10", C1), ("S_M10", "S_G10", C1),
                          ("S_M20", "S_M10", C2), ("S_ALL30", "S_M20", C2),
                          ("FG_M10", "S_M10", C3), ("FG_ALL30", "S_ALL30", C3), ("YO", "S_ALL30", C4)):
            groups.append(({"k_true": kt, "contrast": f"{a} - {b}"}, f"{a} − {b}", col))
    _contrast_fig("b1", "rmse_c_mean", groups,
                  "B1: heterogeneous attributes (dots = datasets, bar = 95% t-CI; >0: second arm better)",
                  "b1_paired_rmse.png", "paired diff in Procrustes RMSE of Z")


def fig_a2(metric, fname, xlabel):
    ct = pd.read_csv(OUT / "a2" / "analysis" / "contrasts.csv")
    ct = ct[ct.metric == metric]
    groups = []
    colmap = {"P": C1, "Gm": C2, "Gs": C3}
    for _, c in ct.sort_values(["k_true", "ycond", "x_family", "contrast"]).iterrows():
        groups.append(({"k_true": c.k_true, "ycond": c.ycond, "x_family": c.x_family, "contrast": c.contrast},
                       f"Y={c.ycond} X={c.x_family[0].upper()}: {c.contrast}", colmap[c.ycond]))
    _contrast_fig("a2", metric, groups, f"A2: Y distribution — {metric} (dots = datasets, bar = 95% t-CI)",
                  fname, xlabel)


FIGS = {"A1": fig_a1, "C2": fig_c2, "B1": fig_b1,
        "A2": lambda: (fig_a2("rmse_c_mean", "a2_paired_rmse.png", "paired diff in Procrustes RMSE of Z"),
                       fig_a2("heldout_logscore", "a2_paired_heldout.png", "paired diff in held-out log score"))}

if __name__ == "__main__":
    for e in sys.argv[1:]:
        FIGS[e.upper()]()
