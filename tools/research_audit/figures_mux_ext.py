"""Figures for MUX-EXT (read the frozen per_fit / analysis CSVs only; write-once into RESULTS_ROOT/figures/).
usage: python figures_mux_ext.py RESULTS_ROOT
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HET = ROOT / "expfam" / "results" / "mu_x_intercept_20261204" / "mux_het" / "run" / "per_fit.csv"
INK, MUTED, ACCENT, GRID = "#1f2328", "#8c959f", "#2f6db5", "#e6e8eb"


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def per_dataset(rs, metric="rmse_c_mean"):
    v = defaultdict(list)
    for r in rs:
        if r["status"] == "OK" and r.get(metric):
            v[(r["arm"], r["dataset_id"])].append(float(r[metric]))
    out = defaultdict(list)
    for (arm, _), x in v.items():
        out[arm].append(float(np.mean(x)))
    return out


def style(ax, title, ylabel):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)


def dots(ax, data, order, labels, highlight=()):
    rng = np.random.default_rng(0)
    for i, a in enumerate(order):
        x = np.array(data.get(a, []))
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(x)), x, s=14, color=MUTED, alpha=0.8, linewidths=0)
        if len(x):
            ax.plot([i - 0.25, i + 0.25], [x.mean()] * 2, color=ACCENT if a in highlight else INK, linewidth=2,
                    solid_capstyle="round")
    ax.set_xticks(range(len(order)), labels, fontsize=8)


def main(res: Path):
    out = res / "figures"
    out.mkdir(exist_ok=False)
    # Fig 1: block ablation (MUX-HET M1-M4 + MUX-EXT M5-M8)
    abl = [r for r in rows(res / "abl" / "run" / "per_fit.csv") if r["kind"] == "main"]
    het = [r for r in rows(HET) if r["kind"] == "main"]
    d = per_dataset(abl + het)
    order = ["M1", "M7", "M5", "M8", "M6", "M3", "M4", "M2"]
    lab = ["M1\nB+P+G", "M7\nP+G", "M5\nP", "M8\nB+P", "M6\nB+G", "M3\nall-G", "M4\nY only", "M2\nno μ"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    dots(ax, d, order, lab, highlight=("M1",))
    style(ax, "Block ablation (mixed X, Bernoulli Y; 10 datasets, inits averaged)", "Z RMSE (centred Procrustes)")
    fig.text(0.01, 0.01, "M1-M4: MUX-HET (frozen); M5-M8: MUX-EXT ABL. All with μ except M2/M4. Bar = mean.",
             fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig1_block_ablation.png", dpi=160)
    plt.close(fig)
    # Fig 2: Y distribution
    yd = rows(res / "yd" / "run" / "per_fit.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, fy in zip(axes, ("gaussian", "poisson")):
        dd = per_dataset([r for r in yd if r["family_y"] == fy])
        dots(ax, dd, ["Y1", "Y2", "Y3"], ["Y1\nper-column+μ", "Y2\nall-G+μ", "Y3\nY only"], highlight=("Y1",))
        style(ax, f"{fy.capitalize()} Y (6 datasets)", "Z RMSE" if fy == "gaussian" else "")
    fig.tight_layout()
    fig.savefig(out / "fig2_y_distribution.png", dpi=160)
    plt.close(fig)
    # Fig 3: K selection outcome counts
    sel = rows(res / "ksel" / "analysis" / "selection.csv")
    cats = ["under", "correct", "over"]
    cols = {"under": "#b8bec6", "correct": ACCENT, "over": "#5c6670"}
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    groups = [(c, a) for c in ("C_Q", "C_Lap") for a in ("A", "B")]
    for i, (c, a) in enumerate(groups):
        left = 0
        for o in cats:
            n = sum(1 for x in sel if x["arm"] == a and x[f"{c}_outcome"] == o)
            if n:
                ax.barh(i, n, left=left, color=cols[o], edgecolor="white", linewidth=2, height=0.6)
                ax.text(left + n / 2, i, f"{o} {n}", ha="center", va="center", fontsize=7,
                        color="white" if o != "under" else INK)
            left += n
    ax.set_yticks(range(len(groups)), [f"{c}  {'no μ' if a == 'A' else 'with μ'}" for c, a in groups], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 8)
    style(ax, "Selected K vs K_TRUE (8 datasets per row; μ ≠ 0 in the data)", "")
    ax.set_xlabel("datasets", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig3_k_selection.png", dpi=160)
    plt.close(fig)
    print("figures written to", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
