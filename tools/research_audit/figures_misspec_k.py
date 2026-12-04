"""Figures for MISSPEC-K (2026-12-03). Reads only the committed analysis CSVs; writes PNGs.

fig01: C_Q curve by K, relative to the value at K_TRUE (mean over 2 inits per dataset;
       median across the 10 datasets, band = min..max), correct family vs. W arm.
fig02: K selected by C_Q and by C_Lap v2 per dataset (W1, W2, W4; W3 has no C_Lap).

Usage: python figures_misspec_k.py --base expfam/results/k_selection/misspec_k_20261203
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"   # categorical slots 1, 2 (validated default palette)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
ARM_LABEL = {
    "W1": "W1: data P-X/B-Y, fit G-X/B-Y (raw X)",
    "W2": "W2: data P-X/B-Y, fit G-X/B-Y (centred X)",
    "W3": "W3: data B-X/G-Y, fit P-X/G-Y",
    "W4": "W4: data G-X/B-Y, fit G-X/P-Y",
}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def curves(base: Path):
    """{(arm, kt, side): {dataset: array C(K) - C(K_TRUE), K=1..10}}"""
    steps = defaultdict(dict)
    with open(base / "analysis" / "criterion_steps.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            a = int(r["step"].split("->")[0])
            steps[(r["arm"], int(r["k_true"]), r["side"], r["dataset_id"])][a] = float(r["delta_C_Q_bar"])
    out = defaultdict(dict)
    for (arm, kt, side, ds), d in steps.items():
        c = np.concatenate([[0.0], np.cumsum([d[k] for k in range(1, 10)])])
        out[(arm, kt, side)][ds] = c - c[kt - 1]
    return out


def fig01(base: Path, outdir: Path):
    cv = curves(base)
    ks = np.arange(1, 11)
    fig, axes = plt.subplots(4, 2, figsize=(9, 11), sharex=True)
    for i, arm in enumerate(("W1", "W2", "W3", "W4")):
        for j, kt in enumerate((3, 7)):
            ax = axes[i, j]
            _style(ax)
            for side, col, ls, lab in (("correct", BLUE, "-", "correct family"), ("wrong", ORANGE, "--", arm)):
                m = np.array(list(cv[(arm, kt, side)].values()))
                ax.fill_between(ks, m.min(0), m.max(0), color=col, alpha=0.15, lw=0)
                ax.plot(ks, np.median(m, 0), color=col, ls=ls, lw=2, marker="o", ms=4, label=lab)
            ax.axvline(kt, color=INK2, lw=0.8, ls=":")
            ax.axhline(0, color=INK2, lw=0.6)
            lo = min(np.median(np.array(list(cv[(arm, kt, s)].values())), 0)[kt - 2:].min() for s in ("correct", "wrong"))
            ax.set_ylim(lo - 300, 1500)
            ax.set_title(f"{ARM_LABEL[arm]}\nK_TRUE = {kt}", fontsize=8.5, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("mean C_Q(K) − mean C_Q(K_TRUE)", fontsize=8, color=INK2)
            if i == 3:
                ax.set_xlabel("K", fontsize=8, color=INK2)
            ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    axes[-1, -1].set_xticks(ks)
    fig.suptitle("MISSPEC-K: C_Q by K (median of 10 datasets, band = min–max; lower is selected)\n"
                 "lineage E (prototype); C_Q is a Q-based ICL-type criterion, not Schwarz BIC",
                 fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(outdir / "fig01_cq_curves.png", dpi=150)
    plt.close(fig)


def fig02(base: Path, outdir: Path):
    p = base / "secondary_analysis" / "clap_selection_per_dataset.csv"
    if not p.exists():
        print("skip fig02: no secondary_analysis")
        return
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    arms = ("W1", "W2", "W4")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for j, (crit, kc, kw) in enumerate((("C_Q", "K_hat_Q_correct", "K_hat_Q_arm"),
                                         ("C_Lap v2", "K_hat_Lap_correct", "K_hat_Lap_arm"))):
        ax = axes[j]
        _style(ax)
        x = 0
        ticks, labs = [], []
        for arm in arms:
            for kt in (3, 7):
                sel = [r for r in rows if r["arm"] == arm and int(r["k_true"]) == kt]
                for side, key, col, off, mk in (("correct", kc, BLUE, -0.15, "o"), (arm, kw, ORANGE, 0.15, "s")):
                    v = [float(r[key]) for r in sel if r[key].lstrip("-").isdigit()]  # INCOMPLETE/blank not plotted (counted in tables)
                    vals, cnts = np.unique(v, return_counts=True)
                    ax.scatter(np.full(len(vals), x + off), vals, color=col, s=12 + 8 * cnts, marker=mk,
                               label=side if (x == 0) else None, edgecolors="white", linewidths=0.8)
                    for vv, cc in zip(vals, cnts):
                        ax.text(x + off + (0.13 if off > 0 else -0.13), vv, str(cc), fontsize=7, color=INK2,
                                va="center", ha="left" if off > 0 else "right")
                ax.plot([x - 0.35, x + 0.35], [kt, kt], color=INK2, lw=0.8, ls=":")
                ticks.append(x)
                labs.append(f"{arm}\nKT={kt}")
                x += 1
        ax.set_xticks(ticks, labs, fontsize=7.5)
        ax.set_title(f"K selected by {crit}", fontsize=9, color=INK, loc="left")
        ax.set_yticks(range(1, 11))
        if j == 0:
            ax.set_ylabel("selected K", fontsize=8, color=INK2)
        ax.legend(["correct family", "W arm"], fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("MISSPEC-K: selected K per dataset, number = datasets (of 10); dotted = K_TRUE; W3 excluded from C_Lap", fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(outdir / "fig02_selected_k_cq_vs_clap.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    a = ap.parse_args()
    base = Path(a.base)
    outdir = base / "figures"
    outdir.mkdir(exist_ok=True)
    fig01(base, outdir)
    fig02(base, outdir)


if __name__ == "__main__":
    main()
