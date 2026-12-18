"""Figures for FORMAL XY-MISSPEC (reads only analysis/per_dataset.csv and analysis/contrasts.csv; no estimation).

python tools/research_audit/figures_formal_xy_misspec.py  ->  expfam/results/formal_xy_misspec_20261218/figures/
  fig_xy_cells.{pdf,svg,png}      cell means of rmse_c_mean (A/B/C/D) per series x K, error bar = descriptive t 95% CI
                                  of the mean over datasets (inits averaged first); grey lines = individual datasets
  fig_xy_contrasts.{pdf,svg,png}  paired contrasts (D-A, B-A, C-A, D-B, D-C, interaction) per series x K, mean and
                                  descriptive t 95% CI; zero line; n datasets in the panel title
  figure_source_cells.csv         the plotted numbers (cell means and CIs)
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ADIR = ROOT / "expfam" / "results" / "formal_xy_misspec_20261218" / "analysis"
FDIR = ADIR.parent / "figures"
plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "sans-serif"], "font.size": 9, "axes.linewidth": 0.6,
                     "svg.fonttype": "none", "pdf.fonttype": 42})
INK, INK2 = "#191919", "#666666"
YCOL = {"correct": "#257de0", "gaussian": "#f47230"}          # validated categorical slots 1, 2
YMARK = {"correct": "o", "gaussian": "s"}
SERIES = {"YM-B": "真の Y：Bernoulli（全ペア）", "YM-P": "真の Y：Poisson（学習 80% ペア）"}
T975 = {9: 2.262157, 8: 2.306004, 7: 2.364624, 6: 2.446912, 5: 2.570582}


def _read(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _ci(v):
    m = mean(v)
    h = T975.get(len(v) - 1, 1.96) * stdev(v) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
    return m, m - h, m + h


def _save(fig, stem):
    FDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FDIR / f"{stem}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def fig_cells(per_ds):
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.0), sharey=False)
    src = []
    for ax, (sub, k) in zip(axes, [(s, k) for s in ("YM-B", "YM-P") for k in ("3", "7")]):
        rows = [r for r in per_ds if r["sub"] == sub and r["k_true"] == k]
        for r in rows:   # individual datasets: X effect within Y spec
            for yspec, (cx, cg) in {"correct": ("A", "B"), "gaussian": ("C", "D")}.items():
                ax.plot([0, 1], [float(r[cx]), float(r[cg])], color=YCOL[yspec], alpha=0.18, lw=0.6, zorder=1)
        for i, (yspec, (cx, cg)) in enumerate({"correct": ("A", "B"), "gaussian": ("C", "D")}.items()):
            pts = []
            for x, cell in ((0, cx), (1, cg)):
                m, lo, hi = _ci([float(r[cell]) for r in rows])
                pts.append(m)
                ax.errorbar(x + (i - 0.5) * 0.06, m, yerr=[[m - lo], [hi - m]], fmt=YMARK[yspec], ms=6,
                            color=YCOL[yspec], mec="white", mew=1.0, capsize=2, lw=1.0, zorder=3)
                src.append({"sub": sub, "k_true": k, "cell": cell, "y_spec": yspec, "x_spec": "poisson" if x == 0
                            else "gaussian", "mean": m, "t_ci_low": lo, "t_ci_high": hi, "n_datasets": len(rows)})
            ax.plot([(i - 0.5) * 0.06, 1 + (i - 0.5) * 0.06], pts, color=YCOL[yspec], lw=2, zorder=2,
                    label="Y 正指定" if yspec == "correct" else "Y を Gaussian に誤指定")
        ax.set_xticks([0, 1], ["X 正指定\n(Poisson)", "X を Gaussian\nに誤指定"])
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(0, 0.65)
        ax.set_title(f"{SERIES[sub]}\nK = {k}（n = {len(rows)} データ）", fontsize=8.5, color=INK)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0].set_ylabel("Z の RMSE（rmse_c_mean、中心化 Procrustes）")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, -0.06, "点＝データ平均（初期値 2 件を平均した後）、エラーバー＝データ間の記述的 t 95% 区間、細線＝各データ。"
             "A＝左青、B＝右青、C＝左橙、D＝右橙。縦軸は 4 図で共通（0–0.65）。小さな差は対応差の図を参照。", fontsize=7, color=INK2)
    _save(fig, "fig_xy_cells")
    with open(FDIR / "figure_source_cells.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(src[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(src)


def fig_contrasts(cons):
    names = ["D-A", "B-A", "C-A", "D-B", "D-C", "interaction D-B-C+A"]
    labels = ["D−A（両方誤）", "B−A（X のみ誤）", "C−A（Y のみ誤）", "D−B", "D−C", "交互作用\nD−B−C+A"]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.2), sharey=True, gridspec_kw={"wspace": 0.35})
    for ax, (sub, k) in zip(axes, [(s, k) for s in ("YM-B", "YM-P") for k in ("3", "7")]):
        rows = {r["contrast"]: r for r in cons if r["sub"] == sub and r["k_true"] == k}
        for i, nm in enumerate(names):
            r = rows[nm]
            m, lo, hi = float(r["mean"]), float(r["t_ci_low"]), float(r["t_ci_high"])
            col = "#257de0" if nm != "interaction D-B-C+A" else "#00b894"
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="D" if nm == "D-A" else "o", ms=6, color=col,
                        mec="white", mew=1.0, capsize=2, lw=1.0)
            ax.text(hi, i, f"  {m:+.3f}", va="center", fontsize=7, color=INK2)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_yticks(range(len(names)), labels)
        ax.invert_yaxis()
        n = rows["D-A"]["n_datasets"]
        ax.set_title(f"{SERIES[sub]}\nK = {k}（n = {n} データ）", fontsize=8.5, color=INK)
        ax.grid(axis="x", color="#e6e6e6", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_xlabel("対応差（Z の RMSE、正＝悪化）", fontsize=8)
    fig.text(0.01, -0.08, "点＝データ単位の対応差の平均、エラーバー＝記述的 t 95% 区間（df = n − 1）。確認的検定ではない。横軸の範囲は図ごとに異なる（0 の縦線が基準）。",
             fontsize=7, color=INK2)
    _save(fig, "fig_xy_contrasts")


if __name__ == "__main__":
    fig_cells(_read(ADIR / "per_dataset.csv"))
    fig_contrasts(_read(ADIR / "contrasts.csv"))
    print("figures ->", FDIR)
