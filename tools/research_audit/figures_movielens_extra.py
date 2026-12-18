"""Figures of the ML-FORMAL additional analysis (no fit): reads extra_analysis_20261219/*.csv only.

fig_ml_info_fraction   left: plug-in X/Y information ratio (trace) vs observed-pair fraction (M2);
                       right: Laplace-type posterior sd of z_i with and without the attribute information (M2).
                       80 % is the fitted mask; 40/20/10 % are calculations at the 80 % estimates (no fit).
fig_ml_similarity      centred Procrustes disparity and prediction RMS difference: between models vs between inits.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures_movielens_formal as fmf  # noqa: E402  (style, save, write_src)
import run_movielens_formal as rmf  # noqa: E402

SRC = rmf.OUT / "extra_analysis_20261219"
OUT = SRC / "figures"
FR = [0.8, 0.4, 0.2, 0.1]


def q(v):
    v = np.asarray(v, float)
    return np.median(v), np.quantile(v, .1), np.quantile(v, .9)


def fig_info() -> None:
    rs = [r for r in fmf.rows(SRC / "information.csv") if r["model"] == "M2"]
    src = []
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    x = np.arange(len(FR))
    for key, lab, col, mk in (("x_over_y_trace", "Poisson の情報量どおり", fmf.BLUE, "o"),
                              ("x_over_y_trace_dispersion_adj", "学習対の分散で補正", fmf.ORANGE, "s")):
        m, lo, hi = zip(*[q([float(r[key]) for r in rs if float(r["frac"]) == f]) for f in FR])
        ax[0].errorbar(x, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], color=col, marker=mk, ms=5, lw=2,
                       capsize=0, label=lab)
        src += [{"panel": "ratio", "series": key, "frac": f, "median": a, "p10": b, "p90": c}
                for f, a, b, c in zip(FR, m, lo, hi)]
    ax[0].set_ylabel("X / Y の情報量の比（trace、ノード平均）")
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    for key, lab, col, mk in (("pred_sd_y_only", "関係のみ（M0 に相当）", fmf.GRAY, "s"),
                              ("pred_sd_xy", "関係＋属性（M2）", fmf.BLUE, "o")):
        m, lo, hi = zip(*[q([float(r[key]) for r in rs if float(r["frac"]) == f]) for f in FR])
        ax[1].errorbar(x, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], color=col, marker=mk, ms=5, lw=2,
                       capsize=0, label=lab)
        src += [{"panel": "pred_sd", "series": key, "frac": f, "median": a, "p10": b, "p90": c}
                for f, a, b, c in zip(FR, m, lo, hi)]
    ax[1].set_ylabel("z_i の事後標準偏差（ラプラス近似）")
    ax[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    for a in ax:
        a.set_xticks(x, ["80%\n（実測の fit）", "40%", "20%", "10%"])
        a.set_xlabel("学習に使う映画対の割合")
        a.set_ylim(bottom=0)
        a.grid(axis="y", color=fmf.GRID, lw=0.6)
    fig.text(0.01, -0.08, "M2、30 分割の中央値と 10–90 パーセンタイル。80% の推定値に固定し、観測する対だけを入れ子のマスクで減らした計算"
             "（fit ではない。推定値に基づく情報量で、真値ではない）。", fontsize=7, color=fmf.INK2)
    fmf.save(fig, OUT, "fig_ml_info_fraction")
    fmf.write_src(OUT / "figure_source_info_fraction.csv", src)


def fig_similarity() -> None:
    rs = fmf.rows(SRC / "similarity.csv")
    groups = [("M0–M1", lambda r: r["a"][:2] == "M0" and r["b"][:2] == "M1"),
              ("M0–M2", lambda r: r["a"][:2] == "M0" and r["b"][:2] == "M2"),
              ("M1–M2", lambda r: r["a"][:2] == "M1" and r["b"][:2] == "M2"),
              ("M0\n初期値間", lambda r: r["kind"] == "between_inits" and r["a"][:2] == "M0"),
              ("M1\n初期値間", lambda r: r["kind"] == "between_inits" and r["a"][:2] == "M1"),
              ("M2\n初期値間", lambda r: r["kind"] == "between_inits" and r["a"][:2] == "M2")]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.0))
    src = []
    g = np.random.default_rng(0)
    for k, (key, ylab) in enumerate((("procrustes_disparity", "中心化 Procrustes 距離（disparity）"),
                                     ("pred_rms_diff_hidden", "隠した対の予測値の差（RMS、人数）"))):
        for i, (lab, sel) in enumerate(groups):
            v = np.array([float(r[key]) for r in rs if sel(r)])
            col = fmf.BLUE if i < 3 else fmf.GRAY
            ax[k].scatter(i + g.uniform(-.18, .18, v.size), v, s=9, color=col, alpha=.6, lw=0)
            m, lo, hi = q(v)
            ax[k].plot([i - .3, i + .3], [m, m], color=fmf.INK, lw=2)
            ax[k].plot([i, i], [lo, hi], color=fmf.INK, lw=1)
            src.append({"metric": key, "group": lab, "n": v.size, "median": m, "p10": lo, "p90": hi})
        ax[k].set_xticks(range(len(groups)), [lab for lab, _ in groups], rotation=0, fontsize=7.5)
        ax[k].set_ylabel(ylab)
        ax[k].set_ylim(bottom=0)
        ax[k].grid(axis="y", color=fmf.GRID, lw=0.6)
    fig.text(0.01, -0.06, "青＝同じ初期値でのモデル間（30 分割 × 2 初期値）、灰＝同じモデルの 2 初期値間（30 分割）。横線＝中央値、縦線＝10–90 パーセンタイル。"
             "回転・反転は Procrustes で合わせた。", fontsize=7, color=fmf.INK2)
    fmf.save(fig, OUT, "fig_ml_similarity")
    fmf.write_src(OUT / "figure_source_similarity.csv", src)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_info()
    fig_similarity()
    print("figures ->", OUT)
