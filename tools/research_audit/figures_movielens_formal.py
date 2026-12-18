"""Thesis figures for the MovieLens formal-model experiment (reads analysis/ only; regenerable).

fig_ml_scores        per-split RMSE and MAE of every model (dots = splits, bar = median, whisker = 10-90 %)
fig_ml_contrasts     per-split paired differences of the 5 pre-specified contrasts (negative = M2 better)
fig_ml_latent_r2     R^2 of each attribute / non-input movie statistic on the posterior-mean latent positions,
                     M2 vs M0 (M0 never sees the attributes), over the 30 splits
fig_ml_f_cosine      median over splits of the cosine between rows of F_hat (M2), rotation invariant
Outputs: <analysis>/../figures/{name}.{pdf,svg,png} + figure_source_*.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT = ROOT / "expfam" / "results" / "movielens_formal_20261218" / "analysis"
INK, INK2, GRID = "#1f2328", "#6e7781", "#d0d7de"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c959f"
MODELS = ["M0", "M1", "M2", "M3", "IND_S", "CONST", "IND"]
LABEL = {"M0": "M0\n属性なし", "M1": "M1\n属性は\n全て G", "M2": "M2\n列ごと\nB/G（主）",
         "M3": "M3\nM2 で\nY を G", "IND_S": "IND_S\n独立×\n倍率", "CONST": "CONST\n定数", "IND": "IND\n独立"}
plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"], "font.size": 8.5,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
                     "pdf.fonttype": 42})


def rows(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_src(path: Path, rs: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rs)


def fig_scores(an: Path, out: Path) -> None:
    ps = rows(an / "per_split.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    src = []
    for ax, metric, title in zip(axes, ("rmse", "mae"), ("RMSE（主指標）", "MAE（補助指標）")):
        for i, m in enumerate(MODELS):
            v = np.array([float(r[metric]) for r in ps if r["model"] == m and r[metric] not in ("", "nan")])
            col = BLUE if m == "M2" else (INK2 if m.startswith("M") else GRAY)
            jit = (np.random.default_rng(i).random(len(v)) - .5) * .35
            ax.scatter(i + jit, v, s=11, color=col, alpha=.55, lw=0, marker="o" if m.startswith("M") else "s")
            md, lo, hi = np.median(v), np.quantile(v, .1), np.quantile(v, .9)
            ax.plot([i - .28, i + .28], [md, md], color=INK, lw=2)
            ax.plot([i, i], [lo, hi], color=INK, lw=1)
            src.append({"metric": metric, "model": m, "n_splits": len(v), "median": md, "p10": lo, "p90": hi,
                        "mean": v.mean()})
        ax.set_xticks(range(len(MODELS)), [LABEL[m] for m in MODELS], fontsize=7.5)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(f"{metric.upper()}（共評価人数、評価群）")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.set_axisbelow(True)
    fig.text(0.01, -0.08, "点＝分割（30）、横線＝中央値、縦線＝10–90 パーセンタイル。モデルは 2 初期値の平均。"
             "G = Gaussian、B = Bernoulli。隠した 990 映画対（学習に未使用）を評価群 471 人の共評価人数と比較。分割は利用者を共有するため独立標本ではない。",
             fontsize=7, color=INK2)
    save(fig, out, "fig_ml_scores")
    write_src(out / "figure_source_scores.csv", src)


def fig_contrasts(an: Path, out: Path) -> None:
    ps = rows(an / "per_split.csv")
    val = {(int(r["split"]), r["model"]): r for r in ps}
    cons = [("M2", "M1", "M2 − M1（主比較）\n属性ごとの分布指定"), ("M2", "M0", "M2 − M0\n属性を使う効果"),
            ("M2", "M3", "M2 − M3\n関係の分布指定"), ("M2", "IND_S", "M2 − IND_S\n人気度だけの予測"),
            ("M2", "CONST", "M2 − CONST\n定数予測")]
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.2))
    src = []
    for r_, metric in enumerate(("rmse", "mae")):
        for i, (a, b, lab) in enumerate(cons):
            ax = axes[r_, i]
            d = []
            for s in range(30):
                x, y = val.get((s, a)), val.get((s, b))
                if x and y and x[metric] not in ("", "nan") and y[metric] not in ("", "nan"):
                    d.append(float(x[metric]) - float(y[metric]))
            d = np.array(d)
            jit = (np.random.default_rng(i).random(len(d)) - .5) * .5
            ax.scatter(jit, d, s=12, color=AQUA if i == 0 else BLUE, alpha=.65, lw=0)
            md, lo, hi = np.median(d), np.quantile(d, .1), np.quantile(d, .9)
            ax.plot([.42, .42], [lo, hi], color=INK, lw=1)
            ax.plot([.32, .52], [md, md], color=INK, lw=2)
            ax.axhline(0, color=INK, lw=.8)
            ax.set_xlim(-.45, .65)
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
            ax.grid(axis="y", color=GRID, lw=.6)
            ax.set_axisbelow(True)
            ax.set_title(f"{lab}\n改善 {int((d < 0).sum())}／悪化 {int((d > 0).sum())}（n = {len(d)}）"
                         if r_ == 0 else f"改善 {int((d < 0).sum())}／悪化 {int((d > 0).sum())}", fontsize=7.5)
            if i == 0:
                ax.set_ylabel(f"分割ごとの差（{metric.upper()}）\n負＝M2 が良い")
            src.append({"metric": metric, "contrast": f"{a}-{b}", "n_splits": len(d), "median": md, "p10": lo,
                        "p90": hi, "mean": d.mean(), "n_improved": int((d < 0).sum()), "n_worse": int((d > 0).sum())})
    fig.tight_layout()
    fig.text(0.01, -0.03, "上段 RMSE（主指標）、下段 MAE。点＝分割、横の太線＝中央値、縦線＝10–90 パーセンタイル、"
             "0 の横線が基準。縦軸の範囲はパネルごとに異なる。検定は行っていない（分割は利用者を共有）。", fontsize=7, color=INK2)
    save(fig, out, "fig_ml_contrasts")
    write_src(out / "figure_source_contrasts.csv", src)


def fig_r2(an: Path, out: Path) -> None:
    rs = rows(an / "interpretation" / "latent_r2_all_splits.csv")
    qs = [k for k in rs[0] if k not in ("split", "model", "t")]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    src = []
    for j, (m, col, mk, dx) in enumerate((("M0", ORANGE, "s", -.18), ("M2", BLUE, "o", .18))):
        for i, q in enumerate(qs):
            v = np.array([float(r[q]) for r in rs if r["model"] == m])
            ax.scatter(np.full(len(v), i + dx) + (np.random.default_rng(i).random(len(v)) - .5) * .12, v,
                       s=8, color=col, alpha=.5, lw=0, marker=mk)
            ax.plot([i + dx - .12, i + dx + .12], [np.median(v)] * 2, color=col, lw=2,
                    label=("M0（属性を使わない）" if m == "M0" else "M2（属性を使う）") if i == 0 else None)
            src.append({"model": m, "quantity": q, "median": float(np.median(v)), "p10": float(np.quantile(v, .1)),
                        "p90": float(np.quantile(v, .9))})
    short = [q.replace(" (not an input)", "\n（入力外）").replace(" (not an X input)", "\n（X の入力外）") for q in qs]
    ax.set_xticks(range(len(qs)), short, rotation=60, ha="right", fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("R²（潜在位置への線形回帰）")
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.text(0.01, -0.32, "各分割で尤度の大きい初期値の事後平均の潜在位置（L 個の標本の平均）に定数項を加えて列を回帰した R²（回転に不変）。"
             "M2 は属性を当てはめるので属性との R² は当てはめの確認であり、独立な検証ではない。M0 は属性を使わない。",
             fontsize=7, color=INK2)
    save(fig, out, "fig_ml_latent_r2")
    write_src(out / "figure_source_latent_r2.csv", src)


def fig_fcos(an: Path, out: Path) -> None:
    rs = rows(an / "interpretation" / "F_row_cosine_median_over_splits_M2.csv")
    names = [r["column"] for r in rs]
    M = np.array([[float(r[f"cos_{n}"]) for n in names] for r in rs])
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and abs(M[i, j]) >= .5:
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5.5,
                        color="white" if abs(M[i, j]) > .75 else INK)
    fig.colorbar(im, ax=ax, shrink=.8, label="推定した F の行どうしの余弦（30 分割の中央値）")
    ax.set_title("M2 の属性負荷の向きの近さ（回転に不変、K = 3 の空間）", fontsize=9)
    save(fig, out, "fig_ml_f_cosine")


def main(an: Path) -> None:
    out = an.parent / "figures"
    out.mkdir(exist_ok=True)
    fig_scores(an, out)
    fig_contrasts(an, out)
    fig_r2(an, out)
    fig_fcos(an, out)
    print("figures ->", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
