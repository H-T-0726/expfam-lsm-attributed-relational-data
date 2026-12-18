"""Figures of the MovieLens observation-fraction experiment (reads analysis_v2/*.csv only).

    python tools/research_audit/figures_movielens_obsfrac.py [ANALYSIS_DIR]   -> ANALYSIS_DIR/figures/
main text candidates : fig_obs_rmse (Fig. 1), fig_obs_contrasts (Fig. 2), fig_obs_information (Fig. 3)
appendix candidates  : fig_obs_rmse_train, fig_obs_similarity, fig_obs_degree_error, fig_obs_sparse_bernoulli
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
import figures_movielens_formal as fmf  # noqa: E402
import run_movielens_obsfrac as rof  # noqa: E402

FR = [0.8, 0.4, 0.2, 0.1]
XL = ["80%", "40%", "20%", "10%"]
COL = {"M0": fmf.GRAY, "M1": fmf.ORANGE, "M2": fmf.BLUE}
LAB = {"M0": "M0 属性なし", "M1": "M1 属性すべて Gaussian", "M2": "M2 ジャンル Bernoulli・年 Gaussian"}
MK = {"M0": "s", "M1": "^", "M2": "o"}


def q(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return float(np.median(v)), float(np.quantile(v, .1)), float(np.quantile(v, .9))


def note(fig, text, y=-0.04):
    fig.text(0.01, y, text, fontsize=7, color=fmf.INK2)


def fr_axis(ax):
    ax.set_xticks(range(4), XL)
    ax.set_xlabel("学習に使う映画対の割合（80% は既存の fit）")
    ax.grid(axis="y", color=fmf.GRID, lw=0.6)


def fig_rmse(A, OUT, target, name, ylab, cap):
    ps = fmf.rows(A / "per_split.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    src = []
    for k, c in enumerate(("M0", "M1", "M2")):
        st = [q([float(r[target]) for r in ps if r["cond"] == c and float(r["frac"]) == f]) for f in FR]
        m, lo, hi = map(np.array, zip(*st))
        x = np.arange(4) + (k - 1) * 0.12
        ax.errorbar(x, m, yerr=[m - lo, hi - m], color=COL[c], marker=MK[c], ms=5, lw=2, capsize=0, label=LAB[c])
        src += [{"cond": c, "frac": f, "median": a, "p10": b, "p90": d} for f, a, b, d in zip(FR, m, lo, hi)]
    fr_axis(ax)
    ax.set_ylabel(ylab)
    ax.legend(frameon=False, fontsize=7.5)
    note(fig, cap, -0.06)
    fmf.save(fig, OUT, name)
    fmf.write_src(OUT / f"figure_source_{name}.csv", src)


def fig_contrasts(A, OUT):
    ps = fmf.rows(A / "per_split.csv")
    P = {(float(r["frac"]), int(r["split"]), r["cond"]): float(r["rmse_eval"]) for r in ps}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=False)
    g = np.random.default_rng(0)
    src = []
    for ax, (a, b, ttl) in zip(axes, (("M2", "M0", "M2 − M0（属性を使う効果、主比較）"),
                                      ("M2", "M1", "M2 − M1（属性ごとの分布指定の効果）"))):
        for i, f in enumerate(FR):
            v = np.array([P[(f, s, a)] - P[(f, s, b)] for s in range(30)])
            ok = np.isfinite(v)
            ax.scatter(i + g.uniform(-.15, .15, ok.sum()), v[ok], s=10, color=fmf.BLUE if a + b == "M2M0" else fmf.AQUA,
                       alpha=.65, lw=0)
            m, lo, hi = q(v)
            ax.plot([i + .22, i + .42], [m, m], color=fmf.INK, lw=2)
            ax.plot([i + .32] * 2, [lo, hi], color=fmf.INK, lw=1)
            ax.text(i, ax.get_ylim()[1] if False else np.nanmax(v) , "", fontsize=6)
            src.append({"contrast": f"{a}-{b}", "frac": f, "median": m, "p10": lo, "p90": hi,
                        "improved": int((v[ok] < 0).sum()), "worse": int((v[ok] > 0).sum()), "n_valid": int(ok.sum())})
        ax.axhline(0, color=fmf.INK, lw=0.8)
        ax.set_title(ttl, fontsize=9)
        fr_axis(ax)
        ax.set_xticklabels([f"{x}\n改善 {r['improved']}／{r['n_valid']}" for x, r in
                            zip(XL, [s for s in src if s["contrast"] == f"{a}-{b}"])])
    axes[0].set_ylabel("評価群 RMSE の分割ごとの差（負 = M2 が良い）")
    note(fig, "点＝分割（30）、横線＝中央値、縦線＝10–90 パーセンタイル。各モデルは 2 初期値の平均。分割は利用者を共有するため検定は行っていない。", -0.08)
    fmf.save(fig, OUT, "fig_obs_contrasts")
    fmf.write_src(OUT / "figure_source_fig_obs_contrasts.csv", src)


def fig_information(A, OUT):
    inf = [r for r in fmf.rows(A / "information.csv") if r["cond"] == "M2"]
    t2 = [r for r in fmf.rows(A / "table2.csv") if r["model"] == "M2"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    src = []
    for key, lab, col, mk in (("ref80_x_over_y_trace", "① 80% の推定値で計算（参考）", fmf.GRAY, "s"),
                              ("own_x_over_y_trace", "② 各割合で再推定した値", fmf.BLUE, "o")):
        m, lo, hi = map(np.array, zip(*[q([float(r[key]) for r in inf if float(r["frac"]) == f]) for f in FR]))
        axes[0].errorbar(np.arange(4), m, yerr=[m - lo, hi - m], color=col, marker=mk, ms=5, lw=2, capsize=0, label=lab)
        src += [{"panel": "ratio", "series": key, "frac": f, "median": a, "p10": b, "p90": c}
                for f, a, b, c in zip(FR, m, lo, hi)]
    axes[0].set_ylabel("属性 / 関係 の情報量の比（M2、trace）")
    axes[0].legend(frameon=False, fontsize=7.5)
    for key, lab, col, mk in (("ref80_sd_reduction_by_x", "① 事後標準偏差の低下（80% の推定値）", fmf.GRAY, "s"),
                              ("own_sd_reduction_by_x", "② 事後標準偏差の低下（再推定）", fmf.BLUE, "o"),
                              ("rmse_train_improvement_vs_M0", "③ 学習群の未観測対の RMSE 改善率", fmf.AQUA, "D"),
                              ("rmse_eval_improvement_vs_M0", "③ 評価群 RMSE の改善率（M2 対 M0）", fmf.ORANGE, "^")):
        v = [100 * float(next(r for r in t2 if float(r["frac"]) == f)[key]) for f in FR]
        axes[1].plot(np.arange(4), v, color=col, marker=mk, ms=5, lw=2, label=lab)
        src += [{"panel": "reduction_pct", "series": key, "frac": f, "median": a} for f, a in zip(FR, v)]
    axes[1].axhline(0, color=fmf.INK, lw=0.8)
    axes[1].set_ylabel("低下率・改善率（%、30 分割の中央値）")
    axes[1].legend(frameon=False, fontsize=7)
    for ax in axes:
        fr_axis(ax)
    note(fig, "情報量は推定値に基づく plug-in 計算で、真の情報量ではない。事後標準偏差の低下率と予測 RMSE の改善率は別の量である。"
              "②は各割合の M2 の推定値と、その割合の観測マスクで計算。", -0.07)
    fmf.save(fig, OUT, "fig_obs_information")
    fmf.write_src(OUT / "figure_source_fig_obs_information.csv", src)


def fig_similarity(A, OUT):
    sm = fmf.rows(A / "similarity.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    src = []
    for k, (lab, sel, col) in enumerate((("M0–M2（モデル間）", lambda r: r["pair"] == "M0-M2", fmf.BLUE),
                                         ("M1–M2（モデル間）", lambda r: r["pair"] == "M1-M2", fmf.AQUA),
                                         ("M2 初期値間", lambda r: r["pair"] == "M2" and r["kind"] == "between_inits", fmf.GRAY),
                                         ("M0 初期値間", lambda r: r["pair"] == "M0" and r["kind"] == "between_inits", fmf.INK2))):
        m, lo, hi = map(np.array, zip(*[q([float(r["procrustes_disparity"]) for r in sm
                                           if sel(r) and float(r["frac"]) == f]) for f in FR]))
        x = np.arange(4) + (k - 1.5) * 0.1
        ax.errorbar(x, m, yerr=[m - lo, hi - m], color=col, marker="o", ms=4, lw=1.8, capsize=0, label=lab)
        src += [{"series": lab, "frac": f, "median": a, "p10": b, "p90": c} for f, a, b, c in zip(FR, m, lo, hi)]
    ax.set_yscale("log")
    ax.set_ylabel("中心化 Procrustes 距離（対数軸）")
    ax.legend(frameon=False, fontsize=7.5)
    fr_axis(ax)
    note(fig, "30 分割の中央値と 10–90 パーセンタイル。回転・反転を合わせた潜在位置（L 標本の平均）の違い。", -0.06)
    fmf.save(fig, OUT, "fig_obs_similarity")
    fmf.write_src(OUT / "figure_source_fig_obs_similarity.csv", src)


def fig_degree(A, OUT):
    de = fmf.rows(A / "degree_error.csv")
    groups = ("low", "mid", "high")
    glab = {"low": "次数 下位 1/3", "mid": "中位 1/3", "high": "上位 1/3"}
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    src = []
    for k, g in enumerate(groups):
        vals, rng = [], []
        for f in FR:
            d = {}
            for r in de:
                if float(r["frac"]) == f and r["group"] == g:
                    d.setdefault((r["split"], r["cond"]), []).append(float(r["rmse_eval"]))
            v = [np.mean(d[(s, "M2")]) - np.mean(d[(s, "M0")]) for s in {x for x, _ in d}
                 if len(d.get((s, "M2"), [])) == 2 and len(d.get((s, "M0"), [])) == 2]
            m, lo, hi = q(v)
            dr = [int(r["deg_min"]) for r in de if float(r["frac"]) == f and r["group"] == g]
            dx = [int(r["deg_max"]) for r in de if float(r["frac"]) == f and r["group"] == g]
            vals.append((m, lo, hi))
            src.append({"group": g, "frac": f, "median_M2_minus_M0": m, "p10": lo, "p90": hi, "n_splits": len(v),
                        "deg_min_median": float(np.median(dr)), "deg_max_median": float(np.median(dx))})
        m, lo, hi = map(np.array, zip(*vals))
        x = np.arange(4) + (k - 1) * 0.12
        ax.errorbar(x, m, yerr=[m - lo, hi - m], marker="o", ms=4.5, lw=1.8, capsize=0, label=glab[g],
                    color=(fmf.INK2, fmf.AQUA, fmf.BLUE)[k])
    ax.axhline(0, color=fmf.INK, lw=0.8)
    ax.set_ylabel("評価群 RMSE の差 M2 − M0（負 = M2 が良い）")
    ax.legend(frameon=False, fontsize=7.5)
    fr_axis(ax)
    note(fig, "隠した 990 対を、2 本の映画のうち観測対数（その割合のマスクでの次数）の少ない方で三等分した。30 分割の中央値と 10–90 パーセンタイル。", -0.06)
    fmf.save(fig, OUT, "fig_obs_degree_error")
    fmf.write_src(OUT / "figure_source_fig_obs_degree_error.csv", src)


def fig_sparse(A, OUT):
    pa = [r for r in fmf.rows(A / "parameters.csv") if r["cond"] == "M2"]
    cols = ["Children", "Musical", "Film-Noir", "Fantasy", "War", "Thriller"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    src = []
    for k, c in enumerate(cols):
        for ax, key in zip(axes, ("mu", "fnorm")):
            m, lo, hi = map(np.array, zip(*[q([float(r[f"{key}_{c}"]) for r in pa if float(r["frac"]) == f]) for f in FR]))
            x = np.arange(4) + (k - 2.5) * 0.08
            ax.errorbar(x, m, yerr=[m - lo, hi - m], marker="o", ms=3.5, lw=1.5, capsize=0, label=c)
            src += [{"column": c, "param": key, "frac": f, "median": a, "p10": b, "p90": d}
                    for f, a, b, d in zip(FR, m, lo, hi)]
    axes[0].set_ylabel("属性切片 μ̂（M2）")
    axes[1].set_ylabel("負荷の大きさ ‖f̂‖（M2）")
    axes[1].legend(frameon=False, fontsize=7, ncol=2)
    for ax in axes:
        fr_axis(ax)
    note(fig, "陽性が少ないジャンル（Children・Musical・Film-Noir・Fantasy）と、参考の War・Thriller。60 fit（30 分割 × 2 初期値）の中央値と 10–90 パーセンタイル。", -0.07)
    fmf.save(fig, OUT, "fig_obs_sparse_bernoulli")
    fmf.write_src(OUT / "figure_source_fig_obs_sparse_bernoulli.csv", src)


def main(argv):
    A = Path(argv[0]) if argv else rof.OUT / "analysis_v2"
    OUT = A / "figures"
    OUT.mkdir(parents=True, exist_ok=True)
    fig_rmse(A, OUT, "rmse_eval", "fig_obs_rmse", "評価群の共評価人数の RMSE",
             "30 分割の中央値と 10–90 パーセンタイル（各分割は 2 初期値の平均）。評価対は全条件で同じ 990 対。")
    fig_rmse(A, OUT, "rmse_train", "fig_obs_rmse_train", "学習群自身の未観測 990 対の RMSE",
             "補助指標：同じ 990 対の学習群の共評価人数（どの fit にも渡していない）との RMSE。")
    fig_contrasts(A, OUT)
    fig_information(A, OUT)
    fig_similarity(A, OUT)
    fig_degree(A, OUT)
    fig_sparse(A, OUT)
    print("figures ->", OUT)


if __name__ == "__main__":
    main(sys.argv[1:])
