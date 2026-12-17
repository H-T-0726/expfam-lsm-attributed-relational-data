"""Figures and thesis tables for FORMAL Y-MISSPEC (attempt 02).  Reads only the frozen analysis outputs and the
independent-verification outputs; writes reports/formal_y_misspec_run_20261217/figures/ and tables/ (write-once).
usage (repository root): python reports/formal_y_misspec_run_20261217/tools/make_figures_tables.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "expfam/results/formal_y_misspec_20261216/analysis"
REP = ROOT / "reports/formal_y_misspec_run_20261217"
VER = REP / "verification"
FIG, TAB = REP / "figures_v2", REP / "tables_v2"   # v2 (2026-12-17 revision); v1 kept in figures/ and tables/
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"], "font.size": 9,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
SUBLAB = {"YM-P": "YM-P：真の Y = Poisson（観測 80 % ペア）", "YM-B": "YM-B：真の Y = Bernoulli（全ペア）"}
FOOT = ("correct arm の結果を知った後に計画した実験。n = 150、d = 15（X: Poisson + μ、正しく指定）、K = K_TRUE（既知）、40 反復、L = 10、formal estimator（lineage E intercept）。"
        "集計単位 = データセット（2 初期値の平均）。Δ = RMSE(Gaussian-Y) − RMSE(正しい Y)、RMSE = 中心化直交 Procrustes RMSE(Z)。"
        "分布族ごとの初期化・固定 40 反復・収束速度の影響は分離していない。")


def save(fig, name):
    for ext in ("png", "pdf"):
        p = FIG / f"{name}.{ext}"
        if p.exists():
            raise SystemExit(f"{p} exists (write-once)")
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=False)
    TAB.mkdir(parents=True, exist_ok=False)
    ds = pd.read_csv(RES / "per_dataset.csv")
    con = pd.read_csv(RES / "contrasts.csv")
    con["k_true"] = con.k_true.astype(str)
    ind = pd.read_csv(VER / "contrasts_independent.csv")
    ind["k_true"] = ind.k_true.astype(str)
    ctx = pd.read_csv(VER / "context_x_misspec_and_y_only.csv")
    ctx["k_true"] = ctx.k_true.astype(str)

    # Fig 1: per-dataset paired Delta with mean and t 95% CI
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=False, gridspec_kw={"wspace": 0.45})
    for ax, sub in zip(axes, ("YM-P", "YM-B")):
        for i, kt in enumerate((3, 7)):
            d = ds[(ds["sub"] == sub) & (ds.k_true == kt)].delta.to_numpy()
            c = con[(con["sub"] == sub) & (con.k_true == str(kt)) & (con.level == "primary")].iloc[0]
            jit = np.linspace(-0.12, 0.12, len(d))
            ax.scatter(i + jit, d, s=22, color=BLUE if kt == 3 else ORANGE, edgecolor="white", linewidth=0.8, zorder=3)
            ax.errorbar(i + 0.32, c.mean_delta, yerr=[[c.mean_delta - c.t_ci_low], [c.t_ci_high - c.mean_delta]],
                        fmt="o", color=INK, ms=5, capsize=3, lw=1.4, zorder=4)
            ax.annotate(f"{c.mean_delta:+.3f}\n[{c.t_ci_low:+.3f}, {c.t_ci_high:+.3f}]", (i + 0.40, c.mean_delta),
                        fontsize=7, color=INK, va="center")
        ax.axhline(0, color=INK2, lw=0.8, zorder=1)
        ax.set_xticks([0, 1], ["K = 3", "K = 7"])
        ax.set_xlim(-0.4, 2.25)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(SUBLAB[sub], fontsize=8.5, color=INK)
        ax.set_ylabel("Δ RMSE(Z)（正 = Gaussian-Y が悪い）")
    fig.suptitle("図 Y-1　関係側を Gaussian で当てはめたときの Z 推定誤差の変化（各データセット・平均 ± t 95% CI、n = 10/セル）",
                 fontsize=9, color=INK, x=0.02, ha="left", y=1.06)
    fig.text(0.02, -0.10, FOOT, fontsize=6.5, color=INK2, wrap=True)
    save(fig, "fig_y1_paired_delta")

    # Fig 2: correct vs Gaussian-Y RMSE per dataset (paired scatter, y = x)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, sub in zip(axes, ("YM-P", "YM-B")):
        g = ds[ds["sub"] == sub]
        lo, hi = min(g.rmse_correct.min(), g.rmse_wrong.min()), max(g.rmse_correct.max(), g.rmse_wrong.max())
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK2, lw=0.8, ls="--", zorder=1)
        for kt, col in ((3, BLUE), (7, ORANGE)):
            h = g[g.k_true == kt]
            ax.scatter(h.rmse_correct, h.rmse_wrong, s=26, color=col, edgecolor="white", linewidth=0.8,
                       label=f"K = {kt}", zorder=3)
        ax.set_xlabel("RMSE(Z)：正しい Y 分布")
        ax.set_ylabel("RMSE(Z)：Gaussian-Y")
        ax.set_title(SUBLAB[sub], fontsize=8.5, color=INK)
        ax.grid(color=GRID, lw=0.6)
        ax.legend(frameon=False, fontsize=7.5)
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle("図 Y-2　データセットごとの対応比較（破線 y = x より上 = Gaussian-Y が悪い、各 K で n = 10）",
                 fontsize=9, color=INK, x=0.02, ha="left", y=1.04)
    fig.text(0.02, -0.12, FOOT, fontsize=6.5, color=INK2, wrap=True)
    save(fig, "fig_y2_paired_scatter")

    # Fig 3: context - Y misspec vs X misspec vs Y only, same datasets (mean Delta and t 95% CI)
    lab = {"GY": ("関係側を Gaussian（本実験）", BLUE), "FG": ("属性側を Gaussian（既存 A2/R1A）", ORANGE),
           "YO": ("属性を使わない Y のみ（既存）", AQUA)}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharex=False, gridspec_kw={"wspace": 0.3})
    for ax, sub in zip(axes, ("YM-P", "YM-B")):
        ticks = []
        for i, kt in enumerate(("3", "7")):
            sub_ctx = ctx[(ctx["sub"] == sub) & (ctx.k_true == kt)]
            for j, key in enumerate(("GY", "FG", "YO")):
                r = sub_ctx[sub_ctx.contrast.str.startswith(key) | sub_ctx.contrast.str.startswith("P-" + key)].iloc[0]
                y = i * 4 + j
                ax.errorbar(r["mean"], y, xerr=[[r["mean"] - r.t_ci_low], [r.t_ci_high - r["mean"]]], fmt="o",
                            color=lab[key][1], ms=5, capsize=2.5, lw=1.4, label=lab[key][0] if i == 0 else None)
            ticks.append((i * 4 + 1, f"K = {kt}"))
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_xlabel("正しい指定との差 Δ RMSE(Z)（平均と t 95% CI）")
        ax.set_title(SUBLAB[sub], fontsize=8.5, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("図 Y-3　同一データセット上の参考比較：関係側の誤指定・属性側の誤指定・属性なし（各セル n = 10）",
                 fontsize=9, color=INK, x=0.02, ha="left", y=1.06)
    fig.text(0.02, -0.22, FOOT + " 属性側誤指定と Y のみは既存 run の値（再実行していない）。3 つの対比は誤指定の種類・情報量が異なり、"
             "同じ尺度の『影響の大きさ』として順位付けするものではない。", fontsize=6.5, color=INK2, wrap=True)
    save(fig, "fig_y3_context")

    # Tables
    ind["pct_change_ratio_of_means"] = 100 * (ind.mean_rmse_wrong / ind.mean_rmse_correct - 1)
    t1 = ind[["level", "sub", "k_true", "n_datasets", "mean_rmse_correct", "sd_rmse_correct", "median_rmse_correct",
              "mean_rmse_wrong", "sd_rmse_wrong", "median_rmse_wrong", "mean_delta", "sd_delta", "median_delta",
              "t_ci_low", "t_ci_high", "boot_ci_low", "boot_ci_high", "pct_change_ratio_of_means", "mean_rel_change", "n_wrong_worse",
              "n_wrong_better", "n_tie", "SUPP_paired_t_p", "SUPP_sign_test_p_exact", "SUPP_wilcoxon_p_exact"]]
    t1.to_csv(TAB / "table_y1_main_results.csv", index=False, lineterminator="\n")
    lines = ["| 条件 | K | n（データセット） | RMSE 正しい Y 平均（SD） | RMSE Gaussian-Y 平均（SD） | 平均 Δ | t 95% CI | bootstrap 95% CI | 変化率（平均の比） | 悪化 / 改善 / 同値 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in t1.itertuples():
        lines.append(f"| {r.sub} | {r.k_true} | {r.n_datasets} | {r.mean_rmse_correct:.4f} ({r.sd_rmse_correct:.4f}) | "
                     f"{r.mean_rmse_wrong:.4f} ({r.sd_rmse_wrong:.4f}) | {r.mean_delta:+.4f} | "
                     f"[{r.t_ci_low:+.4f}, {r.t_ci_high:+.4f}] | [{r.boot_ci_low:+.4f}, {r.boot_ci_high:+.4f}] | "
                     f"{r.pct_change_ratio_of_means:+.1f} % | {r.n_wrong_worse} / {r.n_wrong_better} / {r.n_tie} |")
    (TAB / "table_y1_main_results.md").write_text("\n".join(lines) + "\n\n" + FOOT + "\n変化率 = (Gaussian-Y の平均 RMSE ÷ 正しい Y の平均 RMSE − 1) × 100（丸める前の平均から計算）。p 値の列（SUPP_*）は CSV だけにあり、事前指定のない補足。\n", encoding="utf-8")
    ctx.to_csv(TAB / "table_y2_context.csv", index=False, lineterminator="\n")
    print("figures and tables written")


if __name__ == "__main__":
    main()
