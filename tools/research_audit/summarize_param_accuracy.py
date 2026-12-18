"""Thesis tables / figures from expfam/results/param_accuracy_20261218/<EXP>/ (reads the CSVs only; no fit).

python tools/research_audit/summarize_param_accuracy.py  ->  expfam/results/param_accuracy_20261218/summary/
  table_correct_spec.csv      correctly specified formal fits: Z, F (per family), F F^T, mu, w, w0, E[x|z], E[y|z],
                              variance parameters; mean and SD over datasets (2 inits averaged first)
  table_misspec_datascale.csv misspecified / reduced arms on the data scale (Z, E[x|z], E[y|z]) next to the correct arm
  table_init_handling.csv     Z RMSE: init mean (primary) vs oracle minimum over the 2 inits vs Q_strict-selected init
  fig_r1a_vs_k.{pdf,svg,png}  R1A regime I correct arms: metrics vs K_TRUE
  fig_r3_vs_d.{pdf,svg,png}   R3 mode A correct arms: metrics vs d
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PA = ROOT / "expfam" / "results" / "param_accuracy_20261218"
OUT = PA / "summary"
plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "sans-serif"], "font.size": 9, "svg.fonttype": "none",
                     "pdf.fonttype": 42})
INK2 = "#666666"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MK = ["o", "s", "^", "D"]
METRICS = ["z_rmse_c_mean", "z_gram_relF", "f_relF_bernoulli", "f_relF_poisson", "f_relF_gaussian",
           "fft_relF_bernoulli", "fft_relF_poisson", "fft_relF_gaussian", "f_norm_ratio_bernoulli",
           "f_norm_ratio_poisson", "f_norm_ratio_gaussian", "mu_rmse_bernoulli", "mu_rmse_poisson",
           "mu_rmse_gaussian", "mu_c_rmse", "w_relerr", "w0_err", "xmean_nrmse_mc_bernoulli",
           "xmean_nrmse_mc_poisson", "xmean_nrmse_mc_gaussian", "ymean_nrmse_mc", "ymean_rmse_mc_test",
           "sigx2_hat_mean", "sigy_hat"]


def load(exp):
    return pd.read_csv(PA / exp / "by_condition.csv")


def pick(df, cols):
    keep = [c for c in df.columns if c in cols or any(c == f"{m}__{s}" for m in METRICS for s in ("mean", "sd"))]
    return df[keep]


def table_correct():
    parts = []
    a1 = load("A1")
    parts.append(a1[(a1.mu_on == True) & (a1.arm == "F1")].assign(exp="A1", cond=lambda d: d.series))  # noqa: E712
    a2 = load("A2")
    parts.append(a2[a2.arm == "F1"].assign(exp="A2", cond=lambda d: d.series))
    r1 = load("R1A")
    parts.append(r1[(r1.regime == "I") & r1.arm.isin(["P-COR", "M-COR"])].assign(exp="R1A", cond=lambda d: d.arm))
    r3 = load("R3")
    parts.append(r3[r3.arm.str.endswith("COR")].assign(exp="R3", cond=lambda d: d["mode"] + "-" + d.arm + "-d"
                                                       + d.d.astype(str)))
    t = pd.concat(parts, ignore_index=True)
    t = pick(t, ["exp", "cond", "k_true", "n_datasets"])
    return t


def table_misspec():
    rows = []
    for exp, keyc, arms in (("A1", "series", None), ("A2", "series", None), ("R1A", "arm", None), ("YM", "sub", None)):
        d = load(exp)
        if exp == "A1":
            d = d[d.mu_on == True]  # noqa: E712
        if exp == "R1A":
            d = d[d.regime == "I"]
        rows.append(d.assign(exp=exp))
    t = pd.concat(rows, ignore_index=True)
    cols = ["exp", "series", "sub", "regime", "k_true", "arm", "n_datasets"]
    keep = [c for c in cols if c in t] + [f"{m}__mean" for m in ("z_rmse_c_mean", "xmean_nrmse_mc_bernoulli",
                                                                   "xmean_nrmse_mc_poisson", "xmean_nrmse_mc_gaussian",
                                                                   "ymean_nrmse_mc", "ymean_rmse_mc_test")]
    return t[[c for c in keep if c in t]]


def table_init():
    out = []
    for exp in ("A1", "A2", "R1A", "R3", "YM"):
        p = pd.read_csv(PA / exp / "per_dataset.csv")
        out.append({"exp": exp, "n_datasets": len(p), "z_rmse_init_mean": p.z_rmse_c_mean.mean(),
                    "z_rmse_oracle_min_init": p["z_rmse_c_mean__oracle_min_init"].mean(),
                    "z_rmse_qsel_init": p["z_rmse_c_mean__qsel_init"].mean(),
                    "mean_init_spread": p.init_spread_z_rmse.mean(), "max_init_spread": p.init_spread_z_rmse.max()})
    return pd.DataFrame(out)


def _panel(ax, d, x, metric, label, groups):
    for i, (g, lab) in enumerate(groups):
        s = d[d.arm == g].sort_values(x)
        if f"{metric}__mean" not in s or s[f"{metric}__mean"].isna().all():
            continue
        ax.errorbar(s[x] + (i - 0.5) * 0.08 * (1 if x == "k_true" else s[x] * 0.05), s[f"{metric}__mean"],
                    yerr=s[f"{metric}__sd"], fmt=MK[i] + "-", color=COL[i], ms=5, lw=1.5, capsize=2, mec="white",
                    label=lab)
    if "relerr" in metric or metric.endswith("_err"):
        ax.axhline(0, color=INK2, lw=0.6)
    else:
        ax.set_ylim(bottom=0)
    ax.set_title(label, fontsize=8.5)
    ax.grid(color="#e6e6e6", lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)


def _save(fig, stem):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def figs():
    r1 = load("R1A")
    r1 = r1[r1.regime == "I"]
    groups = [("P-COR", "X：Poisson 15 列"), ("M-COR", "X：混合 15 列（B/P/G 各 5）")]
    ms = [("z_rmse_c_mean", "Z の RMSE"), ("w_relerr", "w の相対誤差 (ŵ−w)/w"),
          ("ymean_nrmse_mc", "E[y|z] の正規化 RMSE"), ("f_relF_poisson", "F の相対誤差（Poisson 列；混合は 5 列）")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    for ax, (m, lab) in zip(axes, ms):
        _panel(ax, r1, "k_true", m, lab, groups)
        ax.set_xlabel("真の潜在次元 K（= 推定の K）", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.text(0.01, -0.1, "R1A（regime I、n = 150、Y Bernoulli 密度 0.20、40 反復）。点＝10 データの平均（初期値 2 件を平均後）、"
             "エラーバー＝データ間の SD。", fontsize=7, color=INK2)
    _save(fig, "fig_r1a_vs_k")
    r3 = load("R3")
    r3 = r3[r3["mode"] == "A"]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4))
    for row, kt in zip(axes, (3, 7)):
        d = r3[r3.k_true == kt]
        g3 = [("B-COR", "X：Bernoulli"), ("P-COR", "X：Poisson"), ("G-COR", "X：Gaussian"), ("M-COR", "X：混合")]
        for ax, (m, lab) in zip(row, [("z_rmse_c_mean", "Z の RMSE"), ("mu_c_rmse", "μ + F·(Z の標本平均) の RMSE"),
                                      ("fft_relF", "FFᵀ の相対誤差"), ("w_relerr", "w の相対誤差")]):
            _panel(ax, d, "d", m, f"{lab}（K = {kt}）", g3)
            ax.set_xscale("log")
            ax.set_xticks([5, 10, 15, 30, 60], ["5", "10", "15", "30", "60"])
            ax.set_xlabel("属性数 d", fontsize=8)
    axes[0][0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.text(0.01, -0.03, "R3 mode A（列あたりの情報量を固定、n = 150、40 反復）。点＝平均、エラーバー＝データ間の SD。"
             "混合 X の F・μ は分布ごとに尺度が異なるため FFᵀ は混合列全体の値。", fontsize=7, color=INK2)
    fig.tight_layout()
    _save(fig, "fig_r3_vs_d")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    table_correct().to_csv(OUT / "table_correct_spec.csv", index=False)
    table_misspec().to_csv(OUT / "table_misspec_datascale.csv", index=False)
    table_init().to_csv(OUT / "table_init_handling.csv", index=False)
    figs()
    print("->", OUT)
