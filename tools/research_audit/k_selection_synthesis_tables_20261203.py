"""Thesis tables and figures for the K-selection synthesis (2026-12-03). No fitting, no evaluation.

Reads only committed primary artifacts and writes CSV + PNG to --out:
  K-exp2 C_Q  : expfam/results/k_selection/k_exp2_generalization_20261125/analysis/summary_by_cell.csv
  v1 / v2     : expfam/results/k_selection/laplace_v2_main_20261202/{analysis/summary_by_cell.csv,
                analysis/selection_by_dataset.csv, run/per_state.csv}
  G           : expfam/results/k_selection/k_confirmation_G_main_20261202/{run/fits.jsonl,
                analysis/selection_by_dataset.csv, analysis/primary.json}
Conditions are never pooled into a single "general" accuracy: every table is per cell
(source x series x regime x K_TRUE); the only aggregations are counts of states by K - K_TRUE for
numerical status / diagnostic flags, always split by source (K-exp2 saved states vs G).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

KS = Path("expfam/results/k_selection")
KEXP2 = KS / "k_exp2_generalization_20261125/analysis/summary_by_cell.csv"
V2 = KS / "laplace_v2_main_20261202"
G = KS / "k_confirmation_G_main_20261202"
COL = {"C_Q": "#257de0", "v1": "#f47230", "v2": "#00b894"}   # validated categorical slots 1-3
OUT_COL = {"exact": "#257de0", "under": "#f47230", "over": "#ec4647", "INCOMPLETE": "#b3b3b3"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"O": "Gaussian-X / Bernoulli-Y", "A": "Poisson-X / Bernoulli-Y", "B": "Gaussian-X / Poisson-Y",
          "C": "Bernoulli-X / Gaussian-Y", "MX": "混合X(G5/B5/P5) / Bernoulli-Y"}

plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "BIZ UDGothic", "DejaVu Sans"], "font.size": 9,
                     "axes.edgecolor": GRID, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})


def rcsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wcsv(p, rows, cols=None):
    cols = cols or list(rows[0].keys())
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def truthy(x):
    return str(x) in ("True", "true", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    (out / "csv").mkdir(parents=True, exist_ok=True)
    (out / "fig").mkdir(parents=True, exist_ok=True)

    # T1 criteria comparison (definitions; text table)
    t1 = [
        {"基準": "元論文 Eq.(26) 型", "尤度の項": "条件付き尤度 ln p(X,Y|Z,θ)（Z の評価点は本文から決まらない）",
         "Z の扱い": "代入", "K 依存の罰則": "(K+1)d − K(K−1)/2（Gaussian-X）",
         "Schwarz BIC か": "いいえ", "本研究での観察": "再構成した条件付き型は過大選択"},
        {"基準": "C_Q（calc_bic_dual / 列名 BIC）", "尤度の項": "−2·Q̄_strict（ln p(Z) を含む Q 関数、E-step 標本 L 個の平均）",
         "Z の扱い": "近似事後標本で平均（事後エントロピーを含まない）", "K 依存の罰則": "p_K·ln n、p_K = Kd − K(K−1)/2 + (K によらない分散の個数)",
         "Schwarz BIC か": "いいえ（Q-based complete-data / ICL 型）", "本研究での観察": "方向ごとの情報が少ない条件（regime b、高い K）で過小選択"},
        {"基準": "C_Lap v1", "尤度の項": "−2·[Φ(Ẑ) + (nK/2)ln 2π − ½ln|H(Ẑ)|]、Ẑ は Φ の同時 mode（Z_last から減衰 Newton）",
         "Z の扱い": "Laplace 近似で積分（θ̂ は MCEM の値を代入）", "K 依存の罰則": "d_K·ln N、d_K = Kd − K(K−1)/2、N = n",
         "Schwarz BIC か": "θ について BIC 型、Z について Laplace。厳密な周辺尤度ではない", "本研究での観察": "停留判定・鞍点で数値失敗（K-exp2 の 7,800 状態で 63）"},
        {"基準": "C_Lap v2", "尤度の項": "v1 と同じ式（Φ・Hessian・罰則の関数は v1 を import）",
         "Z の扱い": "信頼領域 Newton、開始点 Z_last と Z_mean、Φ 最大の OK の峰", "K 依存の罰則": "v1 と同じ",
         "Schwarz BIC か": "v1 と同じ。大域最大の保証なし", "本研究での観察": "7,800 / 7,800 と G の 2,400 / 2,400 で証明書付きの停留点"},
    ]
    wcsv(out / "csv/T1_criteria_comparison.csv", t1)

    # T2 parameter counts (d = 15)
    d = 15
    combos = [("Gaussian", "Bernoulli", d, 0), ("Poisson", "Bernoulli", 0, 0), ("Gaussian", "Poisson", d, 0),
              ("Bernoulli", "Gaussian", 0, 1), ("Bernoulli", "Bernoulli", 0, 0), ("混合 G5/B5/P5", "Bernoulli", 5, 0)]
    t2 = []
    for fx, fy, dg, gy in combos:
        for k in range(1, 11):
            g = k * d - k * (k - 1) // 2
            t2.append({"family_X": fx, "family_Y": fy, "d": d, "K": k, "F_free_Kd_minus_K(K-1)/2": g,
                       "Sigma_X_count": dg, "sigma_Y2_count": gy, "p_K_CQ": g + dg + gy,
                       "d_K_CLap": g if gy == 0 else "", "CLap_supported": "no (Gaussian-Y)" if gy else "yes",
                       "p_K_minus_d_K": (dg + gy) if gy == 0 else "",
                       "original_paper_penalty_(K+1)d-K(K-1)/2": (k + 1) * d - k * (k - 1) // 2})
    wcsv(out / "csv/T2_parameter_counts_d15.csv", t2)

    # T3 K-exp2 selection by cell: C_Q (all 4 series, main 10 iterations) + v1/v2 (O, A, B, main10)
    cq = {(r["series"], r["regime"], int(r["k_true"])): r for r in rcsv(KEXP2)}
    lap = {(r["source"], r["series"], r["regime"], int(r["k_true"])): r for r in rcsv(V2 / "analysis/summary_by_cell.csv")}
    t3 = []
    for (s, rg, kt), r in sorted(cq.items(), key=lambda x: ("OABC".index(x[0][0]), x[0][1], x[0][2])):
        lr = lap.get(("main10", s, rg, kt))
        row = {"series": s, "families": SERIES[s], "regime": rg, "K_TRUE": kt, "n_datasets": r["n_datasets"],
               "CQ_exact": r["exact"], "CQ_under": r["under"], "CQ_over": r["over"], "CQ_INCOMPLETE": r["incomplete"]}
        for c in ("v1", "v2"):
            for o in ("exact", "under", "over", "INCOMPLETE"):
                row[f"{c}_{o}"] = lr[f"{c}_{o}"] if lr else "n/a (Gaussian-Y unsupported)"
        if lr:
            assert int(lr["Q_exact"]) == int(r["exact"]), (s, rg, kt)   # C_Q consistency across the two records
        t3.append(row)
    wcsv(out / "csv/T3_kexp2_selection_main10.csv", t3)

    fig, axes = plt.subplots(2, 4, figsize=(11, 4.6), sharey=True)
    for i, rg in enumerate("ab"):
        for j, s in enumerate("OABC"):
            ax = axes[i, j]
            rows = [r for r in t3 if r["series"] == s and r["regime"] == rg]
            x = list(range(len(rows)))
            crits = [("C_Q", "CQ_exact")] + ([] if s == "C" else [("v1", "v1_exact"), ("v2", "v2_exact")])
            wdt = 0.26
            for m, (c, key) in enumerate(crits):
                off = (m - (len(crits) - 1) / 2) * (wdt + 0.02)
                ax.bar([xx + off for xx in x], [int(r[key]) for r in rows], width=wdt, color=COL[c], label=c,
                       linewidth=0)
            ax.set_xticks(x, [r["K_TRUE"] for r in rows])
            ax.set_ylim(0, 10.5)
            ax.set_title(f"{s}：{SERIES[s]}\nregime {rg}", fontsize=8)
            if j == 0:
                ax.set_ylabel("正解データ数 / 10")
            if i == 1:
                ax.set_xlabel("K_TRUE")
    fig.legend(handles=[Patch(color=COL[c], label=c) for c in ("C_Q", "v1", "v2")], loc="upper right",
               bbox_to_anchor=(1.0, 1.06), ncol=3, fontsize=8)
    fig.subplots_adjust(hspace=0.75)
    axes[0, 3].text(0.5, 0.5, "C_Lap は Gaussian-Y 非対応", transform=axes[0, 3].transAxes, ha="center", fontsize=7, color=TXT2)
    fig.suptitle("K-exp2（探索的、各セル 10 データ、10 反復）：生成時の K を選んだデータ数", fontsize=10, color=TXT, y=1.08)
    fig.savefig(out / "fig/F1_kexp2_selection.png")
    plt.close(fig)

    # T4 numerical success v1 / v2 by K - K_TRUE (K-exp2 saved states 7,800 and G 2,400; separate sources)
    ps = rcsv(V2 / "run/per_state.csv")
    gf = [json.loads(ln) for ln in (G / "run/fits.jsonl").read_text(encoding="utf-8").splitlines()]
    t4, t10 = [], []
    for src, rows in (("K-exp2 保存状態（main10・conv40・混合 X a/b、7,800 評価）", ps), ("確認実験 G（2,400 fit）", gf)):
        by = defaultdict(list)
        for r in rows:
            by[int(r["k"]) - int(r["k_true"])].append(r)
        for dk in sorted(by):
            rr = by[dk]
            t4.append({"source": src, "K_minus_K_TRUE": dk, "n": len(rr),
                       "v1_OK": sum(r["v1_status"] == "OK" for r in rr),
                       "v1_NOT_STATIONARY": sum(r["v1_status"] == "NOT_STATIONARY" for r in rr),
                       "v1_HESSIAN_NOT_PD": sum(r["v1_status"] == "HESSIAN_NOT_PD" for r in rr),
                       "v2_OK": sum(r["v2_status"] == "OK" for r in rr)})
            t10.append({"source": src, "K_minus_K_TRUE": dk, "n": len(rr),
                        **{f: sum(truthy(r[f]) for r in rr) for f in
                           ("flag_multimodal", "flag_weak_curvature", "flag_nonquadratic", "flag_saddle_encountered",
                            "rank_disagree")},
                        "mode_DIFFERENT": sum(r["mode_relation"] == "DIFFERENT" for r in rr)})
    wcsv(out / "csv/T4_numerical_success_by_k_minus_ktrue.csv", t4)
    wcsv(out / "csv/T10_diagnostic_flags_by_k_minus_ktrue.csv", t10)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, src in zip(axes, dict.fromkeys(r["source"] for r in t4)):
        rows = [r for r in t4 if r["source"] == src]
        x = [r["K_minus_K_TRUE"] for r in rows]
        for c in ("v1", "v2"):
            y = [100 * r[f"{c}_OK"] / r["n"] for r in rows]
            ax.plot(x, y, color=COL[c], lw=2, marker="o", ms=4, label=f"C_Lap {c}")
        ax.set_title(src, fontsize=8.5)
        ax.set_xlabel("K − K_TRUE")
        ax.set_ylim(90, 100.5)
        tot = {c: sum(r[f"{c}_OK"] for r in rows) for c in ("v1", "v2")}
        n = sum(r["n"] for r in rows)
        ax.text(0.02, 0.05, f"v1 OK {tot['v1']:,}/{n:,}　v2 OK {tot['v2']:,}/{n:,}", transform=ax.transAxes,
                fontsize=8, color=TXT)
    axes[0].set_ylabel("数値計算が OK の割合（%）")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Laplace 評価器 v1 と v2 の数値計算の成功率（同じ保存状態を評価）", fontsize=10, color=TXT, y=1.08)
    fig.savefig(out / "fig/F2_v1_v2_numerical_success.png")
    plt.close(fig)

    # T5 v1 vs v2 selection per cell (K-exp2 saved states; per source x series x regime x K_TRUE)
    t5 = []
    for r in rcsv(V2 / "analysis/summary_by_cell.csv"):
        t5.append({"source": r["source"], "series": r["series"], "regime": r["regime"], "K_TRUE": r["k_true"],
                   **{f"{c}_{o}": r[f"{p}_{o}"] for c, p in (("CQ", "Q"), ("v1", "v1"), ("v2", "v2"))
                      for o in ("exact", "under", "over", "INCOMPLETE")}})
    wcsv(out / "csv/T5_v1_v2_selection_by_cell.csv", t5)
    diff = [r for r in t5 if not (r["CQ_exact"] == r["v1_exact"] == r["v2_exact"] == "10")]
    fig, ax = plt.subplots(figsize=(10, 0.28 * len(diff) + 1.2))
    labels = [f"{r['source']} {r['series']}-{r['regime']}-{r['K_TRUE']}" for r in diff]
    for m, c in enumerate(("CQ", "v1", "v2")):
        for i, r in enumerate(diff):
            left = 0
            for o in ("exact", "under", "over", "INCOMPLETE"):
                v = int(r[f"{c}_{o}"])
                if v:
                    ax.barh(i + (m - 1) * 0.27, v, left=left, height=0.25, color=OUT_COL[o], edgecolor="white", linewidth=1)
                left += v
    ax.set_yticks(range(len(diff)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("データ数（各セル 10）。各セルの 3 本は上から C_Q・v1・v2")
    ax.set_xlim(0, 10)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=OUT_COL[o], label=lab) for o, lab in
                       (("exact", "正解"), ("under", "過小"), ("over", "過大"), ("INCOMPLETE", "INCOMPLETE"))],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8)
    ax.set_title("K-exp2 の保存状態：C_Q・v1・v2 の選択（3 基準とも 10/10 正解のセルは省略、全セルは T5）", pad=28)
    fig.savefig(out / "fig/F3_v1_v2_selection.png")
    plt.close(fig)

    # T6 G four cells
    gsel = rcsv(G / "analysis/selection_by_dataset.csv")
    t6 = []
    for cell in ("G-A-b-9", "G-B-b-9", "G-A-b-3", "G-A-a-9"):
        rows = [r for r in gsel if r["cell"] == cell]
        for c, key in (("C_Q", "Q"), ("v1", "v1"), ("v2", "v2")):
            cnt = Counter(r[f"outcome_{key}"] for r in rows)
            t6.append({"cell": cell, "role": rows[0]["role"], "criterion": c, "n": len(rows),
                       **{o: cnt.get(o, 0) for o in ("exact", "under", "over", "INCOMPLETE")},
                       "K_hat_distribution": json.dumps(dict(sorted(Counter(r[f"K_hat_{key}"] for r in rows).items(),
                                                                    key=lambda kv: (kv[0] in ("", "None"), kv[0]))))})
    wcsv(out / "csv/T6_G_four_cells.csv", t6)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
    for ax, cell in zip(axes, ("G-A-b-9", "G-B-b-9", "G-A-b-3", "G-A-a-9")):
        rows = [r for r in t6 if r["cell"] == cell]
        for i, r in enumerate(rows):
            left = 0
            for o in ("exact", "under", "over", "INCOMPLETE"):
                v = r[o]
                if v:
                    ax.bar(i, v, bottom=left, width=0.6, color=OUT_COL[o], edgecolor="white", linewidth=1.5)
                    if v >= 3:
                        ax.text(i, left + v / 2, str(v), ha="center", va="center", fontsize=8,
                                color="white" if o in ("exact", "under") else TXT)
                left += v
        ax.set_xticks(range(3), ["C_Q", "v1", "v2"])
        ax.set_title(f"{cell}\n{rows[0]['role']}", fontsize=8.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("データ数 / 30")
    fig.legend(handles=[Patch(color=OUT_COL[o], label=lab) for o, lab in
                        (("exact", "正解"), ("under", "過小"), ("INCOMPLETE", "INCOMPLETE"))],
               loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8)
    fig.suptitle("確認実験 G（事前登録、新しい seed、各セル 30 データ）：選択結果", fontsize=10, color=TXT, y=1.08)
    fig.savefig(out / "fig/F4_G_four_cells.png")
    plt.close(fig)

    # T7 paired tables, T8 differences
    prim = json.loads((G / "analysis/primary.json").read_text())
    t7, t8 = [], []
    for cell in ("G-A-b-9", "G-B-b-9"):
        p = prim[cell]
        t = p["table"]
        t7.append({"cell": cell, "a_both_correct": t["a"], "b_v2_only": t["b"], "c_CQ_only": t["c"], "d_neither": t["d"],
                   "p_one_sided_exact_McNemar": p["p_one_sided"], "p_Holm": p["p_holm"],
                   "H0_rejected_Holm": p["reject_holm"]})
        t8.append({"cell": cell, "rate_v2": p["rate_v2"], "rate_CQ": p["rate_Q"],
                   "delta": p["diff_ci95_newcombe10"]["delta"],
                   "newcombe10_lo": p["diff_ci95_newcombe10"]["lo"], "newcombe10_hi": p["diff_ci95_newcombe10"]["hi"],
                   "newcombe11_lo": p["diff_ci95_newcombe11_cc_sensitivity"]["lo"],
                   "newcombe11_hi": p["diff_ci95_newcombe11_cc_sensitivity"]["hi"]})
    wcsv(out / "csv/T7_G_paired_tables.csv", t7)
    wcsv(out / "csv/T8_G_difference_ci.csv", t8)

    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6))
    for ax, r in zip(axes, t7):
        m = [[r["a_both_correct"], r["b_v2_only"]], [r["c_CQ_only"], r["d_neither"]]]
        ax.imshow([[0.25 if v else 0 for v in row] for row in m], cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{'abcd'[2 * i + j]} = {m[i][j]}", ha="center", va="center", fontsize=11, color=TXT)
        ax.set_xticks([0, 1], ["C_Q 正解", "C_Q 不正解"])
        ax.set_yticks([0, 1], ["v2 正解", "v2 不正解"])
        ax.grid(False)
        ax.set_title(f"{r['cell']}（n = 30）\n片側正確 McNemar p = {r['p_one_sided_exact_McNemar']:.3g}、Holm 後 {r['p_Holm']:.3g}",
                     fontsize=8.5)
    fig.suptitle("主要 2 セルの対応のある正誤表（判定は b と c だけに基づく）", fontsize=10, color=TXT, y=1.08)
    fig.savefig(out / "fig/F5_G_paired_tables.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 2.4))
    for i, r in enumerate(t8):
        ax.plot([r["newcombe11_lo"], r["newcombe11_hi"]], [i - 0.12] * 2, color=TXT2, lw=2, solid_capstyle="round")
        ax.plot([r["newcombe10_lo"], r["newcombe10_hi"]], [i + 0.12] * 2, color=COL["v2"], lw=2.5, solid_capstyle="round")
        ax.plot([r["delta"]], [i + 0.12], "o", color=COL["v2"], ms=7, mec="white", mew=1.5)
        ax.text(r["newcombe10_hi"] + 0.02, i + 0.12, f"Δ = {r['delta']:.3f}  [{r['newcombe10_lo']:.3f}, {r['newcombe10_hi']:.3f}]",
                va="center", fontsize=8)
        ax.text(r["newcombe11_hi"] + 0.02, i - 0.14, f"method 11 [{r['newcombe11_lo']:.3f}, {r['newcombe11_hi']:.3f}]",
                va="center", fontsize=7.5, color=TXT2)
    ax.axvline(0, color=TXT2, lw=1)
    ax.set_yticks([0, 1], [r["cell"] for r in t8])
    ax.set_xlim(-0.05, 1.45)
    ax.set_xlabel("正解率の差 v2 − C_Q（95 % 区間。上：Newcombe method 10、下：method 11（連続性補正））")
    ax.grid(axis="y", visible=False)
    ax.set_title("確認実験 G：正解率の差と 95 % 区間（method 10 は n = 30 で名目を下回ることがある）", fontsize=9)
    fig.savefig(out / "fig/F6_G_difference_ci.png")
    plt.close(fig)

    # T9 residual under-selection (v2) - K-exp2 saved states and G
    t9 = []
    for r in rcsv(V2 / "analysis/selection_by_dataset.csv"):
        if r["outcome_v2"] == "under":
            t9.append({"source": f"K-exp2 {r['source']}", "dataset": r["dataset_id"], "K_TRUE": r["k_true"],
                       "K_hat_CQ": r["K_hat_Q"], "K_hat_v1": r["K_hat_Lap_v1"], "K_hat_v2": r["K_hat_Lap_v2"],
                       "v2_margin_best_vs_second": r["gap_v2"], "C_Lap_v2_KTRUE_minus_Khat": r["dv2_khat_minus_ktrue"].lstrip("-"),
                       "n_mode_different": r["n_mode_different"]})
    by = defaultdict(lambda: defaultdict(list))
    for r in gf:
        by[r["dataset_id"]][r["k"]].append(float(r["v2_C_Lap"]))
    for r in gsel:
        if r["outcome_v2"] == "under":
            m = {k: sum(v) / 2 for k, v in by[r["dataset_id"]].items()}
            kh = int(r["K_hat_v2"])
            t9.append({"source": "G main", "dataset": r["dataset_id"], "K_TRUE": r["k_true"], "K_hat_CQ": r["K_hat_Q"],
                       "K_hat_v1": r["K_hat_v1"] or "INCOMPLETE", "K_hat_v2": kh,
                       "v2_margin_best_vs_second": r["margin_v2"], "C_Lap_v2_KTRUE_minus_Khat": m[int(r["k_true"])] - m[kh],
                       "n_mode_different": r["n_mode_different"]})
    wcsv(out / "csv/T9_residual_under_selection_v2.csv", t9)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    flags = [("flag_saddle_encountered", "鞍点を経由"), ("flag_nonquadratic", "非 2 次性"),
             ("flag_weak_curvature", "弱い曲率 λ_min < 0.1"), ("flag_multimodal", "多峰（2 開始点で別の峰）")]
    fcol = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    for ax, src in zip(axes, dict.fromkeys(r["source"] for r in t10)):
        rows = [r for r in t10 if r["source"] == src]
        x = [r["K_minus_K_TRUE"] for r in rows]
        for (f, lab), c in zip(flags, fcol):
            ax.plot(x, [100 * r[f] / r["n"] for r in rows], color=c, lw=2, marker="o", ms=3.5, label=lab)
        ax.axvline(0, color=TXT2, lw=1, ls=":")
        ax.set_title(src, fontsize=8.5)
        ax.set_xlabel("K − K_TRUE")
    axes[0].set_ylabel("v2 の診断の印が付いた割合（%）")
    axes[1].legend(loc="upper left", fontsize=7.5)
    fig.suptitle("多峰性・弱い曲率などの診断は K > K_TRUE に集中する（閾値は凍結値のまま）", fontsize=10, color=TXT, y=1.08)
    fig.savefig(out / "fig/F7_diagnostics_by_k.png")
    plt.close(fig)
    print("written", sorted(p.name for p in (out / "csv").iterdir()), sorted(p.name for p in (out / "fig").iterdir()))


if __name__ == "__main__":
    main()
