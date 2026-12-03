"""K-selection synthesis v2 (G + H): tables and figures. Display / descriptive only.

Reads committed primary records only (no fit, no criterion evaluation, no change to any frozen file):
  G : expfam/results/k_selection/k_confirmation_G_main_20261202/{run/per_fit.csv, analysis/selection_by_dataset.csv,
      analysis/primary.json}
  H : expfam/results/k_selection/k_nd_sensitivity_H_main_20261203/{run/per_fit.csv, analysis/summary.csv,
      analysis/selection.csv}

Step 1 (recheck): re-select K from per_fit.csv with the frozen rule (2-init mean per K, argmin, ties <= 1e-9 -> smaller K,
INCOMPLETE if any of the 20 values is not OK) for C_Q and C_Lap v2, independently of the frozen analysis scripts, and
compare with the committed selection CSVs. The script stops if any dataset differs.
Step 2: write source CSVs (csv/) and figures (fig/). H is EXPLORATORY: no test, no pooled rate, no difference CI.
The only inferential numbers shown are G's frozen primary results (McNemar + Holm, Newcombe intervals) read from primary.json.
S8 redraws H fig05 (outcome counts) from H analysis/summary.csv with non-overlapping labels; values are unchanged.

Usage: python tools/research_audit/k_selection_synthesis_v2_figs_20261203.py --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import beta  # noqa: E402

KS = Path("expfam/results/k_selection")
G = KS / "k_confirmation_G_main_20261202"
H = KS / "k_nd_sensitivity_H_main_20261203"
TIE = 1e-9
KS_RANGE = range(1, 11)
COL = {"C_Q": "#257de0", "v2": "#00b894"}
OUT_COL = {"exact": "#257de0", "under": "#f47230", "over": "#ec4647", "INCOMPLETE": "#b3b3b3"}
PAIR_COL = {"a": "#8fb8ea", "b": "#00b894", "c": "#ec4647", "d": "#cfcfcf"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
H_ORDER = ["H-n75-d15", "H-n150-d15", "H-n300-d15", "H-n150-d12", "H-n150-d30"]
H_LABEL = {"H-n75-d15": "H n=75, d=15", "H-n150-d15": "H n=150, d=15（基準）", "H-n300-d15": "H n=300, d=15",
           "H-n150-d12": "H n=150, d=12", "H-n150-d30": "H n=150, d=30"}
G_ORDER = ["G-A-b-9", "G-B-b-9", "G-A-b-3", "G-A-a-9"]
G_LABEL = {"G-A-b-9": "G A-b-9（主要1）", "G-B-b-9": "G B-b-9（主要2）", "G-A-b-3": "G A-b-3（対照）",
           "G-A-a-9": "G A-a-9（対照）"}

plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "BIZ UDGothic", "DejaVu Sans"], "font.size": 9,
                     "axes.edgecolor": GRID, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})


def rcsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wcsv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cp95(x, n):
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return lo, hi


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def select_from_per_fit(path, group_key, k_true_key="k_true"):
    """dataset -> {crit: (K_hat or None, outcome), 'means': {crit: {k: mean}}, group, k_true}"""
    by = defaultdict(lambda: defaultdict(list))
    meta = {}
    for r in rcsv(path):
        did = r["dataset_id"]
        meta[did] = (r[group_key], int(r[k_true_key]))
        ok = r.get("status") == "OK"
        q = fnum(r.get("C_Q")) if ok else None
        v2 = fnum(r.get("v2_C_Lap")) if ok and r.get("v2_status") == "OK" else None
        by[did][int(r["k"])].append((q, v2))
    res = {}
    for did, kd in by.items():
        grp, kt = meta[did]
        out = {"group": grp, "k_true": kt, "means": {}}
        for ci, crit in enumerate(("C_Q", "v2")):
            vals = {k: [x[ci] for x in kd[k]] for k in KS_RANGE}
            if any(len(v) != 2 or any(x is None for x in v) for v in vals.values()):
                out[crit] = (None, "INCOMPLETE")
                continue
            m = {k: sum(v) / 2 for k, v in vals.items()}
            out["means"][crit] = m
            best = min(KS_RANGE, key=lambda k: (m[k], k))
            best = min(k for k in KS_RANGE if m[k] <= m[best] + TIE)
            out[crit] = (best, "exact" if best == kt else ("under" if best < kt else "over"))
        res[did] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    od = Path(ap.parse_args().out)
    (od / "csv").mkdir(parents=True, exist_ok=True)
    (od / "fig").mkdir(parents=True, exist_ok=True)

    # ---------------- step 1: recheck against committed selection CSVs ----------------
    gsel = select_from_per_fit(G / "run/per_fit.csv", "cell")
    hsel = select_from_per_fit(H / "run/per_fit.csv", "cond")
    mism = []
    for r in rcsv(G / "analysis/selection_by_dataset.csv"):
        s = gsel[r["dataset_id"]]
        for crit, col in (("C_Q", "K_hat_Q"), ("v2", "K_hat_v2")):
            got = "" if s[crit][0] is None else str(s[crit][0])
            if got != r[col]:
                mism.append(("G", r["dataset_id"], crit, got, r[col]))
    for r in rcsv(H / "analysis/selection.csv"):
        s = hsel[r["dataset_id"]]
        for crit, col in (("C_Q", "K_hat_Q"), ("v2", "K_hat_v2")):
            got = "" if s[crit][0] is None else str(s[crit][0])
            if got != r[col]:
                mism.append(("H", r["dataset_id"], crit, got, r[col]))
    recheck = {"G_datasets": len(gsel), "H_datasets": len(hsel), "mismatches": mism, "PASS": not mism}
    (od / "recheck_selection.json").write_text(json.dumps(recheck, indent=1), encoding="utf-8")
    if mism:
        raise SystemExit(f"STOP: selection recheck mismatch {mism[:5]}")

    # ---------------- per-group tables ----------------
    groups = [(g, "G", G_LABEL[g], gsel) for g in G_ORDER] + [(c, "H", H_LABEL[c], hsel) for c in H_ORDER]
    rate_rows, pair_rows, khat_rows, k89_rows = [], [], [], []
    for grp, study, label, sel in groups:
        ds = sorted(d for d, s in sel.items() if s["group"] == grp)
        n = len(ds)
        for crit in ("C_Q", "v2"):
            oc = Counter(sel[d][crit][1] for d in ds)
            lo, hi = cp95(oc["exact"], n)
            rate_rows.append(dict(study=study, group=grp, label=label, criterion=crit, n=n, exact=oc["exact"],
                                  under=oc["under"], over=oc["over"], INCOMPLETE=oc["INCOMPLETE"],
                                  rate=oc["exact"] / n, cp95_lo=lo, cp95_hi=hi))
            kh = Counter(sel[d][crit][0] for d in ds)
            for k in KS_RANGE:
                khat_rows.append(dict(study=study, group=grp, label=label, criterion=crit, K=k, count=kh.get(k, 0)))
        t = Counter((sel[d]["v2"][1] == "exact", sel[d]["C_Q"][1] == "exact") for d in ds)
        pair_rows.append(dict(study=study, group=grp, label=label, n=n, a_both=t[(True, True)],
                              b_v2_only=t[(True, False)], c_CQ_only=t[(False, True)], d_neither=t[(False, False)]))
        for d in ds:
            s = sel[d]
            if s["k_true"] != 9:
                continue
            row = dict(study=study, group=grp, label=label, dataset_id=d)
            for crit in ("C_Q", "v2"):
                m = s["means"].get(crit)
                row[f"{crit}_C9_minus_C8"] = "" if m is None else m[9] - m[8]
                row[f"K_hat_{crit}"] = "" if s[crit][0] is None else s[crit][0]
            k89_rows.append(row)
    wcsv(od / "csv/S1_paired_tables_G_H.csv", pair_rows)
    wcsv(od / "csv/S2_exact_rate_cp95_G_H.csv", rate_rows)
    wcsv(od / "csv/S5_khat_distribution_G_H.csv", khat_rows)
    wcsv(od / "csv/S6_C9_minus_C8_G_H.csv", k89_rows)
    prim = json.loads((G / "analysis/primary.json").read_text(encoding="utf-8"))
    g_inf = [dict(cell=c, n=prim[c]["n"], a=prim[c]["table"]["a"], b=prim[c]["table"]["b"], c=prim[c]["table"]["c"],
                  d=prim[c]["table"]["d"], p_one_sided=prim[c]["p_one_sided"], p_holm=prim[c]["p_holm"],
                  reject_holm=prim[c]["reject_holm"], delta=prim[c]["diff_ci95_newcombe10"]["delta"],
                  newcombe10_lo=prim[c]["diff_ci95_newcombe10"]["lo"], newcombe10_hi=prim[c]["diff_ci95_newcombe10"]["hi"],
                  newcombe11_lo=prim[c]["diff_ci95_newcombe11_cc_sensitivity"]["lo"],
                  newcombe11_hi=prim[c]["diff_ci95_newcombe11_cc_sensitivity"]["hi"]) for c in ("G-A-b-9", "G-B-b-9")]
    wcsv(od / "csv/S7_G_primary_inference.csv", g_inf)
    pen = [dict(group=g, n=n, d=d, penalty_step_8_to_9=(d - 8) * math.log(n))
           for g, n, d in [("G-A-b-9", 150, 15), ("G-B-b-9", 150, 15), ("H-n75-d15", 75, 15), ("H-n150-d15", 150, 15),
                           ("H-n300-d15", 300, 15), ("H-n150-d12", 150, 12), ("H-n150-d30", 150, 30)]]
    wcsv(od / "csv/S6b_penalty_step.csv", pen)
    hsum = [r for r in rcsv(H / "analysis/summary.csv")]
    s8 = [dict(cond=r["cond"], n=r["n"], d=r["d"], criterion=r["criterion"], exact=r["exact"], under=r["under"],
               over=r["over"], INCOMPLETE=r["INCOMPLETE"]) for r in hsum]
    wcsv(od / "csv/S8_H_outcomes_from_summary.csv", s8)

    R = {(r["group"], r["criterion"]): r for r in rate_rows}

    # ---------------- S1: paired tables ----------------
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labels = [r["label"] for r in pair_rows]
    y = list(range(len(pair_rows)))[::-1]
    for yi, r in zip(y, pair_rows):
        left = 0
        for key, col in (("a_both", "a"), ("b_v2_only", "b"), ("c_CQ_only", "c"), ("d_neither", "d")):
            v = r[key] / r["n"]
            if v:
                ax.barh(yi, v, left=left, color=PAIR_COL[col], edgecolor="white", linewidth=1.5, height=0.62)
                if r[key] >= 2:
                    ax.text(left + v / 2, yi, str(r[key]), ha="center", va="center", fontsize=7.5, color=TXT)
            left += v
    ax.set_yticks(y, [f"{lab}（{r['n']}）" for lab, r in zip(labels, pair_rows)], fontsize=8)
    ax.axhline(len(H_ORDER) - 0.5, color=TXT2, lw=0.8, ls="--")
    ax.set_xlim(0, 1)
    ax.set_xlabel("データの割合（棒の中の数字はデータ数）")
    ax.legend(handles=[Patch(color=PAIR_COL["a"], label="両方正解"), Patch(color=PAIR_COL["b"], label="v2 だけ正解"),
                       Patch(color=PAIR_COL["c"], label="C_Q だけ正解"), Patch(color=PAIR_COL["d"], label="両方不正解")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8)
    ax.set_title("C_Q と C_Lap v2 の対応のある正誤（上：G 確認、30 データ／下：H 探索、10 データ）", fontsize=9.5, pad=22)
    fig.savefig(od / "fig/S1_paired_tables_G_H.png")
    plt.close(fig)

    # ---------------- S2: exact rates with CP intervals ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [4, 5]}, sharey=True)
    for ax, order, title in ((axes[0], G_ORDER, "実験 G（事前登録・確認、各 30 データ）"),
                             (axes[1], H_ORDER, "実験 H（探索的、各 10 データ、検定なし）")):
        for i, g in enumerate(order):
            for j, crit in enumerate(("C_Q", "v2")):
                r = R[(g, crit)]
                x = i + (j - 0.5) * 0.28
                ax.vlines(x, r["cp95_lo"], r["cp95_hi"], color=COL[crit], lw=2.2, alpha=0.45)
                ax.plot(x, r["rate"], "o", color=COL[crit], ms=7, mec="white", mew=1.2)
        ax.set_xticks(range(len(order)), [(G_LABEL if g.startswith("G") else H_LABEL)[g].replace("（", "\n（")
                                          .replace("H ", "").replace("G ", "") for g in order], fontsize=7.5)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(-0.04, 1.04)
    axes[0].set_ylabel("生成時の K（K_TRUE）を選んだ割合")
    fig.legend(handles=[plt.Line2D([], [], marker="o", color=COL[c], lw=2, label=lab)
                        for c, lab in (("C_Q", "C_Q"), ("v2", "C_Lap v2"))], loc="upper center",
               bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8)
    fig.suptitle("正解率と Clopper–Pearson 95 % 区間（条件ごと。条件をまとめた正解率は作らない）", fontsize=10, y=1.1)
    fig.savefig(od / "fig/S2_exact_rate_cp95_G_H.png")
    plt.close(fig)

    # ---------------- S3 / S4: n-wise and d-wise ----------------
    for name, conds, xs, xlab, title in (
            ("S3_by_n", ["H-n75-d15", "H-n150-d15", "H-n300-d15"], [75, 150, 300], "n（ノード数）", "n 感度（d = 15、K_TRUE = 9、regime b、Poisson-X / Bernoulli-Y）"),
            ("S4_by_d", ["H-n150-d12", "H-n150-d15", "H-n150-d30"], [12, 15, 30], "d（属性数）", "d 感度（n = 150、K_TRUE = 9、regime b、Poisson-X / Bernoulli-Y）")):
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        src = []
        for j, crit in enumerate(("C_Q", "v2")):
            off = (j - 0.5) * (0.035 if name == "S3_by_n" else 0.5)
            pts = []
            for c, x in zip(conds, xs):
                r = R[(c, crit)]
                xx = x * (1 + off) if name == "S3_by_n" else x + off
                ax.vlines(xx, r["cp95_lo"], r["cp95_hi"], color=COL[crit], lw=2.2, alpha=0.4)
                pts.append((xx, r["rate"]))
                src.append(dict(study="H", group=c, x=x, criterion=crit, exact=r["exact"], n=r["n"], rate=r["rate"],
                                cp95_lo=r["cp95_lo"], cp95_hi=r["cp95_hi"]))
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=COL[crit], lw=2, ms=6, mec="white",
                    label=("C_Q" if crit == "C_Q" else "C_Lap v2") + "（H）")
            rg = R[("G-A-b-9", crit)]
            gx = 150 if name == "S3_by_n" else 15
            gxx = gx * (1 + off * 2.2) if name == "S3_by_n" else gx + off * 2.2
            ax.vlines(gxx, rg["cp95_lo"], rg["cp95_hi"], color=COL[crit], lw=1.2, ls=":")
            ax.plot(gxx, rg["rate"], "D", mfc="white", mec=COL[crit], ms=6, mew=1.6,
                    label=("C_Q" if crit == "C_Q" else "C_Lap v2") + "（G A-b-9、30 データ）")
            src.append(dict(study="G", group="G-A-b-9", x=gx, criterion=crit, exact=rg["exact"], n=rg["n"],
                            rate=rg["rate"], cp95_lo=rg["cp95_lo"], cp95_hi=rg["cp95_hi"]))
        if name == "S3_by_n":
            ax.set_xscale("log")
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.minorticks_off()
        ax.set_xlabel(xlab)
        ax.set_ylabel("K_TRUE = 9 を選んだ割合")
        ax.set_ylim(-0.04, 1.04)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.savefig(od / f"fig/{name}.png")
        plt.close(fig)
        wcsv(od / f"csv/{name}.csv", src)

    # ---------------- S5: K-hat distribution ----------------
    order = ["G-A-b-9"] + H_ORDER
    fig, axes = plt.subplots(1, len(order), figsize=(13, 2.9), sharey=False)
    for ax, g in zip(axes, order):
        n = R[(g, "C_Q")]["n"]
        for j, crit in enumerate(("C_Q", "v2")):
            cnt = {r["K"]: r["count"] for r in khat_rows if r["group"] == g and r["criterion"] == crit}
            ax.bar([k + (j - 0.5) * 0.38 for k in KS_RANGE], [cnt[k] for k in KS_RANGE], width=0.36, color=COL[crit])
        ax.axvline(9, color=TXT2, ls=":", lw=1)
        ax.set_xticks([1, 3, 5, 7, 9])
        ax.set_ylim(0, n * 1.05)
        ax.set_title((G_LABEL if g.startswith("G") else H_LABEL)[g] + f"\n（{n} データ）", fontsize=8)
        ax.set_xlabel("選ばれた K")
    axes[0].set_ylabel("データ数")
    fig.legend(handles=[Patch(color=COL["C_Q"], label="C_Q"), Patch(color=COL["v2"], label="C_Lap v2")],
               loc="upper right", bbox_to_anchor=(1.0, 1.12), ncol=2, fontsize=8)
    fig.suptitle("選ばれた K の分布（点線 = K_TRUE = 9）", fontsize=10, y=1.1)
    fig.savefig(od / "fig/S5_khat_distribution_G_H.png")
    plt.close(fig)

    # ---------------- S6: C(9) - C(8) ----------------
    order = ["G-A-b-9", "G-B-b-9"] + H_ORDER
    penm = {p["group"]: p["penalty_step_8_to_9"] for p in pen}
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, g in enumerate(order):
        for j, crit in enumerate(("C_Q", "v2")):
            vals = [r[f"{crit}_C9_minus_C8"] for r in k89_rows if r["group"] == g and r[f"{crit}_C9_minus_C8"] != ""]
            xs_ = [i + (j - 0.5) * 0.34 + ((k % 5) - 2) * 0.03 for k in range(len(vals))]
            ax.scatter(xs_, vals, s=14, color=COL[crit], alpha=0.8, edgecolor="none")
    ax.axhline(0, color=TXT, lw=0.9)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylim(-1500, 1000)
    ax.set_xticks(range(len(order)), [(G_LABEL if g.startswith("G") else H_LABEL)[g].replace("（", "\n（")
                                      .replace("H ", "") + f"\n罰則の増分 {penm[g]:.1f}" for g in order], fontsize=7.5)
    ax.set_ylabel("C(9) − C(8)（2 init 平均）\n負なら K = 9 が有利")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=5, color=COL[c], label=lab)
                       for c, lab in (("C_Q", "C_Q"), ("v2", "C_Lap v2"))], loc="upper center",
              bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=8)
    ax.set_title("K = 8 と K = 9 の評価値の差（データごと。罰則の増分 = (d − 8) ln n は両基準に共通）", fontsize=9.5, pad=26)
    fig.savefig(od / "fig/S6_C9_minus_C8_G_H.png")
    plt.close(fig)

    # ---------------- S7: G primary inference ----------------
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for i, r in enumerate(g_inf):
        yy = 1 - i
        ax.hlines(yy + 0.12, r["newcombe10_lo"], r["newcombe10_hi"], color=COL["v2"], lw=3)
        ax.hlines(yy - 0.12, r["newcombe11_lo"], r["newcombe11_hi"], color=TXT2, lw=2)
        ax.plot(r["delta"], yy, "o", color=TXT, ms=6)
        ax.text(1.02, yy, f"表 b={r['b']}・c={r['c']}\nHolm 後 p = {r['p_holm']:.2g}", va="center", fontsize=7.5)
    ax.axvline(0, color=TXT, lw=0.9)
    ax.set_yticks([1, 0], [G_LABEL["G-A-b-9"], G_LABEL["G-B-b-9"]])
    ax.set_xlim(-0.1, 1.0)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("正解率の差 Δ = v2 − C_Q（点）と 95 % 区間")
    ax.legend(handles=[plt.Line2D([], [], color=COL["v2"], lw=3, label="Newcombe method 10（主）"),
                       plt.Line2D([], [], color=TXT2, lw=2, label="method 11（連続性補正、感度）")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.5)
    ax.set_title("実験 G の主要な結果（正確な片側 McNemar、Holm 補正、事前登録）", fontsize=9.5, pad=20)
    fig.savefig(od / "fig/S7_G_primary_inference.png")
    plt.close(fig)

    # ---------------- S8: H fig05 redrawn (display only) ----------------
    crit_order = ["C_Q", "C_Lap v1", "C_Lap v2"]
    short = {"C_Q": "C_Q", "C_Lap v1": "v1", "C_Lap v2": "v2"}
    S = {(r["cond"], r["criterion"]): r for r in hsum}
    fig, axes = plt.subplots(1, len(H_ORDER), figsize=(11.5, 3.2), sharey=True)
    for ax, c in zip(axes, H_ORDER):
        for i, crit in enumerate(crit_order):
            r = S[(c, crit)]
            b = 0
            for o in ("exact", "under", "over", "INCOMPLETE"):
                v = int(r[o])
                if v:
                    ax.bar(i, v, bottom=b, color=OUT_COL[o], edgecolor="white", width=0.7)
                    ax.text(i, b + v / 2, str(v), ha="center", va="center", fontsize=7.5, color="white" if o != "INCOMPLETE" else TXT)
                b += v
        ax.set_xticks(range(3), [short[c_] for c_ in crit_order], fontsize=8)
        ax.set_title(H_LABEL[c].replace("H ", ""), fontsize=8.5)
        ax.set_ylim(0, 10.5)
    axes[0].set_ylabel("データ数（各条件 10）")
    fig.legend(handles=[Patch(color=OUT_COL[o], label=o) for o in OUT_COL], loc="upper center",
               bbox_to_anchor=(0.5, 1.1), ncol=4, fontsize=8)
    fig.suptitle("実験 H：exact / under / over / INCOMPLETE（H 図 5 の描き直し。値は analysis/summary.csv のまま）",
                 fontsize=9.5, y=1.17)
    fig.savefig(od / "fig/S8_H_outcomes_redrawn.png")
    plt.close(fig)

    inputs = [G / "run/per_fit.csv", G / "analysis/selection_by_dataset.csv", G / "analysis/primary.json",
              H / "run/per_fit.csv", H / "analysis/summary.csv", H / "analysis/selection.csv"]
    (od / "inputs_sha256.json").write_text(json.dumps({p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                                       for p in inputs}, indent=1), encoding="utf-8")
    # ---------------- manifest ----------------
    files = sorted(p for p in od.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    with open(od / "SHA256SUMS", "w", encoding="utf-8", newline="\n") as f:
        for p in files:
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(od).as_posix()}\n")
    print(json.dumps(recheck, indent=1))


if __name__ == "__main__":
    main()
