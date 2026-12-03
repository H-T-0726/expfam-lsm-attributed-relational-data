"""Pre-specified DESCRIPTIVE analysis of experiment H (n / d sensitivity; exploratory).

Usage: python analyze_k_nd_h.py --run <run dir> --protocol <frozen protocol> --out <dir>

* Refuses if a recorded fit is not in the manifest or its seeds / (n, d) differ from it.
* A condition is analysed only when all its 200 fits are recorded; otherwise it is listed as
  NOT EXECUTED / PARTIAL and no selection is computed for it (never imputed).
* Selection per dataset and criterion (C_Q, C_Lap v1, C_Lap v2): mean over the 2 inits for each
  K, argmin, ties <= 1e-9 -> smaller K, INCOMPLETE if any of the 20 values is not OK.
* No hypothesis test; no pooling across conditions.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_k_nd_h as H  # noqa: E402

CRIT = {"Q": ("C_Q", None), "v1": ("v1_C_Lap", "v1_status"), "v2": ("v2_C_Lap", "v2_status")}
LABEL = {"Q": "C_Q", "v1": "C_Lap v1", "v2": "C_Lap v2"}
TIE = 1e-9


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def clopper_pearson(x, n, conf=0.95):
    from scipy.stats import beta
    a = (1 - conf) / 2
    lo = 0.0 if x == 0 else float(beta.ppf(a, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a, x + 1, n - x))
    return lo, hi


def value(rec, crit):
    col, stcol = CRIT[crit]
    if rec.get("status") != "OK":
        return None
    if stcol is not None and rec.get(stcol) != "OK":
        return None
    return fnum(rec.get(col))


def select(by_k: dict, crit: str, ks):
    means = {}
    for k in ks:
        vals = [value(by_k[k][t], crit) for t in sorted(by_k[k])]
        if len(vals) != 2 or any(v is None for v in vals):
            return None, None, None
        means[k] = sum(vals) / 2
    best = min(means.values())
    kh = min(k for k, v in means.items() if v <= best + TIE)
    rest = sorted(v for k, v in means.items() if k != kh)
    return kh, rest[0] - means[kh], means


def outcome(kh, kt):
    return "INCOMPLETE" if kh is None else "exact" if kh == kt else "under" if kh < kt else "over"


def load_run(run: Path, proto: dict):
    rows = H.build_manifest(proto, "main")
    man = {r["fit_id"]: r for r in rows}
    done, notes = H.read_done(run / "fits.jsonl")
    if notes:
        raise SystemExit(f"REFUSED: truncated records {notes}")
    for fid, rec in done.items():
        m = man.get(fid)
        if m is None:
            raise SystemExit(f"REFUSED: record not in manifest {fid}")
        for k in ("data_seed", "init_seed", "mc_seed", "k", "t", "k_true", "rep", "n", "d"):
            if int(rec[k]) != int(m[k]):
                raise SystemExit(f"REFUSED: {fid} {k} differs from the manifest")
    return rows, done


def analyse(run: Path, proto: dict) -> dict:
    rows, done = load_run(run, proto)
    des = proto["design"]
    kt = int(des["k_true"])
    ks = list(des["k_candidates"])
    conds = {c["cond"]: c for c in des["conditions"]}
    status = {}
    for c in conds:
        need = [r["fit_id"] for r in rows if r["cond"] == c]
        have = sum(f in done for f in need)
        status[c] = "COMPLETE" if have == len(need) else "NOT EXECUTED" if have == 0 else f"PARTIAL ({have}/{len(need)})"
    by = defaultdict(lambda: defaultdict(dict))
    for rec in done.values():
        by[rec["dataset_id"]][int(rec["k"])][int(rec["t"])] = rec
    sel = []
    for ds in sorted({r["dataset_id"] for r in rows if status[r["cond"]] == "COMPLETE"},
                     key=lambda x: (list(conds).index(next(r["cond"] for r in rows if r["dataset_id"] == x)),
                                    int(x.rsplit("-r", 1)[1]))):
        any_rec = by[ds][ks[0]][0]
        row = {"dataset_id": ds, "cond": any_rec["cond"], "n": int(any_rec["n"]), "d": int(any_rec["d"]),
               "rep": int(any_rec["rep"]), "k_true": kt, "data_seed": int(any_rec["data_seed"])}
        for c in CRIT:
            kh, mg, means = select(by[ds], c, ks)
            row[f"K_hat_{c}"] = kh
            row[f"outcome_{c}"] = outcome(kh, kt)
            row[f"margin_{c}"] = mg
            for t in (0, 1):
                vals = {k: value(by[ds][k][t], c) for k in ks}
                row[f"K_hat_{c}_t{t}"] = (None if any(v is None for v in vals.values())
                                          else min(k for k, v in vals.items() if v <= min(vals.values()) + TIE))
            if means:
                for k in ks:
                    row[f"{c}_mean_K{k}"] = means[k]
        # K = 8 vs 9 decomposition for C_Lap v2
        ell = {}
        for k in (8, 9):
            e = [fnum(by[ds][k][t].get("v2_ell_Lap")) for t in (0, 1)]
            ell[k] = None if None in e else sum(e) / 2
        n, d = row["n"], row["d"]
        row["v2_dell_9_minus_8"] = None if None in ell.values() else ell[9] - ell[8]
        row["penalty_step_8_to_9"] = (H_dk(9, d) - H_dk(8, d)) * math.log(n)
        row["n_mode_different"] = sum(by[ds][k][t].get("mode_relation") == "DIFFERENT" for k in ks for t in (0, 1))
        row["n_v1_not_ok"] = sum(by[ds][k][t].get("v1_status") != "OK" for k in ks for t in (0, 1))
        row["n_v2_not_ok"] = sum(by[ds][k][t].get("v2_status") != "OK" for k in ks for t in (0, 1))
        sel.append(row)

    summary, paired, curves, k89, pen, timing, diag = [], [], [], [], [], [], []
    for c, cd in conds.items():
        srows = [r for r in sel if r["cond"] == c]
        n, d = int(cd["n"]), int(cd["d"])
        pen.append({"cond": c, "n": n, "d": d, "ln_n": math.log(n),
                    **{f"d_K{k}": H_dk(k, d) for k in ks},
                    **{f"penalty_K{k}": H_dk(k, d) * math.log(n) for k in ks},
                    "step_8_to_9": (H_dk(9, d) - H_dk(8, d)) * math.log(n),
                    "step_7_to_9": (H_dk(9, d) - H_dk(7, d)) * math.log(n)})
        if not srows:
            summary.append({"cond": c, "n": n, "d": d, "status": status[c]})
            continue
        for crit in CRIT:
            cnt = Counter(r[f"outcome_{crit}"] for r in srows)
            lo, hi = clopper_pearson(cnt["exact"], len(srows))
            summary.append({"cond": c, "n": n, "d": d, "status": status[c], "criterion": LABEL[crit],
                            "n_datasets": len(srows), **{o: cnt.get(o, 0) for o in ("exact", "under", "over", "INCOMPLETE")},
                            "exact_cp95_lo": lo, "exact_cp95_hi": hi,
                            "K_hat_distribution": json.dumps(dict(sorted(Counter(str(r[f"K_hat_{crit}"]) for r in srows).items()))),
                            "inits_agree": sum(r[f"K_hat_{crit}_t0"] is not None and r[f"K_hat_{crit}_t0"] == r[f"K_hat_{crit}_t1"] for r in srows),
                            "margin_min": min((r[f"margin_{crit}"] for r in srows if r[f"margin_{crit}"] is not None), default=None),
                            "margin_median": (st.median([r[f"margin_{crit}"] for r in srows if r[f"margin_{crit}"] is not None])
                                              if any(r[f"margin_{crit}"] is not None for r in srows) else None)})
            # criterion curve relative to K_TRUE (median over complete datasets)
            for k in ks:
                diffs = [r[f"{crit}_mean_K{k}"] - r[f"{crit}_mean_K{kt}"] for r in srows if f"{crit}_mean_K{k}" in r]
                curves.append({"cond": c, "criterion": LABEL[crit], "K": k, "n_datasets": len(diffs),
                               "median_C_K_minus_C_KTRUE": st.median(diffs) if diffs else None,
                               "min": min(diffs) if diffs else None, "max": max(diffs) if diffs else None})
        t = Counter()
        for r in srows:
            v, q = r["outcome_v2"] == "exact", r["outcome_Q"] == "exact"
            t["a" if v and q else "b" if v else "c" if q else "d"] += 1
        paired.append({"cond": c, "n": n, "d": d, "a_both": t["a"], "b_v2_only": t["b"], "c_CQ_only": t["c"], "d_neither": t["d"]})
        for r in srows:
            k89.append({"cond": c, "dataset_id": r["dataset_id"], "n": n, "d": d,
                        **{f"{LABEL[cr]}_C9_minus_C8": (r[f"{cr}_mean_K9"] - r[f"{cr}_mean_K8"]) if f"{cr}_mean_K9" in r else None
                           for cr in CRIT},
                        "v2_minus2_dell": None if r["v2_dell_9_minus_8"] is None else -2 * r["v2_dell_9_minus_8"],
                        "penalty_step_8_to_9": r["penalty_step_8_to_9"],
                        "K_hat_Q": r["K_hat_Q"], "K_hat_v2": r["K_hat_v2"]})
        recs = [x for x in done.values() if x["cond"] == c]
        timing.append({"cond": c, "n": n, "d": d, "n_fits": len(recs),
                       "fit_s_mean": st.mean(float(x.get("runtime_s") or 0) for x in recs),
                       "fit_s_max": max(float(x.get("runtime_s") or 0) for x in recs),
                       "lap_s_mean": st.mean(float(x.get("v2_seconds") or 0) + float(x.get("v1_seconds") or 0) for x in recs),
                       "lap_s_max": max(float(x.get("v2_seconds") or 0) + float(x.get("v1_seconds") or 0) for x in recs),
                       "v2_peak_MB_max": max(float(x.get("v2_peak_traced_MB") or 0) for x in recs),
                       "cpu_h": sum(float(x.get("job_seconds") or 0) for x in recs) / 3600})
        for dk in sorted({int(x["k"]) - kt for x in recs}):
            rr = [x for x in recs if int(x["k"]) - kt == dk]
            diag.append({"cond": c, "K_minus_K_TRUE": dk, "n": len(rr),
                         "fit_OK": sum(x.get("status") == "OK" for x in rr),
                         "v1_OK": sum(x.get("v1_status") == "OK" for x in rr),
                         "v2_OK": sum(x.get("v2_status") == "OK" for x in rr),
                         **{f: sum(str(x.get(f)) == "True" for x in rr) for f in
                            ("flag_multimodal", "flag_weak_curvature", "flag_nonquadratic", "flag_saddle_encountered", "rank_disagree")},
                         "mode_DIFFERENT": sum(x.get("mode_relation") == "DIFFERENT" for x in rr),
                         "certificate_max": max((fnum(x.get("Z_last_certificate_abs_dC")) or 0) for x in rr)})
    return {"condition_status": status, "selection": sel, "summary": summary, "paired": paired, "curves": curves,
            "k8_k9": k89, "penalty": pen, "timing": timing, "diagnostics": diag,
            "n_records": len(done), "n_manifest": len(rows)}


def H_dk(k, d):
    return k * d - k * (k - 1) // 2


def figures(res: dict, proto: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "DejaVu Sans"], "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "axes.axisbelow": True, "figure.dpi": 150,
                         "savefig.bbox": "tight", "legend.frameon": False})
    col = {"C_Q": "#257de0", "C_Lap v1": "#f47230", "C_Lap v2": "#00b894"}
    ocol = {"exact": "#257de0", "under": "#f47230", "over": "#ec4647", "INCOMPLETE": "#b3b3b3"}
    S = [s for s in res["summary"] if "criterion" in s]
    nsweep = ["H-n75-d15", "H-n150-d15", "H-n300-d15"]
    dsweep = ["H-n150-d12", "H-n150-d15", "H-n150-d30"]
    done_c = {c for c, v in res["condition_status"].items() if v == "COMPLETE"}

    def sweep_plot(conds, xkey, fname, title):
        fig, ax = plt.subplots(figsize=(6, 3.4))
        for crit in ("C_Q", "C_Lap v1", "C_Lap v2"):
            pts = [s for c in conds for s in S if s["cond"] == c and s["criterion"] == crit]
            if not pts:
                continue
            x = [s[xkey] for s in pts]
            y = [s["exact"] / s["n_datasets"] for s in pts]
            ax.plot(x, y, marker="o", lw=2, color=col[crit], label=crit)
            for s in pts:
                ax.vlines(s[xkey], s["exact_cp95_lo"], s["exact_cp95_hi"], color=col[crit], alpha=0.35, lw=6)
        ax.set_xticks([int(c.split("-")[1 if xkey == "n" else 2][1:]) for c in conds])
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel(xkey)
        ax.set_ylabel("K_TRUE = 9 を選んだ割合（各 10 データ）")
        miss = [c for c in conds if c not in done_c]
        ax.set_title(title + (f"（未実施：{', '.join(miss)}）" if miss else ""), fontsize=9)
        ax.legend(fontsize=8)
        fig.savefig(out / fname)
        plt.close(fig)

    sweep_plot(nsweep, "n", "fig01_exact_by_n.png", "n 感度（d = 15）。帯は Clopper–Pearson 95 %")
    sweep_plot(dsweep, "d", "fig02_exact_by_d.png", "d 感度（n = 150）。帯は Clopper–Pearson 95 %")

    order = [c for c in proto["design"]["execution_order"] if c in done_c]
    # fig03 paired table per condition
    fig, axes = plt.subplots(1, max(1, len(order)), figsize=(2.4 * max(1, len(order)), 2.6), squeeze=False)
    for ax, c in zip(axes[0], order):
        p = next(x for x in res["paired"] if x["cond"] == c)
        m = [[p["a_both"], p["b_v2_only"]], [p["c_CQ_only"], p["d_neither"]]]
        ax.imshow([[0.25 if v else 0 for v in r] for r in m], cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(m[i][j]), ha="center", va="center", fontsize=11)
        ax.set_xticks([0, 1], ["C_Q 正解", "不正解"])
        ax.set_yticks([0, 1], ["v2 正解", "不正解"])
        ax.grid(False)
        ax.set_title(c, fontsize=8.5)
    fig.suptitle("C_Q と C_Lap v2 の対応のある正誤表（記述のみ、検定なし）", y=1.05, fontsize=10)
    fig.savefig(out / "fig03_paired_v2_vs_CQ.png")
    plt.close(fig)
    # fig04 K_hat distribution
    fig, axes = plt.subplots(1, max(1, len(order)), figsize=(2.6 * max(1, len(order)), 3), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], order):
        rr = [r for r in res["selection"] if r["cond"] == c]
        for m, (crit, lab) in enumerate((("Q", "C_Q"), ("v1", "C_Lap v1"), ("v2", "C_Lap v2"))):
            cnt = Counter(r[f"K_hat_{crit}"] for r in rr if r[f"K_hat_{crit}"] is not None)
            ks = list(range(1, 11))
            ax.bar([k + (m - 1) * 0.27 for k in ks], [cnt.get(k, 0) for k in ks], width=0.25, color=col[lab], label=lab)
        ax.axvline(9, color="#666", ls=":", lw=1)
        ax.set_title(c, fontsize=8.5)
        ax.set_xlabel("選ばれた K")
    axes[0][0].set_ylabel("データ数")
    axes[0][-1].legend(fontsize=7)
    fig.suptitle("選ばれた K の分布（点線 = K_TRUE）", y=1.03, fontsize=10)
    fig.savefig(out / "fig04_khat_distribution.png")
    plt.close(fig)
    # fig05 outcome stacks
    fig, ax = plt.subplots(figsize=(1.5 * max(1, len(order)) + 2, 3.2))
    xt, xl = [], []
    for i, c in enumerate(order):
        for m, crit in enumerate(("C_Q", "C_Lap v1", "C_Lap v2")):
            s = next(x for x in S if x["cond"] == c and x["criterion"] == crit)
            x = i * 4 + m
            b = 0
            for o in ("exact", "under", "over", "INCOMPLETE"):
                if s[o]:
                    ax.bar(x, s[o], bottom=b, color=ocol[o], edgecolor="white", width=0.8)
                b += s[o]
            xt.append(x)
            xl.append(f"{c.replace('H-', '')}\n{crit.replace('C_Lap ', '')}")
    ax.set_xticks(xt, xl, fontsize=6.5)
    ax.set_ylabel("データ数 / 10")
    ax.legend(handles=[Patch(color=ocol[o], label=o) for o in ocol], fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(out / "fig05_outcomes.png")
    plt.close(fig)
    # fig06 criterion curves
    fig, axes = plt.subplots(1, max(1, len(order)), figsize=(2.6 * max(1, len(order)), 3), squeeze=False)
    for ax, c in zip(axes[0], order):
        for crit in ("C_Q", "C_Lap v2"):
            pts = [x for x in res["curves"] if x["cond"] == c and x["criterion"] == crit and x["median_C_K_minus_C_KTRUE"] is not None]
            ax.plot([x["K"] for x in pts], [x["median_C_K_minus_C_KTRUE"] for x in pts], marker="o", ms=3, color=col[crit], label=crit)
        ax.axhline(0, color="#666", lw=1)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_title(c, fontsize=8.5)
        ax.set_xlabel("K")
    axes[0][0].set_ylabel("C(K) − C(9) の中央値（負なら K の方が良い）")
    axes[0][-1].legend(fontsize=7)
    fig.savefig(out / "fig06_criterion_curves.png")
    plt.close(fig)
    # fig07 K8 vs K9
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for i, c in enumerate(order):
        rr = [x for x in res["k8_k9"] if x["cond"] == c]
        for m, crit in enumerate(("C_Q", "C_Lap v2")):
            ys = [x[f"{crit}_C9_minus_C8"] for x in rr if x[f"{crit}_C9_minus_C8"] is not None]
            ax.scatter([i + (m - 0.5) * 0.3] * len(ys), ys, s=14, color=col[crit], label=crit if i == 0 else None, alpha=0.8)
    ax.axhline(0, color="#666", lw=1)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xticks(range(len(order)), order, fontsize=7.5)
    ax.set_ylabel("C(9) − C(8)（正なら K = 8 が有利）")
    ax.legend(fontsize=8)
    fig.savefig(out / "fig07_k8_vs_k9.png")
    plt.close(fig)
    # fig08 penalty
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for c in proto["design"]["execution_order"]:
        p = next(x for x in res["penalty"] if x["cond"] == c)
        ax.plot(range(1, 11), [p[f"penalty_K{k}"] for k in range(1, 11)], marker="o", ms=3, label=f"{c}（8→9 の増分 {p['step_8_to_9']:.1f}）")
    ax.set_xlabel("K")
    ax.set_ylabel("罰則 d_K ln n")
    ax.legend(fontsize=7)
    fig.savefig(out / "fig08_penalty.png")
    plt.close(fig)
    # fig09 timing
    fig, ax = plt.subplots(figsize=(6, 3))
    tt = [x for x in res["timing"]]
    ax.bar([i - 0.2 for i in range(len(tt))], [x["fit_s_mean"] for x in tt], width=0.4, color="#257de0", label="fit（平均 s）")
    ax.bar([i + 0.2 for i in range(len(tt))], [x["lap_s_mean"] for x in tt], width=0.4, color="#00b894", label="C_Lap v1+v2（平均 s）")
    ax.set_xticks(range(len(tt)), [x["cond"] for x in tt], fontsize=7.5)
    ax.legend(fontsize=8)
    fig.savefig(out / "fig09_timing.png")
    plt.close(fig)
    # fig10 diagnostics
    fig, axes = plt.subplots(1, max(1, len(order)), figsize=(2.6 * max(1, len(order)), 3), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], order):
        dd = [x for x in res["diagnostics"] if x["cond"] == c]
        for f, lab, cc in (("flag_saddle_encountered", "鞍点", "#257de0"), ("flag_nonquadratic", "非2次", "#f47230"),
                           ("flag_weak_curvature", "弱い曲率", "#00b894"), ("flag_multimodal", "多峰", "#f2a600")):
            ax.plot([x["K_minus_K_TRUE"] for x in dd], [x[f] / x["n"] for x in dd], marker="o", ms=3, color=cc, label=lab)
        ax.set_title(c, fontsize=8.5)
        ax.set_xlabel("K − K_TRUE")
    axes[0][0].set_ylabel("v2 の印の割合")
    axes[0][-1].legend(fontsize=7)
    fig.savefig(out / "fig10_diagnostics.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    proto = H.load_json(a.protocol)
    if not str(proto.get("status", "")).startswith("FROZEN"):
        raise SystemExit("REFUSED: protocol is not FROZEN")
    res = analyse(Path(a.run), proto)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("selection", "summary", "paired", "curves", "k8_k9", "penalty", "timing", "diagnostics"):
        if res[name]:
            H.write_csv(out / f"{name}.csv", res[name])
    meta = {k: res[k] for k in ("condition_status", "n_records", "n_manifest")}
    meta["protocol_sha256"] = H.sha256_bytes(Path(a.protocol).read_bytes())
    meta["summary"] = res["summary"]
    meta["paired"] = res["paired"]
    (out / "analysis.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    if not a.no_figures:
        figures(res, proto, out)
    print(json.dumps(meta, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
