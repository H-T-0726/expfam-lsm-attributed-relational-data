"""Pre-specified analysis of confirmation experiment G (protocol r2, section 'analysis').

Reads <run>/per_fit.csv and <run>/run_summary.json; REFUSES unless the run is COMPLETE and the
fit set equals the manifest of the protocol. Never changes hypotheses, tests or R.

Outputs (in --out): selection_by_dataset.csv, primary.json, analysis.json, summary_by_cell.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import k_confirm_g_stats as gs  # noqa: E402

TIE = 1e-9
CRITERIA = {"Q": ("C_Q", "status"), "v2": ("v2_C_Lap", "v2_status"), "v1": ("v1_C_Lap", "v1_status")}


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def select(rows: list[dict], val: str, stat: str, k_candidates, n_inits=2) -> dict:
    """Selection for one dataset and criterion (protocol rule)."""
    by = defaultdict(dict)
    for r in rows:
        by[int(r["k"])][int(r["t"])] = r
    ok = all(len(by.get(k, {})) == n_inits for k in k_candidates) and all(
        r.get(stat) == "OK" and math.isfinite(fnum(r.get(val)))
        for k in k_candidates for r in by[k].values())
    per_init = {}
    for t in range(n_inits):
        vals = {k: fnum(by[k][t].get(val)) for k in k_candidates
                if t in by.get(k, {}) and by[k][t].get(stat) == "OK"}
        if len(vals) == len(k_candidates) and all(math.isfinite(v) for v in vals.values()):
            mn = min(vals.values())
            per_init[t] = min(k for k, v in vals.items() if v <= mn + TIE)
        else:
            per_init[t] = None
    if not ok:
        return {"K_hat": None, "complete": False, "margin": float("nan"), "per_init": per_init}
    means = {k: sum(fnum(r[val]) for r in by[k].values()) / n_inits for k in k_candidates}
    mn = min(means.values())
    kh = min(k for k, v in means.items() if v <= mn + TIE)
    rest = sorted(v for k, v in means.items() if k != kh)
    return {"K_hat": kh, "complete": True, "margin": rest[0] - means[kh], "per_init": per_init,
            "means": means}


def outcome(kh, kt):
    if kh is None:
        return "INCOMPLETE"
    return "exact" if kh == kt else ("under" if kh < kt else "over")


def check_complete(rows, run: Path, proto: dict):
    summ = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    if summ.get("status") != "COMPLETE":
        raise SystemExit("REFUSED: run is not COMPLETE (partial results are never analysed)")
    import run_k_confirm_g as runner                       # manifest definition only
    man = runner.build_manifest(proto, "main")
    if sorted(r["fit_id"] for r in rows) != sorted(m["fit_id"] for m in man):
        raise SystemExit("REFUSED: per_fit.csv does not equal the protocol manifest")
    seeds = {m["fit_id"]: (m["data_seed"], m["init_seed"], m["mc_seed"]) for m in man}
    for r in rows:
        if (int(r["data_seed"]), int(r["init_seed"]), int(r["mc_seed"])) != seeds[r["fit_id"]]:
            raise SystemExit(f"REFUSED: seeds differ from the manifest: {r['fit_id']}")


def analyze(rows: list[dict], proto: dict) -> dict:
    kc = proto["design"]["k_candidates"]
    ni = proto["design"]["n_inits"]
    ds_rows = defaultdict(list)
    for r in rows:
        ds_rows[r["dataset_id"]].append(r)
    sel = []
    for did, rs in sorted(ds_rows.items()):
        r0 = rs[0]
        kt = int(r0["k_true"])
        rec = {"dataset_id": did, "cell": r0["cell"], "role": r0["role"], "series": r0["series"],
               "regime": r0["regime"], "k_true": kt, "rep": int(r0["rep"]), "data_seed": int(r0["data_seed"])}
        for name, (val, stat) in CRITERIA.items():
            s = select(rs, val, stat, kc, ni)
            rec[f"K_hat_{name}"] = s["K_hat"]
            rec[f"outcome_{name}"] = outcome(s["K_hat"], kt)
            rec[f"margin_{name}"] = s["margin"]
            rec[f"K_hat_{name}_t0"] = s["per_init"].get(0)
            rec[f"K_hat_{name}_t1"] = s["per_init"].get(1)
            rec[f"dev_{name}"] = (s["K_hat"] - kt) if s["K_hat"] is not None else None
        rec["n_fit_failed"] = sum(r["status"] != "OK" for r in rs)
        rec["n_v2_not_ok"] = sum(r.get("v2_status") != "OK" for r in rs)
        rec["n_mode_different"] = sum(r.get("mode_relation") == "DIFFERENT" for r in rs)
        sel.append(rec)

    cells = [c["cell"] for c in proto["design"]["cells"]]
    by_cell = {c: [s for s in sel if s["cell"] == c] for c in cells}

    # ---- primary
    fam = proto["analysis"]["primary"]["family"]
    prim, pvals = {}, {}
    for c in fam:
        ss = by_cell[c]
        t = gs.paired_table((s["outcome_v2"] == "exact", s["outcome_Q"] == "exact") for s in ss)
        p = gs.mcnemar_one_sided_exact(t["b"], t["c"])
        pvals[c] = p
        cc = [s for s in ss if s["outcome_v2"] != "INCOMPLETE" and s["outcome_Q"] != "INCOMPLETE"]
        tcc = gs.paired_table((s["outcome_v2"] == "exact", s["outcome_Q"] == "exact") for s in cc)
        prim[c] = {"n": len(ss), "table": t, "discordant": t["b"] + t["c"], "p_one_sided": p,
                   "diff_ci95_newcombe10": gs.newcombe_paired_diff(**t),
                   "diff_ci95_newcombe11_cc_sensitivity": gs.newcombe_paired_diff_cc(**t),
                   "rate_v2": (t["a"] + t["b"]) / len(ss), "rate_Q": (t["a"] + t["c"]) / len(ss),
                   "complete_case": {"n": len(cc), "table": tcc,
                                     "p_one_sided": gs.mcnemar_one_sided_exact(tcc["b"], tcc["c"])}}
    hol = gs.holm(pvals, 0.05)
    for c in fam:
        prim[c]["p_holm"] = hol[c]["p_holm"]
        prim[c]["reject_holm"] = hol[c]["reject"]
        prim[c]["wording"] = ("supported in G" if hol[c]["reject"]
                              else "not supported in G at this size")

    # ---- secondary
    sec = {}
    for c in cells:
        ss = by_cell[c]
        n = len(ss)
        cell: dict = {"n_datasets": n}
        for name in CRITERIA:
            cnt = Counter(s[f"outcome_{name}"] for s in ss)
            ex = cnt.get("exact", 0)
            cell[name] = {o: cnt.get(o, 0) for o in ("exact", "under", "over", "INCOMPLETE")}
            cell[name]["exact_rate_cp95"] = [ex / n, *gs.clopper_pearson(ex, n)]
            cell[name]["over_upper95_one_sided"] = gs.one_sided_upper(cnt.get("over", 0), n)
            cell[name]["K_hat_distribution"] = dict(sorted(Counter(
                str(s[f"K_hat_{name}"]) for s in ss).items()))
            cell[name]["dev_distribution"] = dict(sorted(Counter(
                str(s[f"dev_{name}"]) for s in ss).items()))
            m = [s[f"margin_{name}"] for s in ss if s[f"K_hat_{name}"] is not None]
            cell[name]["margin_min_median"] = [min(m), st.median(m)] if m else None
            cell[name]["init_agreement"] = sum(
                s[f"K_hat_{name}_t0"] is not None and s[f"K_hat_{name}_t0"] == s[f"K_hat_{name}_t1"]
                for s in ss)
        cell["v2_over_while_Q_exact"] = [s["dataset_id"] for s in ss
                                         if s["outcome_v2"] == "over" and s["outcome_Q"] == "exact"]
        cell["v1_to_v2"] = dict(Counter(f"{s['outcome_v1']}->{s['outcome_v2']}" for s in ss))
        sec[c] = cell

    # regime contrast (paired by rep: shared Z, Q and seeds)
    reg = {}
    if "G-A-a-9" in by_cell and "G-A-b-9" in by_cell:
        a = {s["rep"]: s for s in by_cell["G-A-a-9"]}
        b = {s["rep"]: s for s in by_cell["G-A-b-9"]}
        for name in CRITERIA:
            reg[name] = gs.paired_table((a[r][f"outcome_{name}"] == "exact",
                                         b[r][f"outcome_{name}"] == "exact") for r in sorted(a))
        reg["note"] = "paired 2x2 per criterion: a = exact in regime a and b; b = exact only in regime a; c = only in regime b; d = neither (descriptive)"
        reg["data_seed_shared"] = all(a[r]["data_seed"] == b[r]["data_seed"] for r in a)

    # diagnostics
    ok = [r for r in rows if r["status"] == "OK"]
    diag = {
        "fit_status": dict(Counter(r["status"] for r in rows)),
        "mstep_q_decreases_total": sum(int(fnum(r.get("mstep_q_decreases")) or 0) for r in ok),
        "v2_status": dict(Counter(r.get("v2_status") for r in rows)),
        "v1_status": dict(Counter(r.get("v1_status") for r in rows)),
        "v2_convergence_type": dict(Counter(r.get("v2_convergence_type") for r in ok)),
        "mode_relation": dict(Counter(r.get("mode_relation") for r in ok)),
        "rank_disagree": sum(str(r.get("rank_disagree")) == "True" for r in ok),
        "certificate_max": max((fnum(r.get(f"{s}_certificate_abs_dC")) for r in ok for s in ("Z_last", "Z_mean")
                                if r.get(f"{s}_status") == "OK"), default=float("nan")),
        "flags_by_k_minus_ktrue": {
            fl: dict(sorted(Counter(int(r["k"]) - int(r["k_true"]) for r in ok
                                    if str(r.get(fl)) == "True").items()))
            for fl in ("flag_multimodal", "flag_weak_curvature", "flag_nonquadratic", "flag_saddle_encountered")},
        "seconds": {"fit_mean": st.mean(fnum(r.get("runtime_s")) for r in rows),
                    "v2_mean": st.mean(fnum(r.get("v2_seconds")) for r in ok) if ok else None,
                    "job_total_h": sum(fnum(r.get("job_seconds")) for r in rows) / 3600}}
    return {"selection": sel, "primary": prim, "secondary": sec, "regime_contrast": reg,
            "diagnostics": diag}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    proto = json.loads(Path(a.protocol).read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(run / "per_fit.csv", encoding="utf-8")))
    check_complete(rows, run, proto)
    res = analyze(rows, proto)
    out.mkdir(parents=True, exist_ok=True)
    sel = res.pop("selection")
    with open(out / "selection_by_dataset.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sel[0]))
        w.writeheader()
        w.writerows(sel)
    (out / "primary.json").write_text(json.dumps(res["primary"], indent=1), encoding="utf-8")
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    with open(out / "summary_by_cell.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "criterion", "exact", "under", "over", "INCOMPLETE"])
        for c, v in res["secondary"].items():
            for name in CRITERIA:
                w.writerow([c, name] + [v[name][o] for o in ("exact", "under", "over", "INCOMPLETE")])
    print(json.dumps(res["primary"], indent=1))


if __name__ == "__main__":
    main()
