"""Re-verification of the 2026-12-01 K-selection audit (commit 4c81c05). CSV only.

No MCEM, no Laplace evaluation, no state is read except the committed CSVs.
Checks (written before running):
  V1 duplicate states: K_TRUE=3 regime a/b share states (state_sha256 in main per_fit);
     map each failure to a unique state key.
  V2 saddle-type split: stationary saddle (grad_inf <= 1e-8, min eig <= 0) vs
     non-stationary iterate with negative curvature (grad_inf > 1e-8, min eig <= 0).
  V3 dataset level: failures -> INCOMPLETE datasets, with and without the a/b duplicates
     and with conv40 noted as the same data as main10 (different theta-hat).
  V4 saddle-containing datasets: which inits/K failed, the selection restricted to the
     K whose BOTH inits are OK ("restricted"), its margin, and whether every failed K is
     larger than K_TRUE.
  V5 C_Q vs C_Lap + 2H_Lap on complete datasets: unique count, and the disagreeing
     datasets with margins and the residual (termA + 2R3) differences that flip them.
  V6 Part B reproducibility flags read back from B_reeval_spectrum.csv.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_k_completion_audit_20261201 as dg  # noqa: E402  (committed in 4c81c05, unchanged)

OUT = dg.ROOT / "expfam/results/k_selection/laplace_v2_design_20261202/reverification"
AUD = dg.ROOT / "expfam/results/k_selection/k_completion_audit_20261201"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = dg.load_rows()
    res = {}
    # V1 ----------------------------------------------------------------
    sha = {}
    for src, p in (("main10", dg.BASE / "main/per_fit.csv"),
                   ("conv40", dg.BASE / "convergence_sensitivity/run/per_fit.csv")):
        for r in dg.read(p):
            sha[(src, r["fit_id"])] = r["state_sha256"]
    for src in ("mixB", "mixA"):
        for r in dg.read(dg.SRC_FILES[src]):
            sha[(src, r["fit_id"])] = r["state_sha256"]
    for r in rows:
        r["sha"] = sha[(r["source"], r["fit_id"])]
    fails = [r for r in rows if r["lap_status"] != "OK"]
    keys = Counter((r["source"], r["sha"]) for r in fails)
    res["V1_failures"] = len(fails)
    res["V1_unique_failure_states"] = len(keys)
    res["V1_duplicated_failure_pairs"] = sum(1 for v in keys.values() if v == 2)
    dup_pairs = defaultdict(list)
    for r in fails:
        dup_pairs[(r["source"], r["sha"])].append(r["fit_id"])
    res["V1_duplicate_examples"] = [v for v in dup_pairs.values() if len(v) > 1]
    # same state => identical Laplace record?
    res["V1_duplicates_identical_records"] = all(
        len({(x["lap_status"], x["grad_inf"], x["min_eig"])
             for x in fails if (x["source"], x["sha"]) == k}) == 1 for k in keys)
    # V2 ----------------------------------------------------------------
    sub = Counter()
    v2rows = []
    for r in fails:
        cls = dg.classify(r)
        if cls == "SADDLE":
            s = "STATIONARY_SADDLE" if r["grad_inf"] <= dg.GRAD_TOL else "NONSTATIONARY_NEGCURV"
        else:
            s = "PD_STALL"
        sub[s] += 1
        v2rows.append(dict(source=r["source"], fit_id=r["fit_id"], status=r["lap_status"],
                           cls=cls, subclass=s, grad_inf=r["grad_inf"], min_eig=r["min_eig"],
                           k=r["k"], k_true=r["k_true"], sha16=r["sha"][:16]))
    res["V2_subclass_counts"] = dict(sub)
    res["V2_subclass_unique"] = dict(Counter(
        x["subclass"] for x in {(x["source"], x["sha16"]): x for x in v2rows}.values()))
    ns = [x for x in v2rows if x["subclass"] == "NONSTATIONARY_NEGCURV"]
    res["V2_negcurv_grad_range"] = [min(x["grad_inf"] for x in ns), max(x["grad_inf"] for x in ns)]
    dg.write(OUT / "V2_failure_subclasses.csv", v2rows)
    # V3 / V4 -------------------------------------------------------------
    ds = dg.per_dataset(rows)
    inc = []
    for (src, did), rs in sorted(ds.items()):
        bad = [r for r in rs if r["lap_status"] != "OK"]
        if not bad:
            continue
        kt = rs[0]["k_true"]
        has_saddle = any(dg.classify(r) == "SADDLE" for r in bad)
        okk = sorted({r["k"] for r in rs} - {r["k"] for r in bad})
        m = dg.mean_by_k([r for r in rs if r["k"] in okk], "C_Lap")
        kr = dg.select(m)
        comp = [v for k, v in m.items() if k != kt]
        margin = (min(comp) - m[kt]) if kt in m and comp else float("nan")
        state_key = tuple(sorted(r["sha"] for r in rs))
        inc.append(dict(source=src, dataset_id=did, k_true=kt, n_failed_evals=len(bad),
                        failed_k=";".join(f"{r['k']}t{r['t']}" for r in bad),
                        has_saddle=has_saddle,
                        all_failed_k_gt_ktrue=all(r["k"] > kt for r in bad),
                        restricted_k_sel=kr, restricted_margin_ktrue=margin,
                        state_key=hash(state_key)))
    for x in inc:
        x["duplicate_of_regime_a"] = any(y is not x and y["state_key"] == x["state_key"]
                                         and y["dataset_id"] < x["dataset_id"] for y in inc)
    dg.write(OUT / "V3_incomplete_datasets.csv", inc)
    uni = [x for x in inc if not x["duplicate_of_regime_a"]]
    res["V3_incomplete"] = {"all": len(inc), "unique_states": len(uni),
                            "by_source": dict(Counter(x["source"] for x in inc))}
    res["V3_saddle_datasets"] = {"all": sum(x["has_saddle"] for x in inc),
                                 "unique": sum(x["has_saddle"] for x in uni)}
    res["V3_pd_only_datasets"] = {"all": sum(not x["has_saddle"] for x in inc),
                                  "unique": sum(not x["has_saddle"] for x in uni)}
    sad = [x for x in inc if x["has_saddle"]]
    res["V4_saddle_all_failed_k_gt_ktrue"] = sum(x["all_failed_k_gt_ktrue"] for x in sad)
    res["V4_saddle_restricted_selection_eq_ktrue"] = sum(x["restricted_k_sel"] == x["k_true"]
                                                         for x in sad)
    mg = sorted(x["restricted_margin_ktrue"] for x in sad)
    res["V4_saddle_restricted_margin_min_median"] = [mg[0], mg[len(mg) // 2]]
    # V5 ------------------------------------------------------------------
    v5 = []
    agree = Counter()
    seen = set()
    for (src, did), rs in sorted(ds.items()):
        if not all(r["lap_status"] == "OK" for r in rs):
            continue
        key = (src, tuple(sorted(r["sha"] for r in rs)))
        dup = key in seen
        seen.add(key)
        cq = dg.mean_by_k(rs, "C_Q")
        alt = dg.mean_by_k([dict(r, c=r["C_Lap"] + r["k"] * dg.C2H - r["logdet"]
                                 + (r["p_K"] - r["d_K"]) * dg.LN_N) for r in rs], "c")
        lap = dg.mean_by_k(rs, "C_Lap")
        kq, ka = dg.select(cq), dg.select(alt)
        agree[(dup, kq == ka)] += 1
        if kq != ka:
            resid = {k: cq[k] - alt[k] for k in cq}
            v5.append(dict(source=src, dataset_id=did, k_true=rs[0]["k_true"], k_CQ=kq,
                           k_CLap_plus_2H=ka, k_CLap=dg.select(lap),
                           CQ_margin=cq[ka] - cq[kq],
                           alt_margin=alt[kq] - alt[ka],
                           residual_at_kCQ=resid[kq], residual_at_kalt=resid[ka],
                           residual_diff=resid[ka] - resid[kq],
                           duplicate=dup))
    dg.write(OUT / "V5_cq_vs_clap2h_disagreements.csv", v5)
    res["V5_complete_datasets"] = {"all": sum(agree.values()),
                                   "unique": sum(v for (d, _), v in agree.items() if not d)}
    res["V5_agree"] = {f"dup={d}|agree={a}": v for (d, a), v in sorted(agree.items())}
    # V6 ------------------------------------------------------------------
    b = dg.read(AUD / "partB/B_reeval_spectrum.csv")
    res["V6_partB"] = {"n": len(b),
                       "data_equal": sum(x["data_equal"] == "True" for x in b),
                       "status_equal": sum(x["status_repro"] == x["status_official"] for x in b),
                       "grad_bitwise": sum(x["grad_equal"] == "True" for x in b)}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
