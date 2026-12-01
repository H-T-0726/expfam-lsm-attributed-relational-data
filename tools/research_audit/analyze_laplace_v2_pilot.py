"""Descriptive analysis of the Laplace v2 technical pilot (100 states). No K selection.

Reads expfam/results/k_selection/laplace_v2_pilot_20261202/pilot_results.csv and writes
pilot_analysis.json + pilot_by_group.csv next to it. Groups: K > K_TRUE ("over") vs K <= K_TRUE.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parent.parent.parent / \
    "expfam/results/k_selection/laplace_v2_pilot_20261202"


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def q(vals):
    v = sorted(x for x in vals if math.isfinite(x))
    if not v:
        return {"n": 0}
    return {"n": len(v), "min": v[0], "median": st.median(v), "max": v[-1]}


def main():
    R = list(csv.DictReader(open(D / "pilot_results.csv", encoding="utf-8")))
    for r in R:
        r["grp"] = "over" if int(r["k"]) > int(r["k_true"]) else "le"
    out = {"n": len(R), "by_source": dict(Counter(r["source"] for r in R)),
           "by_group": dict(Counter(r["grp"] for r in R)),
           "v1_status": dict(Counter(r["v1_status_repro"] for r in R)),
           "v2_status": dict(Counter(r["v2_status"] for r in R))}
    rows = []
    for g in ("le", "over", "all"):
        rs = [r for r in R if g == "all" or r["grp"] == g]
        e = {"group": g, "n": len(rs)}
        for s in ("Z_last", "Z_mean"):
            e[f"{s}_status"] = dict(Counter(r[f"{s}_status"] for r in rs))
            e[f"{s}_convergence"] = dict(Counter(r[f"{s}_convergence_type"] for r in rs))
            e[f"{s}_precision_limited"] = sum(r[f"{s}_precision_limited"] == "True" for r in rs)
            e[f"{s}_v1_grad_criterion_met"] = sum(r[f"{s}_v1_grad_criterion_met"] == "True"
                                                  for r in rs)
            for key in ("grad_inf", "decrement_sq", "lambda_min", "cond", "certificate_abs_dC",
                        "cert_dphi", "cert_dlogdet", "iterations", "n_indefinite_iterates",
                        "seconds"):
                e[f"{s}_{key}"] = q([abs(f(r[f"{s}_{key}"])) if key.startswith("cert_d")
                                     else f(r[f"{s}_{key}"]) for r in rs])
        e["v1_grad_inf"] = q([f(r["v1_grad_inf"]) for r in rs])
        e["v1_lambda_min"] = q([f(r["v1_lambda_min"]) for r in rs])
        e["v1_cond"] = q([f(r["v1_cond"]) for r in rs])
        e["v1_certificate"] = q([f(r["v1_certificate"]) for r in rs])
        e["v1_seconds"] = q([f(r["v1_seconds"]) for r in rs])
        e["v2_seconds_both"] = q([f(r["v2_seconds"]) for r in rs])
        e["v2_peak_MB"] = q([f(r["v2_peak_traced_MB"]) for r in rs])
        e["zlast_vs_zmean_rms"] = q([f(r["zlast_vs_zmean_rms"]) for r in rs])
        e["zlast_vs_zmean_absdphi"] = q([abs(f(r["zlast_vs_zmean_dphi"])) for r in rs])
        e["n_modes"] = dict(Counter(r["n_modes"] for r in rs))
        e["primary_start"] = dict(Counter(r["v2_primary"] for r in rs))
        e["ell_max_start_differs_from_primary"] = sum(r["ell_max_start"] != r["v2_primary"]
                                                      for r in rs)
        for fl in ("multimodal", "rank_disagree", "weak_curvature", "nonquadratic",
                   "saddle_encountered"):
            e[f"flag_{fl}"] = sum(r[fl] == "True" for r in rs)
        same = [r for r in rs if r["same_mode_as_v1"] == "True"]
        e["same_mode_as_v1"] = len(same)
        e["same_mode_absdC"] = q([abs(f(r["dC_Z_last_minus_v1"])) for r in same])
        e["same_mode_absdC_over_G1tol"] = q([abs(f(r["dC_Z_last_minus_v1"])) / f(r["G1_tol"])
                                             for r in same])
        diff = [r for r in rs if r["v1_status_repro"] == "OK" and r["same_mode_as_v1"] != "True"]
        e["different_mode"] = [dict(fit=r["fit_id"], source=r["source"], k=r["k"],
                                    k_true=r["k_true"],
                                    dphi_Zlast_minus_v1=f(r["Z_last_phi"]) - f(r["v1_phi"]),
                                    dC_Zlast_minus_v1=f(r["dC_Z_last_minus_v1"]),
                                    dC_primary_minus_v1=f(r["v2_C_Lap_primary"])
                                    - f(r["v1_C_Lap_repro"]))
                               for r in diff]
        e["primary_minus_v1_C"] = q([f(r["v2_C_Lap_primary"]) - f(r["v1_C_Lap_repro"])
                                     for r in rs if r["v1_status_repro"] == "OK"])
        e["v1_not_ok"] = [dict(fit=r["fit_id"], v1=r["v1_status_repro"], v2=r["v2_status"],
                               v2_conv=r["Z_last_convergence_type"])
                          for r in rs if r["v1_status_repro"] != "OK"]
        rows.append(e)
    out["groups"] = rows
    # weak-curvature check: relation of certificate and v1 error to lambda_min
    out["cert_vs_lambda_min"] = sorted(
        [(f(r["Z_last_lambda_min"]), f(r["Z_last_certificate_abs_dC"]), f(r["v1_certificate"]))
         for r in R], key=lambda t: t[0])[:10]
    s = json.load(open(D / "pilot_summary.json", encoding="utf-8"))
    tot = s["total_v2_cpu_s"]
    out["resource_projection"] = {
        "pilot_v2_cpu_s_100_states": tot,
        "mean_v2_cpu_s_per_state": tot / len(R),
        "projected_cpu_h_7800": tot / len(R) * 7800 / 3600,
        "projected_wall_h_6_workers": tot / len(R) * 7800 / 3600 / 6,
        "max_v2_seconds_one_state_two_starts": s["max_v2_seconds"],
        "max_peak_traced_MB": s["max_peak_MB"]}
    (D / "pilot_analysis.json").write_text(json.dumps(out, indent=1, default=str),
                                           encoding="utf-8")
    with open(D / "pilot_by_group.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "metric", "value"])
        for e in rows:
            for k, v in e.items():
                if k != "group":
                    w.writerow([e["group"], k, json.dumps(v, default=str)])
    print("written", D / "pilot_analysis.json")


if __name__ == "__main__":
    main()
