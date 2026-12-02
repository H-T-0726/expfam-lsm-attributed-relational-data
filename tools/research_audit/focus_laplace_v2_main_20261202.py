"""Descriptive focus analysis of the frozen Laplace v2 main evaluation (read-only).

Requested after the run (researcher's focus 1-3); NOT part of the frozen pre-specified analysis.
It never changes the primary selection rule (protocol r3: per start pair the Phi-maximal OK mode,
per dataset mean over the 2 inits, argmin, ties <= 1e-9 -> smaller K). The start-choice
sensitivity below is a diagnostic only.

Inputs : <run>/per_state.csv, <analysis>/selection_by_dataset.csv
Outputs: <out>/focus_analysis.json, focus_residual_under.csv, focus_v1_v2_mode_difference.csv,
         focus_multimodal_states.csv, focus_v1_failed_k_margin.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

PHI_TOL = 1e-6      # protocol r3 mode rule |dPhi| (used here only to describe v1 vs v2 primary)
TIE = 1e-9


def f(x):
    return float(x)


def select(rows, col):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r["source"], r["dataset_id"])][int(r["k"])].append(f(r[col]))
    out = {}
    for key, m in by.items():
        means = {k: sum(v) / len(v) for k, v in m.items()}
        mn = min(means.values())
        out[key] = (min(k for k, v in means.items() if v <= mn + TIE), means)
    return out


def outcome(kh, kt):
    return "exact" if kh == kt else ("under" if kh < kt else "over")


def write(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = list(csv.DictReader(open(Path(a.run) / "per_state.csv", encoding="utf-8")))
    S = list(csv.DictReader(open(Path(a.analysis) / "selection_by_dataset.csv", encoding="utf-8")))
    kt = {(s["source"], s["dataset_id"]): int(s["k_true"]) for s in S}
    res: dict = {"note":"descriptive, requested after the run; not part of the frozen pre-specified analysis"}

    # focus 3: residual under-selections
    under = [dict(source=s["source"], dataset_id=s["dataset_id"], k_true=s["k_true"],
                  K_hat_Q=s["K_hat_Q"], K_hat_Lap_v1=s["K_hat_Lap_v1"], K_hat_Lap_v2=s["K_hat_Lap_v2"],
                  outcome_v1=s["outcome_v1"], outcome_v2=s["outcome_v2"],
                  gap_v1=s["gap_v1"], gap_v2=s["gap_v2"],
                  dv2_khat_minus_ktrue=s["dv2_khat_minus_ktrue"], n_mode_different=s["n_mode_different"],
                  unique_representative=s["unique_representative"])
             for s in S if "under" in (s["outcome_v1"], s["outcome_v2"])]
    write(out / "focus_residual_under.csv", under)
    res["residual_under"] = {"n": len(under), "changed_v1_to_v2": sum(u["K_hat_Lap_v1"] != u["K_hat_Lap_v2"] for u in under),
                             "datasets": [(u["source"], u["dataset_id"], u["K_hat_Lap_v1"], u["K_hat_Lap_v2"]) for u in under]}

    # v1-OK states: v2 primary vs v1 (by Phi)
    ok = [r for r in R if r["v1_status"] == "OK"]
    diffrows, cls = [], Counter()
    for r in ok:
        dphi = f(r["v2_phi"]) - f(r["v1_phi_repro"])
        dc = f(r["v2_C_Lap"]) - f(r["v1_C_Lap"])
        c = "same_phi" if abs(dphi) <= PHI_TOL else ("v2_higher_phi" if dphi > 0 else "v2_lower_phi")
        cls[c] += 1
        if c != "same_phi":
            diffrows.append(dict(source=r["source"], fit_id=r["fit_id"], k=r["k"], k_true=r["k_true"], cls=c,
                                 dphi_v2_minus_v1=dphi, dC_v2_minus_v1=dc, mode_relation=r["mode_relation"],
                                 v2_primary=r["v2_primary"], Zlast_same_as_v1=r["same_mode_as_v1"]))
    write(out / "focus_v1_v2_mode_difference.csv", diffrows)
    res["v1_ok_states_primary_vs_v1"] = dict(cls)
    res["v1_ok_states_primary_vs_v1_k_minus_ktrue"] = {
        c: dict(sorted(Counter(int(d["k"]) - int(d["k_true"]) for d in diffrows if d["cls"] == c).items()))
        for c in ("v2_higher_phi", "v2_lower_phi")}
    res["v1_ok_states_dC_when_phi_differs"] = {
        "n_v2_lower_C": sum(d["dC_v2_minus_v1"] < 0 for d in diffrows),
        "n_v2_higher_C": sum(d["dC_v2_minus_v1"] > 0 for d in diffrows),
        "min": min(d["dC_v2_minus_v1"] for d in diffrows), "max": max(d["dC_v2_minus_v1"] for d in diffrows)}

    # multimodal (between the two v2 starts)
    mm = [r for r in R if r["mode_relation"] in ("DIFFERENT", "ONE_OK", "NONE_OK")]
    write(out / "focus_multimodal_states.csv", [dict(
        source=r["source"], fit_id=r["fit_id"], k=r["k"], k_true=r["k_true"], mode_relation=r["mode_relation"],
        v2_primary=r["v2_primary"], rank_disagree=r["rank_disagree"], modes_rms_dZ=r["modes_rms_dZ"],
        modes_abs_dphi=r["modes_abs_dphi"], Z_last_status=r["Z_last_status"], Z_mean_status=r["Z_mean_status"],
        Z_last_C_Lap=r["Z_last_C_Lap"], Z_mean_C_Lap=r["Z_mean_C_Lap"]) for r in mm])
    diff = [r for r in R if r["mode_relation"] == "DIFFERENT"]
    res["between_start_modes"] = {
        "relation": dict(Counter(r["mode_relation"] for r in R)),
        "DIFFERENT_k_minus_ktrue": dict(sorted(Counter(int(r["k"]) - int(r["k_true"]) for r in diff).items())),
        "DIFFERENT_primary": dict(Counter(r["v2_primary"] for r in diff)),
        "DIFFERENT_rank_disagree": dict(Counter(r["rank_disagree"] for r in diff)),
        "DIFFERENT_rms_dZ_range": [min(f(r["modes_rms_dZ"]) for r in diff), max(f(r["modes_rms_dZ"]) for r in diff)],
        "DIFFERENT_abs_dphi_range": [min(f(r["modes_abs_dphi"]) for r in diff), max(f(r["modes_abs_dphi"]) for r in diff)],
        "DIFFERENT_abs_dC_between_modes_median_max": [
            st.median(abs(f(r["Z_last_C_Lap"]) - f(r["Z_mean_C_Lap"])) for r in diff),
            max(abs(f(r["Z_last_C_Lap"]) - f(r["Z_mean_C_Lap"])) for r in diff)],
        "start_level_status": dict(Counter(r[s + "_status"] for r in R for s in ("Z_last", "Z_mean")))}

    # flags by K relative to K_TRUE
    res["flags_k_gt_ktrue_vs_le"] = {
        fl: {"k>k_true": sum(1 for r in R if r[fl] == "True" and int(r["k"]) > int(r["k_true"])),
             "k<=k_true": sum(1 for r in R if r[fl] == "True" and int(r["k"]) <= int(r["k_true"]))}
        for fl in ("flag_multimodal", "flag_weak_curvature", "flag_nonquadratic", "flag_saddle_encountered")}
    res["nonquadratic_at_k_le_ktrue"] = [(r["source"], r["fit_id"]) for r in R
                                         if r["flag_nonquadratic"] == "True" and int(r["k"]) <= int(r["k_true"])]

    # diagnostic: sensitivity of selection to which start/mode is used (primary rule unchanged)
    for r in R:
        r["_minC"] = min(f(r["Z_last_C_Lap"]), f(r["Z_mean_C_Lap"]))
        r["_maxC"] = max(f(r["Z_last_C_Lap"]), f(r["Z_mean_C_Lap"]))
    sens = {}
    prim = select(R, "v2_C_Lap")
    for col in ("v2_C_Lap", "Z_last_C_Lap", "Z_mean_C_Lap", "C_Lap_logsumexp_diag", "_minC", "_maxC"):
        o = select(R, col)
        sens[col.strip("_")] = {"outcomes": dict(Counter(outcome(o[k][0], kt[k]) for k in o)),
                                "n_datasets_K_hat_differs_from_primary": sum(o[k][0] != prim[k][0] for k in o)}
    res["start_choice_sensitivity_diagnostic"] = sens

    # v1-failed K: how far the recovered K's mean C_Lap_v2 is above the dataset minimum
    fail_keys = {(r["source"], r["dataset_id"], int(r["k"])) for r in R if r["v1_status"] != "OK"}
    marg = []
    for (src, ds, k) in sorted(fail_keys):
        kh, means = prim[(src, ds)]
        marg.append(dict(source=src, dataset_id=ds, k_true=kt[(src, ds)], k_with_v1_failure=k,
                         K_hat_Lap_v2=kh, mean_C_Lap_v2_at_k_minus_min=means[k] - means[kh]))
    write(out / "focus_v1_failed_k_margin.csv", marg)
    nz = [m["mean_C_Lap_v2_at_k_minus_min"] for m in marg if m["k_with_v1_failure"] != m["K_hat_Lap_v2"]]
    res["v1_failed_k_margin"] = {"n_dataset_k": len(marg),
                                 "n_failed_k_equal_selected_K": sum(m["k_with_v1_failure"] == m["K_hat_Lap_v2"] for m in marg),
                                 "min_margin_other_k": min(nz), "median_margin_other_k": st.median(nz)}

    # margins
    res["smallest_gap_v2"] = sorted((f(s["gap_v2"]), s["source"], s["dataset_id"], s["outcome_v2"]) for s in S)[:6]
    for key in ("in_F56", "in_F35"):
        g = [f(s["gap_v2"]) for s in S if s[key] == "True"]
        res[f"gap_v2_{key}"] = {"min": min(g), "median": st.median(g)}
    ch = [f(s["gap_v2"]) - f(s["gap_v1"]) for s in S if s["outcome_v1"] != "INCOMPLETE"]
    res["gap_change_v1_complete_datasets"] = {"min": min(ch), "max": max(ch)}

    # timing over unique states
    seen, t1, t2 = set(), 0.0, 0.0
    for r in R:
        if r["state_sha256"] not in seen:
            seen.add(r["state_sha256"])
            t1 += f(r["v1_seconds"])
            t2 += f(r["v2_seconds"])
    res["cpu_hours_unique"] = {"n_unique": len(seen), "v1": t1 / 3600, "v2": t2 / 3600}
    res["max_seconds"] = {"state_v1_plus_v2": max(f(r["v1_seconds"]) + f(r["v2_seconds"]) for r in R),
                          "start": max(f(r[s + "_seconds"]) for r in R for s in ("Z_last", "Z_mean"))}
    (out / "focus_analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
