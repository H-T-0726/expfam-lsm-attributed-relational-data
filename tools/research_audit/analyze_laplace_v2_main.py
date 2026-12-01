"""Pre-specified analysis of the Laplace v2 MAIN evaluation (protocol r3 §8).

Input: <run>/per_state.csv (assembled by run_laplace_v2_main.py; 7,800 rows, complete runs
only). Written BEFORE any main-run result exists and tested on fake data only.

Selection rule (identical for C_Q, C_Lap v1, C_Lap v2):
  per dataset (source, dataset_id): criterion value per K = unweighted mean over the two MCEM
  inits t in {0, 1}; K_hat = argmin; values within 1e-9 of the minimum -> smallest K.
  C_Lap (v1 or v2) is INCOMPLETE for a dataset if ANY of its 20 evaluations is not OK
  (v1: lap_status != OK; v2: v2_status != OK). No imputation, no restricted selection.
Outcome vs K_TRUE: exact / under / over / INCOMPLETE.
Unique-data aggregation: datasets with identical sets of 20 state SHA-256 (the design-
identical K_TRUE = 3 regime a/b datasets) are counted once (the first in (source, dataset_id)
order); both the condition-wise and the unique aggregation are written.
Focus sets (from v1 official records only): F56 = datasets with any v1 non-OK evaluation;
F35 = subset where some failed evaluation had min eig(H) <= 0.
Mode relation per state: SAME / DIFFERENT / ONE_OK / NONE_OK as recorded by the runner
(numerical rule: distinct iff rms dZ > 1e-4 or |dPhi| > 1e-6); RANK_DISAGREE is mode-based.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

TIE = 1e-9
V2_STATUSES = ["OK", "NOT_CONVERGED", "STATIONARY_NOT_PD", "CERTIFICATE_FAIL", "NONFINITE",
               "ERROR", "NO_OK_START", "NOT_RUN"]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def truthy(x):
    return str(x) == "True"


def select(rs, value_key, ok_fn=None):
    """Returns (K_hat or None, means dict, best-second gap)."""
    if ok_fn is not None and not all(ok_fn(r) for r in rs):
        return None, {}, float("nan")
    by = defaultdict(list)
    for r in rs:
        by[int(r["k"])].append(f(r[value_key]))
    means = {k: sum(v) / len(v) for k, v in by.items()}
    best = min(means.values())
    k_hat = min(k for k, v in means.items() if v <= best + TIE)
    ranked = sorted(means.values())
    return k_hat, means, (ranked[1] - ranked[0]) if len(ranked) > 1 else float("nan")


def outcome(k_hat, k_true):
    if k_hat is None:
        return "INCOMPLETE"
    return "exact" if k_hat == k_true else ("under" if k_hat < k_true else "over")


def q(vals):
    v = sorted(x for x in vals if isinstance(x, float) and math.isfinite(x))
    return {"n": len(v), "min": v[0], "median": st.median(v), "max": v[-1]} if v else {"n": 0}


def analyze(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[(r["source"], r["dataset_id"])].append(r)
    for key, rs in by.items():
        if sorted((int(r["k"]), int(r["t"])) for r in rs) != \
                sorted((k, t) for k in range(1, 11) for t in (0, 1)):
            raise RuntimeError(f"dataset {key} is not 10 K x 2 inits")
    skey = {k: hashlib.sha256("".join(sorted(r["state_sha256"] for r in rs)).encode()).hexdigest()
            for k, rs in by.items()}
    first = {}
    for k in sorted(by):
        first.setdefault(skey[k], k)
    # ---------------- A. numerical
    A = {"n_rows": len(rows),
         "v1_status": dict(Counter(r["v1_status"] for r in rows)),
         "v2_status": {s: sum(r["v2_status"] == s for r in rows) for s in V2_STATUSES},
         "v2_convergence_type": dict(Counter(r.get("v2_convergence_type") or "" for r in rows)),
         "precision_floor": sum(r.get("v2_convergence_type") == "precision_floor" for r in rows),
         "recovered_v1_fail_to_v2_ok": sum(r["v1_status"] != "OK" and r["v2_status"] == "OK"
                                           for r in rows),
         "new_fail_v1_ok_to_v2_not_ok": sum(r["v1_status"] == "OK" and r["v2_status"] != "OK"
                                            for r in rows),
         "both_fail": sum(r["v1_status"] != "OK" and r["v2_status"] != "OK" for r in rows),
         "mode_relation": dict(Counter(r.get("mode_relation") for r in rows)),
         "rank_disagree": sum(truthy(r.get("rank_disagree")) for r in rows),
         "same_mode_as_v1": sum(truthy(r.get("same_mode_as_v1")) for r in rows)}
    for key in ("Z_last_iterations", "Z_mean_iterations", "Z_last_lambda_min", "Z_last_cond",
                "Z_last_certificate_abs_dC", "Z_mean_certificate_abs_dC", "v2_seconds",
                "v2_peak_traced_MB"):
        A[key] = q([f(r.get(key)) for r in rows])
    A["flags"] = {fl: sum(truthy(r.get(fl)) for r in rows) for fl in
                  ("flag_multimodal", "flag_weak_curvature", "flag_nonquadratic",
                   "flag_saddle_encountered")}
    A["dC_v2_minus_v1_both_ok"] = q([f(r["v2_C_Lap"]) - f(r["v1_C_Lap"]) for r in rows
                                     if r["v1_status"] == "OK" and r["v2_status"] == "OK"])
    # ---------------- B. selection per dataset
    sel = []
    for key in sorted(by):
        rs = by[key]
        kt = int(rs[0]["k_true"])
        kq, mq, gq = select(rs, "C_Q")
        k1, m1, g1 = select(rs, "v1_C_Lap", lambda r: r["v1_status"] == "OK")
        k2, m2, g2 = select(rs, "v2_C_Lap", lambda r: r["v2_status"] == "OK")
        bad = [r for r in rs if r["v1_status"] != "OK"]
        row = dict(source=key[0], dataset_id=key[1], series=rs[0]["series"],
                   regime=rs[0]["regime"], k_true=kt,
                   K_hat_Q=kq, K_hat_Lap_v1=k1, K_hat_Lap_v2=k2,
                   outcome_Q=outcome(kq, kt), outcome_v1=outcome(k1, kt),
                   outcome_v2=outcome(k2, kt),
                   v1_v2_changed=(k1 != k2),
                   gap_Q=gq, gap_v1=g1, gap_v2=g2,
                   dCQ_khat_minus_ktrue=(mq[kq] - mq[kt]),
                   dv1_khat_minus_ktrue=(m1[k1] - m1[kt]) if k1 else float("nan"),
                   dv2_khat_minus_ktrue=(m2[k2] - m2[kt]) if k2 else float("nan"),
                   in_F56=bool(bad),
                   in_F35=any(not (f(r["v1_min_eig"]) > 0) for r in bad),
                   n_v2_not_ok=sum(r["v2_status"] != "OK" for r in rs),
                   n_mode_different=sum(r.get("mode_relation") == "DIFFERENT" for r in rs),
                   unique_representative=(first[skey[key]] == key),
                   dataset_state_key=skey[key])
        sel.append(row)

    def tally(rows_, crit):
        c = Counter(r[f"outcome_{crit}"] for r in rows_)
        return {o: c.get(o, 0) for o in ("exact", "under", "over", "INCOMPLETE")}

    def block(rows_):
        return {"n": len(rows_), "Q": tally(rows_, "Q"), "v1": tally(rows_, "v1"),
                "v2": tally(rows_, "v2"),
                "v1_to_v2": dict(Counter(f"{r['outcome_v1']}->{r['outcome_v2']}"
                                         for r in rows_)),
                "changed": sum(r["v1_v2_changed"] for r in rows_)}
    uni = [r for r in sel if r["unique_representative"]]
    B = {"all": block(sel), "unique": block(uni)}
    cells = []
    for grp in sorted({(r["source"], r["series"], r["regime"], r["k_true"]) for r in sel}):
        rs = [r for r in sel if (r["source"], r["series"], r["regime"], r["k_true"]) == grp]
        cells.append(dict(source=grp[0], series=grp[1], regime=grp[2], k_true=grp[3],
                          **{f"{c}_{o}": v for c in ("Q", "v1", "v2")
                             for o, v in tally(rs, c).items()}))
    # ---------------- C. focus
    C = {}
    for name, pred in (("F56", lambda r: r["in_F56"]), ("F35", lambda r: r["in_F35"])):
        a = [r for r in sel if pred(r)]
        u = [r for r in a if r["unique_representative"]]
        C[name] = {"all": block(a), "unique": block(u),
                   "new_over_selection_v2": [r["dataset_id"] + "|" + r["source"] for r in a
                                             if r["outcome_v2"] == "over"],
                   "v2_incomplete_remaining": sum(r["outcome_v2"] == "INCOMPLETE" for r in a)}
    C["primary_question_new_over_selection_anywhere"] = {
        "all": sum(r["outcome_v2"] == "over" and r["outcome_v1"] != "over" for r in sel),
        "unique": sum(r["outcome_v2"] == "over" and r["outcome_v1"] != "over" for r in uni)}
    return {"A_numerical": A, "B_selection": B, "C_focus": C, "_sel": sel, "_cells": cells}


def write_csv(path, rows):
    fields = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(Path(a.run) / "per_state.csv", encoding="utf-8")))
    res = analyze(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "selection_by_dataset.csv", res.pop("_sel"))
    write_csv(out / "summary_by_cell.csv", res.pop("_cells"))
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res["C_focus"]["primary_question_new_over_selection_anywhere"]))


if __name__ == "__main__":
    main()
