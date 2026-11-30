"""AF9 pre-registered analysis (written before any pilot or main result).

    --pilot-gate   technical gate only (S3-S5): failure rates, finiteness,
                   completeness, projected main wall time.  It never reads a
                   selection correctness or a score difference.
    --analyze      main-run statistics (protocol 'primary', 'always_reported',
                   'secondary', RQ1 tables) -> statistical_analysis.csv,
                   accuracy_by_family.csv, corrections_side_effects.csv,
                   rq1_summary.csv, rq1_hardq_error_linkage.csv,
                   failure_summary.csv, runtime_summary.csv, results_tables.md
    --figures      figures for the seminar material (from the CSVs only)

Statistical unit: dataset.  Bootstrap: percentile, 10000 resamples, seed
20261201, resampling datasets.  FAILED selections count as not correct in
the primary (sensitivity: excluded).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_af9_refit_validation as rr                                     # noqa: E402

METH = rr.METHODS
SHORT = {"oracle": "A", "support_only": "B", "hard_q": "C", "refit_val": "D"}
PAIRS = [("refit_val", "hard_q"), ("refit_val", "support_only"), ("hard_q", "support_only"),
         ("refit_val", "oracle"), ("hard_q", "oracle"), ("support_only", "oracle")]
SEC_METRICS = ["testx_count_sum_lpd", "testx_all_sum_lpd", "testx_poisson_cols_sum_lpd",
               "testx_cmp_cols_sum_lpd", "testx_count_sum_plugin", "rmse_Z", "rmse_Z_last",
               "rmse_Z_mean5", "gram_corr", "y_test_mean_log_score", "y_test_auc", "y_test_ap"]


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def truthy(x) -> bool:
    return str(x) in ("True", "true", "1")


def boot(values, seed=rr.BOOTSTRAP_SEED, B=rr.BOOTSTRAP_RESAMPLES):
    v = np.asarray([x for x in values if math.isfinite(x)], float)
    if len(v) == 0:
        return {"n": 0, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    means = v[idx].mean(axis=1)
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
            "ci_low": float(np.quantile(means, 0.025)), "ci_high": float(np.quantile(means, 0.975)),
            "n_pos": int(np.sum(v > 0)), "n_zero": int(np.sum(v == 0)), "n_neg": int(np.sum(v < 0))}


def write_csv(path, rows):
    rr.write_csv(path, rows)


# --------------------------------------------------------------------------
# pilot gate (technical only)
# --------------------------------------------------------------------------

def pilot_gate() -> int:
    sd = rr.stage_dir("pilot")
    summ = json.loads((sd / "collect_summary.json").read_text(encoding="utf-8"))
    fits = read(sd / "fit_results.csv")
    fails = [r for r in read(sd / "failure_registry.csv") if r.get("stage_of_failure")]
    final = read(sd / "final_models.csv")
    cvs = read(sd / "candidate_scores_validation.csv")
    rq1 = read(sd / "rq1_column_summary.csv")
    n_em = summ["em_runs"]
    n_fail = summ["em_failed"]
    n_pred_eval = sum(1 for r in fits if r.get("status") == "OK" and r.get("role") == "D_fold") + \
        sum(1 for r in final if r.get("status") in ("OK", "PRED_FAILED"))
    n_pred_fail = summ["predictive_failures"]
    cells = read(sd / "cells.csv")
    mean_cell = float(np.mean([fnum(c["cell_wall_s"]) for c in cells])) if cells else float("inf")
    projected_h = mean_cell * len(rr.MAIN_R) * len(rr.REGIMES) / 6 / 3600
    nonfinite = [r for r in final if r.get("status") == "OK" and not all(
        math.isfinite(fnum(r[k])) for k in ("testx_count_sum_lpd", "testx_all_sum_lpd", "rmse_Z"))]
    nonfinite += [r for r in cvs if r.get("status") == "OK" and not math.isfinite(fnum(r["sum_lpd"]))]
    expected_rows = {"selection": len(cells) * 6 * 4, "final": len(cells) * 4,
                     "cv": len(cells) * 6 * 3 * 2, "rq1_columns": len(cells) * 3 * 6}
    got_rows = {"selection": len(read(sd / "family_selection.csv")), "final": len(final),
                "cv": len(cvs), "rq1_columns": len(rq1)}
    checks = {
        "complete": summ["complete"],
        "S3_em_failure_rate": {"value": n_fail / max(n_em, 1), "limit": 0.10, "pass": n_fail / max(n_em, 1) <= 0.10},
        "S3_predictive_failure_rate": {"value": n_pred_fail / max(n_pred_eval, 1), "limit": 0.10,
                                       "pass": n_pred_fail / max(n_pred_eval, 1) <= 0.10},
        "S4_nonfinite_ok_rows": {"value": len(nonfinite), "pass": len(nonfinite) == 0},
        "S5_projected_main_hours_6_workers": {"value": projected_h, "limit": 6.0, "pass": projected_h <= 6.0},
        "row_counts": {"expected": expected_rows, "got": got_rows, "pass": expected_rows == got_rows},
        "no_stop_file": {"pass": not list(sd.glob("STOP_*.txt"))},
        "mode_status_counts": summ["mode_status_counts"],
        "em_runs": n_em, "em_failed": n_fail, "em_reused": summ["em_reused"],
        "failure_stages": sorted({r["stage_of_failure"] for r in fails}),
        "rq1_failures": summ["rq1_failures"],
        "max_rq1_grad_inf": max((fnum(r.get("max_grad_inf")) for r in rq1 if r.get("status") == "OK"),
                                default=float("nan")),
        "mean_cell_wall_s": mean_cell,
        "note": "technical gate only; no selection correctness, accuracy or score difference was read",
    }
    ok = all(v["pass"] for k, v in checks.items() if isinstance(v, dict) and "pass" in v) and checks["complete"]
    checks["gate_pass"] = ok
    name = "PILOT_GATE_PASS.json" if ok else "PILOT_GATE_FAIL.json"
    (sd / name).write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    return 0 if ok else 1


# --------------------------------------------------------------------------
# main analysis
# --------------------------------------------------------------------------

def per_dataset_correct(sel_rows, regime, method, family=None, exclude_failed=False, field="correct"):
    out = {}
    by = defaultdict(list)
    for r in sel_rows:
        if r["regime"] != regime or r["method"] != method:
            continue
        if family and r["true_model"] != family:
            continue
        by[r["replicate"]].append(r)
    for rep, rows in by.items():
        if exclude_failed:
            rows = [r for r in rows if r["status"] == "OK"]
            out[rep] = (sum(truthy(r[field]) for r in rows), len(rows))
        else:
            out[rep] = (sum(truthy(r[field]) and r["status"] == "OK" for r in rows), len(rows))
    return out


def analyze(stage="main") -> int:
    sd = rr.stage_dir(stage)
    summ = json.loads((sd / "collect_summary.json").read_text(encoding="utf-8"))
    sel = read(sd / "family_selection.csv")
    final = read(sd / "final_models.csv")
    fits = read(sd / "fit_results.csv")
    rq1c = read(sd / "rq1_column_summary.csv")
    rq1r = read(sd / "rq1_mc_replicates.csv")
    fails = [r for r in read(sd / "failure_registry.csv") if r.get("stage_of_failure")]
    stats, acc_rows, cse_rows = [], [], []
    reps_all = sorted({r["replicate"] for r in sel})

    for regime in rr.REGIMES:
        tag = "primary" if regime == "sparse" else "secondary(dense)"
        # ---- accuracy by method x family
        for m in METH:
            for fam in (None, "poisson", "cmp_nu2p0"):
                pdc = per_dataset_correct(sel, regime, m, fam)
                props = [c / n for c, n in pdc.values() if n]
                b = boot(props)
                tot_c = sum(c for c, _ in pdc.values())
                tot_n = sum(n for _, n in pdc.values())
                nfail = sum(1 for r in sel if r["regime"] == regime and r["method"] == m
                            and (fam is None or r["true_model"] == fam) and r["status"] != "OK")
                acc_rows.append(dict(regime=regime, method=m, method_short=SHORT[m],
                                     true_family=fam or "all_count", columns_correct=tot_c, columns=tot_n,
                                     accuracy=tot_c / tot_n if tot_n else float("nan"),
                                     dataset_mean_accuracy=b["mean"], ci_low=b["ci_low"], ci_high=b["ci_high"],
                                     n_datasets=b["n"], selection_failed=nfail))
        # ---- P1 and sensitivities
        for name, mD, mC, kw, field in [
                ("P1_correct_count_D_minus_C", "refit_val", "hard_q", {}, "correct"),
                ("P1sens_excl_failed_D_minus_C(prop)", "refit_val", "hard_q", {"exclude_failed": True}, "correct"),
                ("D_plugin_minus_C", "refit_val", "hard_q", {}, "correct_plugin"),
                ("D_allcols_minus_C", "refit_val", "hard_q", {}, "correct_allcols"),
                ("D_minus_B_correct_count", "refit_val", "support_only", {}, "correct"),
                ("C_minus_B_correct_count", "hard_q", "support_only", {}, "correct")]:
            for fam in (None, "poisson", "cmp_nu2p0"):
                a = per_dataset_correct(sel, regime, mD, fam, field=field, **kw)
                c = per_dataset_correct(sel, regime, mC, fam, **kw)
                diffs = []
                for rep in reps_all:
                    if rep in a and rep in c:
                        if kw.get("exclude_failed"):
                            if a[rep][1] and c[rep][1]:
                                diffs.append(a[rep][0] / a[rep][1] - c[rep][0] / c[rep][1])
                        else:
                            diffs.append(a[rep][0] - c[rep][0])
                b = boot(diffs)
                prim = name.startswith("P1_") and fam is None
                stats.append(dict(regime=regime, role=(tag if prim else "secondary"), contrast=name,
                                  subset=fam or "all_count", **b,
                                  criterion="mean>0 and ci_low>0" if prim else "",
                                  supported=(b["mean"] > 0 and b["ci_low"] > 0) if prim else ""))
        # ---- corrections / side effects
        idx = {(r["regime"], r["replicate"], r["column"], r["method"]): r for r in sel}
        for new, ref in (("refit_val", "hard_q"), ("refit_val", "support_only"), ("hard_q", "support_only")):
            for fam in ("poisson", "cmp_nu2p0"):
                corr = side = both_ok = both_wrong = 0
                for (rg, rep, col, m), r in idx.items():
                    if rg != regime or m != new or r["true_model"] != fam:
                        continue
                    q = idx[(rg, rep, col, ref)]
                    a_ok = r["status"] == "OK" and truthy(r["correct"])
                    b_ok = q["status"] == "OK" and truthy(q["correct"])
                    corr += (not b_ok) and a_ok
                    side += b_ok and (not a_ok)
                    both_ok += a_ok and b_ok
                    both_wrong += (not a_ok) and (not b_ok)
                cse_rows.append(dict(regime=regime, new=new, reference=ref, true_family=fam,
                                     corrections=corr, side_effects=side, both_correct=both_ok,
                                     both_wrong=both_wrong, net=corr - side))
        # ---- P2 and secondary continuous contrasts
        fin = {(r["replicate"], r["method"]): r for r in final if r["regime"] == regime}
        for metric in SEC_METRICS:
            for (m1_, m2_) in PAIRS:
                diffs, excl = [], 0
                for rep in reps_all:
                    a, c = fin.get((rep, m1_)), fin.get((rep, m2_))
                    if not a or not c or a["status"] != "OK" or c["status"] != "OK":
                        excl += 1
                        continue
                    diffs.append(fnum(a[metric]) - fnum(c[metric]))
                b = boot(diffs)
                prim = metric == "testx_count_sum_lpd" and (m1_, m2_) == ("refit_val", "hard_q")
                stats.append(dict(regime=regime, role=(tag if prim else "secondary"),
                                  contrast=f"{metric}:{SHORT[m1_]}-{SHORT[m2_]}"
                                  + (" (P2)" if prim else ""), subset="datasets with both OK",
                                  excluded=excl, **b, criterion="mean>0 and ci_low>0" if prim else "",
                                  supported=(b["mean"] > 0 and b["ci_low"] > 0) if prim else ""))
        # ---- method-level means of continuous metrics
        for m in METH:
            for metric in SEC_METRICS:
                vals = [fnum(fin[(rep, m)][metric]) for rep in reps_all
                        if (rep, m) in fin and fin[(rep, m)]["status"] == "OK"]
                b = boot(vals)
                stats.append(dict(regime=regime, role="descriptive", contrast=f"{metric}:{SHORT[m]}",
                                  subset="OK final models", **b))

    write_csv(sd / "statistical_analysis.csv", stats)
    write_csv(sd / "accuracy_by_family.csv", acc_rows)
    write_csv(sd / "corrections_side_effects.csv", cse_rows)

    # ---- RQ1
    rq1_rows = []
    for regime in rr.REGIMES:
        for state in ("support_only", "hard_q", "oracle"):
            for fam in ("poisson", "cmp_nu2p0"):
                rows = [r for r in rq1c if r["regime"] == regime and r["state"] == state
                        and r["true_model"] == fam]
                ok = [r for r in rows if r["status"] == "OK"]
                per_ds = defaultdict(list)
                for r in ok:
                    per_ds[r["replicate"]].append(r)
                e5_ds = [np.mean([fnum(r["e5"]) for r in v]) for v in per_ds.values()]
                pooled_ds = [np.mean([not truthy(r["pooled_correct"]) for r in v]) for v in per_ds.values()]
                sd_m = [fnum(r["sd_margin_L5"]) for r in ok]
                z = [abs(fnum(r["mean_margin_L5"])) / fnum(r["sd_margin_L5"]) for r in ok
                     if fnum(r["sd_margin_L5"]) > 0]
                inc_err = [r for r in ok if not truthy(r["pooled_correct"])]
                rq1_rows.append(dict(
                    regime=regime, state=state, true_family=fam, columns=len(rows), columns_ok=len(ok),
                    error_rate_L5=float(np.mean([fnum(r["e5"]) for r in ok])) if ok else float("nan"),
                    error_rate_L5_ds_mean=boot(e5_ds)["mean"], error_rate_L5_ci_low=boot(e5_ds)["ci_low"],
                    error_rate_L5_ci_high=boot(e5_ds)["ci_high"],
                    error_rate_pooled=float(np.mean([not truthy(r["pooled_correct"]) for r in ok])) if ok else float("nan"),
                    error_rate_pooled_ci_low=boot(pooled_ds)["ci_low"],
                    error_rate_pooled_ci_high=boot(pooled_ds)["ci_high"],
                    n_mc_unstable=sum(truthy(r["mc_unstable"]) for r in ok),
                    n_any_flip=sum(fnum(r["flip_rate"]) > 0 for r in ok),
                    n_pooled_wrong=len(inc_err),
                    n_systematic_error=sum(truthy(r["systematic_error"]) for r in ok),
                    pooled_wrong_toward_incumbent=sum(1 for r in inc_err if r["pooled_selected"] == r["incumbent"]),
                    median_sd_margin_L5=float(np.median(sd_m)) if sd_m else float("nan"),
                    median_abs_mean_over_sd=float(np.median(z)) if z else float("nan"),
                    median_pooled_jk_se=float(np.median([fnum(r["pooled_jk_se"]) for r in ok])) if ok else float("nan"),
                    max_grad_inf=max((fnum(r["max_grad_inf"]) for r in ok), default=float("nan"))))
    write_csv(sd / "rq1_summary.csv", rq1_rows)
    # link: Hard-Q misselected columns -> RQ1 class on the hard_q refit state
    link = []
    rq1_idx = {(r["regime"], r["replicate"], r["column"], r["state"]): r for r in rq1c}
    for r in sel:
        if r["method"] != "hard_q":
            continue
        q = rq1_idx.get((r["regime"], r["replicate"], r["column"], "hard_q"), {})
        cls = ""
        if q.get("status") == "OK":
            if truthy(q["systematic_error"]):
                cls = "systematic_error"
            elif not truthy(q["pooled_correct"]):
                cls = "pooled_wrong_within_2SE"
            elif truthy(q["mc_unstable"]):
                cls = "mc_unstable_pooled_correct"
            elif fnum(q["e5"]) == 1.0:
                cls = "L5_all_wrong_pooled_correct"
            else:
                cls = "stable_correct"
        link.append(dict(regime=r["regime"], replicate=r["replicate"], column=r["column"],
                         true_model=r["true_model"], hard_q_status=r["status"],
                         hard_q_selected=r.get("selected", ""), hard_q_correct=r["correct"],
                         hard_q_signed_margin=r.get("signed_margin", ""),
                         rq1_status=q.get("status", "MISSING"), rq1_class=cls,
                         rq1_e5=q.get("e5", ""), rq1_mean_margin_L5=q.get("mean_margin_L5", ""),
                         rq1_sd_margin_L5=q.get("sd_margin_L5", ""), rq1_pooled_margin=q.get("pooled_margin", ""),
                         rq1_pooled_jk_se=q.get("pooled_jk_se", "")))
    write_csv(sd / "rq1_hardq_error_linkage.csv", link)
    link_sum = []
    for regime in rr.REGIMES:
        for fam in ("poisson", "cmp_nu2p0"):
            for wrong in (True, False):
                rows = [x for x in link if x["regime"] == regime and x["true_model"] == fam
                        and (not truthy(x["hard_q_correct"])) == wrong]
                cnt = defaultdict(int)
                for x in rows:
                    cnt[x["rq1_class"] or x["rq1_status"]] += 1
                link_sum.append(dict(regime=regime, true_family=fam,
                                     hard_q_decision="wrong" if wrong else "correct", columns=len(rows),
                                     **{f"n_{k}": v for k, v in sorted(cnt.items())}))
    write_csv(sd / "rq1_hardq_error_linkage_summary.csv", link_sum)

    # ---- failures and runtime
    fsum = []
    for regime in rr.REGIMES:
        for role in ("final", "D_fold"):
            rows = [r for r in fits if r["regime"] == regime and r.get("role") == role]
            fsum.append(dict(regime=regime, role=role, em_runs=sum(r["status"] in ("OK", "FAILED") for r in rows),
                             failed=sum(r["status"] == "FAILED" for r in rows),
                             reused=sum(r["status"] == "REUSED" for r in rows),
                             mode_not_ok=sum(r.get("mode_status") not in ("OK", "", None)
                                             for r in rows if r["status"] == "OK")))
        for m in METH:
            rows = [r for r in sel if r["regime"] == regime and r["method"] == m]
            fsum.append(dict(regime=regime, role=f"selection:{m}", columns=len(rows),
                             failed=sum(r["status"] != "OK" for r in rows)))
    fsum.append(dict(regime="all", role="failure_registry_rows", failed=len(fails),
                     stages="|".join(sorted({r["stage_of_failure"] for r in fails}))))
    write_csv(sd / "failure_summary.csv", fsum)
    rt = []
    for role_key, pred in (("A_oracle", lambda k: k.endswith("_A_oracle")),
                           ("B_support_only", lambda k: k.endswith("_B_support_only")),
                           ("C_hard_q(explore+refit)", lambda k: k.endswith("_C_hard_q")),
                           ("D_fold_fit", lambda k: "_D_f" in k and "_D_final" not in k),
                           ("D_final", lambda k: k.endswith("_D_final"))):
        w = [fnum(r["wall_s"]) for r in fits if pred(r["fit_key"]) and r["status"] in ("OK", "FAILED")]
        rt.append(dict(fit_type=role_key, n=len(w), mean_wall_s=float(np.mean(w)) if w else float("nan"),
                       total_wall_s=float(np.sum(w))))
    cells = read(sd / "cells.csv")
    rt.append(dict(fit_type="per cell (all of A-D + modes + predictive + RQ1)", n=len(cells),
                   mean_wall_s=float(np.mean([fnum(c["cell_wall_s"]) for c in cells])),
                   total_wall_s=float(np.sum([fnum(c["cell_wall_s"]) for c in cells]))))
    d_per_ds = 3 * 7 + 1
    rt.append(dict(fit_type="EM runs per dataset-regime: C=2, D=22 (21 fold + final)", n=d_per_ds))
    write_csv(sd / "runtime_summary.csv", rt)
    tables_md(sd, stats, acc_rows, cse_rows, rq1_rows, link_sum, fsum, rt, summ)
    print("analysis written to", sd)
    return 0


def tables_md(sd, stats, acc, cse, rq1, link_sum, fsum, rt, summ):
    def f(x, d=3):
        x = fnum(x)
        return "" if not math.isfinite(x) else f"{x:.{d}f}"
    L = ["# AF9 results tables (generated by analyze_af9_refit_validation.py; do not edit)", "",
         f"completed cells {summ['completed_cells']}/{summ['expected_cells']}, EM runs {summ['em_runs']}, "
         f"failed {summ['em_failed']}, reused {summ['em_reused']}", ""]
    L += ["## Accuracy by method and true family (count columns)", "",
          "| regime | method | family | correct/columns | accuracy | dataset-mean [95% CI] | sel. failed |",
          "|---|---|---|---|---|---|---|"]
    for r in acc:
        L.append(f"| {r['regime']} | {r['method_short']} {r['method']} | {r['true_family']} | "
                 f"{r['columns_correct']}/{r['columns']} | {f(r['accuracy'])} | {f(r['dataset_mean_accuracy'])} "
                 f"[{f(r['ci_low'])}, {f(r['ci_high'])}] | {r['selection_failed']} |")
    L += ["", "## Primary and secondary contrasts (per dataset, bootstrap 95% CI)", "",
          "| regime | role | contrast | subset | n | mean [95% CI] | +/0/- | supported |", "|---|---|---|---|---|---|---|---|"]
    for r in stats:
        if r["role"] == "descriptive":
            continue
        L.append(f"| {r['regime']} | {r['role']} | {r['contrast']} | {r['subset']} | {r.get('n','')} | "
                 f"{f(r['mean'])} [{f(r['ci_low'])}, {f(r['ci_high'])}] | "
                 f"{r.get('n_pos','')}/{r.get('n_zero','')}/{r.get('n_neg','')} | {r.get('supported','')} |")
    L += ["", "## Method means (OK final models)", "", "| regime | metric:method | n | mean [95% CI] |", "|---|---|---|---|"]
    for r in stats:
        if r["role"] == "descriptive":
            L.append(f"| {r['regime']} | {r['contrast']} | {r.get('n','')} | {f(r['mean'], 4)} "
                     f"[{f(r['ci_low'], 4)}, {f(r['ci_high'], 4)}] |")
    L += ["", "## Corrections and side effects", "", "| regime | new vs ref | family | corrections | side effects | net | both correct | both wrong |",
          "|---|---|---|---|---|---|---|---|"]
    for r in cse:
        L.append(f"| {r['regime']} | {SHORT[r['new']]} vs {SHORT[r['reference']]} | {r['true_family']} | "
                 f"{r['corrections']} | {r['side_effects']} | {r['net']} | {r['both_correct']} | {r['both_wrong']} |")
    L += ["", "## RQ1 (fixed state, 20 independent E-step replicates of L=5; pooled L=100)", "",
          "| regime | state | family | cols OK | err L5 | err pooled | MC-unstable | systematic | pooled wrong -> incumbent | median SD(margin, L5) | median abs(mean)/SD | median jk SE | max grad |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rq1:
        L.append(f"| {r['regime']} | {r['state']} | {r['true_family']} | {r['columns_ok']}/{r['columns']} | "
                 f"{f(r['error_rate_L5'])} | {f(r['error_rate_pooled'])} | {r['n_mc_unstable']} | "
                 f"{r['n_systematic_error']} | {r['pooled_wrong_toward_incumbent']}/{r['n_pooled_wrong']} | "
                 f"{f(r['median_sd_margin_L5'], 2)} | {f(r['median_abs_mean_over_sd'], 2)} | "
                 f"{f(r['median_pooled_jk_se'], 2)} | {fnum(r['max_grad_inf']):.1e} |")
    L += ["", "## Hard-Q decisions classified on the Hard-Q refit state (RQ1)", ""]
    keys = sorted({k for r in link_sum for k in r if k.startswith("n_")})
    L += ["| regime | family | Hard-Q decision | columns | " + " | ".join(keys) + " |",
          "|---|---|---|---|" + "---|" * len(keys)]
    for r in link_sum:
        L.append(f"| {r['regime']} | {r['true_family']} | {r['hard_q_decision']} | {r['columns']} | "
                 + " | ".join(str(r.get(k, 0)) for k in keys) + " |")
    L += ["", "## Failures", "", "| regime | role | runs/columns | failed | reused | mode not OK |", "|---|---|---|---|---|---|"]
    for r in fsum:
        L.append(f"| {r['regime']} | {r['role']} | {r.get('em_runs', r.get('columns', ''))} | {r.get('failed','')} | "
                 f"{r.get('reused','')} | {r.get('mode_not_ok','')} |")
    L += ["", "## Runtime", "", "| fit type | n | mean wall s | total wall s |", "|---|---|---|---|"]
    for r in rt:
        L.append(f"| {r['fit_type']} | {r['n']} | {f(r.get('mean_wall_s'), 1)} | {f(r.get('total_wall_s'), 0)} |")
    (sd / "results_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# figures (seminar material; read only the CSVs written above / AF3 CSV)
# --------------------------------------------------------------------------

FAM_COL = {"poisson": "#257de0", "cmp_nu2p0": "#f47230"}
JA = {"oracle": "A Oracle", "support_only": "B Support-only", "hard_q": "C Hard-Q",
      "refit_val": "D 候補refit+検証"}
AF3_CSV = (rr.ROOT / "expfam" / "results" / "auto_family_z_recovery" / "af3_selector_rescoring_20261113"
           / "full" / "analysis" / "arm_summary.csv")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.edgecolor"] = "#666666"
    plt.rcParams["axes.labelcolor"] = "#191919"
    plt.rcParams["xtick.color"] = "#666666"
    plt.rcParams["ytick.color"] = "#666666"
    return plt


def _label_bars(ax, bars, vals, fmt="{:.2f}"):
    for b, v in zip(bars, vals):
        if math.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, fmt.format(v), ha="center",
                    va="bottom", fontsize=7, color="#191919")


def _grid(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)


def figures(stage="main") -> int:
    plt = _plt()
    sd = rr.stage_dir(stage)
    out = sd / "figures"
    out.mkdir(exist_ok=True)
    # fig1: AF3 problem (AF3 primary CSV at f71c04d, zero start, primary arms)
    rows = read(AF3_CSV)
    pick = [("Z1", "", "真の Z"), ("Z3", "dense", "Oracle 推定 Z\ndense"), ("Z3", "sparse", "Oracle 推定 Z\nsparse"),
            ("Z5", "dense", "Support-only\n推定 Z dense"), ("Z5", "sparse", "Support-only\n推定 Z sparse"),
            ("Z7", "dense", "Auto refit Z\ndense"), ("Z7", "sparse", "Auto refit Z\nsparse")]
    vals = []
    for arm, reg, lab in pick:
        r = [x for x in rows if x["arm"] == arm and x["regime"] == reg and x["start"] == "zero"]
        if len(r) != 1:
            raise SystemExit(f"AF3 arm_summary: {arm}/{reg} rows {len(r)} != 1")
        vals.append((lab, fnum(r[0]["cmp_correct_rate"]), fnum(r[0]["pois_correct_rate"])))
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    x = np.arange(len(vals))
    w = 0.38
    b1 = ax.bar(x - w / 2 - 0.01, [v[1] for v in vals], w, color=FAM_COL["cmp_nu2p0"], label="真 CMP2 列の正解率")
    b2 = ax.bar(x + w / 2 + 0.01, [v[2] for v in vals], w, color=FAM_COL["poisson"], label="真 Poisson 列の正解率")
    _label_bars(ax, b1, [v[1] for v in vals])
    _label_bars(ax, b2, [v[2] for v in vals])
    ax.set_xticks(x, [v[0] for v in vals], fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("正解率")
    ax.set_title("AF3：同じ Q スコアでも「どの分布を仮定して作った Z か」で選択が変わる\n"
                 "（AF2 の 20 データ、各族 60 列、出典 AF3 full/analysis/arm_summary.csv @f71c04d）",
                 fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _grid(ax)
    fig.tight_layout()
    fig.savefig(out / "fig1_af3_problem.png")
    plt.close(fig)

    acc = read(sd / "accuracy_by_family.csv")
    summ = json.loads((sd / "collect_summary.json").read_text(encoding="utf-8"))
    # fig2: accuracy by method and family
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), dpi=150, sharey=True)
    for ax, regime in zip(axes, ("dense", "sparse")):
        x = np.arange(len(METH))
        for k, fam in enumerate(("poisson", "cmp_nu2p0")):
            rs = [[r for r in acc if r["regime"] == regime and r["method"] == m and r["true_family"] == fam][0]
                  for m in METH]
            mean = np.array([fnum(r["dataset_mean_accuracy"]) for r in rs])
            lo = np.array([fnum(r["ci_low"]) for r in rs])
            hi = np.array([fnum(r["ci_high"]) for r in rs])
            off = -0.2 if k == 0 else 0.2
            ax.bar(x + off, mean, 0.38, color=FAM_COL[fam], label="真 Poisson 列" if fam == "poisson" else "真 CMP2 列")
            ax.errorbar(x + off, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor="#191919",
                        elinewidth=1, capsize=2)
            for xb, v, h in zip(x + off, mean, hi):
                ax.text(xb, h + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color="#191919")
        ax.set_xticks(x, [JA[m] for m in METH], fontsize=8)
        ax.set_title(f"{regime}（Y 観測 {'100%' if regime == 'dense' else '10%'}）", fontsize=9)
        ax.set_ylim(0, 1.18)
        _grid(ax)
    axes[0].set_ylabel("count 列の選択正解率（データ平均）")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.suptitle(f"AF9：方法別・真の分布別の選択正解率（{stage}、統計単位 = データセット、各族 3 列/データ、"
                 f"95% bootstrap CI、FAILED は不正解扱い、EM 失敗 {summ['em_failed']}/{summ['em_runs']}）\n"
                 f"出典 {stage}/accuracy_by_family.csv", fontsize=8.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig2_accuracy_by_method.png")
    plt.close(fig)

    # fig3: paired contrasts (forest), one panel per metric
    st = read(sd / "statistical_analysis.csv")
    metrics = [("testx_count_sum_lpd", "test X 予測対数尤度\n（count 列合計、+ が良い）"),
               ("rmse_Z", "RMSE(Z) joint mode\n（− が良い）"),
               ("y_test_mean_log_score", "held-out Y 平均対数スコア\n（+ が良い）")]
    pairs = [("D", "C"), ("D", "B"), ("C", "B"), ("D", "A"), ("C", "A")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=150)
    for ax, (mt, title) in zip(axes, metrics):
        ylabels, yk = [], 0
        for regime, mk, col in (("dense", "o", "#257de0"), ("sparse", "s", "#f47230")):
            for (a, b) in pairs:
                r = [q for q in st if q["regime"] == regime and q["contrast"].startswith(f"{mt}:{a}-{b}")]
                if not r:
                    continue
                m_, lo, hi = fnum(r[0]["mean"]), fnum(r[0]["ci_low"]), fnum(r[0]["ci_high"])
                ax.plot([lo, hi], [yk, yk], color="#666666", lw=1.5)
                ax.plot([m_], [yk], marker=mk, ms=7, color=col, markeredgecolor="white", markeredgewidth=1)
                ylabels.append(f"{regime} {a}−{b}")
                yk += 1
        ax.axvline(0, color="#191919", lw=0.8)
        ax.set_yticks(range(len(ylabels)), ylabels, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=8)
        _grid(ax, "x")
    fig.suptitle(f"AF9 RQ3：最終モデルの対比（{stage}、データセット単位の差の平均と 95% CI、両方 OK のデータのみ、"
                 f"● dense / ■ sparse）。出典 {stage}/statistical_analysis.csv", fontsize=8.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig3_rq3_contrasts.png")
    plt.close(fig)

    # fig4: RQ1 error rate at L=5 vs pooled L=100
    rq = read(sd / "rq1_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=150, sharey=True)
    states = [("support_only", "Support-only"), ("hard_q", "Hard-Q refit"), ("oracle", "Oracle")]
    for ax, regime in zip(axes, ("dense", "sparse")):
        labs, e5, ep = [], [], []
        for s, sl in states:
            for fam in ("poisson", "cmp_nu2p0"):
                r = [q for q in rq if q["regime"] == regime and q["state"] == s and q["true_family"] == fam][0]
                labs.append(f"{sl}\n真{'Poisson' if fam == 'poisson' else 'CMP2'}")
                e5.append(fnum(r["error_rate_L5"]))
                ep.append(fnum(r["error_rate_pooled"]))
        x = np.arange(len(labs))
        b1 = ax.bar(x - 0.2, e5, 0.38, color="#257de0", label="L=5（選択器と同じ）")
        b2 = ax.bar(x + 0.2, ep, 0.38, color="#f47230", label="独立 20 反復を併合（L=100）")
        _label_bars(ax, b1, e5)
        _label_bars(ax, b2, ep)
        ax.set_xticks(x, labs, fontsize=6.5)
        ax.set_title(regime, fontsize=9)
        ax.set_ylim(0, 1.1)
        _grid(ax)
    axes[0].set_ylabel("誤選択率（列平均）")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle(f"AF9 RQ1：同じ状態で MC サンプルだけを変えたときの誤選択率（{stage}、独立な E-step 連鎖 20 本 × L=5）\n"
                 f"出典 {stage}/rq1_summary.csv", fontsize=8.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig4_rq1_mc_error.png")
    plt.close(fig)
    print("figures written to", out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-gate", action="store_true")
    ap.add_argument("--analyze", choices=["main", "pilot"])
    ap.add_argument("--figures", choices=["main", "pilot"])
    a = ap.parse_args(argv)
    if a.pilot_gate:
        return pilot_gate()
    if a.analyze:
        return analyze(a.analyze)
    if a.figures:
        return figures(a.figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
