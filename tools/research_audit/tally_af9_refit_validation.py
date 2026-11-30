"""AF9 independent tally (does NOT import run_af9_refit_validation or analyze_af9_refit_validation).

Re-derives, from the raw per-cell CSVs written by the runner, the counts and the
primary statistics that the pre-registered analysis reported, and checks the
integrity conditions of the frozen protocol.  Writes
``<results>/main/independent_tally/tally_checks.json``.

    python tools/research_audit/tally_af9_refit_validation.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "expfam/results/auto_family_z_recovery/af9_refit_validation_20261201"
MAIN = RES / "main"
OUT = MAIN / "independent_tally"
COUNT_COLS = (3, 4, 5, 6, 7, 8)
TRUE_MODEL = {3: "poisson", 4: "poisson", 5: "poisson", 6: "cmp_nu2p0", 7: "cmp_nu2p0",
              8: "cmp_nu2p0"}
N_REP, REGIMES = 40, ("dense", "sparse")


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def boot(v, seed=20261201, B=10000):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main() -> int:
    checks, notes = {}, {}
    proto = json.loads((RES / "protocol.json").read_text(encoding="utf-8"))
    runinfos = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(MAIN.glob("runinfo_shard*of6.json"))]
    checks["six_shard_runinfos"] = len(runinfos) == 6
    checks["runinfo_same_protocol_and_head"] = (
        len({r["protocol_sha256"] for r in runinfos}) == 1
        and runinfos[0]["protocol_sha256"] == proto["sha256"]
        and len({r["git_head"] for r in runinfos}) == 1)
    checks["runinfo_tracked_clean"] = all(r.get("tracked_dirty") is False for r in runinfos)
    notes["runinfo_git_head"] = runinfos[0]["git_head"]

    # ---- completeness: cells vs manifest -------------------------------------------------
    man = [r for r in read(RES / "manifest.csv") if r["stage"] == "main"]
    cells = read(MAIN / "cells.csv")
    exp = {r["cell"] for r in man}
    got = [r["cell"] for r in cells]
    checks["cells_80_unique_match_manifest"] = (len(exp) == 80 and len(got) == 80
                                                and set(got) == exp and len(set(got)) == 80)
    checks["cell_json_sha256_match"] = all(
        sha(MAIN / "cells" / f"{c['cell']}.json") == c["result_json_sha256"] for c in cells)
    att = []
    for p in sorted(MAIN.glob("attempts_*.jsonl")):
        att += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    ac = Counter(a["cell"] for a in att)
    checks["each_cell_attempted_once"] = set(ac) == exp and all(v == 1 for v in ac.values())
    checks["attempts_same_git_head"] = {a["git_head"] for a in att} == {notes["runinfo_git_head"]}

    # ---- seeds ------------------------------------------------------------------------------
    sm = {r["replicate"]: r for r in read(RES / "seed_manifest.csv") if r["stage"] == "main"}
    ok_seed = True
    for r in man:
        s = sm[r["replicate"]]
        ok_seed &= all(r[k] == s[k] for k in ("data_seed", "model_seed", "search_seed",
                                               "ysplit_seed", "xsplit_seed"))
        rr = int(r["r"])
        ok_seed &= int(r["data_seed"]) == 3120001 + rr and int(r["model_seed"]) == 3121000 + rr
    checks["seeds_follow_rule_and_seed_manifest"] = ok_seed
    ds_seeds = [int(s["data_seed"]) for s in sm.values()]
    checks["data_seeds_unique_40"] = len(set(ds_seeds)) == 40
    disj = json.loads((RES / "seed_disjointness.json").read_text(encoding="utf-8"))
    notes["seed_disjointness"] = disj

    # ---- fits -------------------------------------------------------------------------------
    fr = read(MAIN / "fit_results.csv")
    byc = defaultdict(list)
    for r in fr:
        byc[r["cell"]].append(r)
    checks["fit_rows_2000_25_per_cell"] = len(fr) == 2000 and all(len(v) == 25 for v in byc.values())
    checks["fit_keys_unique"] = len({r["fit_key"] for r in fr}) == len(fr)
    st = Counter(r["status"] for r in fr)
    notes["fit_status"] = dict(st)
    checks["no_FAILED_em_run"] = st.get("FAILED", 0) == 0
    checks["em_runs_1962_reused_38"] = st.get("OK", 0) == 1962 and st.get("REUSED", 0) == 38
    # S2: X / Y / Z_true hashes identical inside a cell
    checks["S2_xyz_hash_identical_within_cell"] = all(
        len({(r["x_sha"], r["y_sha"], r["z_true_sha"]) for r in v if r["status"] == "OK"}) == 1
        for v in byc.values())
    checks["y_train_mask_identical_within_cell"] = all(
        len({r["y_train_sha"] for r in v if r["status"] == "OK"}) == 1 for v in byc.values())
    # S1 proxy: observed X counts (75*9 = 675 entries; 135 test; D folds hide 6 x 20 more)
    checks["S1_observed_counts_final540_fold420"] = all(
        (r["n_x_observed"] == "540" if r["role"] == "final" else r["n_x_observed"] == "420")
        for r in fr if r["status"] == "OK")
    checks["fold_masks_differ_from_final"] = all(
        len({r["x_mask_sha"] for r in v if r["status"] == "OK" and r["role"] == "final"}) == 1
        and len({r["x_mask_sha"] for r in v if r["status"] == "OK" and r["role"] == "D_fold"}) == 3
        for v in byc.values())
    ms = Counter(r["mode_status"] for r in fr if r["status"] == "OK")
    notes["mode_status"] = dict(ms)
    finite_q = all(math.isfinite(float(r["Q_strict"])) for r in fr if r["status"] == "OK")
    checks["S4_Q_finite_for_OK"] = finite_q
    checks["S6_failed_em_le_20pct"] = st.get("FAILED", 0) <= 0.2 * 1962
    # S5: wall time of the main run
    from datetime import datetime
    starts = [datetime.fromisoformat(r["started_utc"]) for r in runinfos]
    t_end = max((MAIN / f"shard_{i}.log").stat().st_mtime for i in range(6))
    wall_h = (t_end - min(s.timestamp() for s in starts)) / 3600
    notes["main_wall_hours_from_runinfo_start_to_last_log"] = wall_h
    checks["S5_main_wall_below_10h"] = wall_h < 10

    # ---- selections ---------------------------------------------------------------------------
    fs = read(MAIN / "family_selection.csv")
    checks["selection_rows_1920"] = len(fs) == 1920
    combos = Counter((r["cell"], r["method"], int(r["column"])) for r in fs)
    checks["selection_one_row_per_cell_method_count_column"] = (
        len(combos) == 1920 and all(v == 1 for v in combos.values())
        and {c for _, _, c in combos} == set(COUNT_COLS))
    checks["true_model_column_mapping"] = all(TRUE_MODEL[int(r["column"])] == r["true_model"] for r in fs)
    recorr = all((r["status"] == "OK" and r["selected"] == r["true_model"]) == (r["correct"] == "True")
                 for r in fs)
    checks["correct_flag_recomputed"] = recorr
    checks["failed_selection_never_correct"] = all(r["correct"] != "True" for r in fs if r["status"] != "OK")
    fails = Counter((r["regime"], r["method"]) for r in fs if r["status"] != "OK")
    notes["failed_selections"] = {f"{a}|{b}": v for (a, b), v in fails.items()}
    reg = read(MAIN / "failure_registry.csv")
    notes["failure_registry"] = [{k: r[k] for k in ("cell", "fit_key", "stage_of_failure", "error")}
                                 for r in reg]
    # D failure propagation: base-fold failure -> all 6 columns, column fold failure -> that column
    exp_fail = 0
    for r in reg:
        exp_fail += 6 if r["fit_key"].endswith("_base") else 1
    checks["failed_D_selections_match_registry"] = sum(fails.values()) == exp_fail == 7

    # accuracy table recount
    acc = read(MAIN / "accuracy_by_family.csv")
    ok_acc = True
    for a in acc:
        sub = [r for r in fs if r["regime"] == a["regime"] and r["method"] == a["method"]
               and (a["true_family"] == "all_count" or r["true_model"] == a["true_family"])]
        ok_acc &= (sum(r["correct"] == "True" for r in sub) == int(a["columns_correct"])
                   and len(sub) == int(a["columns"]))
    checks["accuracy_table_recounted"] = ok_acc

    # primary P1 (sparse) and dense secondary: per dataset D - C correct counts
    per = defaultdict(lambda: defaultdict(int))
    for r in fs:
        if r["method"] in ("refit_val", "hard_q") and r["correct"] == "True":
            per[(r["regime"], r["replicate"])][r["method"]] += 1
    sa = read(MAIN / "statistical_analysis.csv")
    res = {}
    for regime in REGIMES:
        reps = sorted({r["replicate"] for r in fs if r["regime"] == regime})
        d = [per[(regime, rp)]["refit_val"] - per[(regime, rp)]["hard_q"] for rp in reps]
        m, lo, hi = boot(d)
        row = next(x for x in sa if x["regime"] == regime and x["contrast"] == "P1_correct_count_D_minus_C"
                   and x["subset"] == "all_count")
        res[f"P1_{regime}"] = {"n": len(d), "mean": m, "ci": [lo, hi],
                               "reported": [float(row["mean"]), float(row["ci_low"]), float(row["ci_high"])],
                               "pos_zero_neg": [sum(x > 0 for x in d), sum(x == 0 for x in d),
                                                sum(x < 0 for x in d)]}
        checks[f"P1_{regime}_mean_matches"] = abs(m - float(row["mean"])) < 1e-12
        checks[f"P1_{regime}_ci_matches_within_0.05"] = (abs(lo - float(row["ci_low"])) < 0.05
                                                         and abs(hi - float(row["ci_high"])) < 0.05)
        checks[f"P1_{regime}_sign_counts_match"] = res[f"P1_{regime}"]["pos_zero_neg"] == [
            int(row["n_pos"]), int(row["n_zero"]), int(row["n_neg"])]
    # P2: test-X summed log predictive over count columns, D - C
    fm = read(MAIN / "final_models.csv")
    checks["final_models_320_all_OK"] = len(fm) == 320 and all(
        r["status"] == "OK" and r["mode_status"] == "OK" for r in fm)
    fmap = {(r["regime"], r["replicate"], r["method"]): r for r in fm}
    checks["S4_testx_finite"] = all(math.isfinite(float(r["testx_count_sum_lpd"])) for r in fm)
    for regime in REGIMES:
        reps = sorted({r["replicate"] for r in fm if r["regime"] == regime})
        d = [float(fmap[(regime, rp, "refit_val")]["testx_count_sum_lpd"])
             - float(fmap[(regime, rp, "hard_q")]["testx_count_sum_lpd"]) for rp in reps]
        m, lo, hi = boot(d)
        row = next(x for x in sa if x["regime"] == regime
                   and x["contrast"].startswith("testx_count_sum_lpd:D-C"))
        res[f"P2_{regime}"] = {"n": len(d), "mean": m, "ci": [lo, hi],
                               "reported": [float(row["mean"]), float(row["ci_low"]), float(row["ci_high"])]}
        checks[f"P2_{regime}_mean_matches"] = abs(m - float(row["mean"])) < 1e-9
        checks[f"P2_{regime}_ci_matches_within_0.5"] = (abs(lo - float(row["ci_low"])) < 0.5
                                                        and abs(hi - float(row["ci_high"])) < 0.5)
    sp1 = next(x for x in sa if x["regime"] == "sparse" and x["contrast"] == "P1_correct_count_D_minus_C"
               and x["subset"] == "all_count")
    sp2 = next(x for x in sa if x["regime"] == "sparse" and x["contrast"].startswith("testx_count_sum_lpd:D-C"))
    checks["primary_verdicts_not_supported_consistent"] = (
        sp1["supported"] == "False" and sp2["supported"] == "False"
        and not (res["P1_sparse"]["mean"] > 0 and res["P1_sparse"]["ci"][0] > 0)
        and not (res["P2_sparse"]["mean"] > 0 and res["P2_sparse"]["ci"][0] > 0))
    # ---- artefacts outside the repo ------------------------------------------------------------
    ext = Path(proto["protocol"]["artifacts"]["states_outside_repo"])
    npz = [r for r in fr if r["status"] == "OK" and r["state_file"]]
    present = [r for r in npz if (ext / r["state_file"]).exists()]
    notes["npz_outside_repo"] = {"dir": str(ext), "expected": len(npz), "present": len(present)}
    sample = present[:: max(1, len(present) // 40)]
    checks["npz_sample_sha256_match"] = bool(sample) and all(
        sha(ext / r["state_file"]) == r["state_sha256"] for r in sample)
    notes["npz_sha_checked"] = len(sample)
    # ---- earlier AF artefacts untouched -------------------------------------------------------
    diff = subprocess.check_output(["git", "diff", "--name-only", "f71c04d", "HEAD", "--",
                                    "expfam/results/auto_family_z_recovery"], cwd=ROOT, text=True)
    changed = [l for l in diff.splitlines() if "af9_refit_validation_20261201" not in l]
    checks["AF1_AF8_artefacts_unchanged_since_base"] = not changed
    st_ = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                  cwd=ROOT, text=True)
    checks["tracked_files_clean"] = not st_.strip()
    OUT.mkdir(exist_ok=True)
    out = {"script": "tools/research_audit/tally_af9_refit_validation.py",
           "imports_runner_or_analyzer": False,
           "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
           "checks": checks, "n_checks": len(checks), "n_pass": sum(bool(v) for v in checks.values()),
           "all_pass": all(bool(v) for v in checks.values()), "primary_recomputed": res, "notes": notes}
    (OUT / "tally_checks.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_checks", "n_pass", "all_pass")}, indent=1))
    print(json.dumps({k: v for k, v in checks.items() if not v}, indent=1))
    print(json.dumps(res, indent=1))
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
