"""Independent tally of the mixed-X regime-a run (does NOT import any runner).

Reads raw per_fit.csv of regime a (and regime b, read-only), recomputes C_Q from
Q_strict and the parameter count, the argmin selections, outcome tallies, paired
a/b comparison, seeds / combinations / hashes, and checks every number in the
analysis CSVs.  The generator (not a runner) is imported only to verify the
regime-a coefficients and the Z/Q pairing; C_Lap re-evaluability is checked by
reloading a sample of saved states with the frozen evaluator module.

    python tools/research_audit/tally_k_exp2_mixedx_regime_a.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics as st  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _p in ("expfam/src", "expfam/src/experimental"):
    sys.path.insert(0, str(ROOT / _p))
BASE = ROOT / "expfam/results/k_selection/k_exp2_generalization_20261125"
A = BASE / "mixedx_regime_a_20261201"
B = BASE / "mixedx_highk_20261126"
OUT = A / "independent_tally"
N, D, KT, KC = 150, 15, (5, 7, 9), tuple(range(1, 11))
SEED_BASE = 30_261_126_000
TIE = 1e-9


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fnum(s):
    s = str(s)
    if s.startswith("np.float64("):
        s = s[11:-1]
    return float(s)


def npar(k):
    return k * D - k * (k - 1) // 2 + 5


def argmin(bar):
    m = min(bar.values())
    return min(k for k, v in bar.items() if v - m <= TIE)


def select(rows):
    """{dataset: {'kt','rep','Q','Lap','Lap400', 'Q_t0','Q_t1','Lap_t0','Lap_t1'}} (None = INCOMPLETE)."""
    g = defaultdict(dict)
    for r in rows:
        g[r["dataset_id"]][(int(r["k"]), int(r["t"]))] = r
    out = {}
    for ds, f in g.items():
        r0 = next(iter(f.values()))
        rec = {"kt": int(r0["k_true"]), "rep": int(r0["rep"])}
        full = all((k, t) in f for k in KC for t in (0, 1))
        okfit = full and all(f[(k, t)]["status"] == "OK" for k in KC for t in (0, 1))

        def val(r, crit):
            if crit == "Q":
                return -2 * fnum(r["Q_strict"]) + npar(int(r["k"])) * math.log(N)
            if crit == "Lap":
                return fnum(r["C_Lap"]) if r["lap_status"] == "OK" else None
            if r["lap_status"] == "NOT_STATIONARY":
                return fnum(r["lap400_C_Lap"]) if r["lap400_status"] == "OK" else None
            return fnum(r["C_Lap"]) if r["lap_status"] == "OK" else None

        for crit in ("Q", "Lap", "Lap400"):
            if not okfit:
                rec[crit] = None
                continue
            v = {(k, t): val(f[(k, t)], crit) for k in KC for t in (0, 1)}
            rec[crit] = None if any(x is None for x in v.values()) else argmin(
                {k: (v[(k, 0)] + v[(k, 1)]) / 2 for k in KC})
            if crit != "Lap400":
                for t in (0, 1):
                    vt = [v[(k, t)] for k in KC] if okfit else [None]
                    rec[f"{crit}_t{t}"] = None if None in vt else argmin(
                        {k: v[(k, t)] for k in KC})
        out[ds] = rec
    return out


def outcome(k, kt):
    return "INCOMPLETE" if k is None else ("exact" if k == kt else ("under" if k < kt else "over"))


def main() -> int:
    checks, notes = {}, {}
    proto = json.loads((A / "protocol" / "protocol.json").read_text(encoding="utf-8"))
    rows = read(A / "run" / "per_fit.csv")
    # ---- counts / combinations / seeds ----------------------------------------------------
    checks["n_fits_600"] = len(rows) == 600
    ids = [r["fit_id"] for r in rows]
    checks["fit_ids_unique"] = len(set(ids)) == len(ids)
    combos = Counter((int(r["k_true"]), int(r["rep"]), int(r["k"]), int(r["t"])) for r in rows)
    want = {(kt, rep, k, t) for kt in KT for rep in range(10) for k in KC for t in (0, 1)}
    checks["combinations_exact"] = set(combos) == want and all(v == 1 for v in combos.values())
    man = read(A / "protocol" / "manifest.csv")
    checks["rows_match_frozen_manifest"] = {m["fit_id"] for m in man} == set(ids) and len(man) == 600
    sd_ok = all(int(r["data_seed"]) == SEED_BASE + 1000 * int(r["k_true"]) + int(r["rep"])
                and int(r["init_seed"]) == 10 * int(r["data_seed"]) + int(r["t"])
                and int(r["mc_seed"]) == 10 * int(r["data_seed"]) + 5 + int(r["t"]) for r in rows)
    checks["seed_rule"] = sd_ok
    checks["init_mc_seeds_unique"] = (len({r["init_seed"] for r in rows if r["k"] == "1"}) == 60
                                      and len({(r["init_seed"], r["mc_seed"]) for r in rows}) == 60)
    checks["data_seeds_30_unique"] = len({r["data_seed"] for r in rows}) == 30
    pil = read(A / "pilot" / "per_fit.csv")
    checks["pilot_seeds_disjoint"] = not ({r["data_seed"] for r in pil} & {r["data_seed"] for r in rows})
    # ---- design columns / generator ------------------------------------------------------------
    from data_generator_canonical_mixed import generate_canonical_mixed_data
    cal = json.loads((BASE / "protocol_v2" / "protocol.json").read_text(encoding="utf-8"))["calibration"]
    gen_ok, pair_ok, hash_ok = True, True, True
    fam = ["gaussian"] * 5 + ["bernoulli"] * 5 + ["poisson"] * 5
    for kt in KT:
        w0a = cal[f"a-K{kt}"]["w0"]
        w0b = cal[f"b-K{kt}"]["w0"]
        for rep in range(10):
            s = SEED_BASE + 1000 * kt + rep
            a = generate_canonical_mixed_data(n=N, d=D, k=kt, seed=s, family_x_list=fam,
                                              family_y="bernoulli", f_scale=math.sqrt(D / 6),
                                              sigma_x_var=0.1, w0=w0a, w=1.0)
            b = generate_canonical_mixed_data(n=N, d=D, k=kt, seed=s, family_x_list=fam,
                                              family_y="bernoulli", f_scale=math.sqrt(0.5 * D / kt),
                                              sigma_x_var=0.1, w0=w0b, w=math.sqrt(3 / kt))
            gen_ok &= (a.metadata["generator_version"] == "canonical-clean-mixed-v1"
                       and int(np.linalg.matrix_rank(a.F)) == kt
                       and abs(np.mean(np.sum(a.F ** 2, 1)) - kt / 6) < 1e-12)
            pair_ok &= bool(np.array_equal(a.Z, b.Z)) and float(
                np.max(np.abs(a.F / math.sqrt(D / 6) - b.F / math.sqrt(0.5 * D / kt)))) < 1e-12
            xh = hashlib.sha256(np.ascontiguousarray(a.X, dtype=np.float64).tobytes()).hexdigest()[:16]
            mine = [r for r in rows if int(r["k_true"]) == kt and int(r["rep"]) == rep]
            hash_ok &= all(r["x_hash"] == xh and float(r["w_true"]) == 1.0
                           and float(r["w0_true"]) == w0a and r["regime"] == "a" for r in mine)
    checks["generator_rank_rownorm_version"] = gen_ok
    checks["Z_Q_paired_with_regime_b"] = pair_ok
    checks["rows_record_regime_a_X_hash_w_w0"] = hash_ok
    # ---- fits / C_Q -------------------------------------------------------------------------------
    stc = Counter(r["status"] for r in rows)
    notes["fit_status"] = dict(stc)
    ok = [r for r in rows if r["status"] == "OK"]
    cq = [abs(-2 * fnum(r["Q_strict"]) + npar(int(r["k"])) * math.log(N) - fnum(r["C_Q"])) for r in ok]
    notes["max_abs_CQ_recompute"] = max(cq) if cq else None
    checks["C_Q_recomputed"] = bool(cq) and max(cq) <= 1e-8
    checks["num_params_formula"] = all(int(r["num_params"]) == npar(int(r["k"])) for r in ok)
    clos = [abs(fnum(r["llZ"]) + fnum(r["llX_gauss"]) + fnum(r["llX_bern"]) + fnum(r["llX_pois"])
                + fnum(r["llY"]) - fnum(r["Q_strict"])) for r in ok]
    notes["max_family_term_closure"] = max(clos) if clos else None
    checks["family_terms_close_to_Q"] = bool(clos) and max(clos) < 1e-6
    lnpz = [abs(fnum(r["llZ"]) + N * int(r["k"]) * (1 + math.log(2 * math.pi)) / 2) for r in ok]
    notes["max_lnpZ_scaleZ_identity_dev"] = max(lnpz) if lnpz else None
    checks["no_retry_replacement"] = all(r["retry_count"] in ("0", "") and r["replacement_count"] in ("0", "")
                                         for r in rows)
    notes["mstep_q_decreases_total"] = sum(int(r["mstep_q_decreases"] or 0) for r in ok)
    notes["lap_status"] = dict(Counter(r["lap_status"] for r in ok))
    notes["lap400_status"] = dict(Counter(r["lap400_status"] for r in ok if r["lap_status"] == "NOT_STATIONARY"))
    lapok = [r for r in ok if r["lap_status"] == "OK"]
    lc = [abs(fnum(r["C_Lap"]) - (-2 * fnum(r["lap_log_observed"]) + fnum(r["lap_penalty"]))) for r in lapok
          if r["lap_log_observed"] and r["lap_penalty"]]
    notes["max_CLap_closure"] = max(lc) if lc else None
    checks["C_Lap_closure"] = (not lc) or max(lc) < 1e-6
    checks["C_Lap_OK_finite_PD"] = all(math.isfinite(fnum(r["C_Lap"])) and fnum(r["lap_min_eig_H"]) > 0
                                       for r in lapok)
    # ---- NPZ hashes ----------------------------------------------------------------------------
    sd = A / "run" / "states"
    have = [r for r in ok if (sd / r["state_file"]).exists()]
    checks["npz_all_present"] = len(have) == len(ok)
    checks["npz_sha256_all_match"] = all(sha(sd / r["state_file"]) == r["state_sha256"] for r in have)
    # ---- C_Lap re-evaluability on a sample (frozen evaluator) --------------------------------------
    sys.path.insert(0, str(ROOT / "tools/research_audit"))
    import run_k_exp2_clap_comparison as rc   # evaluator module (frozen); not the regime-a runner
    from em_runner import build_model
    samp = lapok[:: max(1, len(lapok) // 12)][:12]
    reev = []
    for r in samp:
        kt, k = int(r["k_true"]), int(r["k"])
        a = generate_canonical_mixed_data(n=N, d=D, k=kt, seed=int(r["data_seed"]), family_x_list=fam,
                                          family_y="bernoulli", f_scale=math.sqrt(D / 6),
                                          sigma_x_var=0.1, w0=cal[f"a-K{kt}"]["w0"], w=1.0)
        with np.load(sd / r["state_file"]) as z:
            p = {kk: np.array(z[kk]) for kk in z.files}
        m = build_model(N, D, k, 10, "gaussian", "bernoulli", family_x_list=fam, numerics_mode="consistent")
        m.initialize_params(true_params=None, seed=0)
        m.params.update({"F": p["F"], "sigma": p["sigma"], "w0": float(p["w0"]), "w": float(p["w"]),
                         "var_z": float(p["var_z"]), "Z": p["Z_last"].copy()})
        e = rc.evaluate_state(m, a.X, a.Y, p["Z_last"], k)
        reev.append({"fit_id": r["fit_id"], "status": e["lap_status"], "C_Lap": e["C_Lap"],
                     "recorded": r["C_Lap"], "equal": e["lap_status"] == "OK" and str(e["C_Lap"]) == r["C_Lap"]})
    checks["C_Lap_reevaluable_bitwise_sample"] = bool(reev) and all(x["equal"] for x in reev)
    notes["C_Lap_reevaluated"] = len(reev)
    # ---- selections vs analysis -------------------------------------------------------------------
    sel = select(rows)
    an = {s["dataset_id"]: s for s in read(A / "analysis" / "selection_by_dataset.csv")}
    lab = lambda x: "INCOMPLETE" if x is None else str(x)   # noqa: E731
    checks["selection_matches_analysis"] = set(an) == set(sel) and all(
        lab(sel[d]["Q"]) == an[d]["k_Q"] and lab(sel[d]["Lap"]) == an[d]["k_Lap"]
        and lab(sel[d]["Lap400"]) == an[d]["k_Lap_secondary400"] for d in sel)
    checks["per_init_selection_matches"] = all(
        ("" if sel[d].get(f"{c}_t{t}") is None else str(sel[d][f"{c}_t{t}"])) == an[d][f"k_{c}_init{t}"]
        for d in sel for c in ("Q", "Lap") for t in (0, 1))
    tally = {}
    for kt in KT:
        v = [s for s in sel.values() if s["kt"] == kt]
        for c in ("Q", "Lap", "Lap400"):
            oc = Counter(outcome(s[c], kt) for s in v)
            comp = [s[c] for s in v if s[c] is not None]
            tally[f"{kt}|{c}"] = {"n": len(v), **{o: oc.get(o, 0) for o in ("exact", "under", "over", "INCOMPLETE")},
                                  "mean_k_complete": st.mean(comp) if comp else None,
                                  "median_k_complete": st.median(comp) if comp else None,
                                  "dist": dict(sorted(Counter(comp).items()))}
    sk = read(A / "analysis" / "selected_k_stats_a_and_b.csv")
    cmap = {"Q": "Q", "Lap": "Lap", "Lap400": "Lap_secondary400"}
    ok_sk = True
    for kt in KT:
        for c in ("Q", "Lap", "Lap400"):
            r = next(x for x in sk if x["regime"] == "a" and int(x["k_true"]) == kt and x["criterion"] == cmap[c])
            t = tally[f"{kt}|{c}"]
            ok_sk &= (int(r["exact"]) == t["exact"] and int(r["under"]) == t["under"]
                      and int(r["over"]) == t["over"] and int(r["incomplete"]) == t["INCOMPLETE"]
                      and int(r["n_datasets"]) == 10
                      and json.loads(r["dist"]) == {str(k): v for k, v in t["dist"].items()}
                      and (t["mean_k_complete"] is None or abs(float(r["mean_k_complete"]) - t["mean_k_complete"]) < 1e-12))
    checks["outcome_tallies_match_analysis"] = ok_sk
    summ = read(A / "analysis" / "summary_by_cell.csv")
    checks["summary_by_cell_matches"] = all(
        int(s["Q_exact"]) == tally[f"{s['k_true']}|Q"]["exact"]
        and int(s["Lap_exact"]) == tally[f"{s['k_true']}|Lap"]["exact"]
        and int(s["Lap_incomplete"]) == tally[f"{s['k_true']}|Lap"]["INCOMPLETE"] for s in summ)
    # argmin consistency with criterion_by_dataset table
    cbd = read(A / "analysis" / "criterion_by_dataset_a_and_b.csv")
    ok_arg = True
    for d, s in sel.items():
        if s["Q"] is None:
            continue
        vals = {int(r["k"]): float(r["C_Q_mean"]) for r in cbd if r["regime"] == "a" and r["dataset_id"] == d}
        ok_arg &= argmin(vals) == s["Q"]
    checks["argmin_consistent_with_curve_table"] = ok_arg
    # ---- regime b (read-only) and paired comparison -------------------------------------------------
    for k, p in {"b_per_fit": B / "run" / "per_fit.csv",
                 "b_selection_by_dataset": B / "analysis" / "selection_by_dataset.csv"}.items():
        checks[f"{k}_sha256_unchanged"] = sha(p) == proto["regime_b_inputs_sha256"][k]
    rows_b = read(B / "run" / "per_fit.csv")
    selb = select(rows_b)
    anb = {s["dataset_id"]: s for s in read(B / "analysis" / "selection_by_dataset.csv")}
    checks["regime_b_selection_recomputed_matches_committed"] = all(
        lab(selb[d]["Q"]) == anb[d]["k_Q"] and lab(selb[d]["Lap"]) == anb[d]["k_Lap"] for d in selb)
    bkey = {(s["kt"], s["rep"]): s for s in selb.values()}
    akey = {(s["kt"], s["rep"]): s for s in sel.values()}
    checks["paired_keys_identical_30"] = set(bkey) == set(akey) and len(akey) == 30
    dseed_b = {(int(r["k_true"]), int(r["rep"])): r["data_seed"] for r in rows_b}
    checks["paired_same_data_seed"] = all(dseed_b[(int(r["k_true"]), int(r["rep"]))] == r["data_seed"]
                                          for r in rows)
    pairs = read(A / "analysis" / "paired_regime_a_vs_b.csv")
    ok_p = len(pairs) == 30
    for p in pairs:
        key = (int(p["k_true"]), int(p["rep"]))
        for c, cc in (("Q", "Q"), ("Lap", "Lap"), ("Lap400", "Lap_secondary400")):
            ok_p &= p[f"k_{cc}_a"] == lab(akey[key][c]) and p[f"k_{cc}_b"] == lab(bkey[key][c])
    checks["paired_table_matches"] = ok_p
    abt = {}
    for kt in KT:
        for c in ("Q", "Lap"):
            ea = [outcome(akey[(kt, r)][c], kt) == "exact" for r in range(10)]
            eb = [outcome(bkey[(kt, r)][c], kt) == "exact" for r in range(10)]
            abt[f"{kt}|{c}"] = {"exact_a": sum(ea), "exact_b": sum(eb),
                                "a_only": sum(x and not y for x, y in zip(ea, eb)),
                                "b_only": sum(y and not x for x, y in zip(ea, eb))}
    abs_ = read(A / "analysis" / "paired_regime_a_vs_b_summary.csv")
    checks["paired_summary_matches"] = all(
        int(r["exact_a"]) == abt[f"{r['k_true']}|{r['criterion']}"]["exact_a"]
        and int(r["exact_b"]) == abt[f"{r['k_true']}|{r['criterion']}"]["exact_b"]
        and int(r["a_exact_b_not"]) == abt[f"{r['k_true']}|{r['criterion']}"]["a_only"]
        for r in abs_ if r["criterion"] in ("Q", "Lap"))
    # ---- earlier artefacts untouched, run provenance ---------------------------------------------
    base_commit = "9d12dc4"
    diff = subprocess.check_output(["git", "diff", "--name-only", base_commit, "HEAD"], cwd=ROOT, text=True)
    changed = [l for l in diff.splitlines()
               if not (l.startswith("expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_regime_a_20261201/")
                       or l.startswith("tools/research_audit/run_k_exp2_mixedx_regime_a.py")
                       or l.startswith("tools/research_audit/tally_k_exp2_mixedx_regime_a.py")
                       or l.startswith("reports/k_selection_exp2_generalization/mixedx_regime_a")
                       or l in ("EXPERIMENT_REGISTRY.md",))]
    checks["only_new_files_changed_since_base"] = not changed
    notes["changed_outside_new_paths"] = changed
    if "EXPERIMENT_REGISTRY.md" in diff.splitlines():
        d = subprocess.check_output(["git", "diff", base_commit, "HEAD", "--", "EXPERIMENT_REGISTRY.md"],
                                    cwd=ROOT, text=True)
        checks["registry_append_only"] = not [l for l in d.splitlines()
                                              if l.startswith("-") and not l.startswith("---")]
    ev = [json.loads(l) for l in (A / "run" / "run_events.jsonl").read_text(encoding="utf-8").splitlines() if l]
    notes["run_events"] = ev
    checks["run_finished_without_stop"] = ev[-1]["event"] == "finished"
    ri = json.loads((A / "run" / "runinfo.json").read_text(encoding="utf-8"))
    checks["runinfo_protocol_sha256"] = ri["protocol_sha256"] == sha(A / "protocol" / "protocol.json")
    checks["code_sha256_unchanged_since_freeze"] = all(sha(ROOT / f) == h for f, h in proto["code_sha256"].items())
    OUT.mkdir(exist_ok=True)
    out = {"script": "tools/research_audit/tally_k_exp2_mixedx_regime_a.py", "imports_runner": False,
           "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
           "n_checks": len(checks), "n_pass": sum(bool(v) for v in checks.values()),
           "all_pass": all(bool(v) for v in checks.values()), "checks": checks,
           "tally_regime_a": tally, "paired_exact": abt, "clap_reevaluation": reev, "notes": notes}
    (OUT / "tally_checks.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_checks", "n_pass", "all_pass")}))
    print(json.dumps({k: v for k, v in checks.items() if not v}))
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
