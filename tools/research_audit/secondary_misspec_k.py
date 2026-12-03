"""P0-2 MISSPEC-K secondary step: C_Lap (Laplace evaluator v2) and Procrustes RMSE(Z).

Written and frozen (``freeze``) BEFORE any W1-W4 fit exists.  The runner's ANALYSIS_PLAN
names both as secondary and leaves C_Lap to "a separate pre-registered step"; this file is
that step.  Nothing here changes the primary analysis (analyze_misspec_k.py, C_Q).

C_Lap (secondary; an approximation, not treated as the correct criterion)
  * evaluator: laplace_k_criterion_v2 (trust-region Newton + certificate, DEFAULTS), starts
    {Z_last, Z_mean} of the saved MCEM state, primary = OK point with the largest Phi;
    d_K = K d - K(K-1)/2, N = n = 150.  Identical to laplace_v2_main_20261202 (protocol r3).
  * arms: W1, W2, W4 (fitted Y Bernoulli / Poisson).  W3 (fitted Gaussian Y) is outside the
    verified evaluator and is not evaluated.
  * W2 is evaluated on the column-centred X that the fit used.
  * correct arm: REUSE -> the existing v2 results of the same K-exp2 fits
    (laplace_v2_main_20261202/run/per_state.csv, source main10, series A and O, regime a);
    RERUN -> the rerun states are evaluated by this script in the same way.
  * every evaluation once; no retry, no other start, no tolerance change.  A fit that is not
    OK has no state -> FIT_NOT_OK.
  * selection: per dataset, C_Lap_bar(K) = mean over the 2 inits; argmin over K = 1..10;
    ties within 1e-9 -> smallest K; INCOMPLETE if any of the 20 evaluations is not OK.
  * Delta K_Lap = K_hat_Lap(arm) - K_hat_Lap(correct, same dataset); undefined if either
    side is INCOMPLETE.

RMSE(Z) (secondary; only at K = K_TRUE)
  * Z_hat = Z_mean of the saved state (Z_last also recorded); orthogonal Procrustes rotation
    onto the true Z (no scaling, no centring); RMSE = sqrt(mean((Z_hat R - Z)^2)).
  * dataset value = mean over the 2 inits; paired difference arm - correct.
  * correct arm: K-exp2 NPZ (git-untracked) used only if every file's SHA-256 equals
    main/states_sha256_manifest.csv; otherwise the correct side is NOT_AVAILABLE.
  * a W2 fit is compared with the same true Z (centring X does not change Z).

C_Q is the Q-based complete-data / ICL-type criterion, NOT Schwarz BIC.  Lineage E scalar
prototype; not manuscript evidence.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src", "tools/research_audit"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import misspec_k_design as md  # noqa: E402

SECONDARY_VERSION = "misspec-k-secondary-v1"
CLAP_ARMS = ("W1", "W2", "W4")
TIE_TOL = 1e-9
N_WORKERS = 8
V2_PER_STATE = "expfam/results/k_selection/laplace_v2_main_20261202/run/per_state.csv"
KEXP2_STATES_MANIFEST = "expfam/results/k_selection/k_exp2_generalization_20261125/main/states_sha256_manifest.csv"
OWN_FILES = ("tools/research_audit/secondary_misspec_k.py",)
EVAL_FIELDS = ["fit_id", "arm", "dataset_id", "series", "k_true", "rep", "k", "t", "preprocess",
               "fit_family_x", "fit_family_y", "state_sha256_ok", "data_hash_ok", "v2_status",
               "v2_C_Lap", "v2_primary", "n_modes", "flag_multimodal", "flag_rank_disagree",
               "Z_last_status", "Z_mean_status", "seconds", "error"]
RMSE_FIELDS = ["arm", "dataset_id", "series", "k_true", "rep", "t", "source", "state_sha256_ok",
               "rmse_z_mean", "rmse_z_last", "status"]


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_head_blob(path: str) -> str:
    import subprocess
    b = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{path}"], capture_output=True).stdout
    return hashlib.sha256(b).hexdigest()


def write_new_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_new_json(path: Path, obj) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n")


def read_csv(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- pure helpers

def procrustes_rmse(Z_hat: np.ndarray, Z_true: np.ndarray) -> float:
    """Orthogonal Procrustes (no scaling, no centring); same K on both sides."""
    Z_hat = np.asarray(Z_hat, float)
    Z_true = np.asarray(Z_true, float)
    if Z_hat.shape != Z_true.shape:
        raise ValueError(f"shape {Z_hat.shape} != {Z_true.shape}")
    U, _, Vt = np.linalg.svd(Z_hat.T @ Z_true)
    return float(np.sqrt(np.mean((Z_hat @ (U @ Vt) - Z_true) ** 2)))


def select_clap(vals: dict, k_true: int) -> dict:
    """vals[(k, t)] = C_Lap (float) or None when that evaluation is not OK / missing."""
    bad = sorted(kt for kt in ((k, t) for k in md.K_CANDIDATES for t in md.INITS)
                 if vals.get(kt) is None or not math.isfinite(vals[kt]))
    if bad:
        return {"K_hat": "INCOMPLETE", "not_ok": ";".join(f"K{k}t{t}" for k, t in bad)}
    bar = {k: sum(vals[(k, t)] for t in md.INITS) / len(md.INITS) for k in md.K_CANDIDATES}
    best = min(bar.values())
    k_hat = min(k for k, v in bar.items() if v - best <= TIE_TOL)
    out = {"K_hat": k_hat, "not_ok": ""}
    out["vs_K_TRUE_descriptive"] = "exact" if k_hat == k_true else ("under" if k_hat < k_true else "over")
    return out


def clopper_pearson(x: int, n: int, alpha: float = 0.05):
    from scipy.stats import beta
    lo = 0.0 if x == 0 else float(beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - alpha / 2, x + 1, n - x))
    return lo, hi


# ----------------------------------------------------------------------------- protocol

def build_protocol(approved: str) -> dict:
    return {
        "experiment_id": "misspec_k_p0_2_secondary", "status": "FROZEN_WHEN_COMMITTED",
        "version": SECONDARY_VERSION, "approved_outcome_dependency": approved,
        "clap": {"evaluator": "laplace_k_criterion_v2 DEFAULTS, starts {Z_last, Z_mean}, primary = OK point with largest Phi",
                 "d_K": "K d - K(K-1)/2", "N": md.N, "arms": list(CLAP_ARMS),
                 "excluded": "W3 (fitted Gaussian Y): outside the verified evaluator",
                 "correct_arm": "REUSE: laplace_v2_main_20261202 per_state.csv (main10, A/O, regime a); RERUN: rerun states evaluated here",
                 "selection": "mean over 2 inits, argmin K=1..10, ties 1e-9 -> smallest, INCOMPLETE if any of 20 not OK",
                 "failure": "recorded once; no retry / other start / tolerance change; fit not OK -> FIT_NOT_OK"},
        "rmse": {"z": "Z_mean primary, Z_last recorded", "rotation": "orthogonal Procrustes, no scaling, no centring",
                 "k": "K = K_TRUE only", "dataset_value": "mean over 2 inits", "contrast": "arm - correct, paired",
                 "correct_npz": "K-exp2 main/states, used only if every SHA-256 equals states_sha256_manifest.csv"},
        "inputs_sha256": {V2_PER_STATE: sha256_file(ROOT / V2_PER_STATE),
                          KEXP2_STATES_MANIFEST: sha256_file(ROOT / KEXP2_STATES_MANIFEST)},
        "own_code_sha256_head_blob": {f: sha256_head_blob(f) for f in OWN_FILES},
        "interpretation_limits": ["C_Lap is an approximation; Laplace accuracy unverified",
                                  "a misspecified fit has no correct K",
                                  "C_Q is not Schwarz BIC", "lineage E scalar prototype"],
    }


# ----------------------------------------------------------------------------- data / model

_TABLE = None


def _table():
    global _TABLE
    if _TABLE is None:
        import run_misspec_k as rm
        import misspec_k_reuse as ru
        kp = json.loads((ROOT / ru.RULE["kexp2_protocol"]).read_text(encoding="utf-8"))
        _TABLE = rm.frozen_calibration(kp)
    return _TABLE


def dataset_arrays(series, k_true, rep, preprocess):
    import k_exp2_design as kd
    ds = kd.generate(kd.dataset_spec(series, md.REGIME, k_true, rep, _table()))
    Xu, _ = md.preprocess(ds.X, preprocess)
    return ds, Xu


def restore(k, fx, fy, npz):
    from em_runner import build_model
    model = build_model(md.N, md.D, k, md.L_MC, fx, fy, numerics_mode="consistent")
    model.initialize_params(true_params=None, seed=0)
    model.params.update({"F": np.array(npz["F"], float), "sigma": np.array(npz["sigma"], float),
                         "w0": float(npz["w0"]), "w": float(npz["w"]), "var_z": float(npz["var_z"]),
                         "Z": np.array(npz["Z_last"], float)})
    return model


def _eval_clap(job: dict) -> dict:
    import k_exp2_design as kd
    import laplace_k_criterion as lk
    import laplace_k_criterion_v2 as v2
    out = {f: job.get(f, "") for f in EVAL_FIELDS}
    t0 = time.perf_counter()
    try:
        p = Path(job["state_path"])
        out["state_sha256_ok"] = sha256_file(p) == job["state_sha256"]
        ds, Xu = dataset_arrays(job["series"], int(job["k_true"]), int(job["rep"]), job["preprocess"])
        out["data_hash_ok"] = (kd.array_hash(ds.X) == job["x_hash"] and kd.array_hash(ds.Y) == job["y_hash"]
                               and kd.array_hash(Xu) == job["x_used_hash"])
        if not (out["state_sha256_ok"] and out["data_hash_ok"]):
            out.update(v2_status="INPUT_MISMATCH")
            return out
        with np.load(p, allow_pickle=False) as z:
            npz = {k: np.array(z[k]) for k in z.files}
        k = int(job["k"])
        model = restore(k, job["fit_family_x"], job["fit_family_y"], npz)
        d_K = lk.loading_parameter_count(k, md.D)
        r = v2.evaluate(model, Xu, ds.Y, {"Z_last": np.array(npz["Z_last"], float),
                                          "Z_mean": np.array(npz["Z_mean"], float)}, d_K=d_K, N=md.N)
        ps = r["per_start"]
        out.update(v2_status=r["status"], v2_C_Lap=repr(float(r["C_Lap"])), v2_primary=r.get("primary_start") or "",
                   n_modes=r.get("n_modes", ""), flag_multimodal=r.get("flag_multimodal", ""),
                   flag_rank_disagree=r.get("flag_rank_disagree", ""),
                   Z_last_status=ps["Z_last"]["status"], Z_mean_status=ps["Z_mean"]["status"])
    except Exception as exc:                      # recorded once, never retried
        out.update(v2_status="ERROR", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    out["seconds"] = round(time.perf_counter() - t0, 3)
    return out


def clap_jobs(wrong_run: Path, arms=CLAP_ARMS) -> tuple[list[dict], list[dict]]:
    rows = md.check_fit_records((wrong_run / "per_fit.csv").read_text(encoding="utf-8"),
                                {m["fit_id"]: m for m in md.build_wrong_manifest()})
    jobs, not_ok = [], []
    for r in rows:
        if r["arm"] not in arms:
            continue
        if r["status"] != md.STATUS_OK:
            not_ok.append({**{f: r.get(f, "") for f in EVAL_FIELDS}, "v2_status": "FIT_NOT_OK",
                           "error": r["failure_reason"][:300]})
            continue
        jobs.append(dict(r, state_path=str(wrong_run / "states" / r["state_file"])))
    return jobs, not_ok


def cmd_clap(wrong_run: Path, out: Path, workers: int = N_WORKERS) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    jobs, not_ok = clap_jobs(wrong_run)
    expected = len(CLAP_ARMS) * len(md.K_TRUES) * len(md.REPS) * len(md.K_CANDIDATES) * len(md.INITS)
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=50) as pool:
        res = list(pool.imap_unordered(_eval_clap, jobs, chunksize=1))
    rows = sorted(res + not_ok, key=lambda r: r["fit_id"])
    write_new_csv(out / "evaluations.csv", rows, EVAL_FIELDS)
    summary = {"expected": expected, "recorded": len(rows), "evaluated": len(res), "fit_not_ok": len(not_ok),
               "status_counts": {s: sum(r["v2_status"] == s for r in rows) for s in sorted({r["v2_status"] for r in rows})},
               "wall_s": round(time.time() - t0, 1), "workers": workers}
    write_new_json(out / "clap_summary.json", summary)
    return summary


def cmd_rmse(wrong_run: Path, kexp2_states: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    manifest = {r["state_file"]: r["sha256"] for r in read_csv(ROOT / KEXP2_STATES_MANIFEST)}
    rows = md.check_fit_records((wrong_run / "per_fit.csv").read_text(encoding="utf-8"),
                                {m["fit_id"]: m for m in md.build_wrong_manifest()})
    recs, z_cache = [], {}

    def ztrue(series, kt, rep):
        key = (series, kt, rep)
        if key not in z_cache:
            ds, _ = dataset_arrays(series, kt, rep, "none")
            z_cache[key] = np.asarray(ds.Z, float)
        return z_cache[key]

    def one(arm, series, kt, rep, t, path, sha_expected, source):
        rec = dict(arm=arm, dataset_id=md.dataset_id(series, kt, rep), series=series, k_true=kt, rep=rep,
                   t=t, source=source)
        if path is None or not Path(path).is_file():
            return dict(rec, state_sha256_ok=False, status="NOT_AVAILABLE")
        ok = sha256_file(path) == sha_expected
        if not ok:
            return dict(rec, state_sha256_ok=False, status="SHA_MISMATCH")
        with np.load(path, allow_pickle=False) as z:
            zm, zl = np.array(z["Z_mean"], float), np.array(z["Z_last"], float)
        Zt = ztrue(series, kt, rep)
        return dict(rec, state_sha256_ok=True, status="OK", rmse_z_mean=repr(procrustes_rmse(zm, Zt)),
                    rmse_z_last=repr(procrustes_rmse(zl, Zt)))

    for r in rows:
        if int(r["k"]) != int(r["k_true"]):
            continue
        if r["status"] != md.STATUS_OK:
            recs.append(dict(arm=r["arm"], dataset_id=r["dataset_id"], series=r["series"], k_true=r["k_true"],
                             rep=r["rep"], t=r["t"], source="wrong_run", status="FIT_NOT_OK"))
            continue
        recs.append(one(r["arm"], r["series"], int(r["k_true"]), int(r["rep"]), int(r["t"]),
                        wrong_run / "states" / r["state_file"], r["state_sha256"], "wrong_run"))
    for s in md.CORRECT_SERIES:
        for kt in md.K_TRUES:
            for rep in md.REPS:
                for t in md.INITS:
                    name = f"{md.kexp2_fit_id(s, kt, rep, kt, t)}.npz"
                    recs.append(one(md.CORRECT_ARM, s, kt, rep, t, kexp2_states / name, manifest.get(name),
                                    "kexp2_main_states"))
    write_new_csv(out / "rmse_z_per_fit.csv", recs, RMSE_FIELDS)
    summ = {"status_counts": {s: sum(r["status"] == s for r in recs) for s in sorted({r["status"] for r in recs})},
            "n": len(recs)}
    write_new_json(out / "rmse_summary.json", summ)
    return summ


# ----------------------------------------------------------------------------- analysis

def correct_clap_from_v2_main(per_state_rows: list[dict]) -> dict:
    """{kexp2_fit_id: C_Lap or None} for the main10 regime-a A/O fits."""
    out = {}
    for r in per_state_rows:
        if r["source"] == "main10" and r["regime"] == md.REGIME and r["series"] in ("A", "O"):
            out[r["fit_id"]] = float(r["v2_C_Lap"]) if r["v2_status"] == "OK" else None
    return out


def analyse(per_fit_wrong: list[dict], wrong_evals: list[dict], correct_clap: dict,
            primary_sel: list[dict], rmse_rows: list[dict] | None) -> dict:
    wrong_val = {r["fit_id"]: (float(r["v2_C_Lap"]) if r["v2_status"] == "OK" else None) for r in wrong_evals}
    man = md.build_wrong_manifest()
    per_ds, by_cell = [], {}
    for arm in CLAP_ARMS:
        for kt in md.K_TRUES:
            for rep in md.REPS:
                ms = [m for m in man if m["arm"] == arm and m["k_true"] == kt and m["rep"] == rep]
                vw = {(m["k"], m["t"]): wrong_val.get(m["fit_id"]) for m in ms}
                vc = {(m["k"], m["t"]): correct_clap.get(m["kexp2_fit_id"]) for m in ms}
                sw, sc = select_clap(vw, kt), select_clap(vc, kt)
                dk = (sw["K_hat"] - sc["K_hat"]) if isinstance(sw["K_hat"], int) and isinstance(sc["K_hat"], int) else ""
                rec = dict(arm=arm, series=ms[0]["series"], k_true=kt, rep=rep, dataset_id=ms[0]["dataset_id"],
                           K_hat_Lap_arm=sw["K_hat"], K_hat_Lap_correct=sc["K_hat"], delta_K_Lap=dk,
                           arm_not_ok=sw["not_ok"], correct_not_ok=sc["not_ok"])
                p = next((x for x in primary_sel if x["arm"] == arm and int(x["k_true"]) == kt
                          and int(x["rep"]) == rep), None)
                if p is not None:
                    rec["K_hat_Q_arm"] = p.get("wrong_selected_k", "")
                    rec["K_hat_Q_correct"] = p.get("correct_selected_k", "")
                per_ds.append(rec)
                by_cell.setdefault((arm, kt), []).append(rec)
    summary = []
    for (arm, kt), rs in by_cell.items():
        n = len(rs)
        comp = [r for r in rs if r["delta_K_Lap"] != ""]
        c = {"same": sum(r["delta_K_Lap"] == 0 for r in comp), "smaller": sum(r["delta_K_Lap"] < 0 for r in comp),
             "larger": sum(r["delta_K_Lap"] > 0 for r in comp)}
        row = dict(arm=arm, k_true=kt, n=n, incomplete=n - len(comp), **c,
                   arm_exact_K_TRUE_descriptive=sum(r["K_hat_Lap_arm"] == kt for r in rs),
                   correct_exact_K_TRUE=sum(r["K_hat_Lap_correct"] == kt for r in rs))
        for key in ("same", "smaller", "larger"):
            lo, hi = clopper_pearson(c[key], n)
            row[f"{key}_cp95"] = f"[{lo:.3f}, {hi:.3f}]"
        summary.append(row)
    out = {"per_dataset": per_ds, "summary": summary}
    if rmse_rows is not None:
        out["rmse"] = analyse_rmse(rmse_rows)
    return out


def analyse_rmse(rows: list[dict]) -> list[dict]:
    val = {}
    for r in rows:
        if r["status"] == "OK":
            val.setdefault((r["arm"], r["dataset_id"]), {})[int(r["t"])] = float(r["rmse_z_mean"])
    res = []
    for arm, a in md.ARMS.items():
        for kt in md.K_TRUES:
            diffs, w_vals, c_vals, missing = [], [], [], 0
            for rep in md.REPS:
                ds = md.dataset_id(a["data_series"], kt, rep)
                w, c = val.get((arm, ds), {}), val.get((md.CORRECT_ARM, ds), {})
                if len(w) != len(md.INITS) or len(c) != len(md.INITS):
                    missing += 1
                    continue
                wm, cm = statistics.fmean(w.values()), statistics.fmean(c.values())
                w_vals.append(wm)
                c_vals.append(cm)
                diffs.append(wm - cm)
            row = dict(arm=arm, k_true=kt, n_pairs=len(diffs), missing=missing)
            if diffs:
                row.update(rmse_arm_mean=statistics.fmean(w_vals), rmse_correct_mean=statistics.fmean(c_vals),
                           diff_mean=statistics.fmean(diffs), ratio_of_means=statistics.fmean(w_vals) / statistics.fmean(c_vals),
                           n_arm_worse=sum(d > 0 for d in diffs))
                if len(diffs) > 1:
                    from scipy.stats import t as tdist
                    sd = statistics.stdev(diffs)
                    h = tdist.ppf(0.975, len(diffs) - 1) * sd / math.sqrt(len(diffs))
                    row.update(diff_ci95=f"[{row['diff_mean'] - h:.4f}, {row['diff_mean'] + h:.4f}]")
            res.append(row)
    return res


def cmd_analyze(wrong_run: Path, clap_dir: Path, rmse_dir: Path | None, primary_dir: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    per_fit = read_csv(wrong_run / "per_fit.csv")
    evals = read_csv(clap_dir / "evaluations.csv")
    correct = correct_clap_from_v2_main(read_csv(ROOT / V2_PER_STATE))
    prim = read_csv(primary_dir / "selection_per_dataset.csv")
    rm_rows = read_csv(rmse_dir / "rmse_z_per_fit.csv") if rmse_dir else None
    res = analyse(per_fit, evals, correct, prim, rm_rows)
    pd_fields = sorted({k for r in res["per_dataset"] for k in r}, key=lambda k: list(res["per_dataset"][0]).index(k)
                       if k in res["per_dataset"][0] else 99)
    write_new_csv(out / "clap_selection_per_dataset.csv", res["per_dataset"], pd_fields)
    write_new_csv(out / "clap_summary_by_arm.csv", res["summary"], list(res["summary"][0]))
    if "rmse" in res:
        flds = []
        for r in res["rmse"]:
            flds += [k for k in r if k not in flds]
        write_new_csv(out / "rmse_z_paired.csv", res["rmse"], flds)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--approved", default="REUSE")
    c = sub.add_parser("clap")
    c.add_argument("--wrong-run", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("rmse")
    r.add_argument("--wrong-run", type=Path, required=True)
    r.add_argument("--kexp2-states", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--wrong-run", type=Path, required=True)
    a.add_argument("--clap", type=Path, required=True)
    a.add_argument("--rmse", type=Path)
    a.add_argument("--primary", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    x = ap.parse_args()
    if x.cmd == "freeze":
        x.out.mkdir(parents=True, exist_ok=False)
        write_new_json(x.out / "secondary_protocol.json", build_protocol(x.approved))
    elif x.cmd == "clap":
        print(json.dumps(cmd_clap(x.wrong_run, x.out), indent=2))
    elif x.cmd == "rmse":
        print(json.dumps(cmd_rmse(x.wrong_run, x.kexp2_states, x.out), indent=2))
    else:
        res = cmd_analyze(x.wrong_run, x.clap, x.rmse, x.primary, x.out)
        print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
