"""MUX-HET runner: heterogeneous multi-attribute (B 5 + P 5 + G 5 columns) + mu_x pilot (trial).

modes  freeze OUT | execute OUT [--resume] | analyze OUT      (same conventions as run_mux_comparison)
Design: expfam/src/experimental/mu_x_hetero_design.py.  A failed fit is a result: recorded, never retried.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import orthogonal_procrustes  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mux_comparison as rm  # noqa: E402  (helpers only; its design binding is not used here)

ROOT = rm.ROOT
import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import mu_x_hetero_design as hd  # noqa: E402

N_WORKERS = 8
OWN_CODE = ["expfam/src/experimental/model_dual_expfam_intercept.py",
            "expfam/src/experimental/em_runner_intercept.py",
            "expfam/src/experimental/mu_x_hetero_design.py",
            "expfam/src/experimental/em_runner.py",
            "expfam/src/experimental/model_dual_expfam_consistent.py",
            "expfam/src/experimental/model_dual_expfam_percolumn.py",
            "expfam/src/experimental/model_dual_expfam_masked.py",
            "expfam/src/experimental/objective_consistent_numerics.py",
            "expfam/src/experimental/fair_x_design.py",
            "tools/research_audit/run_mux_comparison.py",
            "tools/research_audit/run_mux_het.py"]
FIELDS = ["fit_id", "kind", "dataset_id", "series", "k_true", "rep", "k", "arm", "role", "fit_family_x",
          "estimate_mu", "fix_x", "t", "num_iter", "data_seed", "init_seed", "mc_seed", "mask_seed", "status",
          "failure_reason", "rmse_c_mean", "rmse_u_mean", "rmse_c_last",
          "mu_rmse_bernoulli", "mu_rmse_poisson", "mu_rmse_gaussian",
          "F_rmse_bernoulli", "F_rmse_poisson", "F_rmse_gaussian", "sigma_g_mean", "mu_hat",
          "heldout_logscore", "constant_logscore", "n_test_pairs", "Q_strict", "w0_hat", "w_hat",
          "num_params", "num_params_with_mu", "retry_count", "replacement_count", "seed_rescue_count",
          "q_rel_change_last", "mstep_q_decreases", "x_hash", "y_hash", "runtime_s", "state_file",
          "state_sha256"]
ANALYSIS_PLAN = {
    "primary_contrasts": {"M3-M1": "per-column family vs all-Gaussian, both with mu (rmse_c_mean)",
                          "M2-M1": "intercept effect with heterogeneous attributes (rmse_c_mean)"},
    "secondary": {"M4-M1": "attribute information vs Y only", "heldout M1-M3": "held-out Y log score (init 0)",
                  "per-block": "mu and F errors per family block (M1; M3 Gaussian block on the identity scale)",
                  "information share": "DERIVED share of the true X Fisher information per block"},
    "cells": "K_TRUE 3, 7 and pooled", "unit": "dataset (inits averaged)",
    "interval": "95% percentile bootstrap over datasets (B=10000, seed 20261209)",
    "reading": "descriptive only (5 datasets per K)", "failures": "listed; a dataset enters a contrast "
    "only through (dataset, init) pairs where both fits are OK",
}


def cmd_freeze(out: Path) -> None:
    pdir = out / "protocol"
    pdir.mkdir(parents=True, exist_ok=False)
    main, held = hd.build_main_manifest(), hd.build_heldout_manifest()
    pre = []
    for kt in hd.K_TRUES:
        w0 = hd.calibration(kt)
        for r in hd.REPS:
            d = hd.generate(kt, r, w0)
            bad = hd.check_data(d["X"], d["Y"])
            if bad:
                raise rm.Stop(f"KT{kt} r{r}: {bad}")
            X = d["X"]
            pre.append({"dataset_id": f"MH-KT{kt}-r{r}", "data_seed": d["seed"], "w0": w0,
                        "x_hash": kd.array_hash(X), "y_hash": kd.array_hash(d["Y"]), "z_hash": kd.array_hash(d["Z"]),
                        "y_density": float(np.triu(d["Y"], 1).sum() / (hd.N * (hd.N - 1) / 2)),
                        "x_col_mean": [float(v) for v in X.mean(0)], "x_max_poisson": float(X[:, 5:10].max()),
                        "info_share_true": hd.x_information_share(d["F"], d["eta_x"])})
    rm.write_csv_new(pdir / "manifest_main.csv", main, list(main[0]))
    rm.write_csv_new(pdir / "manifest_heldout.csv", held, list(held[0]))
    with open(pdir / "preflight.json", "x") as f:
        json.dump({"datasets": pre}, f, indent=2)
    proto = {"experiment": "MUX-HET (heterogeneous attributes + mu_x pilot)", "design_version": hd.DESIGN_VERSION,
             "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
             "code_sha256": {p: rm.sha256_file(ROOT / p) for p in OWN_CODE},
             "design": {"n": hd.N, "d": hd.D, "families": hd.FAMILIES, "mu_grid": hd.MU_GRID, "sigma_g": hd.SIGMA_G,
                        "regime": hd.REGIME, "w_true": hd.W_TRUE, "L": hd.L_MC, "budget": hd.BUDGET,
                        "k_trues": hd.K_TRUES, "reps": hd.REPS, "inits": hd.INITS, "models": hd.MODELS,
                        "heldout_models": hd.HELDOUT_MODELS, "seed_base": hd.SEED_BASE,
                        "test_fraction": fd.TEST_FRACTION, "y_density_target": 0.20},
             "expected_fits": {"main": hd.EXPECTED_MAIN_FITS, "heldout": hd.EXPECTED_HELDOUT_FITS},
             "manifest_main_sha256": rm.manifest_sha(main), "manifest_heldout_sha256": rm.manifest_sha(held),
             "analysis_plan": ANALYSIS_PLAN, "workers": N_WORKERS}
    with open(pdir / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol sha256", rm.sha256_file(pdir / "protocol.json"))


def load_protocol(out: Path) -> dict:
    proto = json.loads((out / "protocol" / "protocol.json").read_text())
    for p, h in proto["code_sha256"].items():
        if rm.sha256_file(ROOT / p) != h:
            raise rm.Stop(f"code changed since freeze: {p}")
    if rm.manifest_sha(hd.build_main_manifest()) != proto["manifest_main_sha256"] or \
            rm.manifest_sha(hd.build_heldout_manifest()) != proto["manifest_heldout_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    return proto


def default_fit(X, Y, job, train_mask=None):
    import em_runner_intercept as eri
    m = hd.MODELS[job["arm"]]
    return eri.run_em_intercept(
        X, Y, "gaussian", "bernoulli", int(job["k"]), estimate_mu=bool(m["estimate_mu"]),
        family_x_list=m["family_x_list"], fix_x=bool(m["fix_x"]), L=hd.L_MC, num_iter=int(job["num_iter"]),
        numerics_mode="consistent", failure_policy="fail_fast", init_seed=int(job["init_seed"]),
        mc_seed=int(job["mc_seed"]), compute_strict_Q=True, mstep_q_diagnostic=True, train_mask=train_mask)


def block_errors(r: dict, d: dict, arm: str) -> dict:
    out = {}
    mu = np.asarray(r["mu"])
    zm = r["Z_samples"].mean(axis=2)
    R, _ = orthogonal_procrustes(zm, d["Z"])                 # Z_true ~ Z_hat R  =>  F_true ~ F_hat R
    Fr = np.asarray(r["F"]) @ R
    for fam, sl in hd.BLOCKS.items():
        if arm != "M4":
            out[f"F_rmse_{fam}"] = repr(float(np.sqrt(np.mean((Fr[sl] - d["F"][sl]) ** 2))))
        if hd.MODELS[arm]["estimate_mu"] and (arm == "M1" or fam == "gaussian"):
            out[f"mu_rmse_{fam}"] = repr(float(np.sqrt(np.mean((mu[sl] - d["mu"][sl]) ** 2))))
    sg = np.diag(np.asarray(r["sigma"]))[hd.BLOCKS["gaussian"]]
    out["sigma_g_mean"] = repr(float(sg.mean()))
    return out


_CAL: dict = {}


def fit_one(job: dict, state_dir: str | None, expected: dict | None, fit_fn=None) -> dict:
    fit_fn = fit_fn or default_fit
    t0 = time.perf_counter()
    row = {k: job.get(k, "") for k in FIELDS}
    kt = int(job["k_true"])
    if kt not in _CAL:
        _CAL[kt] = hd.calibration(kt)
    d = hd.generate(kt, int(job["rep"]), _CAL[kt])
    row.update(x_hash=kd.array_hash(d["X"]), y_hash=kd.array_hash(d["Y"]))
    if expected and (row["x_hash"], row["y_hash"]) != (expected["x_hash"], expected["y_hash"]):
        row.update(status="STOP_DATA_HASH", failure_reason="data differ from the frozen preflight")
        return row
    test = fd.test_mask(int(job["data_seed"])) if job["kind"] == "heldout" else None
    if test is not None:
        row["n_test_pairs"] = int(np.triu(test, 1).sum())
    try:
        r = fit_fn(d["X"], d["Y"], job, None if test is None else fd.train_mask_from_test(test))
        bad = [f"{k}={r.get(k)}" for k in ("retry_count", "replacement_count", "seed_rescue_count", "nan_count")
               if int(r.get(k, 0) or 0)]
        if r.get("q_bic_failed") or not np.isfinite(float(r["Q_strict"])):
            bad.append("Q_strict not computed")
        for key in ("Z_samples", "F", "w0", "w", "mu", "sigma"):
            if not np.all(np.isfinite(np.asarray(r[key], float))):
                bad.append(f"non-finite {key}")
        zm = r["Z_samples"].mean(axis=2)
        hist = r.get("mstep_q_history") or []
        qa = [h["q_after"] for h in hist]
        row.update(status="OK" if not bad else "FAILED", failure_reason="; ".join(bad),
                   rmse_c_mean=repr(fd.procrustes_rmse(zm, d["Z"], True)),
                   rmse_u_mean=repr(fd.procrustes_rmse(zm, d["Z"], False)),
                   rmse_c_last=repr(fd.procrustes_rmse(r["Z_est"], d["Z"], True)),
                   mu_hat=json.dumps([float(v) for v in r["mu"]]),
                   Q_strict=repr(float(r["Q_strict"])), w0_hat=repr(float(r["w0"])), w_hat=repr(float(r["w"])),
                   num_params=r.get("num_params", ""), num_params_with_mu=r.get("num_params_with_mu", ""),
                   retry_count=r.get("retry_count", ""), replacement_count=r.get("replacement_count", ""),
                   seed_rescue_count=r.get("seed_rescue_count", ""),
                   q_rel_change_last=repr(abs(qa[-1] - qa[-2]) / abs(qa[-2])) if len(qa) > 1 and qa[-2] else "",
                   mstep_q_decreases=sum(bool(h["decreased"]) for h in hist))
        row.update(block_errors(r, d, job["arm"]))
        if test is not None:
            row.update(heldout_logscore=repr(fd.heldout_bernoulli_logscore(d["Y"], test, r["Z_samples"],
                                                                          float(r["w0"]), float(r["w"]))),
                       constant_logscore=repr(fd.constant_logscore(d["Y"], test)))
        if state_dir and not bad:
            sp = Path(state_dir) / f"{job['fit_id']}.npz"
            with open(sp, "xb") as f:
                np.savez_compressed(f, Z_samples=r["Z_samples"], Z_est=r["Z_est"], F=r["F"], sigma=r["sigma"],
                                    mu=r["mu"], w0=r["w0"], w=r["w"],
                                    q_after=np.array(qa, float),
                                    q_before=np.array([h["q_before"] for h in hist], float))
            row.update(state_file=sp.name, state_sha256=rm.sha256_file(sp))
    except Exception as exc:
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {exc}"[:500])
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


def run_jobs(jobs, out_csv: Path, state_dir: Path, expected: dict, resume: bool) -> None:
    done = set()
    if out_csv.exists():
        if not resume:
            raise rm.Stop(f"{out_csv} exists; use --resume")
        with open(out_csv, newline="") as f:
            done = {r["fit_id"] for r in csv.DictReader(f)}
    todo = sorted([j for j in jobs if j["fit_id"] not in done], key=lambda j: -int(j["k"]))
    print(f"{len(done)} recorded, {len(todo)} to run", flush=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    new = not out_csv.exists()
    with open(out_csv, "a", newline="") as f, ProcessPoolExecutor(N_WORKERS) as ex:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
        if new:
            w.writeheader()
        futs = {ex.submit(fit_one, j, str(state_dir), expected[j["dataset_id"]]): j for j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            row = fu.result()
            w.writerow(row)
            f.flush()
            print(f"[{i}/{len(todo)}] {row['fit_id']} {row['status']} {row['runtime_s']}s", flush=True)
            if row["status"] == "STOP_DATA_HASH":
                raise rm.Stop(row["fit_id"])


def cmd_execute(out: Path, resume: bool) -> None:
    proto = load_protocol(out)
    sha = rm.sha256_file(out / "protocol" / "protocol.json")
    appr = out / "protocol" / "APPROVED_BY_RESEARCHER.txt"
    if not appr.exists() or sha not in appr.read_text(encoding="utf-8"):
        raise rm.Stop("Human Gate: protocol not approved")
    rdir = out / "run"
    rdir.mkdir(exist_ok=True)
    if not (rdir / "runinfo.json").exists():
        with open(rdir / "runinfo.json", "x") as f:
            json.dump({"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"),
                       "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                       "code_sha256": proto["code_sha256"], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "python": sys.version, "numpy": np.__version__, "workers": N_WORKERS}, f, indent=2)
    expected = {d["dataset_id"]: d for d in json.loads((out / "protocol" / "preflight.json").read_text())["datasets"]}
    run_jobs(hd.build_heldout_manifest(), rdir / "heldout.csv", rdir / "states_heldout", expected, resume)
    run_jobs(hd.build_main_manifest(), rdir / "per_fit.csv", rdir / "states", expected, resume)
    with open(rdir / "finished.json", "x") as f:
        json.dump({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f)


def reading(metric: str, lo: float, hi: float) -> str:
    """Contrast 'first-second'.  For RMSE (lower is better) a CI above 0 means the SECOND arm is better."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    lower_better = metric.startswith("rmse")
    if lo > 0:
        return "second better" if lower_better else "first better"
    if hi < 0:
        return "first better" if lower_better else "second better"
    return "no clear difference"


def cmd_analyze(out: Path) -> None:
    load_protocol(out)
    rdir, adir = out / "run", out / "analysis"
    adir.mkdir(exist_ok=False)
    rows = list(csv.DictReader(open(rdir / "per_fit.csv", newline="")))
    held = list(csv.DictReader(open(rdir / "heldout.csv", newline="")))
    rm.BOOT_SEED = 20_261_209
    cells = [("HX", 3), ("HX", 7), ("HX", None)]
    per_all, sum_all = [], []
    for comp, ref in (("M3", "M1"), ("M2", "M1"), ("M4", "M1"), ("M3", "M2")):
        for metric in ("rmse_c_mean", "rmse_u_mean", "rmse_c_last"):
            p, s = rm.paired(rows, comp, ref, metric, cells)
            per_all += p
            sum_all += s
    hp, hs = rm.paired([dict(r, t="0") for r in held], "M1", "M3", "heldout_logscore", cells)
    for s in sum_all + hs:
        s["reading"] = reading(s["metric"], s["ci_lo"], s["ci_hi"])
    pf = ["dataset_id", "contrast", "metric", "cell_k", "status", "n_inits", "first", "second", "D"]
    sf = ["series", "k_true", "contrast", "metric", "n", "incomplete", "mean_D", "median_D", "count_D_pos",
          "mean_first", "mean_second", "ratio", "ci_lo", "ci_hi", "reading"]
    rm.write_csv_new(adir / "paired_per_dataset.csv", per_all + hp, pf)
    rm.write_csv_new(adir / "paired_summary.csv", sum_all + hs, sf)
    blk = []
    for arm in hd.MODELS:
        for kt in (3, 7, None):
            sel = [r for r in rows if r["arm"] == arm and r["status"] == "OK" and (kt is None or int(r["k_true"]) == kt)]
            row = {"arm": arm, "k_true": kt or "pooled", "n_fits": len(sel)}
            for col in ("mu_rmse_bernoulli", "mu_rmse_poisson", "mu_rmse_gaussian", "F_rmse_bernoulli",
                        "F_rmse_poisson", "F_rmse_gaussian", "sigma_g_mean", "w_hat", "w0_hat", "rmse_c_mean"):
                v = [float(r[col]) for r in sel if r[col]]
                row[col] = float(np.mean(v)) if v else ""
            blk.append(row)
    rm.write_csv_new(adir / "block_summary.csv", blk, list(blk[0]))
    fails = [dict(fit_id=r["fit_id"], status=r["status"], failure_reason=r["failure_reason"]) for r in rows + held
             if r["status"] != "OK"]
    rm.write_csv_new(adir / "failures.csv", fails, ["fit_id", "status", "failure_reason"])
    q = [float(r["q_rel_change_last"]) for r in rows if r["status"] == "OK" and r["q_rel_change_last"]]
    status = {"main_rows": len(rows), "heldout_rows": len(held), "failed": len(fails),
              "failed_by_arm": {a: sum(1 for r in rows + held if r["arm"] == a and r["status"] != "OK")
                                for a in hd.MODELS},
              "mstep_q_decreases_total": sum(int(r["mstep_q_decreases"] or 0) for r in rows if r["status"] == "OK"),
              "q_rel_change_last_median": float(np.median(q)) if q else None,
              "q_rel_change_last_max": float(np.max(q)) if q else None, "git_head": rm._git("rev-parse", "HEAD")}
    with open(adir / "status.json", "x") as f:
        json.dump(status, f, indent=2, sort_keys=True)
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    if mode == "freeze":
        cmd_freeze(out)
    elif mode == "execute":
        cmd_execute(out, "--resume" in sys.argv)
    elif mode == "analyze":
        cmd_analyze(out)
    else:
        raise SystemExit(__doc__)
