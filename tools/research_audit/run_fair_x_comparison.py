"""FAIR-X runner: correct X family vs Gaussian-X comparators (design: fair_x_design.py).

Modes
  freeze  OUT              protocol.json + manifests + data preflight (no fit).  Commit before running.
  pilot   OUT              4 gate fits (needs the researcher's approval file); see PILOT_JOBS
  execute OUT [--resume]   the frozen main (640) and held-out (80) manifests (needs approval + passed pilot)
  analyze OUT              pre-specified tables from per_fit.csv / heldout.csv (no fit)

Failure policy: fail_fast (no retry, no seed change, no replacement fit).  A failed fit is
recorded once and never re-run; --resume only runs fit_ids with no recorded row.
Outputs are written once: an existing file is never overwritten.

Lineage E prototype (DualExpFamLSMConsistent).  Not manuscript evidence without a Human Gate.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime as _dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "expfam" / "src" / "experimental"
sys.path.insert(0, str(EXP))
import fair_x_design as fd  # noqa: E402

N_WORKERS = 8
OWN_CODE = ["expfam/src/experimental/fair_x_design.py", "tools/research_audit/run_fair_x_comparison.py",
            "expfam/src/experimental/em_runner.py", "expfam/src/experimental/model_dual_expfam_consistent.py",
            "expfam/src/experimental/objective_consistent_numerics.py", "expfam/src/experimental/k_exp2_design.py",
            "expfam/src/experimental/data_generator_canonical.py"]
KEXP2_PER_FIT = ROOT / "expfam/results/k_selection/k_exp2_generalization_20261125/main/per_fit.csv"
APPROVAL_FILE = "APPROVED_BY_RESEARCHER.txt"
BOOT_B, BOOT_SEED = 10_000, 20_261_204

FIELDS = ["fit_id", "kind", "dataset_id", "series", "k_true", "rep", "k", "arm", "role", "preprocess",
          "true_family_x", "true_family_y", "fit_family_x", "fit_family_y", "t", "num_iter",
          "data_seed", "init_seed", "mc_seed", "mask_seed",
          "status", "failure_reason", "rmse_c_mean", "rmse_c_last", "rmse_u_mean", "rmse_u_last",
          "heldout_logscore", "constant_logscore", "n_test_pairs",
          "Q_strict", "w0_hat", "w_hat", "nan_count", "retry_count", "replacement_count", "seed_rescue_count",
          "q_after_last", "q_rel_change_last", "mstep_q_decreases",
          "x_hash", "y_hash", "x_used_hash", "mask_hash", "runtime_s", "state_file", "state_sha256"]

# gate fits: K_TRUE=3, rep 0, t 0, 10 iterations.  PB-COR must reproduce K-exp2 A-a-KT3-r0-k03-t0 exactly.
PILOT_JOBS = [("PB", "COR"), ("PB", "GS"), ("BB", "COR"), ("BB", "GS")]


# ----------------------------------------------------------------------------- io helpers

def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def code_hashes() -> dict:
    return {p: sha256_file(ROOT / p) for p in OWN_CODE}


def env() -> dict:
    import scipy
    return {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "executable": sys.executable}


def write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="") as f:
        f.write(text)


def write_json_new(path: Path, obj) -> None:
    write_new(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv_new(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(p) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_row(p: Path, row: dict) -> None:
    new = not p.exists()
    with open(p, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})
        f.flush()
        os.fsync(f.fileno())


# ----------------------------------------------------------------------------- protocol

ANALYSIS_PLAN = {
    "unit": "dataset (10 per series x K_TRUE cell); the 2 initial values are averaged within a dataset",
    "primary_metric": "rmse_c_mean: Procrustes RMSE(Z) after centring both Z_hat and Z_true columns; "
                      "Z_hat = mean of the L=10 draws of the final E-step; optimal rotation, no scaling",
    "primary_budget": fd.PRIMARY_BUDGET,
    "primary_contrast": "D = RMSE(GS) - RMSE(COR) per dataset (positive = proposed model better)",
    "per_cell_report": ["n datasets complete", "mean D", "median D", "count D>0", "ratio mean RMSE(GS)/mean RMSE(COR)",
                        f"95% percentile bootstrap CI of mean D over datasets (B={BOOT_B}, seed {BOOT_SEED})"],
    "cells": "series {PB, BB} x K_TRUE {3, 7}; also pooled per series (20 datasets)",
    "descriptive_reading": "'COR better than GS in a cell' is written only if the bootstrap CI of mean D lies above 0; "
                           "'GS better' only if it lies below 0; otherwise 'no clear difference'.  "
                           "No p-values, no multiplicity correction: descriptive, not a significance test.",
    "secondary": ["the same contrast for GC and GR against COR",
                  "uncentred RMSE (rmse_u_mean), Z_last versions",
                  "budget 10 vs 40: the same tables at 10, and per-arm change RMSE(40)-RMSE(10)",
                  "init variability: |RMSE(t0)-RMSE(t1)| per dataset and arm; sign of D computed per init",
                  "w_hat distribution per arm",
                  "held-out Y: mean test log score per pair, contrast COR - GS (positive = proposed better), "
                  "constant-density reference"],
    "incomplete": "a (dataset, init) pair enters D only if both arms are OK at that budget; a dataset with no "
                  "complete init is INCOMPLETE and counted, never silently dropped.  Every FAILED fit is listed.",
    "stop_rules": ["pilot: PB-COR must reproduce K-exp2 Q_strict exactly (same code path and seeds) and all 4 pilot "
                   "fits must be OK; otherwise STOP and report",
                   "main: STOP if a data hash differs from the frozen preflight",
                   "main: more than 10% FAILED fits -> report as a technical problem before interpreting"],
    "not_claimed": ["convergence at 40 iterations (fixed budget, no criterion)",
                    "identity with the original paper's model (no joint mu_x estimate)",
                    "real-data effectiveness", "generality beyond n=150, d=15, regime a, these two series"],
}


def preflight() -> dict:
    kexp2 = {r["dataset_id"]: r for r in read_csv(KEXP2_PER_FIT)}
    cal = {kt: fd.calibration(kt) for kt in fd.K_TRUES}
    rows = []
    for s in fd.SERIES:
        for kt in fd.K_TRUES:
            for r in fd.REPS:
                ds = fd.generate(s, kt, r, cal[kt]["w0"])
                bad = fd.check_data(s, ds.X, ds.Y)
                if bad:
                    raise fd.DesignStop(f"{s} KT{kt} r{r}: {bad}")
                row = dict(dataset_id=fd.dataset_id(s, kt, r), x_hash=fd.array_hash(ds.X),
                           y_hash=fd.array_hash(ds.Y), z_hash=fd.array_hash(ds.Z),
                           y_density=float(ds.Y[np.triu_indices(fd.N, 1)].mean()),
                           x_mean=float(ds.X.mean()), x_min_col_sd=float(ds.X.std(axis=0).min()),
                           test_mask_hash=fd.array_hash(fd.test_mask(fd.data_seed(s, kt, r)).astype(float)))
                if s in fd.KEXP2_SERIES_OF:
                    k = kexp2[f"{fd.KEXP2_SERIES_OF[s]}-a-KT{kt}-r{r}"]
                    same = (k["x_hash"], k["y_hash"]) == (row["x_hash"], row["y_hash"])
                    if not same or abs(float(k["true_w0"]) - cal[kt]["w0"]) > 1e-12:
                        raise fd.DesignStop(f"{row['dataset_id']} differs from K-exp2")
                    row["kexp2_dataset_id"] = k["dataset_id"]
                rows.append(row)
    return {"calibration": {str(k): v for k, v in cal.items()}, "datasets": rows}


def cmd_freeze(out: Path) -> None:
    pdir = out / "protocol"
    if pdir.exists():
        raise SystemExit(f"{pdir} exists; a frozen protocol is never rewritten")
    main, held = fd.build_main_manifest(), fd.build_heldout_manifest()
    assert len(main) == fd.EXPECTED_MAIN_FITS and len(held) == fd.EXPECTED_HELDOUT_FITS
    pf = preflight()
    mf = list(main[0].keys())
    write_csv_new(pdir / "manifest_main.csv", main, mf)
    write_csv_new(pdir / "manifest_heldout.csv", held, mf)
    write_json_new(pdir / "preflight.json", pf)
    proto = {
        "experiment": "FAIR-X: correct X family vs Gaussian-X comparators (synthetic, lineage E)",
        "design_version": fd.DESIGN_VERSION, "frozen_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_head": git("rev-parse", "HEAD"), "code_sha256": code_hashes(), "environment": env(),
        "design": {"series": fd.SERIES, "kexp2_series_of": fd.KEXP2_SERIES_OF, "n": fd.N, "d": fd.D,
                   "k_trues": fd.K_TRUES, "reps": len(fd.REPS), "inits": fd.INITS, "L": fd.L_MC,
                   "budgets": fd.BUDGETS, "primary_budget": fd.PRIMARY_BUDGET, "arms": fd.ARMS,
                   "fit_family_y": fd.FIT_FAMILY_Y, "regime": fd.REGIME, "w_true": fd.W_TRUE,
                   "heldout": {"arms": fd.HELDOUT_ARMS, "init": fd.HELDOUT_INIT, "budget": fd.HELDOUT_BUDGET,
                               "test_fraction": fd.TEST_FRACTION},
                   "estimator": "em_runner.run_em_experimental(numerics_mode='consistent', failure_policy='fail_fast', "
                                "compute_strict_Q=True, mstep_q_diagnostic=True) with the K-exp2 init/MC seeds",
                   "seeds": "PB data = K-exp2 series A data seeds; BB data seed = 20261204000 + 1000*K_TRUE + rep; "
                            "init = ds*10+t; MC = ds*10+5+t; test mask = ds*10+9"},
        "manifest_main_sha256": fd.manifest_sha256(main), "manifest_heldout_sha256": fd.manifest_sha256(held),
        "expected_fits": {"main": fd.EXPECTED_MAIN_FITS, "heldout": fd.EXPECTED_HELDOUT_FITS,
                          "pilot": len(PILOT_JOBS)},
        "pilot_jobs": PILOT_JOBS, "analysis_plan": ANALYSIS_PLAN, "workers": N_WORKERS,
    }
    write_json_new(pdir / "protocol.json", proto)
    print("frozen:", pdir, "protocol sha256", sha256_file(pdir / "protocol.json"))


def load_protocol(out: Path, require_approval: bool = True) -> dict:
    pdir = out / "protocol"
    proto = json.loads((pdir / "protocol.json").read_text(encoding="utf-8"))
    if code_hashes() != proto["code_sha256"]:
        raise SystemExit("code differs from the frozen protocol")
    if require_approval:
        ap = pdir / APPROVAL_FILE
        if not ap.exists():
            raise SystemExit(f"no {APPROVAL_FILE}: the researcher has not approved this run (Human Gate)")
        if sha256_file(pdir / "protocol.json") not in ap.read_text(encoding="utf-8"):
            raise SystemExit("approval file does not name the frozen protocol.json sha256")
    if fd.manifest_sha256(fd.build_main_manifest()) != proto["manifest_main_sha256"]:
        raise SystemExit("main manifest differs from the frozen protocol")
    return proto


# ----------------------------------------------------------------------------- one fit

_CAL: dict = {}


def default_fit(X, Y, job, train_mask=None):
    from em_runner import run_em_experimental
    return run_em_experimental(
        X, Y, job["fit_family_x"], job["fit_family_y"], int(job["k"]), L=fd.L_MC, num_iter=int(job["num_iter"]),
        numerics_mode="consistent", failure_policy="fail_fast", init_seed=int(job["init_seed"]),
        mc_seed=int(job["mc_seed"]), compute_strict_Q=True, mstep_q_diagnostic=True, train_mask=train_mask)


def fit_one(job: dict, state_dir: str | None, expected: dict | None, fit_fn=None) -> dict:
    fit_fn = fit_fn or default_fit
    t0 = time.perf_counter()
    row = {k: job.get(k, "") for k in FIELDS}
    kt = int(job["k_true"])
    if kt not in _CAL:
        _CAL[kt] = fd.calibration(kt)["w0"]
    ds = fd.generate(job["series"], kt, int(job["rep"]), _CAL[kt])
    row.update(x_hash=fd.array_hash(ds.X), y_hash=fd.array_hash(ds.Y))
    if expected and (row["x_hash"], row["y_hash"]) != (expected["x_hash"], expected["y_hash"]):
        row.update(status="STOP_DATA_HASH", failure_reason="data differ from the frozen preflight")
        return row
    Xu = fd.preprocess(ds.X, job["preprocess"])
    row["x_used_hash"] = fd.array_hash(Xu)
    test = None
    if job["kind"] == "heldout":
        test = fd.test_mask(int(job["data_seed"]))
        row.update(mask_hash=fd.array_hash(test.astype(float)), n_test_pairs=int(np.triu(test, 1).sum()))
    try:
        r = fit_fn(Xu, ds.Y, job, None if test is None else fd.train_mask_from_test(test))
        bad = []
        for key in ("Z_est", "Z_samples", "F", "w0", "w"):
            if not np.all(np.isfinite(np.asarray(r[key], float))):
                bad.append(f"non-finite {key}")
        for key in ("retry_count", "replacement_count", "seed_rescue_count", "nan_count"):
            if int(r.get(key, 0) or 0):
                bad.append(f"{key}={r.get(key)}")
        if r.get("q_bic_failed") or not np.isfinite(float(r["Q_strict"])):
            bad.append("Q_strict not computed")
        zm, zl = r["Z_samples"].mean(axis=2), r["Z_est"]
        hist = r.get("mstep_q_history") or []
        qa = [h["q_after"] for h in hist]
        row.update(
            status="OK" if not bad else "FAILED", failure_reason="; ".join(bad),
            rmse_c_mean=repr(fd.procrustes_rmse(zm, ds.Z, True)), rmse_c_last=repr(fd.procrustes_rmse(zl, ds.Z, True)),
            rmse_u_mean=repr(fd.procrustes_rmse(zm, ds.Z, False)), rmse_u_last=repr(fd.procrustes_rmse(zl, ds.Z, False)),
            Q_strict=repr(float(r["Q_strict"])), w0_hat=repr(float(r["w0"])), w_hat=repr(float(r["w"])),
            nan_count=r.get("nan_count", ""), retry_count=r.get("retry_count", ""),
            replacement_count=r.get("replacement_count", ""), seed_rescue_count=r.get("seed_rescue_count", ""),
            q_after_last=repr(qa[-1]) if qa else "",
            q_rel_change_last=repr(abs(qa[-1] - qa[-2]) / abs(qa[-2])) if len(qa) > 1 and qa[-2] else "",
            mstep_q_decreases=sum(bool(h["decreased"]) for h in hist))
        if test is not None:
            row.update(heldout_logscore=repr(fd.heldout_bernoulli_logscore(ds.Y, test, r["Z_samples"], float(r["w0"]),
                                                                          float(r["w"]))),
                       constant_logscore=repr(fd.constant_logscore(ds.Y, test)))
        if state_dir and not bad:
            sp = Path(state_dir) / f"{job['fit_id']}.npz"
            with open(sp, "xb") as f:
                np.savez_compressed(f, Z_samples=r["Z_samples"], Z_est=r["Z_est"], F=r["F"], sigma=r["sigma"],
                                    w0=r["w0"], w=r["w"])
            row.update(state_file=sp.name, state_sha256=sha256_file(sp))
    except Exception as exc:                      # recorded once; never retried
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {str(exc)[:300]}")
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


def _worker(a):
    return fit_one(*a)


def run_jobs(jobs, out_csv: Path, state_dir: Path, expected: dict, workers=N_WORKERS):
    done = {r["fit_id"] for r in read_csv(out_csv)} if out_csv.exists() else set()
    todo = [j for j in jobs if j["fit_id"] not in done]
    todo.sort(key=lambda j: -int(j["num_iter"]) * int(j["k"]))      # long fits first
    state_dir.mkdir(parents=True, exist_ok=True)
    args = [(j, str(state_dir), expected.get(j["dataset_id"])) for j in todo]
    print(f"{len(done)} recorded, {len(todo)} to run", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, row in enumerate(pool.imap_unordered(_worker, args), 1):
            append_row(out_csv, row)
            print(f"[{i}/{len(todo)}] {row['fit_id']} {row['status']} {row['runtime_s']}s", flush=True)
            if row["status"].startswith("STOP"):
                pool.terminate()
                raise SystemExit(f"STOP: {row['fit_id']} {row['failure_reason']}")


def _expected(out: Path) -> dict:
    pf = json.loads((out / "protocol" / "preflight.json").read_text(encoding="utf-8"))
    return {d["dataset_id"]: d for d in pf["datasets"]}


def cmd_pilot(out: Path) -> None:
    load_protocol(out)
    by_id = {j["fit_id"]: j for j in fd.build_main_manifest()}
    jobs = [by_id[f"FXM-{s}-KT3-r0-{a}-t0-it10"] for s, a in PILOT_JOBS]
    pdir = out / "pilot"
    if (pdir / "pilot.csv").exists():
        raise SystemExit("pilot already run")
    run_jobs(jobs, pdir / "pilot.csv", pdir / "states", _expected(out), workers=len(jobs))
    rows = {r["fit_id"]: r for r in read_csv(pdir / "pilot.csv")}
    kexp2 = {r["fit_id"]: r for r in read_csv(KEXP2_PER_FIT)}
    ref = kexp2["A-a-KT3-r0-k03-t0"]
    cor = rows["FXM-PB-KT3-r0-COR-t0-it10"]
    checks = {"all_ok": all(r["status"] == "OK" for r in rows.values()),
              "pb_cor_Q_equals_kexp2": cor["Q_strict"] == ref["Q_strict"],
              "pb_cor_w_equals_kexp2": cor["w_hat"] == ref["w_hat"],
              "kexp2_reference": {"fit_id": ref["fit_id"], "Q_strict": ref["Q_strict"], "w_hat": ref["w_hat"]},
              "runtime_s": {k: v["runtime_s"] for k, v in rows.items()},
              "proto_sha256": sha256_file(out / "protocol" / "protocol.json"),
              "git_head": git("rev-parse", "HEAD"), "environment": env()}
    checks["passed"] = checks["all_ok"] and checks["pb_cor_Q_equals_kexp2"] and checks["pb_cor_w_equals_kexp2"]
    write_json_new(pdir / "pilot_checks.json", checks)
    print(json.dumps(checks, indent=2))


def cmd_execute(out: Path, resume: bool) -> None:
    load_protocol(out)
    pc = json.loads((out / "pilot" / "pilot_checks.json").read_text(encoding="utf-8"))
    if not pc.get("passed"):
        raise SystemExit("pilot gate did not pass")
    rdir = out / "run"
    if rdir.exists() and not resume:
        raise SystemExit("run/ exists; use --resume")
    rdir.mkdir(parents=True, exist_ok=True)
    info = {"started": _dt.datetime.now().astimezone().isoformat(timespec="seconds"), "git_head": git("rev-parse", "HEAD"),
            "git_dirty": git("status", "--porcelain", "--untracked-files=no"), "environment": env(),
            "code_sha256": code_hashes(), "protocol_sha256": sha256_file(out / "protocol" / "protocol.json"),
            "workers": N_WORKERS}
    n = len(list(rdir.glob("runinfo*.json")))
    write_json_new(rdir / f"runinfo{'' if n == 0 else f'_resume{n}'}.json", info)
    exp = _expected(out)
    run_jobs(fd.build_heldout_manifest(), rdir / "heldout.csv", rdir / "states_heldout", exp)
    run_jobs(fd.build_main_manifest(), rdir / "per_fit.csv", rdir / "states", exp)
    end = {"finished": _dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    write_json_new(rdir / f"finished{'' if n == 0 else f'_resume{n}'}.json", end)


# ----------------------------------------------------------------------------- analysis

def boot_ci(x: np.ndarray, b=BOOT_B, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(b, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def reading(lo, hi, pos="COR better", neg="comparator better"):
    return pos if lo > 0 else neg if hi < 0 else "no clear difference"


def paired(rows, comp, budget, metric, cells):
    """Per dataset D = mean_t[comp] - mean_t[COR] over inits where both are OK."""
    by = {}
    for r in rows:
        if int(r["num_iter"]) == budget:
            by[(r["dataset_id"], r["arm"], r["t"])] = r
    per_ds, summ = [], []
    for (s, kt) in cells:
        ds_ids = sorted({r["dataset_id"] for r in rows if r["series"] == s and (kt is None or int(r["k_true"]) == kt)})
        D, a_m, c_m, inc = [], [], [], 0
        for did in ds_ids:
            pairs = [(by[(did, comp, t)], by[(did, "COR", t)]) for t in ("0", "1")
                     if (did, comp, t) in by and (did, "COR", t) in by
                     and by[(did, comp, t)]["status"] == "OK" and by[(did, "COR", t)]["status"] == "OK"]
            if not pairs:
                inc += 1
                per_ds.append(dict(dataset_id=did, comparator=comp, budget=budget, metric=metric, status="INCOMPLETE"))
                continue
            vc = np.mean([float(p[0][metric]) for p in pairs])
            vo = np.mean([float(p[1][metric]) for p in pairs])
            signs = [float(p[0][metric]) - float(p[1][metric]) for p in pairs]
            D.append(vc - vo); a_m.append(vc); c_m.append(vo)
            per_ds.append(dict(dataset_id=did, comparator=comp, budget=budget, metric=metric, status="OK",
                               n_inits=len(pairs), comp=repr(vc), cor=repr(vo), D=repr(vc - vo),
                               D_t0=repr(signs[0]), D_t1=repr(signs[1]) if len(signs) > 1 else ""))
        D = np.array(D)
        lo, hi = boot_ci(D) if len(D) > 1 else (float("nan"), float("nan"))
        summ.append(dict(series=s, k_true=kt if kt is not None else "pooled", comparator=comp, budget=budget,
                         metric=metric, n=len(D), incomplete=inc, mean_D=float(D.mean()) if len(D) else "",
                         median_D=float(np.median(D)) if len(D) else "", count_D_pos=int((D > 0).sum()),
                         ratio=float(np.mean(a_m) / np.mean(c_m)) if len(D) else "",
                         mean_comp=float(np.mean(a_m)) if len(D) else "", mean_cor=float(np.mean(c_m)) if len(D) else "",
                         ci_lo=lo, ci_hi=hi, reading=reading(lo, hi)))
    return per_ds, summ


def cmd_analyze(out: Path) -> None:
    load_protocol(out, require_approval=True)
    rdir, adir = out / "run", out / "analysis"
    rows = read_csv(rdir / "per_fit.csv")
    held = read_csv(rdir / "heldout.csv")
    if len(rows) != fd.EXPECTED_MAIN_FITS or len(held) != fd.EXPECTED_HELDOUT_FITS:
        raise SystemExit(f"incomplete run: {len(rows)} main, {len(held)} held-out rows")
    cells = [(s, kt) for s in fd.SERIES for kt in fd.K_TRUES] + [(s, None) for s in fd.SERIES]
    per_ds, summ = [], []
    for comp in ("GS", "GC", "GR"):
        for budget in fd.BUDGETS:
            for metric in ("rmse_c_mean", "rmse_u_mean", "rmse_c_last"):
                a, b = paired(rows, comp, budget, metric, cells)
                per_ds += a; summ += b
    pf = sorted({k for r in per_ds for k in r})
    write_csv_new(adir / "paired_per_dataset.csv", per_ds, pf)
    write_csv_new(adir / "paired_summary.csv", summ, list(summ[0].keys()))
    # budget change and init variability (per arm, primary metric)
    bud, ini = [], []
    for s in fd.SERIES:
        for kt in fd.K_TRUES:
            for arm in fd.ARMS:
                sel = [r for r in rows if r["series"] == s and int(r["k_true"]) == kt and r["arm"] == arm and r["status"] == "OK"]
                v = {(r["dataset_id"], r["t"], int(r["num_iter"])): float(r["rmse_c_mean"]) for r in sel}
                ch = [v[(d, t, 40)] - v[(d, t, 10)] for (d, t, b) in v if b == 10 and (d, t, 40) in v]
                gap = {b: [abs(v[(d, "0", b)] - v[(d, "1", b)]) for (d, t, bb) in v if bb == b and t == "0" and (d, "1", b) in v]
                       for b in fd.BUDGETS}
                w = [float(r["w_hat"]) for r in sel if int(r["num_iter"]) == 40]
                bud.append(dict(series=s, k_true=kt, arm=arm, n=len(ch), mean_change_40_minus_10=float(np.mean(ch)),
                                count_improved=int(sum(c < 0 for c in ch)), w_hat_40_min=min(w), w_hat_40_max=max(w),
                                w_hat_40_median=float(np.median(w))))
                for b in fd.BUDGETS:
                    ini.append(dict(series=s, k_true=kt, arm=arm, budget=b, n=len(gap[b]),
                                    median_abs_init_gap=float(np.median(gap[b])), max_abs_init_gap=float(max(gap[b]))))
    write_csv_new(adir / "budget_change_and_w.csv", bud, list(bud[0].keys()))
    write_csv_new(adir / "init_variability.csv", ini, list(ini[0].keys()))
    # held-out Y
    hs, hrows = [], {}
    for r in held:
        hrows[(r["dataset_id"], r["arm"])] = r
    for (s, kt) in cells:
        dids = sorted({r["dataset_id"] for r in held if r["series"] == s and (kt is None or int(r["k_true"]) == kt)})
        D, cst, inc = [], [], 0
        for did in dids:
            a, c = hrows.get((did, "COR")), hrows.get((did, "GS"))
            if not (a and c and a["status"] == "OK" and c["status"] == "OK"):
                inc += 1
                continue
            D.append(float(a["heldout_logscore"]) - float(c["heldout_logscore"]))
            cst.append(float(a["heldout_logscore"]) - float(a["constant_logscore"]))
        D = np.array(D)
        lo, hi = boot_ci(D) if len(D) > 1 else (float("nan"), float("nan"))
        hs.append(dict(series=s, k_true=kt if kt is not None else "pooled", n=len(D), incomplete=inc,
                       mean_D_cor_minus_gs=float(D.mean()), count_D_pos=int((D > 0).sum()), ci_lo=lo, ci_hi=hi,
                       reading=reading(lo, hi), mean_cor_minus_constant=float(np.mean(cst))))
    write_csv_new(adir / "heldout_summary.csv", hs, list(hs[0].keys()))
    fails = [dict(fit_id=r["fit_id"], status=r["status"], failure_reason=r["failure_reason"])
             for r in rows + held if r["status"] != "OK"]
    write_csv_new(adir / "failures.csv", fails, ["fit_id", "status", "failure_reason"])
    st = {"main_rows": len(rows), "heldout_rows": len(held), "failed": len(fails),
          "failed_fraction": len(fails) / (len(rows) + len(held)),
          "q_rel_change_last_max_by_budget": {
              b: max(float(r["q_rel_change_last"]) for r in rows if int(r["num_iter"]) == b and r["q_rel_change_last"])
              for b in fd.BUDGETS},
          "mstep_q_decreases_total": sum(int(r["mstep_q_decreases"] or 0) for r in rows),
          "git_head": git("rev-parse", "HEAD")}
    write_json_new(adir / "status.json", st)
    print(json.dumps(st, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["freeze", "pilot", "execute", "analyze"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out = a.out if a.out.is_absolute() else ROOT / a.out
    {"freeze": lambda: cmd_freeze(out), "pilot": lambda: cmd_pilot(out),
     "execute": lambda: cmd_execute(out, a.resume), "analyze": lambda: cmd_analyze(out)}[a.mode]()


if __name__ == "__main__":
    main()
