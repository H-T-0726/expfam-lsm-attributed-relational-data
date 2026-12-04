"""MUX: intercept vs X-family comparison on synthetic data with a non-zero mu_x (trial; lineage E prototype).

modes
  freeze  OUT          write protocol/ (protocol.json, manifests, data preflight).  No fit.
  execute OUT [--resume]  needs protocol/APPROVED_BY_RESEARCHER.txt containing the protocol sha256.
                       Runs the held-out manifest, then the main manifest.  Write-once outputs.
  analyze OUT          pre-specified paired summaries (analysis/).

Design: expfam/src/experimental/mu_x_design.py.  Every fit: em_runner_intercept.run_em_intercept,
numerics 'consistent', failure_policy 'fail_fast', L = 10, 40 iterations, strict Q + M-step Q diagnostic.
A failed fit is a result: recorded, never retried, never dropped (its dataset is INCOMPLETE for the pair).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import mu_x_design as mx  # noqa: E402

N_WORKERS = 8
BOOT_B, BOOT_SEED = 10_000, 20_261_206
OWN_CODE = ["expfam/src/experimental/model_dual_expfam_intercept.py",
            "expfam/src/experimental/em_runner_intercept.py",
            "expfam/src/experimental/mu_x_design.py",
            "expfam/src/experimental/em_runner.py",
            "expfam/src/experimental/model_dual_expfam_consistent.py",
            "expfam/src/experimental/model_dual_expfam_masked.py",
            "expfam/src/experimental/objective_consistent_numerics.py",
            "expfam/src/experimental/fair_x_design.py",
            "tools/research_audit/run_mux_comparison.py"]
FIELDS = ["fit_id", "kind", "dataset_id", "series", "k_true", "rep", "k", "arm", "role", "fit_family_x",
          "estimate_mu", "preprocess", "t", "num_iter", "data_seed", "init_seed", "mc_seed", "mask_seed",
          "status", "failure_reason", "rmse_c_mean", "rmse_u_mean", "rmse_c_last", "mu_rmse", "mu_corr",
          "mu_hat", "heldout_logscore", "constant_logscore", "n_test_pairs", "Q_strict", "w0_hat", "w_hat",
          "num_params", "num_params_with_mu", "retry_count", "replacement_count", "seed_rescue_count",
          "q_rel_change_last", "mstep_q_decreases", "x_hash", "y_hash", "runtime_s", "state_file",
          "state_sha256"]
ANALYSIS_PLAN = {
    "primary_contrast": "D_RMSE = rmse_c_mean(D) - rmse_c_mean(B) per dataset, inits averaged (positive = "
                        "correct family better with intercepts on both sides)",
    "secondary_contrasts": {"A-B": "intercept effect, correct family", "C-D": "intercept effect, Gaussian X",
                            "R-B": "FAIR-X GS comparator vs proposed", "R-D": "standardised no-intercept vs "
                            "raw Gaussian with intercept", "C-A": "family effect without intercepts"},
    "metrics": ["rmse_c_mean (primary)", "rmse_u_mean", "rmse_c_last", "mu_rmse of B (and A with mu=0)",
                "held-out Y log score B - D (init 0)"],
    "cells": "series {PB, BB} x K_TRUE {3, 7}, plus pooled per series",
    "per_cell_report": ["n complete", "incomplete", "mean D", "median D", "count D>0", "ratio of means",
                        "95% percentile bootstrap CI over datasets (B=10000, seed 20261206)"],
    "reading": "descriptive only: 'COR-family better' if the CI lies above 0, 'comparator better' if below, "
               "otherwise 'no clear difference'.  5 datasets per cell: no confirmatory or general claim.",
    "unit": "dataset (the two inits are averaged first); held-out uses one init",
    "failures": "a (dataset, init) pair enters only if both arms are OK; every FAILED fit is listed",
    "not_claimed": ["convergence at 40 iterations", "adoption of mu_x", "real-data effectiveness",
                    "generality beyond n=150, d=15, regime a, the fixed mu grid"],
}


class Stop(RuntimeError):
    pass


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def write_csv_new(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def manifest_sha(jobs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------- freeze
def cmd_freeze(out: Path) -> None:
    pdir = out / "protocol"
    pdir.mkdir(parents=True, exist_ok=False)
    main, held = mx.build_main_manifest(), mx.build_heldout_manifest()
    pre = []
    for s in mx.SERIES:
        for kt in mx.K_TRUES:
            w0 = mx.calibration(kt)
            for r in mx.REPS:
                d = mx.generate(s, kt, r, w0)
                bad = mx.check_data(s, d["X"], d["Y"])
                if bad:
                    raise Stop(f"{s} KT{kt} r{r}: {bad}")
                X = d["X"]
                pre.append({"dataset_id": f"MX-{s}-KT{kt}-r{r}", "data_seed": d["seed"], "w0": w0,
                            "x_hash": kd.array_hash(X), "y_hash": kd.array_hash(d["Y"]),
                            "z_hash": kd.array_hash(d["Z"]), "y_density": float(np.triu(d["Y"], 1).sum()
                                                                                  / (fd.N * (fd.N - 1) / 2)),
                            "x_col_mean_min": float(X.mean(0).min()), "x_col_mean_max": float(X.mean(0).max()),
                            "x_max": float(X.max())})
    write_csv_new(pdir / "manifest_main.csv", main, list(main[0]))
    write_csv_new(pdir / "manifest_heldout.csv", held, list(held[0]))
    with open(pdir / "preflight.json", "x") as f:
        json.dump({"datasets": pre}, f, indent=2)
    proto = {"experiment": "MUX (attribute intercept trial)", "design_version": mx.DESIGN_VERSION,
             "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": _git("rev-parse", "HEAD"),
             "git_dirty": _git("status", "--porcelain", "--", *OWN_CODE),
             "code_sha256": {p: sha256_file(ROOT / p) for p in OWN_CODE},
             "design": {"n": mx.N, "d": mx.D, "regime": mx.REGIME, "w_true": mx.W_TRUE, "L": mx.L_MC,
                        "budget": mx.BUDGET, "k_trues": mx.K_TRUES, "reps": mx.REPS, "inits": mx.INITS,
                        "series": mx.SERIES, "mu_grid": mx.MU_GRID, "arms": mx.ARMS,
                        "heldout_arms": mx.HELDOUT_ARMS, "test_fraction": mx.TEST_FRACTION,
                        "seed_base": mx.SEED_BASE, "y_density_target": 0.20,
                        "fit": "em_runner_intercept.run_em_intercept, numerics consistent, fail_fast, "
                               "strict Q + M-step Q diagnostic; K fitted = K_TRUE"},
             "expected_fits": {"main": mx.EXPECTED_MAIN_FITS, "heldout": mx.EXPECTED_HELDOUT_FITS},
             "manifest_main_sha256": manifest_sha(main), "manifest_heldout_sha256": manifest_sha(held),
             "analysis_plan": ANALYSIS_PLAN, "workers": N_WORKERS,
             "verification": "V0-V4 passed before freezing (expfam/results/mu_x_intercept_20261204/verification)"}
    with open(pdir / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol sha256", sha256_file(pdir / "protocol.json"))


def load_protocol(out: Path) -> dict:
    proto = json.loads((out / "protocol" / "protocol.json").read_text())
    for p, h in proto["code_sha256"].items():
        if sha256_file(ROOT / p) != h:
            raise Stop(f"code changed since freeze: {p}")
    if manifest_sha(mx.build_main_manifest()) != proto["manifest_main_sha256"] or \
            manifest_sha(mx.build_heldout_manifest()) != proto["manifest_heldout_sha256"]:
        raise Stop("manifest differs from the frozen protocol")
    return proto


# ----------------------------------------------------------------------------- one fit
_CAL: dict = {}


def default_fit(X, Y, job, train_mask=None):
    import em_runner_intercept as eri
    return eri.run_em_intercept(
        X, Y, job["fit_family_x"], "bernoulli", int(job["k"]), estimate_mu=bool(job["estimate_mu"]),
        L=mx.L_MC, num_iter=int(job["num_iter"]), numerics_mode="consistent", failure_policy="fail_fast",
        init_seed=int(job["init_seed"]), mc_seed=int(job["mc_seed"]), compute_strict_Q=True,
        mstep_q_diagnostic=True, train_mask=train_mask)


def fit_one(job: dict, state_dir: str | None, expected: dict | None, fit_fn=None) -> dict:
    fit_fn = fit_fn or default_fit
    t0 = time.perf_counter()
    row = {k: job.get(k, "") for k in FIELDS}
    kt = int(job["k_true"])
    if kt not in _CAL:
        _CAL[kt] = mx.calibration(kt)
    d = mx.generate(job["series"], kt, int(job["rep"]), _CAL[kt])
    row.update(x_hash=kd.array_hash(d["X"]), y_hash=kd.array_hash(d["Y"]))
    if expected and (row["x_hash"], row["y_hash"]) != (expected["x_hash"], expected["y_hash"]):
        row.update(status="STOP_DATA_HASH", failure_reason="data differ from the frozen preflight")
        return row
    X = mx.preprocess(d["X"], job["preprocess"])
    test = fd.test_mask(int(job["data_seed"])) if job["kind"] == "heldout" else None
    if test is not None:
        row["n_test_pairs"] = int(np.triu(test, 1).sum())
    try:
        r = fit_fn(X, d["Y"], job, None if test is None else fd.train_mask_from_test(test))
        bad = [f"{k}={r.get(k)}" for k in ("retry_count", "replacement_count", "seed_rescue_count", "nan_count")
               if int(r.get(k, 0) or 0)]
        if r.get("q_bic_failed") or not np.isfinite(float(r["Q_strict"])):
            bad.append("Q_strict not computed")
        for key in ("Z_samples", "F", "w0", "w", "mu"):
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
        if job["fit_family_x"] == d["family_x"] and job["preprocess"] == "none":
            row.update(mu_rmse=repr(mx.mu_rmse(r["mu"], d["mu"])),
                       mu_corr=repr(float(np.corrcoef(r["mu"], d["mu"])[0, 1])) if np.ptp(r["mu"]) > 0 else "")
        if test is not None:
            row.update(heldout_logscore=repr(fd.heldout_bernoulli_logscore(d["Y"], test, r["Z_samples"],
                                                                          float(r["w0"]), float(r["w"]))),
                       constant_logscore=repr(fd.constant_logscore(d["Y"], test)))
        if state_dir and not bad:
            sp = Path(state_dir) / f"{job['fit_id']}.npz"
            with open(sp, "xb") as f:
                np.savez_compressed(f, Z_samples=r["Z_samples"], Z_est=r["Z_est"], F=r["F"], sigma=r["sigma"],
                                    mu=r["mu"], w0=r["w0"], w=r["w"])
            row.update(state_file=sp.name, state_sha256=sha256_file(sp))
    except Exception as exc:                       # fail_fast: the failure is the result
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {exc}"[:500])
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


def run_jobs(jobs, out_csv: Path, state_dir: Path, expected: dict, resume: bool) -> None:
    done = set()
    if out_csv.exists():
        if not resume:
            raise Stop(f"{out_csv} exists; use --resume")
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
                raise Stop(row["fit_id"])


def cmd_execute(out: Path, resume: bool) -> None:
    proto = load_protocol(out)
    sha = sha256_file(out / "protocol" / "protocol.json")
    appr = out / "protocol" / "APPROVED_BY_RESEARCHER.txt"
    if not appr.exists() or sha not in appr.read_text(encoding="utf-8"):
        raise Stop("Human Gate: protocol not approved")
    rdir = out / "run"
    rdir.mkdir(exist_ok=True)
    info = rdir / "runinfo.json"
    if not info.exists():
        with open(info, "x") as f:
            json.dump({"protocol_sha256": sha, "git_head": _git("rev-parse", "HEAD"),
                       "git_dirty": _git("status", "--porcelain", "--", *OWN_CODE),
                       "code_sha256": proto["code_sha256"], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "python": sys.version, "numpy": np.__version__, "workers": N_WORKERS}, f, indent=2)
    expected = {d["dataset_id"]: d for d in json.loads((out / "protocol" / "preflight.json").read_text())["datasets"]}
    run_jobs(mx.build_heldout_manifest(), rdir / "heldout.csv", rdir / "states_heldout", expected, resume)
    run_jobs(mx.build_main_manifest(), rdir / "per_fit.csv", rdir / "states", expected, resume)
    with open(rdir / "finished.json", "x") as f:
        json.dump({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f)


# ----------------------------------------------------------------------------- analysis
def boot_ci(x: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(BOOT_SEED)
    m = rng.choice(x, size=(BOOT_B, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def reading(lo, hi) -> str:
    return "first-arm better" if lo > 0 else "second-arm better" if hi < 0 else "no clear difference"


def paired(rows, comp, ref, metric, cells):
    """Per dataset D = mean_t metric(comp) - mean_t metric(ref) over inits where both are OK."""
    by = {(r["dataset_id"], r["arm"], str(r["t"])): r for r in rows}
    per, summ = [], []
    for s, kt in cells:
        ids = sorted({r["dataset_id"] for r in rows if r["series"] == s and (kt is None or int(r["k_true"]) == kt)})
        D, vc_all, vr_all, inc = [], [], [], 0
        for did in ids:
            pairs = [(by[(did, comp, t)], by[(did, ref, t)]) for t in ("0", "1")
                     if (did, comp, t) in by and (did, ref, t) in by
                     and by[(did, comp, t)]["status"] == "OK" and by[(did, ref, t)]["status"] == "OK"
                     and by[(did, comp, t)][metric] != "" and by[(did, ref, t)][metric] != ""]
            if not pairs:
                inc += 1
                per.append(dict(dataset_id=did, contrast=f"{comp}-{ref}", metric=metric, cell_k=kt or "pooled",
                                status="INCOMPLETE"))
                continue
            vc = float(np.mean([float(p[0][metric]) for p in pairs]))
            vr = float(np.mean([float(p[1][metric]) for p in pairs]))
            D.append(vc - vr)
            vc_all.append(vc)
            vr_all.append(vr)
            per.append(dict(dataset_id=did, contrast=f"{comp}-{ref}", metric=metric, cell_k=kt or "pooled",
                            status="OK", n_inits=len(pairs), first=vc, second=vr, D=vc - vr))
        Da = np.array(D)
        lo, hi = boot_ci(Da) if len(Da) > 1 else (float("nan"), float("nan"))
        summ.append(dict(series=s, k_true=kt or "pooled", contrast=f"{comp}-{ref}", metric=metric, n=len(Da),
                         incomplete=inc, mean_D=float(Da.mean()) if len(Da) else "",
                         median_D=float(np.median(Da)) if len(Da) else "", count_D_pos=int((Da > 0).sum()),
                         mean_first=float(np.mean(vc_all)) if len(Da) else "",
                         mean_second=float(np.mean(vr_all)) if len(Da) else "",
                         ratio=float(np.mean(vc_all) / np.mean(vr_all)) if len(Da) else "",
                         ci_lo=lo, ci_hi=hi, reading=reading(lo, hi) if len(Da) > 1 else ""))
    return per, summ


CONTRASTS = [("D", "B"), ("A", "B"), ("C", "D"), ("R", "B"), ("R", "D"), ("C", "A")]


def cmd_analyze(out: Path) -> None:
    load_protocol(out)
    rdir, adir = out / "run", out / "analysis"
    adir.mkdir(exist_ok=False)
    rows = list(csv.DictReader(open(rdir / "per_fit.csv", newline="")))
    held = list(csv.DictReader(open(rdir / "heldout.csv", newline="")))
    cells = [(s, kt) for s in mx.SERIES for kt in mx.K_TRUES] + [(s, None) for s in mx.SERIES]
    per_all, sum_all = [], []
    for comp, ref in CONTRASTS:
        for metric in ("rmse_c_mean", "rmse_u_mean", "rmse_c_last"):
            p, s = paired(rows, comp, ref, metric, cells)
            per_all += p
            sum_all += s
    mu_summary = []
    for s_, kt in cells:
        sel = [r for r in rows if r["arm"] == "B" and r["status"] == "OK" and r["series"] == s_
               and (kt is None or int(r["k_true"]) == kt)]
        v = np.array([float(r["mu_rmse"]) for r in sel])
        c = np.array([float(r["mu_corr"]) for r in sel if r["mu_corr"]])
        mu_summary.append(dict(series=s_, k_true=kt or "pooled", n_fits=len(v),
                               mu_rmse_mean=float(v.mean()) if len(v) else "",
                               mu_rmse_median=float(np.median(v)) if len(v) else "",
                               mu_rmse_max=float(v.max()) if len(v) else "",
                               mu_corr_mean=float(c.mean()) if len(c) else "",
                               mu_rmse_if_mu_zero=mx.mu_rmse(np.zeros(mx.D), mx.true_mu(mx.SERIES[s_][0]))))
    hp, hs = paired([dict(r, t="0") for r in held], "B", "D", "heldout_logscore", cells)
    pf = ["dataset_id", "contrast", "metric", "cell_k", "status", "n_inits", "first", "second", "D"]
    sf = ["series", "k_true", "contrast", "metric", "n", "incomplete", "mean_D", "median_D", "count_D_pos",
          "mean_first", "mean_second", "ratio", "ci_lo", "ci_hi", "reading"]
    write_csv_new(adir / "paired_per_dataset.csv", per_all + hp, pf)
    write_csv_new(adir / "paired_summary.csv", sum_all + hs, sf)
    write_csv_new(adir / "mu_summary.csv", mu_summary, list(mu_summary[0]))
    fails = [dict(fit_id=r["fit_id"], status=r["status"], failure_reason=r["failure_reason"]) for r in rows + held
             if r["status"] != "OK"]
    write_csv_new(adir / "failures.csv", fails, ["fit_id", "status", "failure_reason"])
    q = [float(r["q_rel_change_last"]) for r in rows if r["status"] == "OK" and r["q_rel_change_last"]]
    status = {"main_rows": len(rows), "heldout_rows": len(held), "failed": len(fails),
              "failed_by_arm": {a: sum(1 for r in rows + held if r["arm"] == a and r["status"] != "OK")
                                for a in mx.ARMS},
              "mstep_q_decreases_total": sum(int(r["mstep_q_decreases"] or 0) for r in rows if r["status"] == "OK"),
              "q_rel_change_last_median": float(np.median(q)) if q else None,
              "q_rel_change_last_max": float(np.max(q)) if q else None, "git_head": _git("rev-parse", "HEAD")}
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
