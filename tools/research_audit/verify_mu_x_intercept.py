"""V0 (frozen FAIR-X pilot) and V3 (estimation on mu != 0 data) for the attribute-intercept trial.

V0-pilot  The four frozen FAIR-X pilot jobs (KT3, r0, t0, 10 iterations; PB/BB x COR/GS) are re-run through
          ``em_runner_intercept.run_em_intercept(estimate_mu=False)`` and compared, read-only, with the frozen
          pilot.csv values and the frozen pilot NPZ states (Z_samples, Z_est, F, sigma, w0, w): bit equality is
          the target.
V3        Verification data only (seed base mu_x_design.VERIFY_SEED_BASE, never used by the MUX main run):
          PB and BB, K_TRUE 3, rep 0, init 0, 40 iterations, arms B (correct family + mu) and D (Gaussian + mu).
          Checks: completion, M-step Q monotonicity, mu_hat of B against the true mu (and against the
          link-of-mean initial value).  RMSE(Z) is recorded as a sanity value only: one dataset per series is
          not evidence about B vs D.

usage: python verify_mu_x_intercept.py OUT_DIR FAIRX_PILOT_DIR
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
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
import em_runner_intercept as eri  # noqa: E402
import fair_x_design as fd  # noqa: E402
import mu_x_design as mx  # noqa: E402

OWN_CODE = ["expfam/src/experimental/model_dual_expfam_intercept.py",
            "expfam/src/experimental/em_runner_intercept.py",
            "expfam/src/experimental/mu_x_design.py",
            "expfam/src/experimental/em_runner.py",
            "expfam/src/experimental/model_dual_expfam_consistent.py",
            "tools/research_audit/verify_mu_x_intercept.py"]
PILOT = [("PB", "COR"), ("PB", "GS"), ("BB", "COR"), ("BB", "GS")]
V3_ARMS = ("B", "D")


def _fit(X, Y, family_x, k, init_seed, mc_seed, num_iter, estimate_mu):
    return eri.run_em_intercept(X, Y, family_x, "bernoulli", k, estimate_mu=estimate_mu, L=fd.L_MC,
                                num_iter=num_iter, numerics_mode="consistent", failure_policy="fail_fast",
                                init_seed=init_seed, mc_seed=mc_seed, compute_strict_Q=True,
                                mstep_q_diagnostic=True)


def v0_job(args):
    series, arm, pilot_dir = args
    job = next(j for j in fd.build_main_manifest() if j["series"] == series and j["arm"] == arm
               and j["k_true"] == 3 and j["rep"] == 0 and j["t"] == 0 and j["num_iter"] == 10)
    ds = fd.generate(series, 3, 0, fd.calibration(3)["w0"])
    X = fd.preprocess(ds.X, job["preprocess"])
    r = _fit(X, ds.Y, job["fit_family_x"], 3, job["init_seed"], job["mc_seed"], 10, False)
    with open(Path(pilot_dir) / "pilot.csv", newline="") as f:
        ref = next(row for row in csv.DictReader(f) if row["fit_id"] == job["fit_id"])
    st = np.load(Path(pilot_dir) / "states" / f"{job['fit_id']}.npz")
    zm = r["Z_samples"].mean(axis=2)
    out = {"fit_id": job["fit_id"],
           "Q_strict_equal": repr(float(r["Q_strict"])) == ref["Q_strict"],
           "w0_equal": repr(float(r["w0"])) == ref["w0_hat"], "w_equal": repr(float(r["w"])) == ref["w_hat"],
           "rmse_c_mean_equal": repr(fd.procrustes_rmse(zm, ds.Z, True)) == ref["rmse_c_mean"]}
    for key in ("Z_samples", "Z_est", "F", "sigma", "w0", "w"):
        out[f"npz_{key}_equal"] = bool(np.array_equal(np.asarray(r[key]), st[key]))
    out["all_equal"] = all(v for k, v in out.items() if k.endswith("_equal"))
    return out


def v3_job(args):
    series, arm = args
    kt = 3
    d = mx.generate(series, kt, 0, mx.calibration(kt), base=mx.VERIFY_SEED_BASE)
    ds = d["seed"]
    fam = mx.fit_family_x(series, arm)
    t0 = time.perf_counter()
    row = {"series": series, "arm": arm, "fit_family_x": fam, "data_seed": ds}
    try:
        r = _fit(d["X"], d["Y"], fam, kt, mx.init_seed(ds, 0), mx.mc_seed(ds, 0), mx.BUDGET, True)
        hist = r["mstep_q_history"]
        zm = r["Z_samples"].mean(axis=2)
        row.update(status="OK", rmse_c_mean=fd.procrustes_rmse(zm, d["Z"], True),
                   mstep_q_decreases=sum(h["decreased"] for h in hist),
                   q_rel_change_last=abs(hist[-1]["q_after"] - hist[-2]["q_after"]) / abs(hist[-2]["q_after"]),
                   w_hat=float(r["w"]), Q_strict=float(r["Q_strict"]),
                   num_params=int(r["num_params"]), num_params_with_mu=int(r["num_params_with_mu"]))
        if fam == d["family_x"]:
            row.update(mu_rmse_final=mx.mu_rmse(r["mu"], d["mu"]), mu_rmse_init=mx.mu_rmse(r["mu_init"], d["mu"]),
                       mu_corr_final=float(np.corrcoef(r["mu"], d["mu"])[0, 1]),
                       mu_mean_bias=float(np.mean(r["mu"] - d["mu"])))
        else:   # Gaussian mu is on the X scale: compare with the closed-form identity mu = xbar - F zbar
            zbar = r["Z_samples"].mean(axis=(0, 2))
            row.update(gauss_mu_identity_maxabs=float(np.max(np.abs(
                r["mu"] - (d["X"].mean(0) - r["F"] @ zbar)))))
        row["mu_hat"] = json.dumps([float(v) for v in r["mu"]])
    except Exception as exc:               # a failure is a result: recorded, never retried
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {exc}")
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


def _write(path: Path, rows: list[dict]) -> None:
    fields = sorted({k for r in rows for k in r})
    with open(path, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(out: Path, pilot_dir: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    info = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                       text=True).stdout.strip(),
            "git_dirty": subprocess.run(["git", "status", "--porcelain", "--", *OWN_CODE], cwd=ROOT,
                                        capture_output=True, text=True).stdout.strip(),
            "code_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in OWN_CODE},
            "python": sys.version, "numpy": np.__version__, "pilot_dir": str(pilot_dir)}
    with ProcessPoolExecutor(max_workers=8) as ex:
        f0 = [ex.submit(v0_job, (s, a, str(pilot_dir))) for s, a in PILOT]
        f3 = [ex.submit(v3_job, (s, a)) for s in mx.SERIES for a in V3_ARMS]
        v0 = [f.result() for f in f0]
        v3 = [f.result() for f in f3]
    _write(out / "v0_pilot.csv", v0)
    _write(out / "v3_recovery.csv", v3)
    info.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), v0_all_equal=all(r["all_equal"] for r in v0),
                v3_failed=sum(r["status"] != "OK" for r in v3))
    with open(out / "runinfo.json", "x") as f:
        json.dump(info, f, indent=2, sort_keys=True)
    print(json.dumps({"v0": v0, "v3": v3}, indent=1, default=str))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
