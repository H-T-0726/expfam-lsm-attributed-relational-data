"""FORMAL-ROBUST runner (B2, C2R, NS, DIAG) for the formal mu_x model.  Design: formal_robust_design.py.

modes   freeze EXP | pilot | execute EXP [--resume]
        outputs: expfam/results/formal_robust_20261207/<exp lower>/{protocol,run} and .../pilot
Conventions (as run_formal_main.py): a failed fit is a result (recorded, never retried, never dropped); outputs are
write-once; protocol + code hashes are checked at execute; the approval file must name the protocol SHA-256; data
hashes of every dataset are frozen at freeze time and re-checked for every fit (STOP on mismatch).
Budget: B2 <= 320, C2R <= 256, NS <= 384, pilot <= 24, DIAG <= 16, everything <= 1000 (counted from the CSVs).

C2R snapshots: the fit runs the UNCHANGED estimator loop for 80 iterations.  The model classes are wrapped by
subclasses that only COPY state: Z_samples handed to calc_F (the M-step input of an iteration) and, at the first
E-step call of iteration t + 1, a deep copy of the model (its parameters then are the post-M-step values of
iteration t).  Q_strict, C_Q and C_Lap v2 of iterations 10 and 40 are evaluated afterwards on those copies with the
same functions the runner uses at the end of a fit.  The pilot checks bit identity against plain 10-iteration fits
and the frozen C2 / K-exp2 / MISSPEC-K records.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import copy  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mux_comparison as rm  # noqa: E402  (helpers: _git, sha256_file, manifest_sha, write_csv_new, Stop)

ROOT = rm.ROOT
import em_runner_intercept as eri  # noqa: E402
import fair_x_design as fd  # noqa: E402
import formal_model as fmod  # noqa: E402
import formal_robust_design as rd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
from eval_utils import calc_bic_exp, calc_Q_dual_strict_exp  # noqa: E402
from model_dual_expfam_intercept import intercept_parameter_count  # noqa: E402

OUT = ROOT / "expfam" / "results" / "formal_robust_20261207"
FM_OUT = ROOT / "expfam" / "results" / "formal_main_20261207"
N_WORKERS = 8
PILOT_ITER = 3
OWN_CODE = ["expfam/src/experimental/formal_model.py",
            "expfam/src/experimental/formal_robust_design.py",
            "expfam/src/experimental/model_dual_expfam_intercept.py",
            "expfam/src/experimental/em_runner_intercept.py",
            "expfam/src/experimental/em_runner.py",
            "expfam/src/experimental/eval_utils.py",
            "expfam/src/experimental/model_dual_expfam_consistent.py",
            "expfam/src/experimental/model_dual_expfam_percolumn.py",
            "expfam/src/experimental/model_dual_expfam_masked.py",
            "expfam/src/experimental/objective_consistent_numerics.py",
            "expfam/src/experimental/laplace_k_criterion.py",
            "expfam/src/experimental/laplace_k_criterion_v2.py",
            "expfam/src/experimental/fair_x_design.py",
            "expfam/src/experimental/k_exp2_design.py",
            "expfam/src/experimental/mu_x_design.py",
            "expfam/src/experimental/data_generator_canonical.py",
            "tools/research_audit/run_mux_comparison.py",
            "tools/research_audit/run_formal_robust.py"]
FIELDS_ZFIT = ["fit_id", "exp", "dataset_id", "n", "k_true", "rep", "k", "arm", "xset", "how", "fit_family_x",
               "family_y", "estimate_mu", "fix_x", "t", "num_iter", "data_seed", "init_seed", "mc_seed", "status",
               "failure_reason", "rmse_c_mean", "rmse_u_mean", "rmse_c_last", "mu_rmse_all", "mu_rmse_bernoulli",
               "mu_rmse_poisson", "mu_rmse_gaussian", "mu_hat", "w0_hat", "w_hat", "f_rownorm_hat", "Q_strict",
               "C_Q", "C_Q_with_mu", "max_eta_x", "max_eta_y", "retry_count", "replacement_count",
               "seed_rescue_count", "nan_count", "q_after_last", "q_rel_change_last", "mstep_q_decreases",
               "q_min_diff", "x_hash", "y_hash", "runtime_s", "state_file", "state_sha256"]
SNAP_KEYS = ["Q_strict", "C_Q", "C_Q_with_mu", "C_Lap", "C_Lap_status", "w0", "w", "mu_mean", "FFt_fro",
             "FFt_relchange_to80", "rmse_c_mean", "zmean_procrustes_to80", "q_decreases_upto"]
FIELDS_C2R = (["fit_id", "exp", "dataset_id", "series", "k_true", "rep", "k", "arm", "fit_family_x", "family_y",
               "estimate_mu", "t", "num_iter", "data_seed", "init_seed", "mc_seed", "status", "failure_reason"]
              + [f"{key}_{s}" for s in rd.SNAPSHOTS for key in SNAP_KEYS]
              + ["mu_hat_80", "retry_count", "replacement_count", "seed_rescue_count", "nan_count",
                 "mstep_q_decreases", "q_min_diff", "x_hash", "y_hash", "runtime_s", "state_file", "state_sha256"])

ANALYSIS_PLAN = {
    "common": "unit = dataset; the 2 inits are averaged within a dataset (inits are not independent samples); "
              "paired differences between arms on the same dataset; mean, t 95% CI and dataset-level bootstrap 95% "
              "CI (B = 10000, seed 20261207); counts of datasets in each direction; failed fits are reported and a "
              "dataset with a failed fit in a contrast is excluded from that contrast only; init spread = |t0 - t1| "
              "per dataset; no convergence claim (fixed iteration budget); M-step Q decreases reported (KI-024).",
    "B2": "primary rmse_c_mean (centred Procrustes RMSE of the posterior-mean Z) per arm and K_TRUE.  Contrasts "
          "(paired): diversity at matched information: MA-COR - P10, MA-COR - G10, MA-COR - B10, MB-COR - P10, "
          "MB-COR - G10, MB-COR - B10, MA-COR - MB-COR (rule); family specification: MA-FG - MA-COR, MB-FG - "
          "MB-COR; X vs none: YO - MA-COR, YO - MB-COR, YO - each single-family arm.  Information account "
          "(descriptive, computed from the true parameters before the fits): per arm the expected J_X (identical "
          "by design), the sample J_X trace and eigenvalues, the per-node X-information CV and the predicted RMSE; "
          "for each diversity contrast the observed difference is shown next to the predicted difference and the "
          "difference of the two ('beyond the information predictor').  Reading rule (fixed now): a diversity "
          "effect is claimed only if a mixed arm is better than EVERY single-family arm (each paired t CI below 0) "
          "for both rules and the gap is not explained by the predictor; otherwise 'not detected' with the CI "
          "width stated.  Secondary: mu_rmse, w_hat, F row norms, init spread, Q decreases.",
    "C2R": "per dataset x arm x snapshot (10, 40, 80): selected K = argmin of the 2-init mean C_Q over the 4 "
           "candidates (ties within 1e-9 -> smaller K), same for C_Lap v2 (series A only, all 4 K OK, else "
           "'incomplete'); primary quantity: gap = C(K_TRUE + 1) - C(K_TRUE) of the 2-init mean (positive -> K_TRUE "
           "preferred) and its change 10 -> 40 -> 80; per-init selections; agreement of the 10-iteration snapshot "
           "with the frozen C2 (formal arms), K-exp2 main (COR no-mu) and MISSPEC-K (W no-mu) records "
           "(Q_strict, C_Q, w0, w; C_Lap where recorded).  The candidate set is K_TRUE - 1 .. K_TRUE + 2 only: "
           "selections are NOT the K 1..10 selections.  Q trajectory, parameter change (FF^T, w, mu) between "
           "snapshots, mu_hat.  DIAG (r7) is reported separately as a post-hoc diagnostic.",
    "NS": "primary rmse_c_mean per n x K_TRUE x arm; paired contrasts within a dataset: P10-FG - P10-COR, MA-FG - "
          "MA-COR, YO - P10-COR, YO - MA-COR, MA-COR - P10-COR; comparison across n is descriptive (different "
          "datasets); B2 (n = 150, same generator, different datasets) is shown as the n = 150 reference, not as a "
          "paired cell.  Y and X information per node (true parameters) and their ratio per cell; init spread; "
          "Q decreases; failures.  n = 75 instability is a result.",
}


# ------------------------------------------------------------------------------------------------ helpers
def _flag(v) -> bool:
    return v is True or str(v) == "True"


def _r(v) -> str:
    return repr(float(v))


def zfit_spec(job: dict, d: dict) -> dict:
    xs = d["xsets"][job["xset"]]
    how = job["how"]
    if how == "yonly":
        return {"X": xs["X"], "family_x": "gaussian", "family_x_list": None, "estimate_mu": False, "fix_x": True,
                "fams": xs["fams"], "fit_label": "yonly"}
    if how == "gaussian":
        return {"X": xs["X"], "family_x": "gaussian", "family_x_list": None, "estimate_mu": True, "fix_x": False,
                "fams": xs["fams"], "fit_label": "gaussian"}
    fams = xs["fams"]
    if len(set(fams)) == 1:
        return {"X": xs["X"], "family_x": fams[0], "family_x_list": None, "estimate_mu": True, "fix_x": False,
                "fams": fams, "fit_label": fams[0]}
    return {"X": xs["X"], "family_x": None, "family_x_list": list(fams), "estimate_mu": True, "fix_x": False,
            "fams": fams, "fit_label": "per-column"}


def job_data(job: dict) -> dict:
    if job["exp"] in ("B2", "NS"):
        return rd.gen(job["exp"], int(job["k_true"]), int(job["rep"]), int(job["n"]))
    return rd.c2_data(job["series"], int(job["k_true"]), int(job["rep"]))


def job_xy(job: dict, d: dict):
    if job["exp"] in ("B2", "NS"):
        return d["xsets"][job["xset"]]["X"], d["Y"]
    return d["X"], d["Y"]


# ------------------------------------------------------------------------------------------------ Z-recovery fits
def fit_zrec(job: dict, state_dir: str | None, expected: dict | None, num_iter: int | None = None) -> dict:
    t0 = time.perf_counter()
    row = {k: job.get(k, "") for k in FIELDS_ZFIT}
    if num_iter:
        row["num_iter"] = num_iter
    try:
        d = job_data(job)
        sp = zfit_spec(job, d)
        X, Y = sp["X"], d["Y"]
        row.update(x_hash=kd.array_hash(X), y_hash=kd.array_hash(Y), fit_family_x=sp["fit_label"],
                   estimate_mu=sp["estimate_mu"], fix_x=sp["fix_x"])
        if expected and (row["x_hash"], row["y_hash"]) != (expected["x_hash"], expected["y_hash"]):
            row.update(status="STOP_DATA_HASH", failure_reason="data differ from the frozen preflight")
            return row
        k = int(job["k"])
        r = fmod.fit_formal(X, Y, job["family_y"], k, family_x=sp["family_x"], family_x_list=sp["family_x_list"],
                            estimate_mu=sp["estimate_mu"], num_iter=int(num_iter or job["num_iter"]),
                            init_seed=int(job["init_seed"]), mc_seed=int(job["mc_seed"]), fix_x=sp["fix_x"])
        bad = [f"{key}={r.get(key)}" for key in ("retry_count", "replacement_count", "seed_rescue_count",
                                                  "nan_count") if int(r.get(key, 0) or 0)]
        if r.get("q_bic_failed") or not np.isfinite(float(r["Q_strict"])):
            bad.append("Q_strict not computed")
        for key in ("Z_samples", "F", "w0", "w", "mu", "sigma"):
            if not np.all(np.isfinite(np.asarray(r[key], float))):
                bad.append(f"non-finite {key}")
        hist = r.get("mstep_q_history") or []
        qa = [h["q_after"] for h in hist]
        qd = [h["q_diff"] for h in hist]
        zm = r["Z_samples"].mean(axis=2)
        mu_hat = np.asarray(r["mu"], float)
        Fh = np.asarray(r["F"], float)
        eta_y = float(r["w0"]) + float(r["w"]) * (r["Z_est"] @ r["Z_est"].T)
        row.update(status="OK" if not bad else "FAILED", failure_reason="; ".join(bad),
                   rmse_c_mean=_r(fd.procrustes_rmse(zm, d["Z"], True)),
                   rmse_u_mean=_r(fd.procrustes_rmse(zm, d["Z"], False)),
                   rmse_c_last=_r(fd.procrustes_rmse(r["Z_est"], d["Z"], True)),
                   mu_hat=json.dumps([float(v) for v in mu_hat]), w0_hat=_r(r["w0"]), w_hat=_r(r["w"]),
                   f_rownorm_hat=json.dumps([float(v) for v in np.linalg.norm(Fh, axis=1)]),
                   Q_strict=_r(r["Q_strict"]), C_Q=_r(r["bic"]), C_Q_with_mu=_r(r["bic_with_mu"]),
                   max_eta_x=_r(np.max(r["Z_est"] @ Fh.T + mu_hat)) if not sp["fix_x"] else "",
                   max_eta_y=_r(np.max(eta_y)), retry_count=r.get("retry_count", ""),
                   replacement_count=r.get("replacement_count", ""), seed_rescue_count=r.get("seed_rescue_count", ""),
                   nan_count=r.get("nan_count", ""), q_after_last=_r(qa[-1]) if qa else "",
                   q_rel_change_last=_r(abs(qa[-1] - qa[-2]) / abs(qa[-2])) if len(qa) > 1 and qa[-2] else "",
                   mstep_q_decreases=sum(bool(h["decreased"]) for h in hist),
                   q_min_diff=_r(min(qd)) if qd else "")
        if sp["estimate_mu"] and sp["fit_label"] != "gaussian" or (sp["fit_label"] == "gaussian"
                                                                   and set(sp["fams"]) == {"gaussian"}):
            xs = d["xsets"][job["xset"]]
            row["mu_rmse_all"] = _r(np.sqrt(np.mean((mu_hat - xs["mu"]) ** 2)))
            for fam in ("bernoulli", "poisson", "gaussian"):
                idx = [c for c, f in enumerate(xs["fams"]) if f == fam]
                if idx:
                    row[f"mu_rmse_{fam}"] = _r(np.sqrt(np.mean((mu_hat[idx] - xs["mu"][idx]) ** 2)))
        if state_dir and not bad:
            spath = Path(state_dir) / f"{job['fit_id']}.npz"
            with open(spath, "xb") as f:
                np.savez_compressed(f, Z_samples=r["Z_samples"], Z_est=r["Z_est"], F=r["F"], sigma=r["sigma"],
                                    mu=r["mu"], w0=r["w0"], w=r["w"], q_after=np.array(qa, float),
                                    q_before=np.array([h["q_before"] for h in hist], float))
            row.update(state_file=spath.name, state_sha256=rm.sha256_file(spath))
    except Exception as exc:  # a failed fit is a result
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {exc}"[:500])
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


# ------------------------------------------------------------------------------------------------ snapshots
_SNAPS: dict = {}
_SNAP_AT: tuple = ()


def _snapshot_class(base):
    class Snap(base):
        def calc_F(self, X, Z_samples):
            self._snap_last_zs = np.array(Z_samples, copy=True)
            return super().calc_F(X, Z_samples)

        def calc_eta_newton(self, X, Y, *a, **kw):
            c = getattr(self, "_snap_n_estep", 0)
            L = fmod.ESTIMATOR["L"]
            if c and c % L == 0 and (c // L) in _SNAP_AT and (c // L) not in _SNAPS:
                _SNAPS[c // L] = (copy.deepcopy(self), np.array(self._snap_last_zs, copy=True))
            self._snap_n_estep = c + 1
            return super().calc_eta_newton(X, Y, *a, **kw)
    Snap.__name__ = Snap.__qualname__ = base.__name__
    return Snap


def fit_with_snapshots(X, Y, family_y, k, *, family_x, estimate_mu, num_iter, init_seed, mc_seed, snap_at):
    """formal_model.fit_formal with state copies after the iterations in snap_at (< num_iter)."""
    global _SNAP_AT
    orig = (eri.DualExpFamLSMInterceptConsistent, eri.DualExpFamLSMPerColumnInterceptConsistent)
    _SNAPS.clear()
    _SNAP_AT = tuple(snap_at)
    eri.DualExpFamLSMInterceptConsistent = _snapshot_class(orig[0])
    eri.DualExpFamLSMPerColumnInterceptConsistent = _snapshot_class(orig[1])
    try:
        r = fmod.fit_formal(X, Y, family_y, k, family_x=family_x, estimate_mu=estimate_mu, num_iter=num_iter,
                            init_seed=init_seed, mc_seed=mc_seed)
    finally:
        eri.DualExpFamLSMInterceptConsistent, eri.DualExpFamLSMPerColumnInterceptConsistent = orig
        _SNAP_AT = ()
    snaps = dict(_SNAPS)
    _SNAPS.clear()
    return r, snaps


def eval_state(model, Zs, X, Y, k: int, estimate_mu: bool, clap: bool) -> dict:
    """Q_strict, C_Q, C_Q_with_mu, C_Lap v2 at a state, with the functions the estimator / runner use."""
    p = model.params
    F, sigma, w0, w, var_z = p["F"], p["sigma"], float(p["w0"]), float(p["w"]), float(p["var_z"])
    n, d = X.shape
    q = float(calc_Q_dual_strict_exp(X, Y, Zs, F, sigma, var_z, w0, w, model))
    label = getattr(model, "family_y_label", model.family)
    ngc = len(model.columns_of("gaussian")) if model.family_x == "mixed" else None
    bic, _ = calc_bic_exp(q, k, n, d, model.family_x, label, n_gaussian_x_cols=ngc)
    out = {"Q_strict": q, "C_Q": float(bic),
           "C_Q_with_mu": float(bic) + intercept_parameter_count(d, estimate_mu) * math.log(n),
           "C_Lap": float("nan"), "C_Lap_status": "not_evaluated"}
    if clap:
        import laplace_k_criterion as lk
        import laplace_k_criterion_v2 as v2
        try:
            c = v2.evaluate(copy.deepcopy(model), X, Y, {"Z_last": np.array(Zs[:, :, -1], float),
                                                         "Z_mean": np.array(Zs.mean(axis=2), float)},
                            d_K=lk.loading_parameter_count(k, d), N=n)
            out.update(C_Lap=float(c["C_Lap"]), C_Lap_status=c["status"])
        except Exception as exc:  # recorded, not hidden
            out.update(C_Lap_status=f"ERROR {type(exc).__name__}: {str(exc)[:120]}")
    return out


def fit_c2r(job: dict, state_dir: str | None, expected: dict | None, num_iter: int | None = None,
            snap_at: tuple | None = None) -> dict:
    t0 = time.perf_counter()
    row = {k: job.get(k, "") for k in FIELDS_C2R}
    total = int(num_iter or job["num_iter"])
    snap_at = tuple(s for s in (snap_at or rd.SNAPSHOTS) if s < total)
    row["num_iter"] = total
    try:
        d = job_data(job)
        X, Y = d["X"], d["Y"]
        row.update(x_hash=kd.array_hash(X), y_hash=kd.array_hash(Y))
        if expected and (row["x_hash"], row["y_hash"]) != (expected["x_hash"], expected["y_hash"]):
            row.update(status="STOP_DATA_HASH", failure_reason="data differ from the frozen preflight")
            return row
        k, kt, est_mu, clap = int(job["k"]), int(job["k_true"]), _flag(job["estimate_mu"]), _flag(job["clap"])
        r, snaps = fit_with_snapshots(X, Y, job["family_y"], k, family_x=job["fit_family_x"], estimate_mu=est_mu,
                                      num_iter=total, init_seed=int(job["init_seed"]), mc_seed=int(job["mc_seed"]),
                                      snap_at=snap_at)
        bad = [f"{key}={r.get(key)}" for key in ("retry_count", "replacement_count", "seed_rescue_count",
                                                  "nan_count") if int(r.get(key, 0) or 0)]
        if r.get("q_bic_failed") or not np.isfinite(float(r["Q_strict"])):
            bad.append("Q_strict not computed")
        missing = [s for s in snap_at if s not in snaps]
        if missing:
            bad.append(f"snapshots missing {missing}")
        hist = r.get("mstep_q_history") or []
        states = {s: (m.params, zs) for s, (m, zs) in snaps.items()}
        states[total] = (r["model"].params, r["Z_samples"])
        Ff = np.asarray(r["F"], float)
        FFf = Ff @ Ff.T
        zm_f = r["Z_samples"].mean(axis=2)
        for s in list(snap_at) + [total]:
            if s not in states:
                continue
            params, zs = states[s]
            if s == total:
                ev = {"Q_strict": float(r["Q_strict"]), "C_Q": float(r["bic"]), "C_Q_with_mu": float(r["bic_with_mu"])}
                if clap and not bad:
                    ev.update({k2: v for k2, v in eval_state(r["model"], zs, X, Y, k, est_mu, True).items()
                               if k2.startswith("C_Lap")})
                else:
                    ev.update(C_Lap=float("nan"), C_Lap_status="not_evaluated")
            else:
                ev = eval_state(snaps[s][0], zs, X, Y, k, est_mu, clap and not bad)
            F_s = np.asarray(params["F"], float)
            FF = F_s @ F_s.T
            tag = s if s in rd.SNAPSHOTS else 80
            row.update({f"Q_strict_{tag}": _r(ev["Q_strict"]), f"C_Q_{tag}": _r(ev["C_Q"]),
                        f"C_Q_with_mu_{tag}": _r(ev["C_Q_with_mu"]), f"C_Lap_{tag}": _r(ev["C_Lap"]),
                        f"C_Lap_status_{tag}": ev["C_Lap_status"], f"w0_{tag}": _r(params["w0"]),
                        f"w_{tag}": _r(params["w"]), f"mu_mean_{tag}": _r(np.mean(params["mu"])),
                        f"FFt_fro_{tag}": _r(np.linalg.norm(FF)),
                        f"FFt_relchange_to80_{tag}": _r(np.linalg.norm(FF - FFf) / np.linalg.norm(FFf)),
                        f"zmean_procrustes_to80_{tag}": _r(fd.procrustes_rmse(zs.mean(axis=2), zm_f, True)),
                        f"q_decreases_upto_{tag}": sum(bool(h["decreased"]) for h in hist if h["iteration"] <= s)})
            if k == kt:
                row[f"rmse_c_mean_{tag}"] = _r(fd.procrustes_rmse(zs.mean(axis=2), d["Z"], True))
        qd = [h["q_diff"] for h in hist]
        row.update(status="OK" if not bad else "FAILED", failure_reason="; ".join(bad),
                   mu_hat_80=json.dumps([float(v) for v in np.asarray(r["mu"], float)]),
                   retry_count=r.get("retry_count", ""), replacement_count=r.get("replacement_count", ""),
                   seed_rescue_count=r.get("seed_rescue_count", ""), nan_count=r.get("nan_count", ""),
                   mstep_q_decreases=sum(bool(h["decreased"]) for h in hist), q_min_diff=_r(min(qd)) if qd else "")
        if state_dir and not bad:
            spath = Path(state_dir) / f"{job['fit_id']}.npz"
            extra = {}
            for s in snap_at:
                m, zs = snaps[s]
                extra.update({f"Z_samples_{s}": zs, f"F_{s}": m.params["F"], f"mu_{s}": m.params["mu"],
                              f"w0_{s}": m.params["w0"], f"w_{s}": m.params["w"], f"sigma_{s}": m.params["sigma"]})
            with open(spath, "xb") as f:
                np.savez_compressed(f, Z_samples=r["Z_samples"], Z_est=r["Z_est"], F=r["F"], sigma=r["sigma"],
                                    mu=r["mu"], w0=r["w0"], w=r["w"], sigma_y=float(r.get("sigma_y_est", np.nan)),
                                    q_after=np.array([h["q_after"] for h in hist], float),
                                    q_before=np.array([h["q_before"] for h in hist], float), **extra)
            row.update(state_file=spath.name, state_sha256=rm.sha256_file(spath))
    except Exception as exc:  # a failed fit is a result
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {exc}"[:500])
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


def fit_any(job, state_dir, expected, num_iter=None):
    if job["exp"] in ("C2R", "DIAG"):
        return fit_c2r(job, state_dir, expected, num_iter)
    return fit_zrec(job, state_dir, expected, num_iter)


def fields_of(exp: str) -> list[str]:
    return FIELDS_C2R if exp in ("C2R", "DIAG") else FIELDS_ZFIT


# ------------------------------------------------------------------------------------------------ freeze
def information_table(exp: str) -> list[dict]:
    """Descriptive information account from the TRUE parameters (computed at freeze, before any fit)."""
    rows = []
    if exp not in ("B2", "NS"):
        return rows
    seen = set()
    for j in rd.manifest(exp):
        if j["dataset_id"] in seen:
            continue
        seen.add(j["dataset_id"])
        d = job_data(j)
        kt = int(j["k_true"])
        yo = rd.predicted_rmse(d["Z"], [], [], np.zeros((0, kt)), d["w0"], d["w"], use_x=False)
        rows.append({"dataset_id": j["dataset_id"], "n": d["n"], "k_true": kt, "xset": "none", "pop_trace": 0.0,
                     "pop_eig_min": 0.0, "pop_eig_max": 0.0, "sample_trace": 0.0, "sample_eig_min": 0.0,
                     "sample_eig_max": 0.0, "x_node_cv": "", "pred_rmse": yo["pred_rmse"],
                     "x_trace_node_mean": 0.0, "y_trace_node_mean": yo["y_trace_node_mean"], "mu_mean": "",
                     "mu_min": "", "mu_max": "", "f_norm_min": "", "f_norm_max": "", "matched": ""})
        for name, xs in d["xsets"].items():
            pj = np.linalg.eigvalsh(rd.population_jx(xs["fams"], xs["mu"], xs["F"]))
            sj = np.linalg.eigvalsh(rd.sample_jx(xs["fams"], xs["mu"], xs["F"], d["Z"]))
            pr = rd.predicted_rmse(d["Z"], xs["fams"], xs["mu"], xs["F"], d["w0"], d["w"])
            fn = np.linalg.norm(xs["F"], axis=1)
            matched = bool(np.all(np.isfinite(fn)) and fn.max() <= rd.S_MAX
                           and abs(pj.sum() / (rd.KAPPA * kt) - 1) <= rd.MATCH_TOL)
            rows.append({"dataset_id": j["dataset_id"], "n": d["n"], "k_true": kt, "xset": name,
                         "pop_trace": float(pj.sum()), "pop_eig_min": float(pj.min()), "pop_eig_max": float(pj.max()),
                         "sample_trace": float(sj.sum()), "sample_eig_min": float(sj.min()),
                         "sample_eig_max": float(sj.max()), "x_node_cv": pr["x_trace_node_cv"],
                         "pred_rmse": pr["pred_rmse"], "x_trace_node_mean": pr["x_trace_node_mean"],
                         "y_trace_node_mean": pr["y_trace_node_mean"], "mu_mean": float(xs["mu"].mean()),
                         "mu_min": float(xs["mu"].min()), "mu_max": float(xs["mu"].max()),
                         "f_norm_min": float(fn.min()), "f_norm_max": float(fn.max()), "matched": matched})
    return rows


def preflight(exp: str) -> dict:
    out = {}
    fm_c2 = None
    if exp in ("C2R", "DIAG"):
        fm_c2 = json.loads((FM_OUT / "c2" / "protocol" / "preflight.json").read_text())
    for j in rd.manifest(exp):
        key = (j["dataset_id"], j.get("xset", ""))
        if key in out:
            continue
        d = job_data(j)
        X, Y = job_xy(j, d)
        up = Y[np.triu_indices(Y.shape[0], 1)]
        rec = {"x_hash": kd.array_hash(X), "y_hash": kd.array_hash(Y), "data_seed": int(d["data_seed"]),
               "x_max": float(X.max()), "x_min": float(X.min()), "const_cols": int(np.sum(X.std(axis=0) == 0)),
               "y_mean": float(up.mean()), "y_symmetric": bool(np.allclose(Y, Y.T)),
               "finite": bool(np.all(np.isfinite(X)) and np.all(np.isfinite(Y)))}
        if fm_c2 is not None:
            ref = fm_c2[f"C2-{j['series']}-a-KT{j['k_true']}-r{j['rep']}"]
            rec["matches_formal_main_c2"] = (rec["x_hash"], rec["y_hash"]) == (ref["x_hash"], ref["y_hash"])
        out["|".join(map(str, key))] = rec
    return out


def _pkey(job: dict) -> str:
    return f"{job['dataset_id']}|{job.get('xset', '')}"


def recorded_fits() -> int:
    n = 0
    for p in list(OUT.glob("*/run/per_fit.csv")) + list(OUT.glob("pilot/pilot.csv")):
        with open(p, newline="") as f:
            n += sum(1 for _ in csv.DictReader(f))
    return n


def cmd_freeze(exp: str) -> None:
    out = OUT / exp.lower()
    pdir = out / "protocol"
    pdir.mkdir(parents=True, exist_ok=False)
    man = rd.manifest(exp)
    pre = preflight(exp)
    bad = [k for k, v in pre.items() if not v["finite"] or v["const_cols"] or not v["y_symmetric"]
           or v.get("matches_formal_main_c2") is False]
    if bad:
        raise rm.Stop(f"preflight problems: {bad[:5]}")
    info = information_table(exp)
    unmatched = sorted({r["xset"] for r in info if r["matched"] is False})
    rm.write_csv_new(pdir / "manifest.csv", man, list(dict.fromkeys(k for j in man for k in j)))
    with open(pdir / "preflight.json", "x") as f:
        json.dump(pre, f, indent=2)
    if info:
        rm.write_csv_new(pdir / "information_pre_fit.csv", info, list(info[0]))
    proto = {"experiment": f"FORMAL-ROBUST {exp}", "design_version": rd.DESIGN_VERSION,
             "model": fmod.FORMAL_MODEL_VERSION, "estimator": fmod.ESTIMATOR,
             "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
             "code_sha256": {p: rm.sha256_file(ROOT / p) for p in OWN_CODE},
             "design_doc": "formal_robust_design.py module docstring", "inits": rd.INITS,
             "num_iter": rd.ITER.get(exp, rd.ITER["C2R"]), "snapshots": rd.SNAPSHOTS if exp in ("C2R", "DIAG") else [],
             "kappa": rd.KAPPA, "s_max": rd.S_MAX, "match_tol": rd.MATCH_TOL,
             "information_unmatched_xsets": unmatched,
             "expected_fits": rd.PLANNED[exp], "cap": rd.CAPS.get(exp, rd.CAPS["DIAG"]), "total_cap": rd.CAPS["TOTAL"],
             "manifest_sha256": rm.manifest_sha(man),
             "analysis_plan": {"common": ANALYSIS_PLAN["common"],
                               exp: ANALYSIS_PLAN.get(exp, ANALYSIS_PLAN["C2R"] + " (post-hoc diagnostic)")},
             "tie_tol": rd.TIE_TOL, "workers": N_WORKERS,
             "failure_handling": "failed fits recorded with reason, never retried or dropped; STOP_DATA_HASH or "
                                 "an exception outside a fit stops the run",
             "stop_conditions": "data hash mismatch; code / protocol change; cap reached; disk < 5 GB; "
                                "> 10% failed fits in the first 80 (stopped for inspection)"}
    with open(pdir / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print(exp, "protocol sha256", rm.sha256_file(pdir / "protocol.json"), "fits", len(man), "unmatched", unmatched)


def load_protocol(out: Path, exp: str) -> dict:
    proto = json.loads((out / "protocol" / "protocol.json").read_text())
    for p, h in proto["code_sha256"].items():
        if rm.sha256_file(ROOT / p) != h:
            raise rm.Stop(f"code changed since freeze: {p}")
    if rm.manifest_sha(rd.manifest(exp)) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    return proto


# ------------------------------------------------------------------------------------------------ pilot
def _frozen(path: Path, fit_id: str) -> dict:
    with open(path, newline="") as f:
        return next(r for r in csv.DictReader(f) if r["fit_id"] == fit_id)


def _c2r_job(series, kt, rep, arm, k, t=0):
    return next(j for j in rd.manifest("C2R") if j["fit_id"] == f"C2R-{series}-a-KT{kt}-r{rep}-{arm}-k{k:02d}-t{t}")


PILOT_IDENTITY = [  # (tag, job, num_iter, snap_at, frozen csv, frozen fit_id, {our key: frozen key})
    ("plain10_vs_formal_C2", ("A", 3, 0, "COR-MU", 3), 10, (), FM_OUT / "c2" / "run" / "per_fit.csv",
     "C2-A-a-KT3-r0-A-COR-k03-t0"),
    ("snap10_vs_formal_C2", ("A", 3, 0, "COR-MU", 3), 12, (10,), FM_OUT / "c2" / "run" / "per_fit.csv",
     "C2-A-a-KT3-r0-A-COR-k03-t0"),
    ("snap10_vs_formal_C2_W1", ("A", 7, 1, "W-MU", 8), 12, (10,), FM_OUT / "c2" / "run" / "per_fit.csv",
     "C2-A-a-KT7-r1-A-W1-k08-t0"),
    ("snap10_vs_kexp2_COR_M0", ("A", 3, 0, "COR-M0", 4), 12, (10,), None, "A-a-KT3-r0-k04-t0"),
    ("snap10_vs_misspec_W3_M0", ("C", 7, 0, "W-M0", 8), 12, (10,), None, "MK-W3-C-a-KT7-r0-k08-t0"),
    ("plain10_vs_misspec_W3_M0", ("C", 7, 0, "W-M0", 8), 10, (), None, "MK-W3-C-a-KT7-r0-k08-t0"),
]
PILOT_SMOKE = [("B2", "B2-KT7-r0-MA-COR-t0"), ("B2", "B2-KT3-r0-MB-FG-t0"), ("B2", "B2-KT7-r0-B10-t0"),
               ("B2", "B2-KT3-r0-YO-t0"), ("B2", "B2-KT3-r0-P10-t0"), ("NS", "NS-n300-KT7-r0-MA-COR-t0"),
               ("NS", "NS-n75-KT3-r0-P10-FG-t0"), ("NS", "NS-n300-KT3-r0-YO-t0")]


def _pilot_identity(tag, spec, num_iter, snap_at, path, fid):
    import formal_main_design as fm
    job = dict(_c2r_job(*spec), fit_id=f"PILOT-{tag}")
    row = fit_c2r(job, None, None, num_iter, snap_at=snap_at or (10,) if num_iter > 10 else ())
    if path is None:
        path = (fm.KEXP2_DIR / "per_fit.csv") if fid.startswith("A-") else (fm.MISSPEC_DIR / "per_fit.csv")
    ref = _frozen(path, fid)
    key10 = "10"
    ours = {"Q_strict": row.get(f"Q_strict_{key10}"), "w0_hat": row.get(f"w0_{key10}"),
            "w_hat": row.get(f"w_{key10}")}
    if "C_Q" in ref:
        ours["C_Q"] = row.get(f"C_Q_{key10}")
    elif "BIC" in ref:
        ours["BIC"] = row.get(f"C_Q_{key10}")
    if ref.get("C_Lap") not in (None, ""):
        ours["C_Lap"] = row.get(f"C_Lap_{key10}")
    keys = [k for k in ours if ref.get(k) not in (None, "")]
    mism = [k for k in keys if float(ours[k]) != float(ref[k])]
    row.update(pilot_tag=tag, ref_fit_id=fid, ref_keys=";".join(keys), ref_identical=not mism,
               ref_mismatch=";".join(f"{k}:{ours[k]}!={ref[k]}" for k in mism))
    return row


def _pilot_smoke(exp, fid):
    job = next(j for j in rd.manifest(exp) if j["fit_id"] == fid)
    row = fit_zrec(dict(job, fit_id="PILOT-" + fid), None, None, PILOT_ITER)
    row["pilot_tag"] = f"smoke_{exp}"
    return row


def cmd_pilot() -> None:
    pdir = OUT / "pilot"
    pdir.mkdir(parents=True, exist_ok=False)
    n_tasks = len(PILOT_IDENTITY) + len(PILOT_SMOKE)
    if n_tasks > rd.CAPS["PILOT"]:
        raise rm.Stop("pilot cap")
    rows = []
    with ProcessPoolExecutor(N_WORKERS) as ex:
        futs = [ex.submit(_pilot_identity, *t) for t in PILOT_IDENTITY]
        futs += [ex.submit(_pilot_smoke, *t) for t in PILOT_SMOKE]
        for fu in as_completed(futs):
            r = fu.result()
            rows.append(r)
            print(r["pilot_tag"], r["fit_id"], r["status"], r["runtime_s"], r.get("ref_identical", ""),
                  str(r.get("ref_mismatch", ""))[:300], r["failure_reason"][:200], flush=True)
    fields = list(dict.fromkeys(FIELDS_C2R + FIELDS_ZFIT + ["pilot_tag", "ref_fit_id", "ref_keys", "ref_identical",
                                                            "ref_mismatch"]))
    rm.write_csv_new(pdir / "pilot.csv", sorted(rows, key=lambda r: r["fit_id"]), fields)
    with open(pdir / "pilot_info.json", "x") as f:
        json.dump({"git_head": rm._git("rev-parse", "HEAD"), "n_fits": len(rows), "pilot_iter_smoke": PILOT_ITER,
                   "note": "pilot fits are not results; identity rows compare the 10-iteration state (plain fit or "
                           "snapshot of a 12-iteration fit) with frozen records",
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)


# ------------------------------------------------------------------------------------------------ execute
def cmd_execute(exp: str, resume: bool) -> None:
    out = OUT / exp.lower()
    proto = load_protocol(out, exp)
    sha = rm.sha256_file(out / "protocol" / "protocol.json")
    appr = out / "protocol" / "APPROVAL.txt"
    if not appr.exists() or sha not in appr.read_text(encoding="utf-8"):
        raise rm.Stop("approval file missing or does not name the protocol SHA-256")
    rdir = out / "run"
    rdir.mkdir(exist_ok=True)
    pre = json.loads((out / "protocol" / "preflight.json").read_text())
    jobs = rd.manifest(exp)
    csv_path = rdir / "per_fit.csv"
    done = set()
    if csv_path.exists():
        if not resume:
            raise rm.Stop(f"{csv_path} exists; use --resume")
        with open(csv_path, newline="") as f:
            done = {r["fit_id"] for r in csv.DictReader(f)}
    todo = sorted([j for j in jobs if j["fit_id"] not in done],
                  key=lambda j: (-int(j.get("n", 150)), -int(j["k"]), j["fit_id"]))
    if recorded_fits() + len(todo) > rd.CAPS["TOTAL"] or len(jobs) > proto["cap"]:
        raise rm.Stop(f"cap: recorded {recorded_fits()} + {len(todo)} > {rd.CAPS['TOTAL']}")
    if not (rdir / "runinfo.json").exists():
        with open(rdir / "runinfo.json", "x") as f:
            json.dump({"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"),
                       "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                       "code_sha256": proto["code_sha256"], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "python": sys.version, "numpy": np.__version__, "workers": N_WORKERS}, f, indent=2)
    print(f"{len(done)} recorded, {len(todo)} to run", flush=True)
    (rdir / "states").mkdir(exist_ok=True)
    new = not csv_path.exists()
    n_fail = 0
    with open(csv_path, "a", newline="") as f, ProcessPoolExecutor(N_WORKERS) as ex:
        w = csv.DictWriter(f, fieldnames=fields_of(exp), lineterminator="\n", extrasaction="ignore")
        if new:
            w.writeheader()
        futs = {ex.submit(fit_any, j, str(rdir / "states"), pre[_pkey(j)]): j for j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            row = fu.result()
            w.writerow(row)
            f.flush()
            n_fail += row["status"] != "OK"
            print(f"[{i}/{len(todo)}] {row['fit_id']} {row['status']} {row['runtime_s']}s "
                  f"{row['failure_reason'][:80]}", flush=True)
            if row["status"] == "STOP_DATA_HASH":
                raise rm.Stop(row["fit_id"])
            if i == 80 and n_fail > 8:
                raise rm.Stop(f"{n_fail}/80 failed fits: stopped for inspection")
            if i % 50 == 0 and shutil.disk_usage(str(rdir)).free < 5e9:
                raise rm.Stop("disk < 5 GB")
    with open(rdir / "finished.json", "x") as f:
        json.dump({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "failed_fits": n_fail}, f)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "freeze":
        cmd_freeze(sys.argv[2])
    elif mode == "pilot":
        cmd_pilot()
    elif mode == "execute":
        cmd_execute(sys.argv[2], "--resume" in sys.argv)
    else:
        raise SystemExit(__doc__)
