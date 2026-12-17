"""MUX-EXT runner: ABL (block ablation), YD (Gaussian / Poisson Y), KSEL (K-selection pilot), ITER (80 iterations).

modes   freeze EXP ROOT | pilot ROOT | execute EXP ROOT [--resume] | analyze EXP ROOT
        ROOT = expfam/results/mu_x_extended_20261205 ; experiment directory = ROOT/<exp lower case>
Design: expfam/src/experimental/mu_x_ext_design.py.  Conventions as run_mux_het.py: a failed fit is a result
(recorded, never retried), write-once outputs, protocol + code hashes checked at execute, Human Gate approval
file must name the protocol SHA-256.  Budget: executing refuses to start if the recorded fits of all four
experiments + the pilot + this run would exceed FIT_CAP = 240.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.linalg import orthogonal_procrustes  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mux_comparison as rm  # noqa: E402  (helpers only: _git, sha256_file, manifest_sha, write_csv_new, Stop)

ROOT = rm.ROOT
import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import mu_x_ext_design as xd  # noqa: E402
import mu_x_hetero_design as hd  # noqa: E402

N_WORKERS = 8
FIT_CAP = 240
PILOT_ITER = 5
BOOT_B, BOOT_SEED = 10_000, 20_261_205
HET_DIR = ROOT / "expfam" / "results" / "mu_x_intercept_20261204" / "mux_het"
MUX_DIRS = {"P1": ROOT / "expfam" / "results" / "mu_x_intercept_20261204" / "mux",
            "P2": ROOT / "expfam" / "results" / "mu_x_intercept_20261204" / "mux_r2"}
OWN_CODE = ["expfam/src/experimental/model_dual_expfam_intercept.py",
            "expfam/src/experimental/em_runner_intercept.py",
            "expfam/src/experimental/em_runner.py",
            "expfam/src/experimental/model_dual_expfam_consistent.py",
            "expfam/src/experimental/model_dual_expfam_percolumn.py",
            "expfam/src/experimental/model_dual_expfam_masked.py",
            "expfam/src/experimental/objective_consistent_numerics.py",
            "expfam/src/experimental/eval_utils.py",
            "expfam/src/experimental/laplace_k_criterion.py",
            "expfam/src/experimental/laplace_k_criterion_v2.py",
            "expfam/src/experimental/fair_x_design.py",
            "expfam/src/experimental/k_exp2_design.py",
            "expfam/src/experimental/mu_x_design.py",
            "expfam/src/experimental/mu_x_design_r2.py",
            "expfam/src/experimental/mu_x_hetero_design.py",
            "expfam/src/experimental/mu_x_ext_design.py",
            "expfam/src/experimental/data_generator_canonical.py",
            "tools/research_audit/run_mux_comparison.py",
            "tools/research_audit/run_mux_ext.py"]
FIELDS = ["fit_id", "exp", "kind", "dataset_id", "series", "k_true", "rep", "k", "arm", "role", "columns",
          "family_y", "estimate_mu", "fix_x", "t", "num_iter", "data_seed", "init_seed", "mc_seed", "mask_seed",
          "source_fit_id", "status", "failure_reason", "rmse_c_mean", "rmse_u_mean", "rmse_c_last",
          "mu_rmse_bernoulli", "mu_rmse_poisson", "mu_rmse_gaussian", "mu_rmse_all",
          "F_rmse_bernoulli", "F_rmse_poisson", "F_rmse_gaussian", "F_fro", "mu_hat", "w0_hat", "w_hat",
          "sigma_y_hat", "heldout_logscore", "constant_logscore", "n_test_pairs", "Q_strict", "C_Q", "C_Q_with_mu",
          "num_params", "num_params_with_mu", "C_Lap", "C_Lap_with_mu", "C_Lap_status", "C_Lap_primary",
          "C_Lap_flag_multimodal", "C_Lap_seconds", "max_eta_x", "max_eta_y", "retry_count", "replacement_count",
          "seed_rescue_count", "q_rel_change_last", "mstep_q_decreases", "q_min_diff",
          "at40_rmse_c_mean", "at40_rmse_c_last", "at40_mu_hat", "at40_w0", "at40_w", "at40_q_rel_change",
          "at40_matches_frozen", "at40_mismatch", "x_hash", "y_hash", "runtime_s", "state_file", "state_sha256"]

ANALYSIS_PLAN = {
    "common": {"unit": "dataset (inits averaged where 2 inits)", "primary_metric": "rmse_c_mean (centred Procrustes "
               "RMSE of the MC-mean Z, rotation only)", "secondary": ["rmse_u_mean", "rmse_c_last"],
               "difference": "D = metric(first) - metric(second); RMSE: D > 0 => second better; log score: "
               "D > 0 => first better", "intervals": "95% percentile bootstrap over datasets (B=10000, seed "
               "20261205) AND 95% t interval over datasets; a direction is read only when the interval excludes 0; "
               "K-specific cells (n<=5) are read with the t interval", "failures": "a failed fit is never dropped "
               "silently: a dataset enters a contrast only through (dataset, init) pairs where both fits are OK; "
               "the number of incomplete datasets is reported", "exploratory": True},
    "ABL": {"contrasts": ["M5-M1", "M6-M1", "M7-M1", "M8-M1", "M5-M4"], "comparators": "M1..M4 = frozen MUX-HET "
            "fits (read only)", "heldout": "M5 vs M1 (frozen HET held-out, same mask, init 0)", "cells": "K_TRUE 3, "
            "7, pooled (10 datasets)", "also": "per-block mu / F RMSE (F after the Procrustes rotation of Z), init "
            "spread, Q diagnostics; DERIVED information shares are descriptive and NOT a contribution share"},
    "YD": {"contrasts": ["Y2-Y1", "Y3-Y1", "Y3-Y2"], "heldout": ["Y1-Y2", "Y1-Y3"], "cells": "within each Y family: "
           "K_TRUE 3, 7, pooled (6 datasets)", "never": "log scores are not compared across Y families",
           "also": "mu RMSE per block, sigma_y_hat (Gaussian Y), Q diagnostics, max eta"},
    "KSEL": {"criteria": ["C_Q = -2 Q_strict + p ln n (not Schwarz BIC)", "C_Lap v2"], "selection": "per dataset "
             "and arm: argmin over the 3 candidate K, each criterion separately; both always reported",
             "outcomes": "correct / under / over per criterion and arm; mu vs no-mu agreement; C_Q vs C_Lap "
             "agreement; RMSE at K = K_TRUE (A vs B)", "note": "the d intercept parameters do not depend on K, "
             "so they cannot change the K ranking (DERIVED); 8 datasets per arm: no performance claim"},
    "ITER": {"rule": xd.IT_RULE, "checks": "iteration-40 state of the 80-iteration run vs the frozen 40-iteration "
             "record (rmse_c_mean, rmse_c_last, mu_hat, w0, w, q_rel_change_last; exact equality)",
             "contrasts": "D-B at 40 (frozen) and at 80 per dataset (4 datasets per series)", "also": "RMSE, mu, "
             "F norm, Q change between 40 and 80; q_rel_change_last at 80 (no convergence claim)"},
}


def exp_dir(root: Path, exp: str) -> Path:
    return root / exp.lower()


# ------------------------------------------------------------------------------------------------ data
_CACHE: dict = {}


def dataset(job: dict) -> dict:
    key = (job["exp"], job["dataset_id"], job.get("source_phase", ""))
    if key in _CACHE:
        return _CACHE[key]
    kt, rep = int(job["k_true"]), int(job["rep"])
    if job["exp"] == "ABL":
        d = hd.generate(kt, rep, hd.calibration(kt))
    elif job["exp"] == "YD":
        d = xd.yd_generate(job["family_y"], kt, rep)
    elif job["exp"] == "KSEL":
        d = xd.ks_generate(job["series"], kt, rep)
    else:
        d = xd.it_generate(job)
    _CACHE.clear()
    _CACHE[key] = d
    return d


def x_used(job: dict, d: dict) -> tuple[np.ndarray, list[int]]:
    cols = [int(c) for c in str(job["columns"]).split(";")] if job.get("columns") else list(range(d["X"].shape[1]))
    return d["X"][:, cols], cols


def fit_config(job: dict, cols: list[int]) -> dict:
    if job["exp"] == "ABL":
        return dict(family_x="gaussian", family_x_list=[hd.FAMILIES[c] for c in cols])
    if job["exp"] == "YD":
        m = xd.YD_MODELS[job["arm"]]
        return dict(family_x="gaussian", family_x_list=m["family_x_list"])
    return dict(family_x=job["fit_family_x"], family_x_list=None)


def needs_mask(job: dict) -> bool:
    return job["exp"] == "YD" or job["kind"] == "heldout"


def run_fit(X, Y, job, cols, train_mask, num_iter=None):
    import em_runner_intercept as eri
    cfg = fit_config(job, cols)
    return eri.run_em_intercept(
        X, Y, cfg["family_x"], job["family_y"], int(job["k"]), estimate_mu=bool(job["estimate_mu"]),
        family_x_list=cfg["family_x_list"], fix_x=bool(job["fix_x"]), L=xd.L_MC,
        num_iter=int(num_iter or job["num_iter"]), numerics_mode="consistent", failure_policy="fail_fast",
        init_seed=int(job["init_seed"]), mc_seed=int(job["mc_seed"]), compute_strict_Q=True,
        mstep_q_diagnostic=True, train_mask=train_mask)


class _Capture:
    """Record the state after iteration `at` of an EM run without changing any computation (ITER only).
    Wraps calc_sigma (called once per iteration right after calc_F), calc_w0 and calc_w of the intercept classes
    for the duration of one fit."""

    def __init__(self, at: int):
        self.at, self.n, self.snap = at, defaultdict(int), {}

    def __enter__(self):
        import model_dual_expfam_intercept as mi
        self.saved = []
        cap = self

        def wrap(cls, name):
            orig = getattr(cls, name)

            def f(self_, *a, **k):
                out = orig(self_, *a, **k)
                cap.n[(cls.__name__, name)] += 1
                if cap.n[(cls.__name__, name)] == cap.at:
                    if name == "calc_sigma":
                        cap.snap.update(Z_samples=np.array(a[1]).copy(), F=np.array(a[2]).copy(),
                                        mu=np.array(self_.params["mu"]).copy())
                    else:
                        cap.snap[name] = float(out)
                return out
            self.saved.append((cls, name, cls.__dict__.get(name)))
            setattr(cls, name, f)
        for cls in (mi.DualExpFamLSMInterceptConsistent, mi.DualExpFamLSMPerColumnInterceptConsistent):
            for name in ("calc_sigma", "calc_w0", "calc_w"):
                wrap(cls, name)
        return self

    def __exit__(self, *exc):
        for cls, name, old in self.saved:
            if old is None:
                delattr(cls, name)
            else:
                setattr(cls, name, old)


def block_errors(job, r, d, cols) -> dict:
    out = {}
    if int(job["k"]) != int(job["k_true"]):
        return out
    mu_hat, F_hat = np.asarray(r["mu"]), np.asarray(r["F"])
    mu_true, F_true = d["mu"][cols], d["F"][cols]
    out["mu_rmse_all"] = repr(float(np.sqrt(np.mean((mu_hat - mu_true) ** 2)))) if job["estimate_mu"] else ""
    if job["exp"] not in ("ABL", "YD"):
        return out
    R, _ = orthogonal_procrustes(r["Z_samples"].mean(axis=2), d["Z"])
    Fr = F_hat @ R
    fams = [hd.FAMILIES[c] for c in cols]
    gaussian_fit = job["exp"] == "YD" and job["arm"] == "Y2"
    for fam in ("bernoulli", "poisson", "gaussian"):
        idx = [i for i, f in enumerate(fams) if f == fam]
        if not idx:
            continue
        if not job["fix_x"]:
            out[f"F_rmse_{fam}"] = repr(float(np.sqrt(np.mean((Fr[idx] - F_true[idx]) ** 2))))
        if job["estimate_mu"] and (not gaussian_fit or fam == "gaussian"):
            out[f"mu_rmse_{fam}"] = repr(float(np.sqrt(np.mean((mu_hat[idx] - mu_true[idx]) ** 2))))
    return out


def frozen_row(job: dict) -> dict | None:
    if job["exp"] != "ITER":
        return None
    with open(MUX_DIRS[job["source_phase"]] / "run" / "per_fit.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["fit_id"] == job["source_fit_id"]:
                return r
    return None


def fit_one(job: dict, state_dir: str | None, expected: dict | None, num_iter: int | None = None,
            y_override=None, capture_at: int | None = None) -> dict:
    t0 = time.perf_counter()
    row = {k: job.get(k, "") for k in FIELDS}
    if num_iter:
        row["num_iter"] = num_iter
    d = dataset(job)
    X, cols = x_used(job, d)
    Y = d["Y"] if y_override is None else y_override
    row.update(x_hash=kd.array_hash(X), y_hash=kd.array_hash(d["Y"]))
    if expected and (row["x_hash"], row["y_hash"]) != (expected["x_hash"], expected["y_hash"]):
        row.update(status="STOP_DATA_HASH", failure_reason="data differ from the frozen preflight")
        return row
    test = fd.test_mask(int(job["data_seed"])) if needs_mask(job) else None
    if test is not None:
        row["n_test_pairs"] = int(np.triu(test, 1).sum())
    cap_at = capture_at or (xd.IT_CAPTURE if job["exp"] == "ITER" else None)
    try:
        if cap_at:
            with _Capture(cap_at) as cap:
                r = run_fit(X, Y, job, cols, None if test is None else fd.train_mask_from_test(test), num_iter)
        else:
            cap = None
            r = run_fit(X, Y, job, cols, None if test is None else fd.train_mask_from_test(test), num_iter)
        bad = [f"{k}={r.get(k)}" for k in ("retry_count", "replacement_count", "seed_rescue_count", "nan_count")
               if int(r.get(k, 0) or 0)]
        if r.get("q_bic_failed") or not np.isfinite(float(r["Q_strict"])):
            bad.append("Q_strict not computed")
        for key in ("Z_samples", "F", "w0", "w", "mu", "sigma"):
            if not np.all(np.isfinite(np.asarray(r[key], float))):
                bad.append(f"non-finite {key}")
        hist = r.get("mstep_q_history") or []
        qa = [h["q_after"] for h in hist]
        qd = [h["q_diff"] for h in hist]
        k, kt = int(job["k"]), int(job["k_true"])
        zm = r["Z_samples"].mean(axis=2)
        eta_x = r["Z_est"] @ np.asarray(r["F"]).T + np.asarray(r["mu"])
        eta_y = float(r["w0"]) + float(r["w"]) * (r["Z_est"] @ r["Z_est"].T)
        d_cols = len(cols)
        row.update(status="OK" if not bad else "FAILED", failure_reason="; ".join(bad),
                   mu_hat=json.dumps([float(v) for v in r["mu"]]), w0_hat=repr(float(r["w0"])),
                   w_hat=repr(float(r["w"])), F_fro=repr(float(np.linalg.norm(r["F"]))),
                   sigma_y_hat=repr(float(r.get("sigma_y_est", ""))) if job["family_y"] == "gaussian" else "",
                   Q_strict=repr(float(r["Q_strict"])), C_Q=repr(float(r["bic"])),
                   C_Q_with_mu=repr(float(r["bic_with_mu"])), num_params=r.get("num_params", ""),
                   num_params_with_mu=r.get("num_params_with_mu", ""),
                   max_eta_x=repr(float(np.max(eta_x))) if not job["fix_x"] else "",
                   max_eta_y=repr(float(np.max(eta_y))), retry_count=r.get("retry_count", ""),
                   replacement_count=r.get("replacement_count", ""), seed_rescue_count=r.get("seed_rescue_count", ""),
                   q_rel_change_last=repr(abs(qa[-1] - qa[-2]) / abs(qa[-2])) if len(qa) > 1 and qa[-2] else "",
                   mstep_q_decreases=sum(bool(h["decreased"]) for h in hist),
                   q_min_diff=repr(float(min(qd))) if qd else "")
        if k == kt:
            row.update(rmse_c_mean=repr(fd.procrustes_rmse(zm, d["Z"], True)),
                       rmse_u_mean=repr(fd.procrustes_rmse(zm, d["Z"], False)),
                       rmse_c_last=repr(fd.procrustes_rmse(r["Z_est"], d["Z"], True)))
        row.update(block_errors(job, r, d, cols))
        if test is not None:
            fy = job["family_y"]
            if fy == "bernoulli":
                hs = fd.heldout_bernoulli_logscore(d["Y"], test, r["Z_samples"], float(r["w0"]), float(r["w"]))
                cs = fd.constant_logscore(d["Y"], test)
            elif fy == "gaussian":
                hs = xd.heldout_gaussian_logscore(d["Y"], test, r["Z_samples"], float(r["w0"]), float(r["w"]),
                                                  float(r["sigma_y_est"]))
                cs = xd.constant_logscore_y(fy, d["Y"], test)
            else:
                hs = xd.heldout_poisson_logscore(d["Y"], test, r["Z_samples"], float(r["w0"]), float(r["w"]))
                cs = xd.constant_logscore_y(fy, d["Y"], test)
            row.update(heldout_logscore=repr(float(hs)), constant_logscore=repr(float(cs)))
        if job["exp"] == "KSEL" and not bad:
            import laplace_k_criterion as lk
            import laplace_k_criterion_v2 as v2
            t1 = time.perf_counter()
            try:
                dK = lk.loading_parameter_count(k, d_cols)
                c = v2.evaluate(r["model"], X, d["Y"], {"Z_last": np.array(r["Z_est"], float),
                                                       "Z_mean": np.array(zm, float)}, d_K=dK, N=xd.N)
                extra = d_cols * math.log(xd.N) if job["estimate_mu"] else 0.0
                row.update(C_Lap=repr(float(c["C_Lap"])), C_Lap_with_mu=repr(float(c["C_Lap"]) + extra),
                           C_Lap_status=c["status"], C_Lap_primary=c.get("primary_start") or "",
                           C_Lap_flag_multimodal=c.get("flag_multimodal", ""))
            except Exception as exc:
                row.update(C_Lap_status="ERROR", C_Lap_primary=f"{type(exc).__name__}: {str(exc)[:200]}")
            row["C_Lap_seconds"] = round(time.perf_counter() - t1, 2)
        if cap is not None and cap.snap:
            s = cap.snap
            zm40 = s["Z_samples"].mean(axis=2)
            q40 = abs(qa[cap_at - 1] - qa[cap_at - 2]) / abs(qa[cap_at - 2])
            row.update(at40_rmse_c_mean=repr(fd.procrustes_rmse(zm40, d["Z"], True)),
                       at40_rmse_c_last=repr(fd.procrustes_rmse(s["Z_samples"][:, :, -1], d["Z"], True)),
                       at40_mu_hat=json.dumps([float(v) for v in s["mu"]]), at40_w0=repr(s.get("calc_w0")),
                       at40_w=repr(s.get("calc_w")), at40_q_rel_change=repr(q40))
            fr = frozen_row(job)
            if fr is not None:
                mism = [k2 for k1, k2 in (("at40_rmse_c_mean", "rmse_c_mean"), ("at40_rmse_c_last", "rmse_c_last"),
                                          ("at40_w0", "w0_hat"), ("at40_w", "w_hat"),
                                          ("at40_q_rel_change", "q_rel_change_last"))
                        if row[k1] != fr[k2]]
                if json.loads(row["at40_mu_hat"]) != [float(v) for v in json.loads(fr["mu_hat"])]:
                    mism.append("mu_hat")
                row.update(at40_matches_frozen=not mism, at40_mismatch=";".join(mism))
        if state_dir and not bad:
            sp = Path(state_dir) / f"{job['fit_id']}.npz"
            extra_state = {}
            if cap is not None and cap.snap:
                extra_state = dict(at40_Z_samples=cap.snap["Z_samples"], at40_F=cap.snap["F"], at40_mu=cap.snap["mu"])
            with open(sp, "xb") as f:
                np.savez_compressed(f, Z_samples=r["Z_samples"], Z_est=r["Z_est"], F=r["F"], sigma=r["sigma"],
                                    mu=r["mu"], w0=r["w0"], w=r["w"], sigma_y=float(r.get("sigma_y_est", np.nan)),
                                    q_after=np.array(qa, float),
                                    q_before=np.array([h["q_before"] for h in hist], float), **extra_state)
            row.update(state_file=sp.name, state_sha256=rm.sha256_file(sp))
    except Exception as exc:
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {exc}"[:500])
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


# ------------------------------------------------------------------------------------------------ freeze
def preflight(exp: str) -> list[dict]:
    seen, out = set(), []
    for j in xd.MANIFESTS[exp]():
        key = (j["dataset_id"], j.get("source_phase", ""))
        if key in seen:
            continue
        seen.add(key)
        d = dataset(j)
        X, _ = d["X"], None
        rec = {"dataset_id": j["dataset_id"], "source_phase": j.get("source_phase", ""), "data_seed": j["data_seed"],
               "x_hash_full": kd.array_hash(X), "y_hash": kd.array_hash(d["Y"]), "z_hash": kd.array_hash(d["Z"])}
        if exp == "YD":
            bad = xd.yd_check(j["family_y"], X, d["Y"])
            yu = d["Y"][np.triu_indices(xd.N, 1)]
            rec.update(check=bad, y_mean=float(yu.mean()), y_sd=float(yu.std()), y_max=float(yu.max()),
                       eta_y_min=d["eta_y_min"], eta_y_max=d["eta_y_max"], w=d["w"], w0=d["w0"],
                       x_max_poisson=float(X[:, 5:10].max()), info_share_true=hd.x_information_share(d["F"], d["eta_x"]))
            if bad:
                raise rm.Stop(f"{j['dataset_id']}: {bad}")
        if exp in ("ABL", "ITER"):                   # must be the frozen data of MUX-HET / MUX / MUX-R2
            src = HET_DIR if exp == "ABL" else MUX_DIRS[j["source_phase"]]
            pre = {p["dataset_id"]: p for p in json.loads((src / "protocol" / "preflight.json").read_text())["datasets"]}
            p = pre[j["dataset_id"]]
            if (rec["x_hash_full"], rec["y_hash"]) != (p["x_hash"], p["y_hash"]):
                raise rm.Stop(f"{j['dataset_id']}: regenerated data differ from the frozen preflight of {src.name}")
            rec["matches_frozen_preflight"] = str(src.relative_to(ROOT)).replace("\\", "/")
        out.append(rec)
    return out


def expected_hashes(exp: str, pre: list[dict]) -> dict:
    """fit_id -> {x_hash (of the columns used), y_hash}."""
    by = {(p["dataset_id"], p["source_phase"]): p for p in pre}
    out = {}
    for j in xd.MANIFESTS[exp]():
        d = dataset(j)
        X, _ = x_used(j, d)
        p = by[(j["dataset_id"], j.get("source_phase", ""))]
        if kd.array_hash(d["X"]) != p["x_hash_full"]:
            raise rm.Stop(f"{j['fit_id']}: data drift")
        out[j["fit_id"]] = {"x_hash": kd.array_hash(X), "y_hash": p["y_hash"]}
    return out


def cmd_freeze(exp: str, root: Path) -> None:
    out = exp_dir(root, exp)
    pdir = out / "protocol"
    pdir.mkdir(parents=True, exist_ok=False)
    man = xd.MANIFESTS[exp]()
    if len({j["fit_id"] for j in man}) != len(man) or len(man) != xd.EXPECTED[exp]:
        raise rm.Stop("manifest size / duplicate ids")
    pre = preflight(exp)
    exp_h = expected_hashes(exp, pre)
    rm.write_csv_new(pdir / "manifest.csv", man, list(dict.fromkeys(k for j in man for k in j)))
    with open(pdir / "preflight.json", "x") as f:
        json.dump({"datasets": pre, "expected_hashes": exp_h}, f, indent=2)
    design = {"ABL": {"models": xd.ABL_MODELS, "columns": {m: xd.abl_columns(m) for m in xd.ABL_MODELS},
                      "heldout_models": xd.ABL_HELDOUT_MODELS, "data": "MUX-HET (hd.generate), frozen preflight"},
              "YD": {"y_families": xd.YD_FAMILIES, "k_trues": xd.YD_K_TRUES, "reps": xd.YD_REPS,
                     "seed_base": xd.YD_SEED_BASE, "y_rule": {fy: {"kexp2_series": xd.YD_SERIES_RULE[fy],
                                                                  "w": {k: xd.yd_w(fy, k) for k in xd.YD_K_TRUES},
                                                                  "w0": {k: xd.yd_w0(fy, k) for k in xd.YD_K_TRUES}}
                                                             for fy in xd.YD_FAMILIES},
                     "sigma_y_true": xd.YD_SIGMA_Y, "sigma_y_fit": "existing masked M-step MLE, init = train-pair SD",
                     "x_rule": "MUX-HET block design", "models": xd.YD_MODELS, "test_fraction": fd.TEST_FRACTION,
                     "all_fits_masked": True},
              "KSEL": {"series": xd.KS_SERIES, "k_candidates": xd.KS_K_CAND, "reps": xd.KS_REPS, "arms": xd.KS_ARMS,
                       "seed_base": xd.KS_SEED_BASE, "init": xd.KS_INIT, "clap": "laplace_k_criterion_v2 DEFAULTS, "
                       "starts Z_last (=Z_est) and Z_mean; d_K = Kd - K(K-1)/2; C_Lap_with_mu adds d ln n"},
              "ITER": {"rule": xd.IT_RULE, "budget": xd.IT_BUDGET, "capture_at": xd.IT_CAPTURE}}[exp]
    proto = {"experiment": f"MUX-EXT {exp}", "design_version": xd.DESIGN_VERSION,
             "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
             "code_sha256": {p: rm.sha256_file(ROOT / p) for p in OWN_CODE},
             "common": {"n": xd.N, "L": xd.L_MC, "budget": xd.BUDGET, "inits": xd.INITS, "numerics": "consistent",
                        "failure_policy": "fail_fast"},
             "design": design, "expected_fits": xd.EXPECTED[exp], "fit_cap_all_new_runs": FIT_CAP,
             "manifest_sha256": rm.manifest_sha(man), "analysis_plan": {"common": ANALYSIS_PLAN["common"],
                                                                       exp: ANALYSIS_PLAN[exp]},
             "workers": N_WORKERS}
    with open(pdir / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print(exp, "protocol sha256", rm.sha256_file(pdir / "protocol.json"))


def load_protocol(out: Path, exp: str) -> dict:
    proto = json.loads((out / "protocol" / "protocol.json").read_text())
    for p, h in proto["code_sha256"].items():
        if rm.sha256_file(ROOT / p) != h:
            raise rm.Stop(f"code changed since freeze: {p}")
    if rm.manifest_sha(xd.MANIFESTS[exp]()) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    return proto


# ------------------------------------------------------------------------------------------------ budget
def recorded_fits(root: Path) -> int:
    n = 0
    for sub in ("abl", "yd", "ksel", "iter"):
        p = root / sub / "run" / "per_fit.csv"
        if p.exists():
            with open(p, newline="") as f:
                n += sum(1 for _ in csv.DictReader(f))
    p = root / "pilot" / "pilot.csv"
    if p.exists():
        with open(p, newline="") as f:
            n += sum(1 for _ in csv.DictReader(f))
    return n


# ------------------------------------------------------------------------------------------------ pilot
def pilot_jobs() -> list[tuple[str, dict, dict]]:
    """(tag, job, options).  10 fits, PILOT_ITER iterations, not results."""
    abl = {j["fit_id"]: j for j in xd.abl_manifest()}
    yd = {j["fit_id"]: j for j in xd.yd_manifest()}
    ks = {j["fit_id"]: j for j in xd.ks_manifest()}
    it = {j["fit_id"]: j for j in xd.it_manifest()}
    return [("abl_main", abl["MAM-KT7-r0-M5-t0"], {}), ("abl_heldout", abl["MAH-KT7-r0-M5-t0"], {}),
            ("yd_gauss_Y1", yd["MYM-G-KT7-r0-Y1-t0"], {}), ("yd_pois_Y1", yd["MYM-P-KT7-r0-Y1-t0"], {}),
            ("yd_gauss_Y3", yd["MYM-G-KT7-r0-Y3-t0"], {}),
            ("leak_gauss_Y2", yd["MYM-G-KT3-r0-Y2-t0"], {}), ("leak_gauss_Y2_flipped", yd["MYM-G-KT3-r0-Y2-t0"],
                                                               {"flip": True}),
            ("ksel_K9_mu", ks["MKM-BB-KT7-r0-K9-B"], {}),
            ("iter_capture_3_of_6", it["MIT-MXM-PB-KT3-r0-B-t0"], {"num_iter": 6, "capture_at": 3}),
            ("iter_plain_3", it["MIT-MXM-PB-KT3-r0-B-t0"], {"num_iter": 3})]


def _pilot_one(tag, job, opt):
    job = dict(job, fit_id=f"{job['fit_id']}-pilot-{tag}")
    if job["exp"] == "ITER":
        job["exp"] = "ITER_PILOT"                   # no frozen comparison inside the pilot
        job_d = dict(job, exp="ITER")
    else:
        job_d = job
    n_it = opt.get("num_iter", PILOT_ITER)
    y = None
    if opt.get("flip"):
        d = dataset(job_d)
        test = fd.test_mask(int(job["data_seed"]))
        y = d["Y"].copy()
        y[test] = y[test] + 7.0
    if job["exp"] == "ITER_PILOT":
        job = job_d
    row = fit_one(job, None, None, num_iter=n_it, y_override=y, capture_at=opt.get("capture_at"))
    return tag, row


def cmd_pilot(root: Path) -> None:
    out = root / "pilot"
    out.mkdir(parents=True, exist_ok=False)
    jobs = pilot_jobs()
    if recorded_fits(root) + len(jobs) > FIT_CAP:
        raise rm.Stop("fit cap")
    t0 = time.time()
    with ProcessPoolExecutor(N_WORKERS) as ex:
        res = dict(f.result() for f in [ex.submit(_pilot_one, *j) for j in jobs])
    rows = [dict(r, pilot_tag=tag) for tag, r in res.items()]
    rm.write_csv_new(out / "pilot.csv", rows, ["pilot_tag"] + FIELDS)
    leak_keys = ["mu_hat", "w0_hat", "w_hat", "sigma_y_hat", "F_fro", "Q_strict"]
    a, b = res["leak_gauss_Y2"], res["leak_gauss_Y2_flipped"]
    cap, plain = res["iter_capture_3_of_6"], res["iter_plain_3"]
    summary = {
        "fits": len(rows), "elapsed_s": round(time.time() - t0, 1),
        "status": {t: [r["status"], r["failure_reason"], r["mstep_q_decreases"], r["runtime_s"]] for t, r in res.items()},
        "leak_check_gaussian_y": {k: a[k] == b[k] for k in leak_keys},
        "no_leakage": all(a[k] == b[k] for k in leak_keys) and a["status"] == "OK",
        "capture_check": {"rmse_c_mean": cap["at40_rmse_c_mean"] == plain["rmse_c_mean"],
                          "rmse_c_last": cap["at40_rmse_c_last"] == plain["rmse_c_last"],
                          "mu": cap["at40_mu_hat"] == plain["mu_hat"], "w0": cap["at40_w0"] == plain["w0_hat"],
                          "w": cap["at40_w"] == plain["w_hat"]},
        "ksel_clap": [res["ksel_K9_mu"][k] for k in ("C_Lap_status", "C_Lap", "C_Lap_seconds", "C_Q")],
        "git_head": rm._git("rev-parse", "HEAD")}
    summary["capture_identical"] = all(summary["capture_check"].values())
    with open(out / "pilot_summary.json", "x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


# ------------------------------------------------------------------------------------------------ execute
def cmd_execute(exp: str, root: Path, resume: bool) -> None:
    out = exp_dir(root, exp)
    proto = load_protocol(out, exp)
    sha = rm.sha256_file(out / "protocol" / "protocol.json")
    appr = out / "protocol" / "APPROVED_BY_RESEARCHER.txt"
    if not appr.exists() or sha not in appr.read_text(encoding="utf-8"):
        raise rm.Stop("Human Gate: protocol not approved")
    rdir = out / "run"
    rdir.mkdir(exist_ok=True)
    pre = json.loads((out / "protocol" / "preflight.json").read_text())
    expected = pre["expected_hashes"]
    jobs = xd.MANIFESTS[exp]()
    csv_path = rdir / "per_fit.csv"
    done = set()
    if csv_path.exists():
        if not resume:
            raise rm.Stop(f"{csv_path} exists; use --resume")
        with open(csv_path, newline="") as f:
            done = {r["fit_id"] for r in csv.DictReader(f)}
    todo = sorted([j for j in jobs if j["fit_id"] not in done], key=lambda j: -int(j["k"]))
    if recorded_fits(root) + len(todo) > FIT_CAP:
        raise rm.Stop(f"fit cap {FIT_CAP}: recorded {recorded_fits(root)} + {len(todo)}")
    if not (rdir / "runinfo.json").exists():
        with open(rdir / "runinfo.json", "x") as f:
            json.dump({"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"),
                       "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                       "code_sha256": proto["code_sha256"], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "python": sys.version, "numpy": np.__version__, "workers": N_WORKERS}, f, indent=2)
    print(f"{len(done)} recorded, {len(todo)} to run", flush=True)
    (rdir / "states").mkdir(exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f, ProcessPoolExecutor(N_WORKERS) as ex:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
        if new:
            w.writeheader()
        futs = {ex.submit(fit_one, j, str(rdir / "states"), expected[j["fit_id"]]): j for j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            row = fu.result()
            w.writerow(row)
            f.flush()
            print(f"[{i}/{len(todo)}] {row['fit_id']} {row['status']} {row['runtime_s']}s {row['failure_reason'][:80]}",
                  flush=True)
            if row["status"] == "STOP_DATA_HASH":
                raise rm.Stop(row["fit_id"])
    with open(rdir / "finished.json", "x") as f:
        json.dump({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f)


# ------------------------------------------------------------------------------------------------ analyze
def read_csv(p: Path) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def boot_ci(d: np.ndarray) -> tuple[float, float]:
    m = np.random.default_rng(BOOT_SEED).choice(d, size=(BOOT_B, len(d)), replace=True).mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def t_ci(d: np.ndarray) -> tuple[float, float]:
    if len(d) < 2:
        return float("nan"), float("nan")
    se = d.std(ddof=1) / math.sqrt(len(d))
    q = stats.t.ppf(0.975, len(d) - 1)
    return float(d.mean() - q * se), float(d.mean() + q * se)


def reading(metric: str, lo: float, hi: float, first: str, second: str) -> str:
    """Correct direction.  RMSE: lower is better, D = first - second > 0 => SECOND better.
    log score: higher is better, D > 0 => FIRST better."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    lower_better = metric.startswith("rmse")
    if lo > 0:
        return f"{second} better" if lower_better else f"{first} better"
    if hi < 0:
        return f"{first} better" if lower_better else f"{second} better"
    return "no clear difference"


def contrast(rows: list[dict], first: str, second: str, metric: str, cell: str, sel) -> tuple[dict, list[dict]]:
    v = defaultdict(dict)
    for r in rows:
        if sel(r) and r["arm"] in (first, second):
            v[(r["dataset_id"], r["arm"])][str(r["t"])] = (r["status"], r.get(metric, ""))
    per, D, A, B, inc = [], [], [], [], 0
    for did in sorted({k[0] for k in v}):
        f, s = v.get((did, first), {}), v.get((did, second), {})
        ts = [t for t in sorted(set(f) & set(s)) if f[t][0] == "OK" and s[t][0] == "OK" and f[t][1] != "" and s[t][1] != ""]
        if not ts:
            inc += 1
            per.append(dict(dataset_id=did, contrast=f"{first}-{second}", metric=metric, cell=cell, status="INCOMPLETE"))
            continue
        a = float(np.mean([float(f[t][1]) for t in ts]))
        b = float(np.mean([float(s[t][1]) for t in ts]))
        D.append(a - b)
        A.append(a)
        B.append(b)
        per.append(dict(dataset_id=did, contrast=f"{first}-{second}", metric=metric, cell=cell, status="OK",
                        n_inits=len(ts), first=a, second=b, D=a - b))
    Da = np.array(D)
    lo, hi = boot_ci(Da) if len(Da) > 1 else (float("nan"), float("nan"))
    tl, th = t_ci(Da)
    lower_better = metric.startswith("rmse")
    summ = dict(cell=cell, first=first, second=second, metric=metric, n=len(Da), incomplete=inc,
                mean_first=float(np.mean(A)) if A else "", mean_second=float(np.mean(B)) if B else "",
                mean_D=float(Da.mean()) if len(Da) else "", median_D=float(np.median(Da)) if len(Da) else "",
                ratio=float(np.mean(A) / np.mean(B)) if A else "",
                n_first_better=int((Da < 0).sum()) if lower_better else int((Da > 0).sum()),
                n_second_better=int((Da > 0).sum()) if lower_better else int((Da < 0).sum()),
                boot_lo=lo, boot_hi=hi, t_lo=tl, t_hi=th, reading_boot=reading(metric, lo, hi, first, second),
                reading_t=reading(metric, tl, th, first, second))
    return summ, per


def init_spread(rows: list[dict], metric: str) -> list[dict]:
    v = defaultdict(dict)
    for r in rows:
        if r["status"] == "OK" and r.get(metric, "") != "":
            v[(r["arm"], r["k_true"], r.get("family_y", ""), r["dataset_id"])][str(r["t"])] = float(r[metric])
    agg = defaultdict(list)
    for (arm, kt, fy, _), tv in v.items():
        if "0" in tv and "1" in tv:
            agg[(arm, kt, fy)].append(abs(tv["0"] - tv["1"]))
    return [dict(arm=a, k_true=k, family_y=fy, metric=metric, n=len(x), mean_abs_t0_t1=float(np.mean(x)),
                 max_abs_t0_t1=float(np.max(x))) for (a, k, fy), x in sorted(agg.items())]


def qdiag(rows: list[dict]) -> list[dict]:
    agg = defaultdict(list)
    for r in rows:
        agg[(r["arm"], r["k_true"], r.get("family_y", ""))].append(r)
    out = []
    for (arm, kt, fy), rs in sorted(agg.items()):
        ok = [r for r in rs if r["status"] == "OK"]
        q = [float(r["q_rel_change_last"]) for r in ok if r["q_rel_change_last"]]
        ex = [float(r["max_eta_x"]) for r in ok if r["max_eta_x"]]
        out.append(dict(arm=arm, k_true=kt, family_y=fy, fits=len(rs), ok=len(ok),
                        failed=len(rs) - len(ok), mstep_q_decreases=sum(int(r["mstep_q_decreases"] or 0) for r in ok),
                        q_min_diff=min((float(r["q_min_diff"]) for r in ok if r["q_min_diff"]), default=""),
                        q_rel_change_last_median=float(np.median(q)) if q else "",
                        q_rel_change_last_max=float(np.max(q)) if q else "", max_eta_x=max(ex) if ex else "",
                        mean_F_fro=float(np.mean([float(r["F_fro"]) for r in ok])) if ok else ""))
    return out


def summarise_cols(rows, cols, keys=("arm", "k_true", "family_y")) -> list[dict]:
    agg = defaultdict(list)
    for r in rows:
        if r["status"] == "OK":
            agg[tuple(r.get(k, "") for k in keys)].append(r)
    out = []
    for key, rs in sorted(agg.items()):
        rec = dict(zip(keys, key), n_fits=len(rs))
        for c in cols:
            v = [float(r[c]) for r in rs if r.get(c, "") not in ("", None)]
            rec[c] = float(np.mean(v)) if v else ""
        out.append(rec)
    return out


def cmd_analyze(exp: str, root: Path) -> None:
    out = exp_dir(root, exp)
    load_protocol(out, exp)
    rdir, adir = out / "run", out / "analysis"
    adir.mkdir(exist_ok=False)
    rows = read_csv(rdir / "per_fit.csv")
    summ, per = [], []

    def add(rs, first, second, metric, cell, sel):
        s, p = contrast(rs, first, second, metric, cell, sel)
        summ.append(s)
        per.extend(p)

    if exp == "ABL":
        het = read_csv(HET_DIR / "run" / "per_fit.csv")
        het_held = read_csv(HET_DIR / "run" / "heldout.csv")
        main = [r for r in rows if r["kind"] == "main"] + het
        held = [r for r in rows if r["kind"] == "heldout"] + [dict(r, t="0") for r in het_held]
        for metric in ("rmse_c_mean", "rmse_u_mean", "rmse_c_last"):
            for first, second in (("M5", "M1"), ("M6", "M1"), ("M7", "M1"), ("M8", "M1"), ("M5", "M4")):
                for kt in ("3", "7", "pooled"):
                    add(main, first, second, metric, f"K{kt}", lambda r, k=kt: k == "pooled" or r["k_true"] == k)
        for kt in ("3", "7", "pooled"):
            add(held, "M5", "M1", "heldout_logscore", f"K{kt}", lambda r, k=kt: k == "pooled" or r["k_true"] == k)
        blocks = summarise_cols([r for r in rows if r["kind"] == "main"],
                                ["rmse_c_mean", "rmse_u_mean", "mu_rmse_bernoulli", "mu_rmse_poisson",
                                 "mu_rmse_gaussian", "F_rmse_bernoulli", "F_rmse_poisson", "F_rmse_gaussian",
                                 "w0_hat", "w_hat", "F_fro"], keys=("arm", "k_true"))
        rm.write_csv_new(adir / "block_summary.csv", blocks, list(dict.fromkeys(k for b in blocks for k in b)))
        spread = init_spread([r for r in rows if r["kind"] == "main"], "rmse_c_mean")
    elif exp == "YD":
        for fy in xd.YD_FAMILIES:
            sub = [r for r in rows if r["family_y"] == fy]
            for kt in ("3", "7", "pooled"):
                sel = (lambda r, k=kt: k == "pooled" or r["k_true"] == k)
                for metric in ("rmse_c_mean", "rmse_u_mean", "rmse_c_last"):
                    for first, second in (("Y2", "Y1"), ("Y3", "Y1"), ("Y3", "Y2")):
                        add(sub, first, second, metric, f"{fy}Y K{kt}", sel)
                for first, second in (("Y1", "Y2"), ("Y1", "Y3")):
                    add(sub, first, second, "heldout_logscore", f"{fy}Y K{kt}", sel)
        blocks = summarise_cols(rows, ["rmse_c_mean", "heldout_logscore", "constant_logscore", "mu_rmse_bernoulli",
                                       "mu_rmse_poisson", "mu_rmse_gaussian", "F_rmse_bernoulli", "F_rmse_poisson",
                                       "F_rmse_gaussian", "sigma_y_hat", "w0_hat", "w_hat", "max_eta_y"])
        rm.write_csv_new(adir / "block_summary.csv", blocks, list(dict.fromkeys(k for b in blocks for k in b)))
        spread = init_spread(rows, "rmse_c_mean")
    elif exp == "KSEL":
        sel_rows = []
        by = defaultdict(list)
        for r in rows:
            by[(r["dataset_id"], r["arm"])].append(r)
        for (did, arm), rs in sorted(by.items()):
            kt = int(rs[0]["k_true"])
            rec = dict(dataset_id=did, series=rs[0]["series"], k_true=kt, arm=arm,
                       candidates=";".join(str(c) for c in xd.KS_K_CAND[kt]),
                       all_ok=all(r["status"] == "OK" for r in rs) and len(rs) == 3)
            for crit in ("C_Q", "C_Lap"):
                ok = [r for r in rs if r["status"] == "OK" and r.get(crit, "") != ""
                      and (crit != "C_Lap" or r["C_Lap_status"] == "OK")]
                for r in rs:
                    rec[f"{crit}_K{r['k']}"] = r.get(crit, "")
                if len(ok) == 3:
                    kh = int(min(ok, key=lambda r: float(r[crit]))["k"])
                    rec[f"{crit}_selected"] = kh
                    rec[f"{crit}_outcome"] = "correct" if kh == kt else "under" if kh < kt else "over"
                else:
                    rec[f"{crit}_selected"] = ""
                    rec[f"{crit}_outcome"] = "INCOMPLETE"
            rec["C_Q_vs_C_Lap_agree"] = rec["C_Q_selected"] == rec["C_Lap_selected"] if rec["C_Lap_selected"] != "" else ""
            rec["C_Lap_status"] = ";".join(r["C_Lap_status"] for r in sorted(rs, key=lambda r: int(r["k"])))
            sel_rows.append(rec)
        rm.write_csv_new(adir / "selection.csv", sel_rows, list(dict.fromkeys(k for s in sel_rows for k in s)))
        tally = []
        for crit in ("C_Q", "C_Lap"):
            for arm in xd.KS_ARMS:
                for s in xd.KS_SERIES:
                    for kt in xd.KS_K_CAND:
                        rs = [x for x in sel_rows if x["arm"] == arm and x["series"] == s and x["k_true"] == kt]
                        tally.append(dict(criterion=crit, arm=arm, series=s, k_true=kt, n=len(rs),
                                          **{o: sum(1 for x in rs if x[f"{crit}_outcome"] == o)
                                             for o in ("correct", "under", "over", "INCOMPLETE")}))
        rm.write_csv_new(adir / "selection_tally.csv", tally, list(tally[0]))
        mu_effect = []
        for did in sorted({x["dataset_id"] for x in sel_rows}):
            a = next(x for x in sel_rows if x["dataset_id"] == did and x["arm"] == "A")
            b = next(x for x in sel_rows if x["dataset_id"] == did and x["arm"] == "B")
            mu_effect.append(dict(dataset_id=did, k_true=a["k_true"], C_Q_A=a["C_Q_selected"], C_Q_B=b["C_Q_selected"],
                                  C_Lap_A=a["C_Lap_selected"], C_Lap_B=b["C_Lap_selected"],
                                  C_Q_changed_by_mu=a["C_Q_selected"] != b["C_Q_selected"],
                                  C_Lap_changed_by_mu=a["C_Lap_selected"] != b["C_Lap_selected"]))
        rm.write_csv_new(adir / "mu_effect_on_selection.csv", mu_effect, list(mu_effect[0]))
        tk = [r for r in rows if r["k"] == r["k_true"]]
        for kt in ("3", "7", "pooled"):
            for s in xd.KS_SERIES:
                add(tk, "A", "B", "rmse_c_mean", f"{s} K{kt}",
                    lambda r, k=kt, s_=s: r["series"] == s_ and (k == "pooled" or r["k_true"] == k))
        spread = []
    else:   # ITER
        recs = []
        for r in rows:
            recs.append(dict(fit_id=r["fit_id"], source_fit_id=r["source_fit_id"], status=r["status"],
                             at40_matches_frozen=r["at40_matches_frozen"], at40_mismatch=r["at40_mismatch"],
                             rmse40=r["at40_rmse_c_mean"], rmse80=r["rmse_c_mean"],
                             rmse_change=(float(r["rmse_c_mean"]) - float(r["at40_rmse_c_mean"]))
                             if r["status"] == "OK" and r["at40_rmse_c_mean"] else "",
                             q_rel_change_at40=r["at40_q_rel_change"], q_rel_change_at80=r["q_rel_change_last"],
                             mstep_q_decreases=r["mstep_q_decreases"],
                             mu_change_rms=float(np.sqrt(np.mean((np.array(json.loads(r["mu_hat"])) -
                                                                  np.array(json.loads(r["at40_mu_hat"]))) ** 2)))
                             if r["status"] == "OK" and r["at40_mu_hat"] else ""))
        rm.write_csv_new(adir / "iteration_check.csv", recs, list(recs[0]))
        r40 = [dict(r, rmse_c_mean=r["at40_rmse_c_mean"], arm=r["arm"]) for r in rows]
        for s in ("PB", "BB"):
            sel = (lambda r, s_=s: r["series"] == s_)
            for tag, rs in (("iter40", r40), ("iter80", rows)):
                add(rs, "D", "B", "rmse_c_mean", f"{s} {tag}", sel)
        spread = []
    rm.write_csv_new(adir / "paired_summary.csv", summ, list(dict.fromkeys(k for s in summ for k in s)))
    if per:
        rm.write_csv_new(adir / "paired_per_dataset.csv", per, list(dict.fromkeys(k for p in per for k in p)))
    if spread:
        rm.write_csv_new(adir / "init_spread.csv", spread, list(spread[0]))
    qd = qdiag(rows)
    rm.write_csv_new(adir / "q_and_numerics.csv", qd, list(qd[0]))
    fails = [dict(fit_id=r["fit_id"], status=r["status"], failure_reason=r["failure_reason"]) for r in rows
             if r["status"] != "OK"]
    rm.write_csv_new(adir / "failures.csv", fails or [dict(fit_id="", status="none", failure_reason="")],
                     ["fit_id", "status", "failure_reason"])
    status = {"rows": len(rows), "expected": xd.EXPECTED[exp], "failed": len(fails),
              "mstep_q_decreases_total": sum(int(r["mstep_q_decreases"] or 0) for r in rows if r["status"] == "OK"),
              "git_head": rm._git("rev-parse", "HEAD")}
    with open(adir / "status.json", "x") as f:
        json.dump(status, f, indent=2)
    print(json.dumps(status))
    for s in summ:
        if s["metric"] in ("rmse_c_mean", "heldout_logscore"):
            print(f"{s['cell']:14s} {s['first']}-{s['second']} {s['metric'][:9]} n={s['n']} D={s['mean_D']:+.4f} "
                  f"ratio={s['ratio']:.3f} {s['n_second_better']}/{s['n']} 2nd-better  t[{s['t_lo']:+.4f},{s['t_hi']:+.4f}] "
                  f"{s['reading_t']} | boot {s['reading_boot']}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pilot":
        cmd_pilot(Path(sys.argv[2]))
    elif mode in ("freeze", "execute", "analyze"):
        exp, root = sys.argv[2].upper(), Path(sys.argv[3])
        {"freeze": lambda: cmd_freeze(exp, root), "execute": lambda: cmd_execute(exp, root, "--resume" in sys.argv),
         "analyze": lambda: cmd_analyze(exp, root)}[mode]()
    else:
        raise SystemExit(__doc__)
