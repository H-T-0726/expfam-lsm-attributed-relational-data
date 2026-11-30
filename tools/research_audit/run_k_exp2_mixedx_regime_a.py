"""Mixed-X (G5/B5/P5) K selection under REGIME a at K_TRUE = 5, 7, 9.

EXPLORATORY (planned 2026-12-01 after the mixed-X regime-b run, follow-up C of
2026-11-26, and the single-X K-exp2 runs were seen).  New MCEM fits only; no
earlier artefact is changed.

What is new compared with the regime-b run (``run_k_exp2_mixedx_highk.py``):
  * ONLY the signal rule.  Regime a of K-exp2 (``k_exp2_design``):
      F = s_a Q,  s_a = sqrt(d/6)  (mean ||f_l||^2 = 0.5 K / 3, per-direction fixed)
      w = 1.0  (rule of the O/A series, Bernoulli-Y)
      w0 = frozen K-exp2 protocol_v2 calibration entry ('a', K) -- population mean
           edge probability 0.20 under w = 1.0 (NOT the regime-b w0); recomputed at
           tech-check with ``kd.calibrate_bernoulli_w0`` and required to match.
  * Everything else is the regime-b run: generator canonical-clean-mixed-v1 (called
    directly, its maths unchanged), n = 150, d = 15, G5/B5/P5 in this column order,
    Gaussian-X variance 0.1, Bernoulli Y, K_TRUE 5/7/9, candidates 1..10, 10 datasets,
    2 inits, L = 10, 10 MCEM iterations, numerics 'consistent', failure 'fail_fast',
    C_Q / C_Lap (v1, Z0 = Z_last, grad_tol 1e-8, max_iter 200, d_K ln n) on the same
    saved state, pre-specified secondary C_Lap max_iter 400 for NOT_STATIONARY,
    selection rule argmin of the 2-init mean (ties <= 1e-9 -> smaller K).
  * Seeds: data_seed = 30,261,126,000 + 1000 K_TRUE + rep (rep 0..9), i.e. the SAME
    data seeds as regime b.  The generator draws Z, then the Gaussian matrix behind Q,
    before any regime-dependent quantity, so Z and Q are shared with regime b (paired
    design, verified bitwise at tech-check).  X/Y noise is NOT claimed to be shared.
    init_seed = 10 data_seed + t, mc_seed = 10 data_seed + 5 + t (as regime b).
    Pilot seeds: + 6,000,000 (regime-b pilot used + 5,000,000), K_TRUE 7/9, reps 100/101.

Modes:
  --tech-check OUT                 generator / calibration / pairing / maths / FD checks (no fit)
  --pilot OUT [--workers W]        80 technical-pilot fits (technical criteria only) +
                                   worker-count invariance re-run of 4 fits in-process
  --freeze OUT --pilot-dir P --tech-dir T
  --execute OUT --protocol P [--resume] [--deadline ISO] [--workers W]
  --analyze RUN --out OUT          pre-specified analysis + regime a/b comparison + figures
Lineage E prototype; C_Q is not Schwarz BIC; C_Lap is not an exact marginal likelihood.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics as stats  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_k_exp2_clap_comparison as rc  # noqa: E402  (frozen; reused unchanged)
import run_k_exp2_mixedx_highk as mx  # noqa: E402  (frozen regime-b runner; reused unchanged)

ROOT = rc.ROOT
kd = rc.kd
N, D = mx.N, mx.D
FAMILY_X_LIST = mx.FAMILY_X_LIST
FAM_IDX = mx.FAM_IDX
K_TRUES, K_CANDS, N_REP = mx.K_TRUES, mx.K_CANDS, mx.N_REP
L_MC, NUM_ITER, SIGMA_X_VAR = mx.L_MC, mx.NUM_ITER, mx.SIGMA_X_VAR
SEED_BASE = mx.SEED_BASE
PILOT_OFFSET_A = 6_000_000
PILOT_K_TRUES, PILOT_REPS = mx.PILOT_K_TRUES, mx.PILOT_REPS
DEFAULT_WORKERS = 6
MEM_STOP_MB = mx.MEM_STOP_MB
CLAP_SECONDARY_MAX_ITER = mx.CLAP_SECONDARY_MAX_ITER
REGIME = "a"
B_DIR = mx.OUT_BASE                                  # regime-b run (read-only)
OUT_BASE = rc.BASE / "mixedx_regime_a_20261201"
CODE_FILES = mx.CODE_FILES + ("tools/research_audit/run_k_exp2_mixedx_regime_a.py",)
B_INPUTS = {   # read-only comparison inputs; sha256 frozen at --freeze, re-checked at analysis
    "b_protocol": B_DIR / "protocol" / "protocol.json",
    "b_per_fit": B_DIR / "run" / "per_fit.csv",
    "b_selection_by_dataset": B_DIR / "analysis" / "selection_by_dataset.csv",
    "b_summary_by_cell": B_DIR / "analysis" / "summary_by_cell.csv",
    "b_criterion_curves": B_DIR / "analysis" / "criterion_curves.csv",
}
need, Stop = rc.need, rc.Stop

FIT_FIELDS = mx.FIT_FIELDS[:2] + ["regime", "generator_version", "f_scale_true", "w_true",
                                  "w0_true", "z_hash", "q_hash"] + mx.FIT_FIELDS[2:]


def now():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


# --------------------------------------------------------------------------
# regime-a design (K-exp2 rules, A series = Poisson-X / Bernoulli-Y)
# --------------------------------------------------------------------------

def design_a(k_true):
    return {"f_scale": kd.f_scale_of("a", k_true), "w": kd.w_of("A", "a", k_true),
            "w0": float(rc.bern_table()[("a", k_true)]["w0"]), "sigma_x_var": SIGMA_X_VAR}


def data_seed(k_true, rep, pilot=False):
    return SEED_BASE + (PILOT_OFFSET_A if pilot else 0) + 1000 * k_true + rep


def generate_a(k_true, seed):
    from data_generator_canonical_mixed import generate_canonical_mixed_data
    dz = design_a(k_true)
    return generate_canonical_mixed_data(
        n=N, d=D, k=k_true, seed=seed, family_x_list=FAMILY_X_LIST, family_y="bernoulli",
        f_scale=dz["f_scale"], sigma_x_var=dz["sigma_x_var"], w0=dz["w0"], w=dz["w"])


def fit_id(phase, k_true, rep, k, t):
    return f"{'P-' if phase == 'pilot' else ''}MXA-KT{k_true}-r{rep}-k{k:02d}-t{t}"


def jobs_for(phase):
    kts, reps = (PILOT_K_TRUES, PILOT_REPS) if phase == "pilot" else (K_TRUES, range(N_REP))
    out = []
    for kt in kts:
        for rep in reps:
            ds = data_seed(kt, rep, phase == "pilot")
            for k in K_CANDS:
                for t in (0, 1):
                    out.append({"phase": phase, "fit_id": fit_id(phase, kt, rep, k, t),
                                "dataset_id": f"{'P-' if phase == 'pilot' else ''}MXA-KT{kt}-r{rep}",
                                "k_true": kt, "rep": rep, "k": k, "t": t, "data_seed": ds,
                                "init_seed": 10 * ds + t, "mc_seed": 10 * ds + 5 + t})
    return out


# --------------------------------------------------------------------------
# one fit (identical to mx.fit_one except the generator call and the design columns)
# --------------------------------------------------------------------------

def fit_one(job, state_dir):
    from em_runner import run_em_experimental
    from data_generator_canonical_mixed import MIXED_GENERATOR_VERSION
    t0 = time.perf_counter()
    row = {f: "" for f in FIT_FIELDS}
    row.update({k: job[k] for k in ("phase", "fit_id", "dataset_id", "k_true", "rep", "k", "t",
                                    "data_seed", "init_seed", "mc_seed")})
    row["worker_pid"] = os.getpid()
    dz = design_a(job["k_true"])
    ds = generate_a(job["k_true"], job["data_seed"])
    X, Y = ds.X, ds.Y          # the estimator below receives ONLY X, Y, families, K and seeds
    iu = np.triu_indices(N, 1)
    row.update(regime=REGIME, generator_version=MIXED_GENERATOR_VERSION,
               f_scale_true=repr(dz["f_scale"]), w_true=repr(dz["w"]), w0_true=repr(dz["w0"]),
               z_hash=kd.array_hash(ds.Z), q_hash=kd.array_hash(ds.F / dz["f_scale"]),
               x_hash=kd.array_hash(X), y_hash=kd.array_hash(Y), y_density=float(Y[iu].mean()))
    try:
        r = run_em_experimental(
            X, Y, "gaussian", "bernoulli", job["k"], L=L_MC, num_iter=NUM_ITER,
            family_x_list=FAMILY_X_LIST, numerics_mode="consistent", failure_policy="fail_fast",
            init_seed=job["init_seed"], mc_seed=job["mc_seed"], compute_strict_Q=True,
            mstep_q_diagnostic=True)
        q, cq, npar = float(r["Q_strict"]), float(r["bic"]), int(r["num_params"])
        hist = r.get("mstep_q_history") or []
        qa = [h["q_after"] for h in hist]
        finite = all(np.all(np.isfinite(np.asarray(r[k], float)))
                     for k in ("F", "sigma", "w0", "w"))
        ok = (np.isfinite(q) and np.isfinite(cq) and not r["q_bic_failed"] and finite
              and r["retry_count"] == 0 and r["replacement_count"] == 0)
        row.update(status="OK" if ok else "FAILED",
                   failure_reason="" if ok else (r.get("failure_reason") or "non-finite/integrity"),
                   Q_strict=repr(q), C_Q=repr(cq), num_params=npar,
                   C_Q_recomputed_absdiff=repr(abs(-2 * q + npar * math.log(N) - cq)),
                   q_after_last=repr(qa[-1]) if qa else "",
                   q_rel_change_last=(repr(abs(qa[-1] - qa[-2]) / abs(qa[-2]))
                                      if len(qa) > 1 else ""),
                   mstep_q_decreases=sum(bool(h["decreased"]) for h in hist),
                   w0_hat=repr(float(r["w0"])), w_hat=repr(float(r["w"])),
                   retry_count=r["retry_count"], replacement_count=r["replacement_count"],
                   nan_count=r["nan_count"])
        if ok:
            Zs = r["Z_samples"]
            k = job["k"]
            parts = np.zeros(4)
            for l in range(Zs.shape[2]):
                parts += mx.family_terms(X, Y, Zs[:, :, l], r["F"], r["sigma"], r["w0"], r["w"])
            parts /= Zs.shape[2]
            llz = float(np.mean([-(N * k / 2) * math.log(2 * math.pi * r["var_z"])
                                 - np.sum(Zs[:, :, l] ** 2) / (2 * r["var_z"])
                                 for l in range(Zs.shape[2])]))
            tot = llz + float(parts.sum())
            row.update(llZ=repr(llz), llX_gauss=repr(float(parts[0])),
                       llX_bern=repr(float(parts[1])), llX_pois=repr(float(parts[2])),
                       llY=repr(float(parts[3])), terms_closure_absdiff=repr(abs(tot - q)))
            need(abs(tot - q) <= 1e-6 + 1e-10 * abs(q), f"family-term closure {job['fit_id']}")
            params = {"F": r["F"], "sigma": r["sigma"], "w0": r["w0"], "w": r["w"],
                      "var_z": r["var_z"], "Z_last": r["Z_est"], "Z_mean": Zs.mean(axis=2)}
            sp = Path(state_dir) / f"{job['fit_id']}.npz"
            np.savez_compressed(sp, F=r["F"], sigma=r["sigma"], w0=r["w0"], w=r["w"],
                                var_z=r["var_z"], Z_last=r["Z_est"], Z_mean=Zs.mean(axis=2),
                                Z_samples=Zs, mstep_q_after=np.asarray(qa, float))
            row["state_file"] = sp.name
            row["state_sha256"] = rc.sha256_file(sp)
            row.update(mx.eval_clap(params, X, Y, k))
            if row["lap_status"] == "NOT_STATIONARY":      # pre-specified secondary, once
                e4 = rc.evaluate_state(mx.restore(k, params, params["Z_last"]), X, Y,
                                       params["Z_last"], k, max_iter=CLAP_SECONDARY_MAX_ITER)
                row.update(lap400_status=e4["lap_status"], lap400_C_Lap=e4["C_Lap"],
                           lap400_grad_inf=e4.get("lap_grad_inf", ""),
                           lap400_iterations=e4.get("lap_iterations", ""),
                           lap400_min_eig_H=e4.get("lap_min_eig_H", ""))
    except rc.Stop:
        raise
    except Exception as exc:                 # recorded once; never retried / re-seeded
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {str(exc)[:300]}")
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


def run_jobs(jobs, out: Path, workers: int, deadline=None):
    import psutil
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    state_dir = out / "states"
    state_dir.mkdir(parents=True, exist_ok=True)
    pf = out / "per_fit.csv"
    done = {r["fit_id"] for r in rc.read_csv(pf)} if pf.exists() else set()
    todo = [j for j in jobs if j["fit_id"] not in done]
    rc.append_jsonl(out / "run_events.jsonl", {"event": "start", "time": now(),
                                               "git_head": rc.git("rev-parse", "HEAD"),
                                               "done": len(done), "todo": len(todo),
                                               "workers": workers, "deadline": deadline})
    t0, n, low, stopped = time.time(), 0, 0, None
    it = iter(todo)
    pending = set()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        while True:
            while stopped is None and len(pending) < workers:
                if deadline and _dt.datetime.now().astimezone() >= _dt.datetime.fromisoformat(deadline):
                    stopped = "STOPPED_DEADLINE"
                    break
                avail = psutil.virtual_memory().available / 2 ** 20
                low = low + 1 if avail < MEM_STOP_MB else 0
                if low >= 2:
                    stopped = f"STOPPED_MEMORY ({avail:.0f} MB)"
                    break
                j = next(it, None)
                if j is None:
                    break
                pending.add(ex.submit(fit_one, j, str(state_dir)))
            if not pending:
                break
            fin, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                rc.append_csv(pf, [f.result()], FIT_FIELDS)
                n += 1
                if n % 20 == 0:
                    print(f"{n}/{len(todo)} fits ({time.time() - t0:.0f}s)", flush=True)
    rc.append_jsonl(out / "run_events.jsonl", {"event": stopped or "finished", "time": now(),
                                               "fits_run": n, "wall_s": round(time.time() - t0, 1)})
    return stopped


# --------------------------------------------------------------------------
# technical check (no fit)
# --------------------------------------------------------------------------

def tech_check(out: Path):
    import laplace_k_criterion as lk
    from scipy import stats as sst
    from eval_utils import calc_Q_dual_strict_exp, calc_bic_exp
    from data_generator_canonical_mixed import MIXED_GENERATOR_VERSION
    need(not out.exists(), f"output exists: {out}")
    checks, notes = {}, {}
    rng = np.random.default_rng(20261201)
    tab = rc.bern_table()
    # 1) design + calibration (frozen table vs fresh recomputation)
    cal = {}
    for kt in K_TRUES + tuple(k for k in PILOT_K_TRUES if k not in K_TRUES):
        dz = design_a(kt)
        fresh = kd.calibrate_bernoulli_w0(1.0, kt)
        cal[kt] = {"f_scale": dz["f_scale"], "w": dz["w"], "w0_frozen": dz["w0"],
                   "w0_recomputed": fresh["w0"], "p_adaptive": fresh["p_adaptive"],
                   "p_chi2_hermite": fresh["p_chi2_hermite"],
                   "w0_regime_b": mx.design(kt)["w0"],
                   "table_w": tab[("a", kt)]["w"]}
    notes["calibration"] = cal
    checks["f_scale_is_sqrt_d_over_6"] = all(abs(c["f_scale"] - math.sqrt(D / 6)) < 1e-15
                                             for c in cal.values())
    checks["w_is_1"] = all(c["w"] == 1.0 and c["table_w"] == 1.0 for c in cal.values())
    checks["w0_frozen_equals_recomputed"] = all(abs(c["w0_frozen"] - c["w0_recomputed"]) < 1e-9
                                                for c in cal.values())
    checks["population_edge_prob_0.20"] = all(abs(c["p_adaptive"] - 0.2) < 1e-10
                                              and abs(c["p_chi2_hermite"] - 0.2) < 1e-8
                                              for c in cal.values())
    checks["w0_differs_from_regime_b"] = all(abs(c["w0_frozen"] - c["w0_regime_b"]) > 0.1
                                             for c in cal.values())
    # 2) generator on all main + pilot datasets, pairing with regime b
    gen = []
    for phase, kts, reps in (("main", K_TRUES, range(N_REP)), ("pilot", PILOT_K_TRUES, PILOT_REPS)):
        for kt in kts:
            for rep in reps:
                s = data_seed(kt, rep, phase == "pilot")
                a, a2 = generate_a(kt, s), generate_a(kt, s)
                dz = design_a(kt)
                eta = a.Z @ a.F.T
                g, b_, p = FAM_IDX["gaussian"], FAM_IDX["bernoulli"], FAM_IDX["poisson"]
                iu = np.triu_indices(N, 1)
                Qa = a.F / dz["f_scale"]
                row = {"phase": phase, "k_true": kt, "rep": rep, "seed": s,
                       "generator_version": a.metadata["generator_version"],
                       "family_x_list_ok": a.metadata["family_x_list"] == FAMILY_X_LIST,
                       "rank_F": int(np.linalg.matrix_rank(a.F)),
                       "Q_orthonormal_err": float(np.max(np.abs(Qa.T @ Qa - np.eye(kt)))),
                       "mean_row_norm_sq": float(np.mean(np.sum(a.F ** 2, 1))),
                       "target_mean_row_norm_sq": 0.5 * kt / 3.0,
                       "max_eta_poisson": float(eta[:, p].max()),
                       "max_lambda_poisson": float(np.exp(eta[:, p]).max()),
                       "poisson_x_max": float(a.X[:, p].max()),
                       "poisson_x_mean": float(a.X[:, p].mean()),
                       "poisson_expected_mean": float(np.mean(np.exp(0.5 * np.sum(a.F[p] ** 2, 1)))),
                       "bern_x_mean": float(a.X[:, b_].mean()),
                       "gauss_resid_var": float((a.X[:, g] - eta[:, g]).var()),
                       "z_mean_abs": float(np.abs(a.Z.mean(0)).max()),
                       "z_col_var_mean": float(a.Z.var(axis=0).mean()),
                       "y_density": float(a.Y[iu].mean()),
                       "y_symmetric_zero_diag": bool(np.array_equal(a.Y, a.Y.T)
                                                     and np.all(np.diag(a.Y) == 0)),
                       "metadata_f_scale": a.metadata["f_scale"], "metadata_w": a.metadata["w"],
                       "metadata_w0": a.metadata["w0"],
                       "reproducible": bool(np.array_equal(a.X, a2.X) and np.array_equal(a.Y, a2.Y)
                                            and np.array_equal(a.Z, a2.Z))}
                if phase == "main":
                    bb = mx.generate(kt, mx.data_seed(kt, rep))
                    Qb = bb.F / mx.design(kt)["f_scale"]
                    eb = bb.Z @ bb.F.T
                    row.update(
                        b_seed=mx.data_seed(kt, rep),
                        Z_equal_regime_b=bool(np.array_equal(a.Z, bb.Z)),
                        Q_equal_regime_b_maxabs=float(np.max(np.abs(Qa - Qb))),
                        gauss_noise_equal_regime_b=bool(np.allclose(a.X[:, g] - eta[:, g],
                                                                    bb.X[:, g] - eb[:, g],
                                                                    rtol=0, atol=1e-12)),
                        bern_x_equal_regime_b=bool(np.array_equal(a.X[:, b_], bb.X[:, b_])),
                        pois_x_equal_regime_b=bool(np.array_equal(a.X[:, p], bb.X[:, p])),
                        Y_equal_regime_b=bool(np.array_equal(a.Y, bb.Y)),
                        y_density_regime_b=float(bb.Y[iu].mean()))
                gen.append(row)
    main = [r for r in gen if r["phase"] == "main"]
    checks["generator_version_mixed_v1"] = all(r["generator_version"] == MIXED_GENERATOR_VERSION
                                               == "canonical-clean-mixed-v1" for r in gen)
    checks["columns_G5_B5_P5_in_order"] = (FAMILY_X_LIST == ["gaussian"] * 5 + ["bernoulli"] * 5
                                           + ["poisson"] * 5) and all(r["family_x_list_ok"] for r in gen)
    checks["rank_F_equals_K_TRUE_all"] = all(r["rank_F"] == r["k_true"] for r in gen)
    checks["Q_orthonormal_columns"] = all(r["Q_orthonormal_err"] < 1e-12 for r in gen)
    checks["mean_row_norm_sq_0.5K_over_3"] = all(abs(r["mean_row_norm_sq"] - r["target_mean_row_norm_sq"])
                                                 < 1e-12 for r in gen)
    checks["metadata_records_regime_a_values"] = all(
        r["metadata_f_scale"] == design_a(r["k_true"])["f_scale"] and r["metadata_w"] == 1.0
        and r["metadata_w0"] == design_a(r["k_true"])["w0"] for r in gen)
    checks["generation_reproducible_bitwise"] = all(r["reproducible"] for r in gen)
    checks["Y_symmetric_zero_diag"] = all(r["y_symmetric_zero_diag"] for r in gen)
    checks["poisson_lambda_below_1e3_no_clip"] = max(r["max_lambda_poisson"] for r in gen) < 1e3
    checks["Z_shared_with_regime_b_bitwise"] = all(r["Z_equal_regime_b"] for r in main)
    checks["Q_shared_with_regime_b"] = all(r["Q_equal_regime_b_maxabs"] < 1e-12 for r in main)
    checks["gaussian_noise_shared_with_regime_b"] = all(r["gauss_noise_equal_regime_b"] for r in main)
    z = np.concatenate([generate_a(r["k_true"], r["seed"]).Z.ravel() for r in main])
    ks = sst.kstest(z, "norm")
    notes["Z_pooled_N01_check"] = {"n": int(z.size), "mean": float(z.mean()), "var": float(z.var()),
                                   "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue)}
    checks["Z_moments_close_to_N01"] = abs(z.mean()) < 0.02 and abs(z.var() - 1) < 0.03
    notes["generator"] = {
        "n_datasets": len(gen),
        "max_lambda_poisson": max(r["max_lambda_poisson"] for r in gen),
        "max_poisson_count": max(r["poisson_x_max"] for r in gen),
        "y_density_range": [min(r["y_density"] for r in gen), max(r["y_density"] for r in gen)],
        "y_density_mean_main": stats.mean(r["y_density"] for r in main),
        "gauss_resid_var_range": [min(r["gauss_resid_var"] for r in gen),
                                  max(r["gauss_resid_var"] for r in gen)],
        "shared_with_regime_b": {
            "Z": sum(r["Z_equal_regime_b"] for r in main),
            "Q": sum(r["Q_equal_regime_b_maxabs"] < 1e-12 for r in main),
            "gaussian_noise": sum(r["gauss_noise_equal_regime_b"] for r in main),
            "bernoulli_X_identical": sum(r["bern_x_equal_regime_b"] for r in main),
            "poisson_X_identical": sum(r["pois_x_equal_regime_b"] for r in main),
            "Y_identical": sum(r["Y_equal_regime_b"] for r in main), "of": len(main)}}
    # 3) the estimator never sees the truth
    src = inspect.getsource(fit_one)
    call = src[src.index("run_em_experimental("):src.index("mstep_q_diagnostic=True)")]
    checks["estimator_gets_no_truth"] = all(tok not in call for tok in
                                            ("ds.Z", "ds.F", "k_true", "true_params", "dz["))
    checks["estimator_gets_candidate_K"] = 'job["k"]' in call
    # 4) model maths on a regime-a dataset with random theta (K = 4)
    ds = generate_a(7, data_seed(7, 100, True))
    k = 4
    Z = rng.standard_normal((N, k)) * 0.8
    F = rng.standard_normal((D, k)) * 0.3
    sigma = np.diag(rng.uniform(0.05, 0.3, D))
    params = {"F": F, "sigma": sigma, "w0": -1.5, "w": 0.4, "var_z": 1.0, "Z_last": Z}
    m = mx.restore(k, params, Z)
    eta = Z @ F.T
    g, b_, p = FAM_IDX["gaussian"], FAM_IDX["bernoulli"], FAM_IDX["poisson"]
    sc = (sst.norm.logpdf(ds.X[:, g], eta[:, g], np.sqrt(np.diag(sigma)[g])).sum()
          + sst.bernoulli.logpmf(ds.X[:, b_], 1 / (1 + np.exp(-eta[:, b_]))).sum()
          + sst.poisson.logpmf(ds.X[:, p], np.exp(eta[:, p])).sum())
    iu = np.triu_indices(N, 1)
    ey = -1.5 + 0.4 * (Z @ Z.T)[iu]
    sc += sst.bernoulli.logpmf(ds.Y[iu], 1 / (1 + np.exp(-ey))).sum()
    lnpz = -(N * k / 2) * math.log(2 * math.pi) - 0.5 * float(np.sum(Z ** 2))
    q = calc_Q_dual_strict_exp(ds.X, ds.Y, Z[:, :, None], F, sigma, 1.0, -1.5, 0.4, m)
    mine = sum(mx.family_terms(ds.X, ds.Y, Z, F, sigma, -1.5, 0.4)) + lnpz
    notes["strict_Q_vs_scipy_rel"] = float(abs((q - lnpz) - sc) / abs(sc))
    checks["strict_Q_equals_scipy_loglik"] = bool(abs((q - lnpz) - sc) / abs(sc) < 1e-10)
    checks["family_terms_equal_strict_Q"] = bool(abs(mine - q) / abs(q) < 1e-12)
    _, npar = calc_bic_exp(0.0, k, N, D, "mixed", "bernoulli", n_gaussian_x_cols=5)
    checks["num_params_Kd_minus_rot_plus_5"] = npar == k * D - k * (k - 1) // 2 + 5
    worst_g = worst_p = 0.0
    h = 1e-5
    for i in (0, 17, 99):
        gi = m._calc_gradient(ds.X, ds.Y, Z, F, sigma, 1.0, -1.5, 0.4, i)
        Pi = m._calc_precision_matrix(Z, F, sigma, 1.0, -1.5, 0.4, i)
        fd = np.zeros(k)
        jac = np.zeros((k, k))
        for a_ in range(k):
            Zp, Zm = Z.copy(), Z.copy()
            Zp[i, a_] += h
            Zm[i, a_] -= h
            fd[a_] = (lk.complete_log_density(m, ds.X, ds.Y, Zp)
                      - lk.complete_log_density(m, ds.X, ds.Y, Zm)) / (2 * h)
            # _calc_gradient returns -grad Phi; the precision is its forward Jacobian
            jac[:, a_] = (m._calc_gradient(ds.X, ds.Y, Zp, F, sigma, 1.0, -1.5, 0.4, i)
                          - m._calc_gradient(ds.X, ds.Y, Zm, F, sigma, 1.0, -1.5, 0.4, i)) / (2 * h)
        worst_g = max(worst_g, float(np.max(np.abs(gi + fd)) / max(1.0, np.max(np.abs(fd)))))
        worst_p = max(worst_p, float(np.max(np.abs(Pi - jac)) / max(1.0, np.max(np.abs(Pi)))))
    notes["estep_fd_rel"] = {"gradient": worst_g, "precision": worst_p}
    checks["estep_gradient_matches_fd"] = worst_g < 1e-5
    checks["estep_precision_matches_fd_jacobian"] = worst_p < 1e-4
    wg, wh = rc._fd_checks(m, ds.X, ds.Y, Z, rng)
    notes["laplace_fd_rel"] = {"gradient": wg, "hessian": wh}
    checks["laplace_gradient_hessian_match_fd"] = wg < 1e-5 and wh < 1e-4
    lap = rc.evaluate_state(m, ds.X, ds.Y, Z, k)
    checks["laplace_evaluator_runs_on_mixed_model"] = lap["lap_status"] in (
        "OK", "NOT_STATIONARY", "HESSIAN_NOT_PD")
    notes["laplace_status_random_theta"] = lap["lap_status"]
    out.mkdir(parents=True)
    rc.write_csv(out / "generator_checks.csv", gen)
    res = {"created": now(), "git_head": rc.git("rev-parse", "HEAD"), "regime": REGIME,
           "checks": {k_: bool(v) for k_, v in checks.items()},
           "all_ok": all(bool(v) for v in checks.values()), "notes": notes}
    rc.write_json(out / "tech_check.json", res)
    print(json.dumps(res, indent=2, default=str))
    return 0 if res["all_ok"] else 1


# --------------------------------------------------------------------------
# pilot (technical only) + worker-count invariance
# --------------------------------------------------------------------------

INVARIANCE_FIELDS = ("status", "Q_strict", "C_Q", "llX_gauss", "llX_bern", "llX_pois", "llY",
                     "w0_hat", "w_hat", "q_after_last", "state_sha256", "lap_status", "C_Lap",
                     "lap_logdet_H", "lap_zhat_sq")


def pilot(out: Path, workers: int):
    need(not out.exists(), f"output exists: {out}")
    out.mkdir(parents=True)
    t0 = time.time()
    stopped = run_jobs(jobs_for("pilot"), out, workers)
    rows = rc.read_csv(out / "per_fit.csv")
    ok = [r for r in rows if r["status"] == "OK"]
    reload_ok = True
    for r in ok[:: max(1, len(ok) // 4)][:4]:
        with np.load(out / "states" / r["state_file"]) as z:
            params = {k: np.array(z[k]) for k in z.files}
        ds = generate_a(int(r["k_true"]), int(r["data_seed"]))
        e = mx.eval_clap(params, ds.X, ds.Y, int(r["k"]))
        reload_ok &= (e["lap_status"] == r["lap_status"] and str(e["C_Lap"]) == r["C_Lap"])
        reload_ok &= rc.sha256_file(out / "states" / r["state_file"]) == r["state_sha256"]
    # worker-count invariance: 4 fits re-run serially in this process (workers = 1)
    inv_dir = out / "invariance_serial"
    inv_dir.mkdir()
    jobs = {j["fit_id"]: j for j in jobs_for("pilot")}
    picks = [r["fit_id"] for r in rows][:: max(1, len(rows) // 4)][:4]
    inv = []
    for fid in picks:
        r2 = fit_one(jobs[fid], str(inv_dir))
        r1 = next(r for r in rows if r["fit_id"] == fid)
        diff = [f for f in INVARIANCE_FIELDS if str(r2[f]) != r1[f]]
        inv.append({"fit_id": fid, "pool_pid": r1["worker_pid"], "serial_pid": r2["worker_pid"],
                    "fields_differing": ";".join(diff)})
    rc.write_csv(out / "worker_invariance.csv", inv)
    rt = [float(r["runtime_s"]) for r in rows]
    by_k = defaultdict(list)
    for r in rows:
        by_k[int(r["k"])].append(float(r["runtime_s"]))
    mean_rt = stats.mean(rt) if rt else float("nan")
    checks = {
        "all_80_recorded": len(rows) == 80 and stopped is None,
        "no_failed_fit": all(r["status"] == "OK" for r in rows),
        "C_Q_recomputed_exact": all(float(r["C_Q_recomputed_absdiff"] or "nan") == 0.0 for r in ok),
        "family_terms_closure": all(float(r["terms_closure_absdiff"]) <= 1e-6 for r in ok),
        "clap_evaluated_every_ok_fit": all(r["lap_status"] in ("OK", "NOT_STATIONARY",
                                                                "HESSIAN_NOT_PD", "ERROR")
                                           for r in ok),
        "npz_reload_reproduces_C_Lap_bitwise": reload_ok,
        "worker_count_invariance_bitwise": all(i["fields_differing"] == "" for i in inv),
        "design_columns_regime_a": all(r["regime"] == "a" and float(r["w_true"]) == 1.0 for r in rows),
    }
    proj_h = mean_rt * 600 / workers / 3600 * 1.15
    notes = {"wall_s": round(time.time() - t0, 1), "workers": workers, "mean_runtime_s": mean_rt,
             "runtime_by_k": {k: round(stats.mean(v), 1) for k, v in sorted(by_k.items())},
             "projected_main_hours": proj_h,
             "lap_status": dict(Counter(r["lap_status"] for r in ok)),
             "mstep_q_decreases_total": sum(int(r["mstep_q_decreases"] or 0) for r in ok),
             "failures": [r["failure_reason"] for r in rows if r["status"] != "OK"][:10]}
    res = {"created": now(), "checks": checks, "all_ok": all(checks.values()), "notes": notes,
           "scope": "technical pilot on pilot seeds; selections are NOT computed or used"}
    rc.write_json(out / "pilot_check.json", res)
    print(json.dumps(res, indent=2, default=str))
    return 0 if res["all_ok"] else 1


# --------------------------------------------------------------------------
# freeze / execute
# --------------------------------------------------------------------------

def freeze(out: Path, pilot_dir: Path, tech_dir: Path, workers: int):
    need(not out.exists(), f"output exists: {out}")
    pc = json.loads((pilot_dir / "pilot_check.json").read_text(encoding="utf-8"))
    tc = json.loads((tech_dir / "tech_check.json").read_text(encoding="utf-8"))
    need(pc["all_ok"] and tc["all_ok"], "pilot / tech check not OK")
    jobs = jobs_for("main")
    out.mkdir(parents=True)
    rc.write_csv(out / "manifest.csv", jobs)
    proto = {
        "experiment_id": "k_exp2_mixedx_regime_a_20261201", "status": "FROZEN_NOT_EXECUTED",
        "frozen_at": now(), "git_head_at_freeze": rc.git("rev-parse", "HEAD"),
        "nature": "EXPLORATORY; planned after the mixed-X regime-b run (follow-up C) and the "
                  "single-X K-exp2 runs were seen",
        "research_question": "With G5/B5/P5 mixed X under regime a, does C_Q (and C_Lap) select "
                             "the generating K_TRUE in 5/7/9, and how do selections differ from "
                             "the paired regime-b datasets?",
        "lineage": "E (DualExpFamLSMPerColumnConsistent via em_runner family_x_list); prototype",
        "design": {"n": N, "d": D, "family_x_list": FAMILY_X_LIST, "family_y": "bernoulli",
                   "generator": "canonical-clean-mixed-v1 (called directly; no wrapper needed: "
                                "f_scale, w, w0 are arguments)",
                   "regime": "a (per-direction signal fixed): f_scale = sqrt(d/6), w = 1.0, "
                             "w0 = K-exp2 protocol_v2 calibration ('a', K) (pop. edge prob 0.20)",
                   "per_k_true": {kt: design_a(kt) for kt in K_TRUES},
                   "regime_b_reference_per_k_true": {kt: mx.design(kt) for kt in K_TRUES},
                   "k_true": list(K_TRUES), "candidates": list(K_CANDS), "datasets": N_REP,
                   "inits": [0, 1], "L": L_MC, "num_iter": NUM_ITER,
                   "numerics_mode": "consistent", "failure_policy": "fail_fast",
                   "seeds": "data = 30,261,126,000 + 1000 K_TRUE + rep (rep 0..9; SAME as "
                            "regime b); init = 10 data + t; mc = 10 data + 5 + t; pilot "
                            "data seeds + 6,000,000 (K_TRUE 7/9, reps 100/101)",
                   "pairing_with_regime_b": "Z and Q bitwise identical (tech check); Gaussian-X "
                                            "noise identical; Bernoulli/Poisson-X and Y draws "
                                            "are NOT identical (parameter-dependent rng use)"},
        "n_fits": len(jobs), "manifest_sha256": mx.jobs_hash(jobs),
        "code_sha256": {f: rc.sha256_file(ROOT / f) for f in CODE_FILES},
        "calibration_source": {"protocol_v2_sha256": rc.MAIN_PROTOCOL_SHA256,
                               "entries": {kt: rc.bern_table()[("a", kt)] for kt in K_TRUES}},
        "regime_b_inputs_sha256": {k: rc.sha256_file(p) for k, p in B_INPUTS.items()},
        "criteria": {"C_Q": "-2 Q_strict + p ln n, p = Kd - K(K-1)/2 + 5 (calc_bic_exp)",
                     "C_Lap": "laplace_k_criterion v1 via rc.evaluate_state; Z0 = Z_last; "
                              "grad_tol 1e-8; max_iter 200; d_K ln n",
                     "C_Lap_secondary": "NOT_STATIONARY evaluations once with max_iter 400 "
                                        "(pre-specified, reported separately)"},
        "selection_rule": "argmin_K of 2-init unweighted mean; ties <= 1e-9 -> smaller K "
                          "(mx.analyze_rows, identical to regime b)",
        "primary": "per K_TRUE, number of the 10 datasets whose C_Q selection equals K_TRUE "
                   "(denominator 10; Clopper-Pearson 95 % CI)",
        "secondary": ["C_Lap exact / under / over / INCOMPLETE (denominator 10)",
                      "C_Lap secondary max_iter 400", "full distribution of selected K",
                      "mean / median selected K and MAE over completed datasets (n stated)",
                      "init agreement", "criterion curves", "adjacent gaps",
                      "family-wise likelihood steps", "convergence diagnostics",
                      "paired regime a vs b by (K_TRUE, rep)", "C_Q vs C_Lap crosstab"],
        "failure_rule": {"fit": "fail_fast; exception / non-finite / retry>0 -> FAILED once, "
                                "never re-run or re-seeded; any FAILED fit -> dataset "
                                "INCOMPLETE for both criteria",
                         "clap": "any non-OK of the 20 evaluations -> C_Lap INCOMPLETE "
                                 "(no retry beyond the pre-specified max_iter-400 secondary)",
                         "generator": "GeneratorStop -> dataset INCOMPLETE (no reseed)",
                         "stop": ["family-term closure failure", "mode recomputation "
                                  "mismatch", "code sha256 mismatch", "dirty working tree"]},
        "execution": {"workers": workers, "blas_threads": 1,
                      "worker_invariance": "pilot: 4 fits re-run serially, bitwise identical",
                      "resume_rule": "a fit is done iff its fit_id is in per_fit.csv",
                      "memory_rule": f"stop dispatching if available < {MEM_STOP_MB} MB twice",
                      "deadline_rule": "stop dispatching new fits at the deadline; running "
                                       "fits finish; resumable",
                      "states": "states/*.npz (gitignored; sha256 in per_fit.csv)",
                      "af9_guard": "main run starts only after the AF9 main run finished and "
                                   "its processes exited"},
        "outputs": {"run": "mixedx_regime_a_20261201/run", "analysis": "mixedx_regime_a_20261201/analysis",
                    "tally": "mixedx_regime_a_20261201/independent_tally"},
        "interpretation_rules": [
            "match to the generating K_TRUE, not to a population minimal dimension K_0; "
            "identifiability of K for mixed X is unproven (UNRESOLVED)",
            "regime a vs b: same data seeds, shared Z and Q, but X/Y noise and w, w0, f_scale "
            "differ -> paired-descriptive comparison, not a causal attribution to one factor",
            "comparisons with single-X runs are descriptive only",
            "pilot results were not used to change any setting",
            "INCOMPLETE never imputed; denominator 10; completed-only figures labelled with n"],
        "pilot": {"dir": str(pilot_dir.relative_to(ROOT)), "checks": pc["checks"],
                  "projected_main_hours": pc["notes"]["projected_main_hours"]},
        "tech_check": {"dir": str(tech_dir.relative_to(ROOT)), "checks": tc["checks"]},
    }
    rc.write_json(out / "protocol.json", proto)
    print("protocol sha256", rc.sha256_file(out / "protocol.json"))


def execute(proto_path: Path, out: Path, resume: bool, deadline, workers: int):
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    need(proto["code_sha256"] == {f: rc.sha256_file(ROOT / f) for f in CODE_FILES}, "code sha256")
    need(not rc.git("status", "--porcelain", "--untracked-files=no"), "working tree must be clean")
    jobs = jobs_for("main")
    need(mx.jobs_hash(jobs) == proto["manifest_sha256"], "manifest")
    if out.exists():
        need(resume, f"output exists (use --resume): {out}")
    else:
        out.mkdir(parents=True)
    ri = out / "runinfo.json"
    info = json.loads(ri.read_text(encoding="utf-8")) if ri.exists() else {"sessions": []}
    info.update({"protocol": str(proto_path.relative_to(ROOT)).replace("\\", "/"),
                 "protocol_sha256": rc.sha256_file(proto_path),
                 "environment": rc.environment(), "git_head": rc.git("rev-parse", "HEAD"),
                 "git_branch": rc.git("rev-parse", "--abbrev-ref", "HEAD")})
    info["sessions"].append({"started": now(), "workers": workers, "deadline": deadline,
                             "resume": resume})
    rc.write_json(ri, info)
    stopped = run_jobs(jobs, out, workers, deadline)
    print("stopped:", stopped)


# --------------------------------------------------------------------------
# analysis (pre-specified; mx.analyze_rows is the regime-b analysis, unchanged)
# --------------------------------------------------------------------------



def paired_ab(sel_a, sel_b):
    """Paired regime a vs regime b by (K_TRUE, rep)."""
    bmap = {(int(s["k_true"]), int(s["rep"])): s for s in sel_b}
    out = []
    for s in sel_a:
        key = (int(s["k_true"]), int(s["rep"]))
        b = bmap.get(key)
        row = {"k_true": key[0], "rep": key[1], "dataset_a": s["dataset_id"],
               "dataset_b": b["dataset_id"] if b else "MISSING"}
        for crit in ("Q", "Lap", "Lap_secondary400"):
            ka = s[f"k_{crit}"]
            kb = b[f"k_{crit}"] if b else "MISSING"
            row[f"k_{crit}_a"], row[f"k_{crit}_b"] = ka, kb
            row[f"outcome_{crit}_a"] = s[f"outcome_{crit}"]
            row[f"outcome_{crit}_b"] = b[f"outcome_{crit}"] if b else "MISSING"
            both = ka != "INCOMPLETE" and kb not in ("INCOMPLETE", "MISSING")
            row[f"diff_{crit}_a_minus_b"] = (int(ka) - int(kb)) if both else ""
        out.append(row)
    return out


def ab_summary(pairs):
    out = []
    for kt in K_TRUES:
        v = [p for p in pairs if p["k_true"] == kt]
        for crit in ("Q", "Lap", "Lap_secondary400"):
            d = [p for p in v if p[f"diff_{crit}_a_minus_b"] != ""]
            ea = [p[f"outcome_{crit}_a"] == "exact" for p in v]
            eb = [p[f"outcome_{crit}_b"] == "exact" for p in v]
            out.append({
                "k_true": kt, "criterion": crit, "n_pairs": len(v),
                "exact_a": sum(ea), "exact_b": sum(eb),
                "incomplete_a": sum(p[f"outcome_{crit}_a"] == "INCOMPLETE" for p in v),
                "incomplete_b": sum(p[f"outcome_{crit}_b"] == "INCOMPLETE" for p in v),
                "both_exact": sum(x and y for x, y in zip(ea, eb)),
                "a_exact_b_not": sum(x and not y for x, y in zip(ea, eb)),
                "b_exact_a_not": sum(y and not x for x, y in zip(ea, eb)),
                "n_both_complete": len(d),
                "a_gt_b": sum(p[f"diff_{crit}_a_minus_b"] > 0 for p in d),
                "a_eq_b": sum(p[f"diff_{crit}_a_minus_b"] == 0 for p in d),
                "a_lt_b": sum(p[f"diff_{crit}_a_minus_b"] < 0 for p in d),
                "mcnemar_exact_p": _mcnemar(sum(x and not y for x, y in zip(ea, eb)),
                                            sum(y and not x for x, y in zip(ea, eb)))})
    return out


def _mcnemar(b, c):
    from scipy.stats import binomtest
    n = b + c
    return 1.0 if n == 0 else float(binomtest(b, n, 0.5).pvalue)


def selected_k_stats(sel, tag):
    out = []
    for kt in K_TRUES:
        v = [s for s in sel if int(s["k_true"]) == kt]
        for crit in ("Q", "Lap", "Lap_secondary400"):
            comp = [int(s[f"k_{crit}"]) for s in v if s[f"k_{crit}"] != "INCOMPLETE"]
            ex = sum(k == kt for k in comp)
            lo, hi = rc.clopper_pearson(ex, len(v))
            out.append({"regime": tag, "k_true": kt, "criterion": crit, "n_datasets": len(v),
                        "n_complete": len(comp), "exact": ex, "exact_rate_of_10": ex / len(v),
                        "exact_ci_lo": lo, "exact_ci_hi": hi,
                        "under": sum(k < kt for k in comp), "over": sum(k > kt for k in comp),
                        "incomplete": len(v) - len(comp),
                        "mean_k_complete": stats.mean(comp) if comp else "",
                        "median_k_complete": stats.median(comp) if comp else "",
                        "min_k": min(comp) if comp else "", "max_k": max(comp) if comp else "",
                        "mae_complete": stats.mean(abs(k - kt) for k in comp) if comp else "",
                        "dist": json.dumps(dict(sorted(Counter(comp).items())))})
    return out


def init_agreement(sel, tag):
    out = []
    for kt in K_TRUES:
        v = [s for s in sel if int(s["k_true"]) == kt]
        for crit in ("Q", "Lap"):
            both = [s for s in v if s[f"k_{crit}_init0"] != "" and s[f"k_{crit}_init1"] != ""]
            agree = sum(str(s[f"k_{crit}_init0"]) == str(s[f"k_{crit}_init1"]) for s in both)
            out.append({"regime": tag, "k_true": kt, "criterion": crit,
                        "n_both_inits_complete": len(both), "agree": agree,
                        "agree_rate": agree / len(both) if both else ""})
    return out


def per_dataset_curves(rows, tag):
    g = defaultdict(dict)
    for r in rows:
        g[r["dataset_id"]][(int(r["k"]), int(r["t"]))] = r
    out = []
    for dsid, f in sorted(g.items()):
        r0 = next(iter(f.values()))
        for k in K_CANDS:
            rec = {"regime": tag, "dataset_id": dsid, "k_true": int(r0["k_true"]),
                   "rep": int(r0["rep"]), "k": k}
            for crit, col, sc in (("C_Q", "C_Q", None), ("C_Lap", "C_Lap", "lap_status")):
                vals = []
                for t in (0, 1):
                    x = f.get((k, t))
                    vals.append(float(x[col]) if x and x["status"] == "OK"
                                and (sc is None or x[sc] == "OK") else None)
                rec[f"{crit}_t0"], rec[f"{crit}_t1"] = ("" if vals[0] is None else vals[0],
                                                        "" if vals[1] is None else vals[1])
                rec[f"{crit}_mean"] = "" if None in vals else (vals[0] + vals[1]) / 2
            out.append(rec)
    return out


def clap_contrast(sel, tag):
    out = []
    for kt in K_TRUES:
        v = [s for s in sel if int(s["k_true"]) == kt]
        both = [s for s in v if s["k_Q"] != "INCOMPLETE" and s["k_Lap"] != "INCOMPLETE"]
        out.append({"regime": tag, "k_true": kt, "n_both_complete": len(both),
                    "same": sum(int(s["k_Q"]) == int(s["k_Lap"]) for s in both),
                    "Lap_gt_Q": sum(int(s["k_Lap"]) > int(s["k_Q"]) for s in both),
                    "Lap_lt_Q": sum(int(s["k_Lap"]) < int(s["k_Q"]) for s in both),
                    "Q_exact_Lap_not": sum(s["outcome_Q"] == "exact" and s["outcome_Lap"] != "exact"
                                           for s in v),
                    "Lap_exact_Q_not": sum(s["outcome_Lap"] == "exact" and s["outcome_Q"] != "exact"
                                           for s in v),
                    "Lap_incomplete": sum(s["k_Lap"] == "INCOMPLETE" for s in v)})
    return out


def analyze(run: Path, out: Path):
    need(not out.exists(), f"output exists: {out}")
    proto = json.loads((OUT_BASE / "protocol" / "protocol.json").read_text(encoding="utf-8"))
    for k, p in B_INPUTS.items():
        need(rc.sha256_file(p) == proto["regime_b_inputs_sha256"][k], f"regime-b input changed: {k}")
    rows = rc.read_csv(run / "per_fit.csv")
    need(len({r["fit_id"] for r in rows}) == len(rows), "duplicate fit_id in per_fit.csv")
    res = mx.analyze_rows(rows)
    rows_b = rc.read_csv(B_INPUTS["b_per_fit"])
    res_b = mx.analyze_rows(rows_b)           # recomputed with the same frozen function
    sel_b_file = rc.read_csv(B_INPUTS["b_selection_by_dataset"])
    for s_new, s_old in zip(res_b["selection"], sel_b_file):
        need(str(s_new["k_Q"]) == s_old["k_Q"] and str(s_new["k_Lap"]) == s_old["k_Lap"],
             f"regime-b recomputation differs from its committed analysis: {s_old['dataset_id']}")
    out.mkdir(parents=True)
    rc.write_csv(out / "selection_by_dataset.csv", res["selection"])
    rc.write_csv(out / "summary_by_cell.csv", res["summary"])
    rc.write_csv(out / "criterion_curves.csv", res["curves"])
    rc.write_csv(out / "term_steps_median.csv", res["steps"])
    rc.write_csv(out / "adjacent_gaps.csv", res["gaps"])
    rc.write_csv(out / "convergence_by_k.csv", res["convergence"])
    fails = [r for r in rows if r["status"] != "OK" or r["lap_status"] != "OK"]
    rc.write_csv(out / "failures.csv", fails or [{"none": ""}], FIT_FIELDS if fails else None)
    sk = selected_k_stats(res["selection"], "a") + selected_k_stats(res_b["selection"], "b")
    rc.write_csv(out / "selected_k_stats_a_and_b.csv", sk)
    ia = init_agreement(res["selection"], "a") + init_agreement(res_b["selection"], "b")
    rc.write_csv(out / "init_agreement_a_and_b.csv", ia)
    pairs = paired_ab(res["selection"], res_b["selection"])
    rc.write_csv(out / "paired_regime_a_vs_b.csv", pairs)
    abs_ = ab_summary(pairs)
    rc.write_csv(out / "paired_regime_a_vs_b_summary.csv", abs_)
    rc.write_csv(out / "cq_vs_clap_a_and_b.csv",
                 clap_contrast(res["selection"], "a") + clap_contrast(res_b["selection"], "b"))
    curves_ds = per_dataset_curves(rows, "a") + per_dataset_curves(rows_b, "b")
    rc.write_csv(out / "criterion_by_dataset_a_and_b.csv", curves_ds)
    rc.write_csv(out / "criterion_curves_regime_b_recomputed.csv", res_b["curves"])
    gen = []
    for kt in K_TRUES:
        for rep in range(N_REP):
            ds = generate_a(kt, data_seed(kt, rep))
            iu = np.triu_indices(N, 1)
            gen.append({"k_true": kt, "rep": rep, "data_seed": data_seed(kt, rep),
                        "y_density": float(ds.Y[iu].mean()),
                        "poisson_x_mean": float(ds.X[:, FAM_IDX["poisson"]].mean()),
                        "poisson_x_max": float(ds.X[:, FAM_IDX["poisson"]].max()),
                        "bern_x_mean": float(ds.X[:, FAM_IDX["bernoulli"]].mean())})
    rc.write_csv(out / "data_descriptives_regime_a.csv", gen)
    checks = dict(res["checks"])
    checks.update({"n_unique_fit_ids": len({r["fit_id"] for r in rows}),
                   "regime_b_recomputation_matches_committed": True,
                   "regime_b_inputs_sha256_unchanged": True})
    rc.write_json(out / "checks.json", checks)
    make_figures(out, sk, res["curves"], res_b["curves"], pairs, curves_ds)
    print(json.dumps(checks, indent=2))


# --------------------------------------------------------------------------
# figures (Japanese labels; from the analysis tables only)
# --------------------------------------------------------------------------

C_A, C_B = "#1f5fbf", "#d9822b"            # regime a / regime b
C_Q_, C_L_ = "#2a78d6", "#c2410c"          # C_Q / C_Lap
OUTC = {"exact": "#2f9e44", "under": "#1c7ed6", "over": "#e8590c", "INCOMPLETE": "#868e96"}


def _jp():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    names = {f.name for f in fm.fontManager.ttflist}
    for cand in ("Yu Gothic", "Meiryo", "BIZ UDGothic", "MS Gothic"):
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["savefig.dpi"] = 160
    return plt


def _line_panel(ax, series, title):
    """series: list of (label, color, marker, offset, {kt: (mean, n, list_of_k, n_incomplete)})."""
    ax.plot([4.5, 9.5], [4.5, 9.5], color="#999", lw=1, ls="--", label="理想（選択K = K_TRUE）")
    for lab, col, mk, off, d in series:
        xs = [kt + off for kt in K_TRUES]
        ys = [d[kt][0] for kt in K_TRUES]
        ax.plot(xs, ys, f"-{mk}", color=col, lw=2, ms=7, label=lab)
        for kt in K_TRUES:
            ks = d[kt][2]
            for kv, c in Counter(ks).items():
                ax.scatter(kt + off, kv, s=14 + 22 * c, facecolors="none", edgecolors=col,
                           alpha=0.55, lw=1)
            note = f"n={d[kt][1]}" + (f"\n未完了{d[kt][3]}" if d[kt][3] else "")
            ax.annotate(note, (kt + off, d[kt][0]), textcoords="offset points",
                        xytext=(6 if off >= 0 else -6, -16), fontsize=7, color=col,
                        ha="left" if off >= 0 else "right")
    ax.set_xticks(K_TRUES)
    ax.set_yticks(range(1, 11))
    ax.set_xlim(4.2, 9.8)
    ax.set_ylim(0.5, 10.5)
    ax.set_xlabel("生成時の潜在次元 K_TRUE")
    ax.set_ylabel("選択された K")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)


def _sel_dict(sk, regime, crit):
    d = {}
    for r in sk:
        if r["regime"] == regime and r["criterion"] == crit:
            dist = {int(k): v for k, v in json.loads(r["dist"]).items()}
            ks = [k for k, c in dist.items() for _ in range(c)]
            d[int(r["k_true"])] = (float(r["mean_k_complete"]) if r["mean_k_complete"] != ""
                                   else float("nan"), int(r["n_complete"]), ks, int(r["incomplete"]))
    return d


def make_figures(out, sk, curves_a, curves_b, pairs, curves_ds):
    plt = _jp()
    foot = ("線＝選択が完了したデータでの平均選択K（n＝完了データ数）。白抜き円＝各データの選択K"
            "（円が大きいほど同じKのデータが多い）。未完了（INCOMPLETE）は平均に含めず件数を表示。")
    # A: regime a, C_Q vs C_Lap
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    _line_panel(ax, [("C_Q", C_Q_, "o", -0.12, _sel_dict(sk, "a", "Q")),
                     ("C_Lap", C_L_, "s", 0.12, _sel_dict(sk, "a", "Lap"))],
                "図A 混合X・regime a：C_Q と C_Lap の選択K")
    fig.text(0.01, 0.005, foot, fontsize=6.5, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "figA_regime_a_CQ_vs_CLap.png")
    plt.close(fig)
    # B / C: regime a vs b per criterion
    for tag, crit, name in (("B", "Q", "C_Q"), ("C", "Lap", "C_Lap")):
        fig, ax = plt.subplots(figsize=(6.2, 5.0))
        _line_panel(ax, [("regime a", C_A, "o", -0.12, _sel_dict(sk, "a", crit)),
                         ("regime b（既存）", C_B, "^", 0.12, _sel_dict(sk, "b", crit))],
                    f"図{tag} 混合X：regime a と regime b の {name} による選択K")
        fig.text(0.01, 0.005, foot, fontsize=6.5, wrap=True)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(out / f"fig{tag}_regime_a_vs_b_{name}.png")
        plt.close(fig)
    # D: distribution of selected K (rows = criterion, cols = K_TRUE; a vs b side by side)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharey=True)
    for i, (crit, name) in enumerate((("Q", "C_Q"), ("Lap", "C_Lap"))):
        for j, kt in enumerate(K_TRUES):
            ax = axes[i][j]
            for regime, col, off in (("a", C_A, -0.2), ("b", C_B, 0.2)):
                r = next(x for x in sk if x["regime"] == regime and x["criterion"] == crit
                         and int(x["k_true"]) == kt)
                dist = {int(k): v for k, v in json.loads(r["dist"]).items()}
                ax.bar([k + off for k in K_CANDS], [dist.get(k, 0) for k in K_CANDS], 0.4,
                       color=col, label=f"regime {regime}")
                if int(r["incomplete"]):
                    ax.bar(11 + off, int(r["incomplete"]), 0.4, color=col, alpha=0.35, hatch="//")
            ax.axvline(kt, color="#2f9e44", lw=1.2, ls="--")
            ax.set_xticks(list(K_CANDS) + [11], [str(k) for k in K_CANDS] + ["未完了"], fontsize=7)
            ax.set_title(f"{name}, K_TRUE = {kt}", fontsize=9)
            ax.set_ylim(0, 10.5)
            if j == 0:
                ax.set_ylabel("データ数（各10）")
            if i == 1:
                ax.set_xlabel("選択された K（緑破線＝K_TRUE）")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle("図D 各 K_TRUE で選択された K の分布（regime a と b）", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figD_selected_k_distribution.png")
    plt.close(fig)
    # E: criterion curves (median of crit(K) - crit(K_TRUE)) + per-dataset thin lines, regime a
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    for i, (crit, col, name) in enumerate((("C_Q", C_Q_, "C_Q"), ("C_Lap", C_L_, "C_Lap"))):
        for j, kt in enumerate(K_TRUES):
            ax = axes[i][j]
            for regime, cc, ls, lw_thin in (("a", col, "-", 0.6), ("b", "#999", ":", 0.0)):
                dsets = defaultdict(dict)
                for r in curves_ds:
                    if r["regime"] == regime and int(r["k_true"]) == kt and r[f"{crit}_mean"] != "":
                        dsets[r["dataset_id"]][int(r["k"])] = float(r[f"{crit}_mean"])
                comp = [v for v in dsets.values() if len(v) == len(K_CANDS)]
                rel = [[v[k] - v[kt] for k in K_CANDS] for v in comp]
                if lw_thin:
                    for y in rel:
                        ax.plot(K_CANDS, y, color=cc, lw=lw_thin, alpha=0.35)
                if rel:
                    med = np.median(np.array(rel), axis=0)
                    ax.plot(K_CANDS, med, ls, color=cc if regime == "a" else "#555", lw=2.2,
                            label=f"regime {regime} 中央値（n={len(rel)}）")
            ax.axhline(0, color="#444", lw=0.8)
            ax.axvline(kt, color="#2f9e44", lw=1, ls="--")
            ax.set_xticks(K_CANDS)
            ax.set_title(f"{name}, K_TRUE = {kt}", fontsize=9)
            ax.set_xlabel("候補 K")
            if j == 0:
                ax.set_ylabel(f"{name}(K) − {name}(K_TRUE)\n（小さいほど選ばれやすい）")
            ax.legend(fontsize=7, frameon=False)
            ax.set_yscale("symlog", linthresh=50)
    fig.suptitle("図E 候補Kに対する基準曲線（regime a：細線＝各データ、太線＝中央値；点線＝regime b の中央値）"
                 "\n縦軸は ±50 を超えると対数目盛", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figE_criterion_curves.png")
    plt.close(fig)
    # F: stacked outcomes
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (crit, name) in zip(axes, (("Q", "C_Q"), ("Lap", "C_Lap"))):
        labels, xs = [], []
        x = 0
        for kt in K_TRUES:
            for regime in ("a", "b"):
                r = next(z for z in sk if z["regime"] == regime and z["criterion"] == crit
                         and int(z["k_true"]) == kt)
                bottom = 0
                for oc, key in (("exact", "exact"), ("under", "under"), ("over", "over"),
                                ("INCOMPLETE", "incomplete")):
                    v = int(r[key])
                    ax.bar(x, v, 0.7, bottom=bottom, color=OUTC[oc],
                           label={"exact": "正解", "under": "過小", "over": "過大",
                                  "INCOMPLETE": "未完了"}[oc] if x == 0 else None)
                    if v:
                        ax.text(x, bottom + v / 2, str(v), ha="center", va="center", fontsize=8,
                                color="white")
                    bottom += v
                labels.append(f"K={kt}\n{regime}")
                xs.append(x)
                x += 1
            x += 0.5
        ax.set_xticks(xs, labels, fontsize=8)
        ax.set_ylim(0, 10.5)
        ax.set_title(f"{name}", fontsize=10)
        ax.set_ylabel("データ数（各10）")
    axes[0].legend(fontsize=8, frameon=False, loc="upper right", ncol=2)
    fig.suptitle("図F 正解・過小・過大・未完了の内訳（混合X、regime a と b、母数10）", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figF_outcome_breakdown.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tech-check")
    ap.add_argument("--pilot")
    ap.add_argument("--freeze")
    ap.add_argument("--pilot-dir")
    ap.add_argument("--tech-dir")
    ap.add_argument("--execute")
    ap.add_argument("--protocol")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--deadline")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--analyze")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.tech_check:
        return tech_check(ROOT / a.tech_check)
    if a.pilot:
        return pilot(ROOT / a.pilot, a.workers)
    if a.freeze:
        return freeze(ROOT / a.freeze, ROOT / a.pilot_dir, ROOT / a.tech_dir, a.workers) or 0
    if a.execute:
        return execute(ROOT / a.protocol, ROOT / a.execute, a.resume, a.deadline, a.workers) or 0
    if a.analyze:
        return analyze(ROOT / a.analyze, ROOT / a.out) or 0
    ap.error("no mode")


if __name__ == "__main__":
    raise SystemExit(main())
