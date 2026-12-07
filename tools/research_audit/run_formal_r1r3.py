"""FORMAL R1 (K_TRUE = 1..9) and R3 (d = 5..60) runner for the formal mu_x model.  Design: formal_r1r3_design.py.

modes   check                 generator / calibration / information / seed checks, no fit (writes nothing)
        freeze EXP            EXP in R1A R1B R3: protocol.json, manifest.csv, preflight.json, information_pre_fit.csv
        smoke                 technical smoke test: <= 40 short fits (3 iterations) on PILOT seeds (reps 100+),
                              never research data; writes pilot/smoke.csv
        execute EXP [--resume]  REFUSES unless protocol/APPROVAL.txt exists, names the protocol SHA-256 and contains
                              the line 'APPROVED-BY-RESEARCHER' (written by the researcher, not by an agent)
Outputs: expfam/results/formal_r1r3_20261207/<exp lower>/{protocol,run}, .../pilot.
Conventions as run_formal_robust.py: failed fits are results (recorded, never retried or dropped), outputs are
write-once, code and protocol hashes are checked at execute, data hashes are frozen and re-checked for every fit.
R1B fits are 20 iterations with a state copy after iteration 10 (the snapshot wrapper of run_formal_robust.py, which
only copies state; bit identity with plain fits is tested in test_formal_robust.py and re-checked by the smoke test).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_robust as rr  # noqa: E402  (eval_state, snapshot wrapper, helpers)
import run_mux_comparison as rm  # noqa: E402

ROOT = rm.ROOT
import em_runner_intercept as eri  # noqa: E402
import fair_x_design as fd  # noqa: E402
import formal_model as fmod  # noqa: E402
import formal_r1r3_design as r3d  # noqa: E402
import formal_robust_design as rd  # noqa: E402
import k_exp2_design as kd  # noqa: E402

OUT = ROOT / "expfam" / "results" / "formal_r1r3_20261207"
N_WORKERS = 8
SMOKE_ITER = 3
SMOKE_REPS = (100, 101)
APPROVAL_LINE = "APPROVED-BY-RESEARCHER"
OWN_CODE = sorted(set(rr.OWN_CODE) | {"expfam/src/experimental/formal_r1r3_design.py",
                                      "tools/research_audit/run_formal_r1r3.py"})
ANALYSIS_CODE = ["tools/research_audit/analyze_formal_r1r3.py"]   # recorded at freeze (pre-registration)
FIELDS = ["fit_id", "exp", "study", "regime", "mode", "k_true", "rep", "k", "d", "xset", "how", "arm", "t",
          "num_iter", "data_seed", "init_seed", "mc_seed", "status", "failure_reason", "fit_family_x", "estimate_mu",
          "fix_x", "x_hash", "y_hash", "rmse_c_mean", "rmse_u_mean", "rmse_c_last", "mu_rmse_all", "mu_hat", "w0_hat",
          "w_hat", "f_rownorm_hat", "Q_strict", "C_Q", "C_Q_with_mu", "max_eta_x", "max_eta_y", "retry_count",
          "replacement_count", "seed_rescue_count", "nan_count", "mstep_q_decreases", "q_min_diff",
          "q_rel_change_last", "runtime_s", "state_file", "state_sha256"]
SNAP_FIELDS = [f"{key}_{s}" for s in (10, 20) for key in ("Q_strict", "C_Q", "C_Q_with_mu", "C_Lap", "C_Lap_status",
                                                          "w0", "w", "mu_mean", "rmse_c_mean", "q_decreases_upto")]
FIELDS_R1B = FIELDS + SNAP_FIELDS

ANALYSIS_PLAN = {
    "common": "unit = dataset (K_TRUE, rep); the 2 inits are averaged within a dataset (not independent samples); "
              "paired differences between arms on the same dataset; mean, t 95% CI and dataset-level bootstrap 95% CI "
              "(B = 10000, seed 20261208); direction counts; failed fits reported, never retried; a dataset with a "
              "failed fit is excluded from the affected contrast only (count reported); no convergence claim "
              "(fixed iterations, KI-024); M-step Q decreases reported; init spread = |t0 - t1| per dataset.",
    "R1A": "primary rmse_c_mean (centred Procrustes RMSE of the posterior-mean Z) per K_TRUE and arm (regime I). "
           "Contrasts per K_TRUE: P-FG - P-COR, M-FG - M-COR, YO - P-COR, YO - M-COR, M-COR - P-COR.  K trend: "
           "per arm the dataset-level RMSE regressed on K_TRUE (OLS slope and its t CI over the 90 datasets, "
           "descriptive) and the observed - predicted gap (predictor from the true parameters, frozen at freeze) per "
           "K_TRUE.  Optimisation difficulty: init spread, Q decreases, runtime per K_TRUE.  Regime T vs I (K_TRUE "
           "1, 5, 9, same Z / U / uniforms): paired difference T - I per arm.  Reading rule: 'RMSE does not depend on "
           "K_TRUE beyond the information predictor' is stated only if the observed - predicted gap has a slope CI "
           "that contains 0; otherwise the size of the slope is reported.",
    "R1B": "per dataset x cell x iteration (10, 20; 20 primary): selected K = argmin over the candidates "
           "max(1, K_TRUE-3)..K_TRUE+3 of the 2-init mean C_Q (ties within 1e-9 -> smaller K); same for C_Lap v2 "
           "(all candidates OK, else 'incomplete', reported).  Outcomes per K_TRUE: correct / under / over counts, "
           "Wilson 95% CI of the correct rate; gap+1 = C(K_TRUE+1) - C(K_TRUE) and gap-1 = C(K_TRUE-1) - C(K_TRUE). "
           "K_TRUE = 1 is reported separately (only over-selection is possible: lower bound of the grid). "
           "Confirmatory comparisons (exact two-sided McNemar over the 80 datasets of K_TRUE 2..9, Holm over the "
           "two): (i) C_Q vs C_Lap correct, P-COR regime I; (ii) P-COR vs P-FG correct with C_Q.  Descriptive: "
           "per-init selections, 10 vs 20 iteration agreement, M-COR (K_TRUE 2, 5, 8), regime T (K_TRUE 5, 9).",
    "R3": "primary rmse_c_mean per d x K_TRUE x arm x mode.  Mode A (per-column information fixed): per arm the "
          "dataset-level RMSE against log d (OLS slope, t CI), and paired contrasts between consecutive d on the same "
          "dataset (Z, Y shared; X drawn per d).  Mode B (total X information fixed): the same; the A - B "
          "difference at each d (paired) separates 'more information' from 'more columns'.  Family: FG - COR per "
          "set (B, P, M) and d.  YO - COR per d.  Computation: runtime_s per d (median).  d < K (d = 5, K_TRUE = 7): "
          "reported separately (X cannot inform all K directions; rank F = 5).  The d = 15 mode A P / M arms and YO "
          "are the R1A regime I fits (same jobs, see r3_reuse_map); they are read, not refitted.",
}


# ------------------------------------------------------------------------------------------------ fits
def fit_spec(job: dict, d: dict) -> dict:
    fams, how = d["fams"], job["how"]
    if how == "yonly":
        return {"family_x": "gaussian", "family_x_list": None, "estimate_mu": False, "fix_x": True, "label": "yonly"}
    if how == "gaussian":
        return {"family_x": "gaussian", "family_x_list": None, "estimate_mu": True, "fix_x": False, "label": "gaussian"}
    if len(set(fams)) == 1:
        return {"family_x": fams[0], "family_x_list": None, "estimate_mu": True, "fix_x": False, "label": fams[0]}
    return {"family_x": None, "family_x_list": list(fams), "estimate_mu": True, "fix_x": False, "label": "per-column"}


def _fit(X, Y, k, sp, num_iter, init_seed, mc_seed, snap_at=()):
    if not snap_at:
        return fmod.fit_formal(X, Y, "bernoulli", k, family_x=sp["family_x"], family_x_list=sp["family_x_list"],
                               estimate_mu=sp["estimate_mu"], num_iter=num_iter, init_seed=init_seed,
                               mc_seed=mc_seed, fix_x=sp["fix_x"]), {}
    orig = (eri.DualExpFamLSMInterceptConsistent, eri.DualExpFamLSMPerColumnInterceptConsistent)
    rr._SNAPS.clear()
    rr._SNAP_AT = tuple(snap_at)
    eri.DualExpFamLSMInterceptConsistent = rr._snapshot_class(orig[0])
    eri.DualExpFamLSMPerColumnInterceptConsistent = rr._snapshot_class(orig[1])
    try:
        r = fmod.fit_formal(X, Y, "bernoulli", k, family_x=sp["family_x"], family_x_list=sp["family_x_list"],
                            estimate_mu=sp["estimate_mu"], num_iter=num_iter, init_seed=init_seed, mc_seed=mc_seed,
                            fix_x=sp["fix_x"])
    finally:
        eri.DualExpFamLSMInterceptConsistent, eri.DualExpFamLSMPerColumnInterceptConsistent = orig
        rr._SNAP_AT = ()
    snaps = dict(rr._SNAPS)
    rr._SNAPS.clear()
    return r, snaps


def fit_one(job: dict, state_dir: str | None, expected: dict | None, num_iter: int | None = None) -> dict:
    t0 = time.perf_counter()
    row = {k: job.get(k, "") for k in FIELDS_R1B}
    total = int(num_iter or job["num_iter"])
    snap_at = tuple(s for s in r3d.R1B_SNAPSHOTS if s < total) if job["exp"] == "R1B" else ()
    row["num_iter"] = total
    try:
        d = r3d.job_data(job)
        X, Y = d["X"], d["Y"]
        sp = fit_spec(job, d)
        row.update(x_hash=kd.array_hash(X), y_hash=kd.array_hash(Y), fit_family_x=sp["label"],
                   estimate_mu=sp["estimate_mu"], fix_x=sp["fix_x"])
        if expected and (row["x_hash"], row["y_hash"]) != (expected["x_hash"], expected["y_hash"]):
            row.update(status="STOP_DATA_HASH", failure_reason="data differ from the frozen preflight")
            return row
        k, kt = int(job["k"]), int(job["k_true"])
        r, snaps = _fit(X, Y, k, sp, total, int(job["init_seed"]), int(job["mc_seed"]), snap_at)
        bad = [f"{key}={r.get(key)}" for key in ("retry_count", "replacement_count", "seed_rescue_count",
                                                  "nan_count") if int(r.get(key, 0) or 0)]
        if r.get("q_bic_failed") or not np.isfinite(float(r["Q_strict"])):
            bad.append("Q_strict not computed")
        for key in ("Z_samples", "F", "w0", "w", "mu", "sigma"):
            if not np.all(np.isfinite(np.asarray(r[key], float))):
                bad.append(f"non-finite {key}")
        if [s for s in snap_at if s not in snaps]:
            bad.append("snapshot missing")
        hist = r.get("mstep_q_history") or []
        qa = [h["q_after"] for h in hist]
        qd = [h["q_diff"] for h in hist]
        zm = r["Z_samples"].mean(axis=2)
        mu_hat, Fh = np.asarray(r["mu"], float), np.asarray(r["F"], float)
        rmse = {"rmse_c_mean": rr._r(fd.procrustes_rmse(zm, d["Z"], True)),
                "rmse_u_mean": rr._r(fd.procrustes_rmse(zm, d["Z"], False)),
                "rmse_c_last": rr._r(fd.procrustes_rmse(r["Z_est"], d["Z"], True))} if k == kt else {}
        row.update(status="OK" if not bad else "FAILED", failure_reason="; ".join(bad), **rmse,
                   mu_hat=json.dumps([float(v) for v in mu_hat]), w0_hat=rr._r(r["w0"]), w_hat=rr._r(r["w"]),
                   f_rownorm_hat=json.dumps([float(v) for v in np.linalg.norm(Fh, axis=1)]),
                   Q_strict=rr._r(r["Q_strict"]), C_Q=rr._r(r["bic"]), C_Q_with_mu=rr._r(r["bic_with_mu"]),
                   max_eta_x=rr._r(np.max(r["Z_est"] @ Fh.T + mu_hat)) if not sp["fix_x"] else "",
                   max_eta_y=rr._r(np.max(float(r["w0"]) + float(r["w"]) * (r["Z_est"] @ r["Z_est"].T))),
                   retry_count=r.get("retry_count", ""), replacement_count=r.get("replacement_count", ""),
                   seed_rescue_count=r.get("seed_rescue_count", ""), nan_count=r.get("nan_count", ""),
                   mstep_q_decreases=sum(bool(h["decreased"]) for h in hist), q_min_diff=rr._r(min(qd)) if qd else "",
                   q_rel_change_last=rr._r(abs(qa[-1] - qa[-2]) / abs(qa[-2])) if len(qa) > 1 and qa[-2] else "")
        if sp["estimate_mu"] and (sp["label"] != "gaussian" or set(d["fams"]) == {"gaussian"}):
            row["mu_rmse_all"] = rr._r(np.sqrt(np.mean((mu_hat - d["mu"]) ** 2)))
        if job["exp"] == "R1B":
            states = {s: (snaps[s][0], snaps[s][1]) for s in snap_at if s in snaps}
            for s, (m, zs) in states.items():
                ev = rr.eval_state(m, zs, X, Y, k, sp["estimate_mu"], bool(job["clap"]) and not bad)
                row.update(_snap_row(s, ev, m.params, zs, hist, d["Z"], k == kt))
            ev = {"Q_strict": float(r["Q_strict"]), "C_Q": float(r["bic"]), "C_Q_with_mu": float(r["bic_with_mu"])}
            if bool(job["clap"]) and not bad:
                ev.update({a: b for a, b in rr.eval_state(r["model"], r["Z_samples"], X, Y, k, sp["estimate_mu"],
                                                          True).items() if a.startswith("C_Lap")})
            else:
                ev.update(C_Lap=float("nan"), C_Lap_status="not_evaluated")
            row.update(_snap_row(total, ev, r["model"].params, r["Z_samples"], hist, d["Z"], k == kt))
        if state_dir and not bad:
            spath = Path(state_dir) / f"{job['fit_id']}.npz"
            extra = {}
            for s in snap_at:
                m, zs = snaps[s]
                extra.update({f"Z_samples_{s}": zs, f"F_{s}": m.params["F"], f"mu_{s}": m.params["mu"],
                              f"w0_{s}": m.params["w0"], f"w_{s}": m.params["w"]})
            with open(spath, "xb") as f:
                np.savez_compressed(f, Z_samples=r["Z_samples"], Z_est=r["Z_est"], F=r["F"], sigma=r["sigma"],
                                    mu=r["mu"], w0=r["w0"], w=r["w"], q_after=np.array(qa, float),
                                    q_before=np.array([h["q_before"] for h in hist], float), **extra)
            row.update(state_file=spath.name, state_sha256=rm.sha256_file(spath))
    except Exception as exc:  # a failed fit is a result
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {exc}"[:500])
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


def _snap_row(s, ev, params, zs, hist, Ztrue, at_true) -> dict:
    out = {f"Q_strict_{s}": rr._r(ev["Q_strict"]), f"C_Q_{s}": rr._r(ev["C_Q"]),
           f"C_Q_with_mu_{s}": rr._r(ev["C_Q_with_mu"]), f"C_Lap_{s}": rr._r(ev["C_Lap"]),
           f"C_Lap_status_{s}": ev["C_Lap_status"], f"w0_{s}": rr._r(params["w0"]), f"w_{s}": rr._r(params["w"]),
           f"mu_mean_{s}": rr._r(np.mean(params["mu"])),
           f"q_decreases_upto_{s}": sum(bool(h["decreased"]) for h in hist if h["iteration"] <= s)}
    if at_true:
        out[f"rmse_c_mean_{s}"] = rr._r(fd.procrustes_rmse(zs.mean(axis=2), Ztrue, True))
    return out


# ------------------------------------------------------------------------------------------------ checks / freeze
def information_rows(exp: str) -> list[dict]:
    """Per dataset x X set: population / sample J_X, loadings, mu, predictor (true parameters).  Before any fit."""
    rows, seen = [], set()
    for j in r3d.manifest(exp) + ([] if exp != "R3" else []):
        key = (j["regime"], j.get("mode", ""), j["k_true"], j["rep"], j["xset"], j["d"], j["how"] == "yonly")
        if key in seen:
            continue
        seen.add(key)
        d = r3d.job_data(j)
        kt = int(j["k_true"])
        if j["how"] == "yonly":
            pr = rd.predicted_rmse(d["Z"], [], [], np.zeros((0, kt)), d["w0"], d["w"], use_x=False)
            rows.append({"regime": j["regime"], "mode": j.get("mode", ""), "k_true": kt, "rep": j["rep"], "d": 0,
                         "xset": "none", "pred_rmse": pr["pred_rmse"], "y_trace_node_mean": pr["y_trace_node_mean"],
                         "w0": d["w0"], "w": d["w"]})
            continue
        pj = np.linalg.eigvalsh(r3d.population_jx(d["spec"], d["U"]))
        sj = np.linalg.eigvalsh(rd.sample_jx(d["fams"], d["mu"], d["F"], d["Z"]))
        pr = rd.predicted_rmse(d["Z"], d["fams"], d["mu"], d["F"], d["w0"], d["w"])
        fn = np.linalg.norm(d["F"], axis=1)
        rows.append({"regime": j["regime"], "mode": j.get("mode", ""), "k_true": kt, "rep": j["rep"],
                     "d": int(j["d"]), "xset": j["xset"], "col_target": r3d.job_target(j),
                     "pop_eig_min": float(pj.min()), "pop_eig_max": float(pj.max()), "pop_trace": float(pj.sum()),
                     "sample_eig_min": float(sj.min()), "sample_eig_max": float(sj.max()),
                     "rank_F": int(np.linalg.matrix_rank(d["F"])), "f_norm_min": float(fn.min()),
                     "f_norm_max": float(fn.max()), "mu_mean": float(d["mu"].mean()),
                     "pred_rmse": pr["pred_rmse"], "x_trace_node_mean": pr["x_trace_node_mean"],
                     "y_trace_node_mean": pr["y_trace_node_mean"], "x_over_y": pr["x_trace_node_mean"] /
                     pr["y_trace_node_mean"], "w0": d["w0"], "w": d["w"]})
    return rows


def preflight(exp: str) -> dict:
    out = {}
    for j in r3d.manifest(exp):
        key = pkey(j)
        if key in out:
            continue
        d = r3d.job_data(j)
        X, Y = d["X"], d["Y"]
        up = Y[np.triu_indices(Y.shape[0], 1)]
        bad = []
        for c, fam in enumerate(d["fams"]):
            col = X[:, c]
            if fam == "bernoulli" and not np.all(np.isin(col, (0.0, 1.0))):
                bad.append(f"col{c} not binary")
            if fam == "poisson" and (np.any(col < 0) or np.any(col != np.round(col))):
                bad.append(f"col{c} not count")
        out[key] = {"x_hash": kd.array_hash(X), "y_hash": kd.array_hash(Y), "data_seed": int(j["data_seed"]),
                    "x_max": float(X.max()), "const_cols": int(np.sum(X.std(axis=0) == 0)),
                    "y_mean": float(up.mean()), "y_symmetric": bool(np.allclose(Y, Y.T)),
                    "finite": bool(np.all(np.isfinite(X)) and np.all(np.isfinite(Y))), "support_problems": bad}
    return out


def pkey(j: dict) -> str:
    return f"{j['regime']}|{j.get('mode', '')}|{j['k_true']}|{j['rep']}|{j['xset']}|{j['d']}|{r3d.job_target(j)!r}"


def cmd_check() -> dict:
    """No fit.  Calibration, information matching, seeds, reuse identity.  Returns a summary (printed)."""
    out = {"y_calibration": {f"{reg}{k}": r3d.y_calibration(reg, k) for reg in ("I", "T") for k in r3d.R1_K
                             if reg == "I" or k in r3d.R1A_T_K + (r3d.K_REF,) or k in (5, 9)}}
    unmatched = []
    for exp in ("R1A", "R1B", "R3"):
        for j in r3d.manifest(exp):
            spec = r3d.set_spec(j["xset"], int(j["d"]), r3d.job_target(j))
            if any(not np.isfinite(s[2]) for s in spec):
                unmatched.append(j["fit_id"])
    out["unmatched_jobs"] = len(unmatched)
    seeds = r3d.new_data_seeds()
    out["seed_overlap_formal_robust"] = len(seeds & rd.new_data_seeds())
    import formal_main_design as fm
    out["seed_overlap_formal_main"] = len(seeds & fm.new_data_seeds())
    old = {kd.data_seed(se, kt, r) for se in kd.SERIES for kt in range(1, 11) for r in range(20)}
    out["seed_overlap_k_exp2"] = len(seeds & old)
    out["fits"] = {e: len(r3d.manifest(e)) for e in ("R1A", "R1B", "R3")}
    out["r3_reused_from_r1a"] = len(r3d.r3_reuse_map())
    return out


def cmd_freeze(exp: str) -> None:
    out = OUT / exp.lower()
    pdir = out / "protocol"
    pdir.mkdir(parents=True, exist_ok=False)
    man = r3d.manifest(exp)
    if len(man) > r3d.CAPS[exp]:
        raise rm.Stop("manifest exceeds the cap")
    pre = preflight(exp)
    bad = [k for k, v in pre.items() if not v["finite"] or v["const_cols"] or not v["y_symmetric"]
           or v["support_problems"]]
    if bad:
        raise rm.Stop(f"preflight problems: {bad[:5]}")
    info = information_rows(exp)
    rm.write_csv_new(pdir / "manifest.csv", man, list(dict.fromkeys(k for j in man for k in j)))
    with open(pdir / "preflight.json", "x") as f:
        json.dump(pre, f, indent=2)
    rm.write_csv_new(pdir / "information_pre_fit.csv", info, list(dict.fromkeys(k for r in info for k in r)))
    proto = {"experiment": f"FORMAL {exp}", "design_version": r3d.DESIGN_VERSION, "model": fmod.FORMAL_MODEL_VERSION,
             "estimator": fmod.ESTIMATOR, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "git_head": rm._git("rev-parse", "HEAD"), "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
             "code_sha256": {p: rm.sha256_file(ROOT / p) for p in OWN_CODE},
             "analysis_code_sha256": {p: rm.sha256_file(ROOT / p) for p in ANALYSIS_CODE},
             "design_doc": "formal_r1r3_design.py module docstring; reports/formal_r1r3_design_20261207/",
             "n": r3d.N, "kappa": r3d.KAPPA, "k_ref": r3d.K_REF, "density": r3d.DENSITY, "inits": r3d.INITS,
             "reps": r3d.REPS, "num_iter": {"R1A": r3d.R1A_ITER, "R1B": r3d.R1B_ITER, "R3": r3d.R3_ITER}[exp],
             "snapshots": list(r3d.R1B_SNAPSHOTS) if exp == "R1B" else [],
             "candidate_rule": "max(1, K_TRUE - 3) .. K_TRUE + 3" if exp == "R1B" else "K = K_TRUE",
             "y_calibration": {f"{reg}{k}": r3d.y_calibration(reg, k) for reg in ("I", "T") for k in r3d.R1_K
                               if reg == "I" or k in (1, 3, 5, 9)},
             "expected_fits": len(man), "cap": r3d.CAPS[exp], "manifest_sha256": rm.manifest_sha(man),
             "reuse": r3d.r3_reuse_map() if exp == "R3" else {},
             "analysis_plan": {"common": ANALYSIS_PLAN["common"], exp: ANALYSIS_PLAN[exp]}, "tie_tol": r3d.TIE_TOL,
             "workers": N_WORKERS,
             "failure_handling": "failed fits recorded with reason, never retried or dropped; STOP_DATA_HASH or an "
                                 "exception outside a fit stops the run",
             "stop_conditions": "data hash mismatch; code / protocol change; cap reached; disk < 5 GB; > 10% failed "
                                "fits in the first 80 (stopped for inspection); approval missing"}
    with open(pdir / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print(exp, "protocol sha256", rm.sha256_file(pdir / "protocol.json"), "fits", len(man))


# ------------------------------------------------------------------------------------------------ smoke
SMOKE_CASES = [  # (exp, regime, mode, K_TRUE, k, d, xset, how) - extreme / edge cells, PILOT seeds only
    ("R1A", "I", "", 1, 1, 15, "P", "correct"), ("R1A", "I", "", 9, 9, 15, "M", "correct"),
    ("R1A", "T", "", 1, 1, 15, "P", "gaussian"), ("R1A", "T", "", 9, 9, 15, "P", "correct"),
    ("R1A", "I", "", 9, 9, 15, "P", "yonly"), ("R1B", "I", "", 9, 12, 15, "P", "correct"),
    ("R1B", "I", "", 1, 4, 15, "P", "gaussian"), ("R1B", "I", "", 8, 11, 15, "M", "correct"),
    ("R1B", "T", "", 9, 6, 15, "P", "correct"), ("R1B", "I", "", 2, 1, 15, "P", "correct"),
    ("R3", "I", "A", 7, 7, 5, "B", "correct"), ("R3", "I", "B", 7, 7, 5, "B", "correct"),
    ("R3", "I", "A", 7, 7, 60, "M", "correct"), ("R3", "I", "A", 3, 3, 60, "G", "correct"),
    ("R3", "I", "B", 3, 3, 60, "P", "gaussian"), ("R3", "I", "A", 3, 3, 5, "M", "gaussian"),
]


def _smoke_job(case, rep, t=0):
    exp, reg, mode, kt, k, d, xset, how = case
    ds = r3d.dataset_seed(kt, rep)
    study = "R1" if exp != "R3" else f"R3{mode}"
    return {"exp": exp, "fit_id": f"SMOKE-{exp}-{reg}{mode}-KT{kt}-k{k:02d}-d{d}-{xset}-{how}-r{rep}", "study": study,
            "regime": reg, "mode": mode, "k_true": kt, "rep": rep, "k": k, "d": d, "xset": xset, "how": how,
            "arm": f"{xset}-{how}", "t": t, "num_iter": SMOKE_ITER, "clap": exp == "R1B", "data_seed": ds,
            "init_seed": kd.init_seed(ds, t), "mc_seed": kd.mc_seed(ds, t)}


def _smoke_identity(rep):
    """Snapshot wrapper on R1 data: iteration-2 copy of a 3-iteration fit == plain 2-iteration fit (mixed X)."""
    job = _smoke_job(("R1B", "I", "", 5, 5, 15, "M", "correct"), rep)
    d = r3d.job_data(job)
    sp = fit_spec(job, d)
    plain, _ = _fit(d["X"], d["Y"], 5, sp, 2, job["init_seed"], job["mc_seed"])
    _, snaps = _fit(d["X"], d["Y"], 5, sp, 3, job["init_seed"], job["mc_seed"], (2,))
    m, zs = snaps[2]
    ev = rr.eval_state(m, zs, d["X"], d["Y"], 5, True, False)
    same = (np.array_equal(zs, plain["Z_samples"]) and ev["Q_strict"] == float(plain["Q_strict"])
            and ev["C_Q"] == float(plain["bic"]) and np.array_equal(m.params["F"], plain["F"]))
    return {"fit_id": f"SMOKE-identity-r{rep}", "status": "OK" if same else "FAILED",
            "failure_reason": "" if same else "snapshot differs from the plain fit", "runtime_s": 0.0,
            "exp": "identity"}


def cmd_smoke() -> None:
    pdir = OUT / "pilot"
    pdir.mkdir(parents=True, exist_ok=False)
    jobs = [_smoke_job(c, SMOKE_REPS[0]) for c in SMOKE_CASES]
    if len(jobs) + 1 > r3d.CAPS["PILOT"]:
        raise rm.Stop("pilot cap")
    rows = []
    with ProcessPoolExecutor(N_WORKERS) as ex:
        futs = [ex.submit(fit_one, j, None, None) for j in jobs] + [ex.submit(_smoke_identity, SMOKE_REPS[1])]
        for fu in as_completed(futs):
            r = fu.result()
            rows.append(r)
            print(r["fit_id"], r["status"], r["runtime_s"], str(r.get("failure_reason", ""))[:200],
                  r.get("C_Lap_status_3", ""), flush=True)
    fields = list(dict.fromkeys(FIELDS_R1B + [f"{k}_3" for k in ("Q_strict", "C_Q", "C_Q_with_mu", "C_Lap",
                                                                  "C_Lap_status", "w0", "w", "mu_mean",
                                                                  "rmse_c_mean", "q_decreases_upto")]))
    rm.write_csv_new(pdir / "smoke.csv", sorted(rows, key=lambda r: r["fit_id"]), fields)
    with open(pdir / "smoke_info.json", "x") as f:
        json.dump({"git_head": rm._git("rev-parse", "HEAD"), "n_fits": len(rows), "iterations": SMOKE_ITER,
                   "seeds": "pilot reps 100 / 101 (dataset seeds disjoint from the research reps 0..9)",
                   "note": "technical smoke test: not a result; only checks that every edge cell runs, C_Lap v2 "
                           "status, and the snapshot identity on mixed X; runtime per iteration for the budget",
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)


# ------------------------------------------------------------------------------------------------ execute
def recorded_fits() -> int:
    n = 0
    for p in list(OUT.glob("*/run/per_fit.csv")) + list(OUT.glob("pilot/smoke.csv")):
        with open(p, newline="") as f:
            n += sum(1 for _ in csv.DictReader(f))
    return n


def cmd_execute(exp: str, resume: bool) -> None:
    out = OUT / exp.lower()
    proto = json.loads((out / "protocol" / "protocol.json").read_text())
    for p, h in proto["code_sha256"].items():
        if rm.sha256_file(ROOT / p) != h:
            raise rm.Stop(f"code changed since freeze: {p}")
    if rm.manifest_sha(r3d.manifest(exp)) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    sha = rm.sha256_file(out / "protocol" / "protocol.json")
    appr = out / "protocol" / "APPROVAL.txt"
    text = appr.read_text(encoding="utf-8") if appr.exists() else ""
    if sha not in text or APPROVAL_LINE not in text:
        raise rm.Stop("not approved: protocol/APPROVAL.txt must name the protocol SHA-256 and contain "
                      f"'{APPROVAL_LINE}' (written by the researcher)")
    rdir = out / "run"
    rdir.mkdir(exist_ok=True)
    pre = json.loads((out / "protocol" / "preflight.json").read_text())
    jobs = r3d.manifest(exp)
    csv_path = rdir / "per_fit.csv"
    done = set()
    if csv_path.exists():
        if not resume:
            raise rm.Stop(f"{csv_path} exists; use --resume")
        with open(csv_path, newline="") as f:
            done = {r["fit_id"] for r in csv.DictReader(f)}
    todo = sorted([j for j in jobs if j["fit_id"] not in done], key=lambda j: (-int(j["k"]), -int(j["d"]), j["fit_id"]))
    if len(done) + len(todo) > r3d.CAPS[exp]:
        raise rm.Stop("cap")
    if not (rdir / "runinfo.json").exists():
        with open(rdir / "runinfo.json", "x") as f:
            json.dump({"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"),
                       "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                       "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version,
                       "numpy": np.__version__, "workers": N_WORKERS}, f, indent=2)
    print(f"{len(done)} recorded, {len(todo)} to run", flush=True)
    (rdir / "states").mkdir(exist_ok=True)
    fields = FIELDS_R1B if exp == "R1B" else FIELDS
    new = not csv_path.exists()
    n_fail = 0
    with open(csv_path, "a", newline="") as f, ProcessPoolExecutor(N_WORKERS) as ex:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        if new:
            w.writeheader()
        futs = {ex.submit(fit_one, j, str(rdir / "states"), pre[pkey(j)]): j for j in todo}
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
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check":
        print(json.dumps(cmd_check(), indent=1, default=str))
    elif mode == "freeze":
        cmd_freeze(sys.argv[2])
    elif mode == "smoke":
        cmd_smoke()
    elif mode == "execute":
        cmd_execute(sys.argv[2], "--resume" in sys.argv)
    else:
        raise SystemExit(__doc__)
