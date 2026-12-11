"""FORMAL-MAIN runner (A1, C2, C1, B1, A2) for the formal mu_x model.  Design: formal_main_design.py.

modes   freeze EXP | pilot | execute EXP [--resume]
        outputs: expfam/results/formal_main_20261207/<exp lower>/{protocol,run} and .../pilot
Conventions (as run_mux_ext.py): a failed fit is a result (recorded, never retried, never dropped); outputs are
write-once; protocol + code hashes are checked at execute; the approval file must name the protocol SHA-256;
data hashes of every dataset are frozen at freeze time and re-checked for every fit (STOP on mismatch).
Budget: per-experiment caps (fm.CAPS), pilots <= fm.PILOT_CAP, all main fits + pilots <= 4168 (<= 4200 absolute).
Fits go through formal_model.fit_formal (frozen estimator).  Nothing here changes a computation.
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
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mux_comparison as rm  # noqa: E402  (helpers: _git, sha256_file, manifest_sha, write_csv_new, Stop)

ROOT = rm.ROOT
import fair_x_design as fd  # noqa: E402
import formal_main_design as fm  # noqa: E402
import formal_model as fmod  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import mu_x_ext_design as xd  # noqa: E402

OUT = ROOT / "expfam" / "results" / "formal_main_20261207"
N_WORKERS = 8
TOTAL_CAP = 4168
PILOT_ITER = 3
OWN_CODE = ["expfam/src/experimental/formal_model.py",
            "expfam/src/experimental/formal_main_design.py",
            "expfam/src/experimental/model_dual_expfam_intercept.py",
            "expfam/src/experimental/em_runner_intercept.py",
            "expfam/src/experimental/em_runner.py",
            "expfam/src/experimental/model_dual_expfam_consistent.py",
            "expfam/src/experimental/model_dual_expfam_percolumn.py",
            "expfam/src/experimental/model_dual_expfam_masked.py",
            "expfam/src/experimental/objective_consistent_numerics.py",
            "expfam/src/experimental/laplace_k_criterion.py",
            "expfam/src/experimental/laplace_k_criterion_v2.py",
            "expfam/src/experimental/fair_x_design.py",
            "expfam/src/experimental/k_exp2_design.py",
            "expfam/src/experimental/mu_x_design.py",
            "expfam/src/experimental/mu_x_ext_design.py",
            "expfam/src/experimental/data_generator_canonical.py",
            "tools/research_audit/run_mux_comparison.py",
            "tools/research_audit/run_formal_main.py"]
FIELDS = ["fit_id", "exp", "dataset_id", "series", "cell", "ycond", "k_true", "rep", "k", "arm", "columns",
          "fit_family_x", "family_y", "estimate_mu", "fix_x", "mu_on", "masked", "t", "num_iter", "data_seed",
          "init_seed", "mc_seed", "status", "failure_reason", "rmse_c_mean", "rmse_u_mean", "rmse_c_last",
          "mu_rmse_bernoulli", "mu_rmse_poisson", "mu_rmse_gaussian", "mu_rmse_all", "mu_hat", "w0_hat", "w_hat",
          "sigma_y_hat", "heldout_logscore", "constant_logscore", "n_test_pairs", "Q_strict", "C_Q", "C_Q_with_mu",
          "num_params", "num_params_with_mu", "p_K", "C_Lap", "C_Lap_status", "C_Lap_primary",
          "C_Lap_flag_multimodal", "C_Lap_seconds", "max_eta_x", "max_eta_y", "retry_count", "replacement_count",
          "seed_rescue_count", "nan_count", "q_after_last", "q_rel_change_last", "mstep_q_decreases", "q_min_diff",
          "x_hash", "y_hash", "runtime_s", "state_file", "state_sha256"]

ANALYSIS_PLAN = {
    "common": "unit = dataset; the 2 inits are averaged within a dataset (inits are not independent samples); "
              "paired differences between arms on the same dataset; mean, t 95% CI and dataset-level bootstrap "
              "95% CI (B = 10000, seed 20261207); count of datasets in each direction; failed fits are reported and "
              "a dataset with any failed fit in a contrast is listed and excluded from that contrast only; "
              "no convergence claim (fixed iteration budget); Q decreases in the M-step are reported (KI-024).",
    "A1": "primary rmse_c_mean (centred Procrustes RMSE of the posterior-mean Z), per series x mu x K_TRUE. "
          "Contrasts: FG - F1 (PB, BB), F0 - F1 (O, own fits) and FAIR-X COR (mu fixed 0, frozen) - F1 (PB, BB, "
          "mu = 0 only; same data, same seeds).  Secondary: mu_rmse (correct-family arm), init spread, Q diagnostics.",
    "C2": "per dataset and arm: selected K = argmin over K 1..10 of the 2-init mean C_Q (ties within 1e-9 -> "
          "smaller K); same for C_Lap v2 (only if all 10 K have status OK, else 'incomplete').  Outcomes: "
          "correct / under / over vs K_TRUE; primary comparison formal correct vs formal wrong family "
          "(A-COR vs A-W1, C-COR vs C-W3); secondary: each formal arm vs the frozen no-mu record of the same "
          "family on the same data (K-exp2 main A/C regime a, MISSPEC-K W1/W3).  C_Q and C_Lap reported separately.",
    "C1": "selected K over the candidate set 5..10 (C_Q; C_Lap v2 if complete) per dataset; correct / under / "
          "over vs K_TRUE 9; comparator: frozen G records of the same datasets restricted to K 5..10 (mu = 0 "
          "data only).  mu != 0 cell reported on its own (no restricted-model comparator).",
    "B1": "primary rmse_c_mean per arm; paired contrasts on the same dataset: S_M10 - S_B10, S_M10 - S_P10, "
          "S_M10 - S_G10 (mixed vs single family, 10 columns each), S_M20 - S_M10, S_ALL30 - S_M20 (count), "
          "FG_M10 - S_M10, FG_ALL30 - S_ALL30 (family specification), YO - S_ALL30.  Descriptive per-column "
          "information proxy: mean of A''(eta) * ||f_c||^2 per block, from the true parameters.",
    "A2": "within each Y condition (P, Gm, Gs) separately: rmse_c_mean and held-out Y log score (correct Y "
          "likelihood) per arm; paired contrasts FG - F1 (X B / P), YO - F1, YO - FG.  Log scores are never "
          "compared across Y conditions.  Cross-Y description only on rmse_c_mean with the Y information index "
          "stated (P and Gm matched by w^2 E[A''] / phi; Gs stronger)."}


# ------------------------------------------------------------------------------------------------ fit
def fit_spec(job: dict) -> dict:
    """family_x / family_x_list / columns used by a job."""
    if job["exp"] != "B1":
        return {"cols": list(range(fm.D)), "family_x": job["fit_family_x"], "family_x_list": None}
    cols = [int(c) for c in str(job["columns"]).split(";")]
    _, how = fm.B1_ARMS[job["arm"]]
    if how == "gaussian":
        return {"cols": cols, "family_x": "gaussian", "family_x_list": None}
    fams = [fm.B1_FAMS[c] for c in cols]
    if len(set(fams)) == 1:
        return {"cols": cols, "family_x": fams[0], "family_x_list": None}
    return {"cols": cols, "family_x": None, "family_x_list": fams}


def _true_fams(job: dict, cols: list[int], d: dict) -> list[str]:
    if job["exp"] == "B1":
        return [fm.B1_FAMS[c] for c in cols]
    return [d.get("family_x") or fm.fd.SERIES.get(job["series"], ("gaussian",))[0]] * len(cols)


def _flag(v) -> bool:
    return v is True or str(v) == "True"


def fit_one(job: dict, state_dir: str | None, expected: dict | None, num_iter: int | None = None) -> dict:
    t0 = time.perf_counter()
    row = {k: job.get(k, "") for k in FIELDS}
    if num_iter:
        row["num_iter"] = num_iter
    try:
        d = fm.data_for(job)
        row.update(x_hash=kd.array_hash(d["X"]), y_hash=kd.array_hash(d["Y"]))
        if expected and (row["x_hash"], row["y_hash"]) != (expected["x_hash"], expected["y_hash"]):
            row.update(status="STOP_DATA_HASH", failure_reason="data differ from the frozen preflight")
            return row
        sp = fit_spec(job)
        cols = sp["cols"]
        X = np.ascontiguousarray(d["X"][:, cols])
        masked = _flag(job["masked"])
        test = fd.test_mask(int(job["data_seed"])) if masked else None
        if test is not None:
            row["n_test_pairs"] = int(np.triu(test, 1).sum())
        k, kt = int(job["k"]), int(job["k_true"])
        est_mu, fix_x = _flag(job["estimate_mu"]), _flag(job["fix_x"])
        r = fmod.fit_formal(X, d["Y"], job["family_y"], k, family_x=sp["family_x"],
                            family_x_list=sp["family_x_list"], estimate_mu=est_mu,
                            num_iter=int(num_iter or job["num_iter"]), init_seed=int(job["init_seed"]),
                            mc_seed=int(job["mc_seed"]),
                            train_mask=None if test is None else fd.train_mask_from_test(test), fix_x=fix_x)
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
        eta_x = r["Z_est"] @ np.asarray(r["F"]).T + mu_hat
        eta_y = float(r["w0"]) + float(r["w"]) * (r["Z_est"] @ r["Z_est"].T)
        row.update(status="OK" if not bad else "FAILED", failure_reason="; ".join(bad),
                   mu_hat=json.dumps([float(v) for v in mu_hat]), w0_hat=repr(float(r["w0"])),
                   w_hat=repr(float(r["w"])),
                   sigma_y_hat=repr(float(r.get("sigma_y_est", "nan"))) if job["family_y"] == "gaussian" else "",
                   Q_strict=repr(float(r["Q_strict"])), C_Q=repr(float(r["bic"])),
                   C_Q_with_mu=repr(float(r["bic_with_mu"])), num_params=r.get("num_params", ""),
                   num_params_with_mu=r.get("num_params_with_mu", ""),
                   p_K=k * len(cols) - k * (k - 1) // 2,
                   max_eta_x=repr(float(np.max(eta_x))) if not fix_x else "",
                   max_eta_y=repr(float(np.max(eta_y))), retry_count=r.get("retry_count", ""),
                   replacement_count=r.get("replacement_count", ""), seed_rescue_count=r.get("seed_rescue_count", ""),
                   nan_count=r.get("nan_count", ""), q_after_last=repr(float(qa[-1])) if qa else "",
                   q_rel_change_last=repr(abs(qa[-1] - qa[-2]) / abs(qa[-2])) if len(qa) > 1 and qa[-2] else "",
                   mstep_q_decreases=sum(bool(h["decreased"]) for h in hist),
                   q_min_diff=repr(float(min(qd))) if qd else "")
        if k == kt:
            row.update(rmse_c_mean=repr(fd.procrustes_rmse(zm, d["Z"], True)),
                       rmse_u_mean=repr(fd.procrustes_rmse(zm, d["Z"], False)),
                       rmse_c_last=repr(fd.procrustes_rmse(r["Z_est"], d["Z"], True)))
        if est_mu:
            true_f = _true_fams(job, cols, d)
            fit_f = sp["family_x_list"] or [sp["family_x"]] * len(cols)
            mu_true = np.asarray(d["mu"], float)[cols]
            same = [i for i in range(len(cols)) if fit_f[i] == true_f[i]]
            if len(same) == len(cols):
                row["mu_rmse_all"] = repr(float(np.sqrt(np.mean((mu_hat - mu_true) ** 2))))
            for fam in ("bernoulli", "poisson", "gaussian"):
                idx = [i for i in same if true_f[i] == fam]
                if idx:
                    row[f"mu_rmse_{fam}"] = repr(float(np.sqrt(np.mean((mu_hat[idx] - mu_true[idx]) ** 2))))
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
        if _flag(job["clap"]) and not bad:
            import laplace_k_criterion as lk
            import laplace_k_criterion_v2 as v2
            t1 = time.perf_counter()
            try:
                c = v2.evaluate(r["model"], X, d["Y"], {"Z_last": np.array(r["Z_est"], float),
                                                       "Z_mean": np.array(zm, float)},
                                d_K=lk.loading_parameter_count(k, len(cols)), N=fm.N)
                row.update(C_Lap=repr(float(c["C_Lap"])), C_Lap_status=c["status"],
                           C_Lap_primary=c.get("primary_start") or "",
                           C_Lap_flag_multimodal=c.get("flag_multimodal", ""))
            except Exception as exc:  # recorded, not hidden
                row.update(C_Lap_status="ERROR", C_Lap_primary=f"{type(exc).__name__}: {str(exc)[:200]}")
            row["C_Lap_seconds"] = round(time.perf_counter() - t1, 2)
        if state_dir and not bad:
            spath = Path(state_dir) / f"{job['fit_id']}.npz"
            with open(spath, "xb") as f:
                np.savez_compressed(f, Z_samples=r["Z_samples"], Z_est=r["Z_est"], F=r["F"], sigma=r["sigma"],
                                    mu=r["mu"], w0=r["w0"], w=r["w"], sigma_y=float(r.get("sigma_y_est", np.nan)),
                                    q_after=np.array(qa, float),
                                    q_before=np.array([h["q_before"] for h in hist], float))
            row.update(state_file=spath.name, state_sha256=rm.sha256_file(spath))
    except Exception as exc:  # a failed fit is a result
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {exc}"[:500])
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


# ------------------------------------------------------------------------------------------------ freeze
def preflight(exp: str) -> dict:
    """dataset_id -> data hashes and descriptive checks (computed once, before any fit)."""
    out = {}
    for j in fm.manifest(exp):
        if j["dataset_id"] in out:
            continue
        d = fm.data_for(j)
        X, Y = d["X"], d["Y"]
        up = Y[np.triu_indices(fm.N, 1)]
        out[j["dataset_id"]] = {"x_hash": kd.array_hash(X), "y_hash": kd.array_hash(Y),
                                "data_seed": int(d["data_seed"]), "x_seed": d.get("x_seed", ""),
                                "x_max": float(X.max()), "x_min": float(X.min()),
                                "const_cols": int(np.sum(X.std(axis=0) == 0)),
                                "y_mean": float(up.mean()), "y_var": float(up.var()),
                                "y_symmetric": bool(np.allclose(Y, Y.T)),
                                "finite": bool(np.all(np.isfinite(X)) and np.all(np.isfinite(Y)))}
        if exp == "C1" and "g_x_hash" in d and not _flag(j["mu_on"]):
            out[j["dataset_id"]]["matches_G_record"] = (out[j["dataset_id"]]["x_hash"] == d["g_x_hash"]
                                                       and out[j["dataset_id"]]["y_hash"] == d["g_y_hash"])
    return out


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
    man = fm.manifest(exp)
    pre = preflight(exp)
    bad = [k for k, v in pre.items() if not v["finite"] or v["const_cols"] or not v["y_symmetric"]
           or v.get("matches_G_record") is False]
    if bad:
        raise rm.Stop(f"preflight problems: {bad[:5]}")
    rm.write_csv_new(pdir / "manifest.csv", man, list(dict.fromkeys(k for j in man for k in j)))
    with open(pdir / "preflight.json", "x") as f:
        json.dump(pre, f, indent=2)
    proto = {"experiment": f"FORMAL-MAIN {exp}", "design_version": fm.DESIGN_VERSION,
             "model": fmod.FORMAL_MODEL_VERSION, "estimator": fmod.ESTIMATOR,
             "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
             "code_sha256": {p: rm.sha256_file(ROOT / p) for p in OWN_CODE},
             "design_doc": "formal_main_design.py module docstring", "n": fm.N, "inits": fm.INITS,
             "expected_fits": fm.PLANNED[exp], "cap": fm.CAPS[exp], "total_cap": TOTAL_CAP,
             "absolute_cap": fm.ABSOLUTE_CAP, "manifest_sha256": rm.manifest_sha(man),
             "analysis_plan": {"common": ANALYSIS_PLAN["common"], exp: ANALYSIS_PLAN[exp]},
             "tie_tol": fm.TIE_TOL, "workers": N_WORKERS,
             "failure_handling": "failed fits recorded with reason, never retried or dropped; STOP_DATA_HASH or "
                                 "an exception outside a fit stops the run",
             "stop_conditions": "data hash mismatch; code / protocol change; cap reached; disk < 5 GB; "
                                "> 10% failed fits in the first 80 (reported, run stopped for inspection)"}
    with open(pdir / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print(exp, "protocol sha256", rm.sha256_file(pdir / "protocol.json"), "fits", len(man))


def load_protocol(out: Path, exp: str) -> dict:
    proto = json.loads((out / "protocol" / "protocol.json").read_text())
    for p, h in proto["code_sha256"].items():
        if rm.sha256_file(ROOT / p) != h:
            raise rm.Stop(f"code changed since freeze: {p}")
    if rm.manifest_sha(fm.manifest(exp)) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    return proto


# ------------------------------------------------------------------------------------------------ pilot
REFS = [  # restricted-model (mu = 0) bit-identity references: (tag, csv, fit_id, job overrides)
    ("ref_fairx_cor_it40", fm.FAIRX_DIR / "run" / "per_fit.csv", "FXM-PB-KT3-r0-COR-t0-it40",
     dict(exp="A1", series="PB", k_true=3, rep=0, k=3, mu_on=False, num_iter=40, fit_family_x="poisson")),
    ("ref_kexp2_A", fm.KEXP2_DIR / "per_fit.csv", "A-a-KT3-r0-k03-t0",
     dict(exp="C2", series="A", k_true=3, rep=0, k=3, mu_on=False, num_iter=10, fit_family_x="poisson")),
    ("ref_misspec_W1", fm.MISSPEC_DIR / "per_fit.csv", "MK-W1-A-a-KT3-r0-k03-t0",
     dict(exp="C2", series="A", k_true=3, rep=0, k=3, mu_on=False, num_iter=10, fit_family_x="gaussian")),
    ("ref_G_A_b_9", fm.G_DIR / "run" / "per_fit.csv", "G-A-b-KT9-r0-k09-t0",
     dict(exp="C1", series="A", cell="A-b-9", k_true=9, rep=0, k=9, mu_on=False, num_iter=10,
          fit_family_x="poisson")),
]
SMOKE = [("A1", "A1-PB-KT7-r0-MU-F1-t0"), ("A1", "A1-O-KT3-r0-MU-F1-t0"), ("A1", "A1-BB-KT3-r0-MU-FG-t0"),
         ("B1", "B1-KT7-r0-S_ALL30-t0"), ("B1", "B1-KT3-r0-YO-t0"), ("B1", "B1-KT7-r0-FG_ALL30-t0"),
         ("A2", "A2-P-XP-KT7-r0-F1-t0"), ("A2", "A2-Gm-XB-KT3-r0-FG-t0"), ("A2", "A2-Gs-XG-KT7-r0-YO-t0"),
         ("C2", "C2-C-a-KT7-r0-C-W3-k10-t0"), ("C1", "C1-A-b-9-r0-MU-F1-k10-t0")]


def _ref_job(over: dict, rec: dict) -> dict:
    j = {k: "" for k in FIELDS}
    j.update(fit_id="PILOT-" + rec["fit_id"], dataset_id="", t=0, arm="F0", estimate_mu=False, fix_x=False,
             masked=False, clap=False, columns="", family_y="bernoulli",
             data_seed=int(rec["data_seed"]), init_seed=int(rec["init_seed"]), mc_seed=int(rec["mc_seed"]))
    j.update(over)
    return j


def _pilot_one(tag, job, num_iter, ref):
    row = fit_one(job, None, None, num_iter)
    row["pilot_tag"] = tag
    if ref is not None:
        keys = [k for k in ("Q_strict", "w0_hat", "w_hat", "rmse_c_mean") if ref.get(k) not in (None, "")]
        mism = [k for k in keys if row.get(k) != ref[k]]
        row["ref_keys"] = ";".join(keys)
        row["ref_identical"] = not mism
        row["ref_mismatch"] = ";".join(f"{k}:{row.get(k)}!={ref[k]}" for k in mism)
    return row


def cmd_pilot() -> None:
    pdir = OUT / "pilot"
    pdir.mkdir(parents=True, exist_ok=False)
    tasks = []
    for tag, path, fid, over in REFS:
        with open(path, newline="") as f:
            rec = next(r for r in csv.DictReader(f) if r["fit_id"] == fid)
        tasks.append((tag, _ref_job(over, rec), None, rec))
    for exp, fid in SMOKE:
        job = next(j for j in fm.manifest(exp) if j["fit_id"] == fid)
        tasks.append((f"smoke_{exp}", dict(job, fit_id="PILOT-" + fid), PILOT_ITER, None))
    if len(tasks) > fm.PILOT_CAP:
        raise rm.Stop("pilot cap")
    rows = []
    with ProcessPoolExecutor(N_WORKERS) as ex:
        futs = [ex.submit(_pilot_one, *t) for t in tasks]
        for fu in as_completed(futs):
            r = fu.result()
            rows.append(r)
            print(r["pilot_tag"], r["fit_id"], r["status"], r["runtime_s"], r.get("ref_identical", ""),
                  r.get("ref_mismatch", "")[:200], r["failure_reason"][:150], flush=True)
    fields = FIELDS + ["pilot_tag", "ref_keys", "ref_identical", "ref_mismatch"]
    rm.write_csv_new(pdir / "pilot.csv", sorted(rows, key=lambda r: r["fit_id"]), fields)
    with open(pdir / "pilot_info.json", "x") as f:
        json.dump({"git_head": rm._git("rev-parse", "HEAD"), "n_fits": len(rows), "pilot_iter_smoke": PILOT_ITER,
                   "note": "pilot fits are not results; references = restricted model (mu = 0) bit identity",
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
    jobs = fm.manifest(exp)
    csv_path = rdir / "per_fit.csv"
    done = set()
    if csv_path.exists():
        if not resume:
            raise rm.Stop(f"{csv_path} exists; use --resume")
        with open(csv_path, newline="") as f:
            done = {r["fit_id"] for r in csv.DictReader(f)}
    todo = sorted([j for j in jobs if j["fit_id"] not in done], key=lambda j: (-int(j["k"]), j["fit_id"]))
    if recorded_fits() + len(todo) > TOTAL_CAP or len(jobs) > proto["cap"]:
        raise rm.Stop(f"cap: recorded {recorded_fits()} + {len(todo)} > {TOTAL_CAP}")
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
    import shutil
    with open(csv_path, "a", newline="") as f, ProcessPoolExecutor(N_WORKERS) as ex:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
        if new:
            w.writeheader()
        futs = {ex.submit(fit_one, j, str(rdir / "states"), pre[j["dataset_id"]]): j for j in todo}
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
