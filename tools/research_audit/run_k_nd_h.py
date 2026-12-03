"""Experiment H: sensitivity of K selection (C_Q vs C_Lap v2) to n and d. EXPLORATORY.

Series A (Poisson-X / Bernoulli-Y), regime b, K_TRUE = 9, candidate K 1..10, 2 inits, L = 10,
10 iterations (= experiment G). Conditions (n, d): (150, 15) shared base, n-sweep (75, 15) and
(300, 15), d-sweep (150, 12) and (150, 30); 10 datasets each = 50 datasets, 1,000 fits.

Re-used unchanged: the K-exp2 estimator call (run_em_experimental with the K-exp2 settings),
the canonical generator (generate_canonical_data), the frozen Bernoulli w0 calibration, the
r3 Laplace evaluation (run_laplace_v2_main.evaluate_state) and the G execution machinery
(execute / gate / finish / read_done from run_k_confirm_g). New here: only the parametrisation
by (n, d) -- the K-exp2 wrappers hard-code N, D = 150, 15:
  * generation   f_scale = sqrt(0.5 d / K_TRUE)  (the K-exp2 regime-b rule with d as a parameter),
                 w = sqrt(3 / K_TRUE), w0 = frozen K-exp2 calibration for (b, K_TRUE)
  * fit          the body of run_k_exp2_generalization.fit_one with n taken from the data
  * C_Lap        load_state / restore_model of run_k_exp2_clap_comparison with (n, d) arguments
At (n, d) = (150, 15) the generator is bitwise identical to k_exp2_design.generate (tested) and
the fit reproduces a recorded experiment-G fit bitwise (checked in preflight).

Subcommands: manifest, seedscan, preflight, pilot, run, freeze.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import functools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_k_confirm_g as G  # noqa: E402  (also puts expfam/src, experimental, reproduction on sys.path)

ROOT = G.ROOT
sha256_bytes, file_sha, git, load_json = G.sha256_bytes, G.file_sha, G.git, G.load_json
write_csv, read_done, finish, environment = G.write_csv, G.read_done, G.finish, G.environment

H_FILES = ("tools/research_audit/run_k_nd_h.py",
           "tools/research_audit/analyze_k_nd_h.py",
           "tools/research_audit/audit_k_nd_h_independent.py",
           "tools/research_audit/run_k_confirm_g.py",
           "tools/research_audit/design_check_G_20261202.py")
FROZEN_CODE_FILES = tuple(dict.fromkeys(G.LAPLACE_FILES + G.KEXP2_FILES + H_FILES))
SERIES, REGIME = "A", "b"
FAMILY_X, FAMILY_Y = "poisson", "bernoulli"


# ------------------------------------------------------------------ design
def conditions(proto: dict) -> list[dict]:
    return list(proto["design"]["conditions"])


def data_seed(proto: dict, cond_index: int, rep: int, phase: str) -> int:
    s = proto["seeds"]
    return int(s["data_seed_base"]) + int(s["phase_offset"][phase]) + 100_000 * int(cond_index) + int(rep)


def prefix(phase: str) -> str:
    return "H" if phase == "main" else "HP"


def dataset_id(phase, c, rep) -> str:
    return f"{prefix(phase)}-n{c['n']}-d{c['d']}-KT{c['k_true']}-r{rep}"


def build_manifest(proto: dict, phase: str = "main") -> list[dict]:
    des = proto["design"]
    reps = range(des["replicates_per_condition"]) if phase == "main" else proto["pilot"]["reps"]
    ks = des["k_candidates"] if phase == "main" else proto["pilot"]["k_candidates"]
    order = {c: i for i, c in enumerate(des["execution_order"])}
    rows = []
    for c in sorted(conditions(proto), key=lambda c: order[c["cond"]]):
        c = dict(c, k_true=int(des["k_true"]))
        for rep in reps:
            ds = data_seed(proto, c["index"], rep, phase)
            did = dataset_id(phase, c, rep)
            for k in ks:
                for t in range(des["n_inits"]):
                    rows.append(dict(
                        phase=phase, cond=c["cond"], role=c["role"], n=int(c["n"]), d=int(c["d"]),
                        fit_id=f"{did}-k{k:02d}-t{t}", dataset_id=did, series=SERIES, regime=REGIME,
                        k_true=int(des["k_true"]), rep=int(rep), k=int(k), t=int(t),
                        family_x=FAMILY_X, family_y=FAMILY_Y,
                        data_seed=ds, init_seed=10 * ds + t, mc_seed=10 * ds + 5 + t))
    return rows


def manifest_sha(rows: list[dict]) -> str:
    keys = ("fit_id", "n", "d", "data_seed", "init_seed", "mc_seed")
    return sha256_bytes("\n".join("|".join(str(r[k]) for k in keys) for r in rows).encode())


def check_manifest(proto: dict, rows: list[dict], phase: str = "main") -> list[str]:
    p = []
    des = proto["design"]
    nrep = des["replicates_per_condition"] if phase == "main" else len(proto["pilot"]["reps"])
    nk = len(des["k_candidates"] if phase == "main" else proto["pilot"]["k_candidates"])
    exp = len(conditions(proto)) * nrep * nk * des["n_inits"]
    if len(rows) != exp:
        p.append(f"manifest has {len(rows)} rows, expected {exp}")
    if len({r["fit_id"] for r in rows}) != len(rows):
        p.append("duplicate fit_id")
    data = {r["data_seed"] for r in rows}
    init = {r["init_seed"] for r in rows}
    mc = {r["mc_seed"] for r in rows}
    if (data & init) or (data & mc) or (init & mc):
        p.append("seed roles overlap (data / init / mc)")
    by_ds, owner = {}, {}
    for r in rows:
        by_ds.setdefault(r["dataset_id"], set()).add(r["data_seed"])
        owner.setdefault(r["data_seed"], set()).add(r["dataset_id"])
    if any(len(v) != 1 for v in by_ds.values()):
        p.append("a dataset has more than one data_seed")
    if any(len(v) != 1 for v in owner.values()):
        p.append("one data_seed used by different datasets")
    for r in rows:
        if not (1 <= r["k"] <= min(r["d"], 10)) or r["k_true"] > r["d"]:
            p.append(f"candidate K outside 1..min(d, 10) or K_TRUE > d: {r['fit_id']}")
            break
        if r["k"] >= r["d"] + 2:
            p.append(f"K >= d + 2 (penalty Kd - K(K-1)/2 would undercount): {r['fit_id']}")
            break
    nds = len({r["dataset_id"] for r in rows})
    if nds != len(conditions(proto)) * nrep:
        p.append(f"{nds} datasets, expected {len(conditions(proto)) * nrep} (shared base counted once)")
    return p


# ------------------------------------------------------------------ generator / estimator
@functools.lru_cache(maxsize=None)
def bern_table():
    return G.bern_table()


def gen_params(n: int, d: int, k_true: int) -> dict:
    import k_exp2_design as kd
    return dict(n=int(n), d=int(d), k=int(k_true), family_x=FAMILY_X, family_y=FAMILY_Y,
                f_scale=math.sqrt(0.5 * d / k_true), sigma_x_var=kd.SIGMA_X_VAR,
                w0=float(kd.w0_of(SERIES, REGIME, k_true, bern_table())),
                w=float(kd.w_of(SERIES, REGIME, k_true)), sigma_y_sd=kd.SIGMA_Y_SD)


def generate(n: int, d: int, k_true: int, seed: int):
    from data_generator_canonical import generate_canonical_data
    return generate_canonical_data(seed=int(seed), **gen_params(n, d, k_true))


def fit_one_nd(job: dict, state_dir: str | None) -> dict:
    """run_k_exp2_generalization.fit_one with (n, d) taken from the job (same estimator call)."""
    import numpy as np
    import k_exp2_design as kd
    import run_k_exp2_generalization as kg
    from em_runner import run_em_experimental
    t0 = time.perf_counter()
    row = {f: "" for f in kg.FIT_FIELDS}
    row.update({k: job[k] for k in ("fit_id", "dataset_id", "series", "regime", "k_true", "rep", "k", "t",
                                    "family_x", "family_y", "data_seed", "init_seed", "mc_seed")})
    row["worker_pid"] = os.getpid()
    gp = gen_params(job["n"], job["d"], job["k_true"])
    ds = generate(job["n"], job["d"], job["k_true"], job["data_seed"])
    X, Y = ds.X, ds.Y
    n = X.shape[0]
    row.update(x_hash=kd.array_hash(X), y_hash=kd.array_hash(Y),
               y_mean=float(Y[np.triu_indices(n, 1)].mean()), x_mean=float(X.mean()),
               true_w0=gp["w0"], true_w=gp["w"], true_f_scale=gp["f_scale"])
    try:
        r = run_em_experimental(
            X, Y, job["family_x"], job["family_y"], job["k"], L=kd.L_MC,
            num_iter=kd.NUM_ITER, numerics_mode="consistent", failure_policy="fail_fast",
            init_seed=job["init_seed"], mc_seed=job["mc_seed"], compute_strict_Q=True,
            mstep_q_diagnostic=True)
        q = float(r["Q_strict"])
        cq = float(r["bic"])
        npar = int(r["num_params"])
        recomputed = -2.0 * q + npar * math.log(n)
        hist = r.get("mstep_q_history") or []
        qa = [h["q_after"] for h in hist]
        finite_theta = all(np.all(np.isfinite(np.asarray(r[key], float))) for key in ("F", "sigma", "w0", "w"))
        ok = (np.isfinite(q) and np.isfinite(cq) and not r["q_bic_failed"] and finite_theta
              and r["retry_count"] == 0 and r["replacement_count"] == 0)
        row.update(
            status="OK" if ok else "FAILED",
            failure_reason="" if ok else (r.get("failure_reason") or "non-finite or integrity"),
            Q_strict=repr(q), C_Q=repr(cq), num_params=npar,
            C_Q_recomputed_absdiff=repr(abs(recomputed - cq)),
            w0_hat=repr(float(r["w0"])), w_hat=repr(float(r["w"])),
            sigma_y_hat=repr(float(r["sigma_y_est"])),
            retry_count=r["retry_count"], replacement_count=r["replacement_count"],
            seed_rescue_count=r["seed_rescue_count"], nan_count=r["nan_count"],
            q_after_last=repr(qa[-1]) if qa else "", q_after_prev=repr(qa[-2]) if len(qa) > 1 else "",
            q_rel_change_last=(repr(abs(qa[-1] - qa[-2]) / abs(qa[-2])) if len(qa) > 1 and qa[-2] != 0 else ""),
            mstep_q_decreases=sum(bool(h["decreased"]) for h in hist))
        row["_hist"] = [{"fit_id": job["fit_id"], **h} for h in hist]
        if state_dir and ok:
            sp = Path(state_dir) / f"{job['fit_id']}.npz"
            np.savez_compressed(sp, F=r["F"], sigma=r["sigma"], w0=r["w0"], w=r["w"],
                                var_z=r["var_z"], sigma_y=r["sigma_y_est"],
                                Z_last=r["Z_est"], Z_mean=r["Z_samples"].mean(axis=2))
            row["state_file"] = sp.name
    except Exception as exc:  # recorded once; never retried
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {str(exc)[:300]}")
        row["_hist"] = []
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


STATE_KEYS = ("F", "sigma", "w0", "w", "var_z", "sigma_y", "Z_last", "Z_mean")


def load_state(path: Path, n: int, d: int, k: int) -> dict:
    """run_k_exp2_clap_comparison.load_state with (n, d) arguments."""
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(STATE_KEYS):
            raise RuntimeError(f"NPZ keys {path.name}: {z.files}")
        st = {key: np.array(z[key], dtype=np.float64) for key in STATE_KEYS}
    if st["F"].shape != (d, k) or st["sigma"].shape != (d, d):
        raise RuntimeError(f"F / sigma shape {path.name}")
    if st["Z_last"].shape != (n, k) or st["Z_mean"].shape != (n, k):
        raise RuntimeError(f"Z shape {path.name}")
    if not all(np.all(np.isfinite(v)) for v in st.values()):
        raise RuntimeError(f"non-finite state {path.name}")
    if float(st["var_z"]) != 1.0:
        raise RuntimeError(f"var_z != 1 {path.name}")
    return st


def restore_model(n: int, d: int, k: int, st: dict, Z0):
    """run_k_exp2_clap_comparison.restore_model with (n, d) arguments."""
    import k_exp2_design as kd
    from em_runner import build_model
    model = build_model(n, d, k, kd.L_MC, FAMILY_X, FAMILY_Y, numerics_mode="consistent")
    model.initialize_params(true_params=None, seed=0)   # creates the dict; all overwritten
    model.params.update({"F": st["F"].copy(), "sigma": st["sigma"].copy(),
                         "w0": float(st["w0"]), "w": float(st["w"]),
                         "var_z": float(st["var_z"]), "Z": Z0.copy()})
    return model


def evaluate_saved_state(job: dict, npz_path: Path) -> dict:
    """C_Lap v1 + v2 on the saved state with the unchanged r3 evaluation function."""
    import numpy as np
    import k_exp2_design as kd
    import run_laplace_v2_main as rv
    ds = generate(job["n"], job["d"], job["k_true"], job["data_seed"])
    X, Y = np.asarray(ds.X, float), np.asarray(ds.Y, float)
    data_equal = (kd.array_hash(X) == job.get("x_hash") and kd.array_hash(Y) == job.get("y_hash"))
    st = load_state(npz_path, int(job["n"]), int(job["d"]), int(job["k"]))
    model = restore_model(int(job["n"]), int(job["d"]), int(job["k"]), st, st["Z_last"])
    try:
        rec = rv.evaluate_state(model, X, Y, st["Z_last"], st["Z_mean"], int(job["k"]), None, float("nan"))
    except Exception as exc:                                 # recorded once, never retried
        rec = dict(v2_status="ERROR", error=f"{type(exc).__name__}: {exc}", G1_pass=None)
    rec.pop("v1_repro_bitwise", None)
    rec["v1_status"] = rec.pop("v1_status_repro", None)
    rec["v1_C_Lap"] = rec.pop("v1_C_Lap_repro", None)
    rec["v1_phi"] = rec.pop("v1_phi_repro", None)
    rec["data_equal"] = data_equal
    return rec


def real_job(job: dict) -> dict:
    state_dir = Path(job["_state_dir"])
    t0 = time.perf_counter()
    row = fit_one_nd(job, str(state_dir))
    hist = row.pop("_hist", [])
    rec = {k: job[k] for k in ("phase", "cond", "role", "n", "d")}
    rec.update(row)
    rec["mstep_q_history"] = [{k: h[k] for k in ("iteration", "q_before", "q_after", "decreased") if k in h}
                              for h in hist]
    if row["status"] == "OK":
        p = state_dir / row["state_file"]
        rec["state_sha256"] = sha256_bytes(p.read_bytes())
        rec.update(evaluate_saved_state(dict(job, **row), p))
    else:
        rec.update(v2_status="NOT_RUN_FIT_FAILED", v1_status="NOT_RUN_FIT_FAILED", data_equal=None)
    rec["job_seconds"] = time.perf_counter() - t0
    try:
        import psutil
        rec["rss_MB_end"] = psutil.Process().memory_info().rss / 2 ** 20
    except Exception:                                          # pragma: no cover
        pass
    return rec


gate = G.gate


# ------------------------------------------------------------------ protocol binding
def current_settings() -> dict:
    import k_exp2_design as kd
    import run_laplace_v2_main as rv
    return {"laplace": json.loads(json.dumps(rv.current_settings())),
            "generator": {"L_MC": kd.L_MC, "NUM_ITER": kd.NUM_ITER, "SIGMA_X_VAR": kd.SIGMA_X_VAR,
                          "SIGMA_Y_SD": kd.SIGMA_Y_SD, "BERN_P_TARGET": kd.BERN_P_TARGET,
                          "W_REL": kd.W_REL, "K_REF": kd.K_REF, "DESIGN_VERSION": kd.DESIGN_VERSION,
                          "f_scale_rule": "sqrt(0.5*d/K_TRUE)",
                          "w0_b_K9_frozen": float(kd.w0_of(SERIES, REGIME, 9, bern_table()))}}


def check_protocol(proto: dict) -> list[str]:
    probs = []
    if not str(proto.get("status", "")).startswith("FROZEN"):
        probs.append("protocol is not FROZEN")
    code = proto.get("code_sha256") or {}
    if set(code) != set(FROZEN_CODE_FILES):
        probs.append("protocol code_sha256 does not list exactly the frozen code files")
    for f_, h in code.items():                       # LF-normalised: independent of the checkout EOL
        if not (ROOT / f_).is_file() or G.file_sha_lf(f_) != h:
            probs.append(f"code differs from the frozen hash: {f_}")
    if proto.get("settings") != json.loads(json.dumps(current_settings())):
        probs.append("scientific settings in code differ from the frozen settings")
    if proto.get("manifest_sha256_main") not in (None, manifest_sha(build_manifest(proto, "main"))):
        probs.append("manifest differs from the frozen manifest")
    probs += G.check_laplace_binding()
    return probs


# ------------------------------------------------------------------ seeds
def own_pilot_seeds() -> set:
    """Seeds written by H's own committed technical pilot record (fits.jsonl of the pilot)."""
    out = set()
    for p in ROOT.glob("expfam/results/k_selection/k_nd_sensitivity_H_pilot_*/fits.jsonl"):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                out |= {int(r["data_seed"]), int(r["init_seed"]), int(r["mc_seed"])}
    return out


def seed_disjointness(proto: dict, roots: list[str], git_repo: str | None) -> dict:
    """r1.1: MAIN seeds must occur nowhere (strict). PILOT seeds may occur only in H's own
    pilot record (after the pilot ran, its record necessarily contains them; experiment G
    excluded its own records by path for the same reason)."""
    import design_check_G_20261202 as dc
    s = lambda rr: {r["data_seed"] for r in rr} | {r["init_seed"] for r in rr} | {r["mc_seed"] for r in rr}  # noqa: E731
    main, pilot = s(build_manifest(proto, "main")), s(build_manifest(proto, "pilot"))
    own = own_pilot_seeds()
    ex, nfiles = dc.existing_seeds(roots, Path(os.devnull))
    rep = {"roots": roots, "n_files": nfiles, "n_existing": len(ex), "n_main_seeds": len(main),
           "n_pilot_seeds": len(pilot), "n_own_pilot_record_seeds": len(own),
           "main_overlap_worktrees": len(main & ex), "pilot_overlap_worktrees": len(pilot & ex),
           "pilot_overlap_not_own_worktrees": len((pilot & ex) - own)}
    ok = rep["main_overlap_worktrees"] == 0 and rep["pilot_overlap_not_own_worktrees"] == 0
    if git_repo:
        refs, vals = dc.git_ref_seeds(git_repo)
        rep.update(n_refs=refs["n_refs"], n_blobs=refs["n_blobs"], n_existing_git=len(vals),
                   main_overlap_git=len(main & vals), pilot_overlap_git=len(pilot & vals),
                   pilot_overlap_not_own_git=len((pilot & vals) - own))
        ok = ok and rep["main_overlap_git"] == 0 and rep["pilot_overlap_not_own_git"] == 0
    rep["PASS"] = ok
    return rep


# ------------------------------------------------------------------ identity checks (preflight)
def identity_checks(proto: dict) -> dict:
    """(1) generator at (150, 15) == k_exp2_design.generate bitwise (several seeds);
    (2) fit_one_nd reproduces a recorded experiment-G fit bitwise (C_Q, x/y hash)."""
    import k_exp2_design as kd
    out = {}
    eq = []
    for seed in (40261309000, 40261309007, 12345):
        a = generate(150, 15, 9, seed)
        spec = kd.DatasetSpec(SERIES, REGIME, 9, 0, kd.w_of(SERIES, REGIME, 9),
                              kd.w0_of(SERIES, REGIME, 9, bern_table()), kd.f_scale_of(REGIME, 9), seed)
        b = kd.generate(spec)
        eq.append(kd.array_hash(a.X) == kd.array_hash(b.X) and kd.array_hash(a.Y) == kd.array_hash(b.Y))
    out["generator_equals_kexp2_at_150_15"] = all(eq)
    ref = proto["preflight_reference_fit"]
    job = dict(ref["job"], n=150, d=15)
    t0 = time.perf_counter()
    row = fit_one_nd(job, None)
    out["reference_fit"] = {"fit_id": job["fit_id"], "C_Q_recorded": ref["C_Q"], "C_Q_now": row.get("C_Q"),
                            "x_hash_equal": row.get("x_hash") == ref["x_hash"],
                            "y_hash_equal": row.get("y_hash") == ref["y_hash"],
                            "seconds": time.perf_counter() - t0}
    out["fit_reproduces_G_bitwise"] = (row.get("C_Q") == ref["C_Q"] and out["reference_fit"]["x_hash_equal"]
                                       and out["reference_fit"]["y_hash_equal"])
    return out


# ------------------------------------------------------------------ commands
def cmd_manifest(a):
    proto = load_json(a.protocol)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ph in ("main", "pilot"):
        rows = build_manifest(proto, ph)
        write_csv(out / f"manifest_{ph}.csv", rows)
        print(ph, len(rows), manifest_sha(rows), check_manifest(proto, rows, ph))


def cmd_seedscan(a):
    proto = load_json(a.protocol)
    rep = seed_disjointness(proto, a.seed_roots, a.git_repo)
    rep.update(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), git_head=git("rev-parse", "HEAD"),
               protocol_sha256=sha256_bytes(Path(a.protocol).read_bytes()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "roots"}, indent=1))


def cmd_preflight(a):
    proto = load_json(a.protocol)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = build_manifest(proto, "main")
    prow = build_manifest(proto, "pilot")
    ro = Path(a.run_out).resolve()
    seeds = lambda rr: {r["data_seed"] for r in rr} | {r["init_seed"] for r in rr} | {r["mc_seed"] for r in rr}  # noqa: E731
    rep = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": git("rev-parse", "HEAD"),
           "git_clean": git("status", "--porcelain") == "",
           "protocol": {"path": str(a.protocol), "sha256": sha256_bytes(Path(a.protocol).read_bytes()),
                        "status": proto.get("status"), "problems": check_protocol(proto)},
           "manifest": {"n_main": len(rows), "sha256_main": manifest_sha(rows),
                        "problems_main": check_manifest(proto, rows, "main"),
                        "n_pilot": len(prow), "problems_pilot": check_manifest(proto, prow, "pilot"),
                        "main_pilot_seed_overlap": len(seeds(rows) & seeds(prow))},
           "laplace_binding_problems": G.check_laplace_binding(),
           "kexp2_binding": G.check_kexp2_binding(),
           "calibration": G.calibration_check({"design": {"cells": [{"series": "A", "regime": "b", "k_true": 9}]}}),
           "identity": identity_checks(proto) if not a.skip_identity else {"skipped": True},
           "seeds": seed_disjointness(proto, a.seed_roots, a.git_repo) if a.seed_roots else {"PASS": None},
           "run_output": {"path": str(ro), "exists": ro.exists(), "inside_repo": str(ROOT.resolve()) in str(ro)},
           "environment": environment()}
    try:
        import psutil
        rep["resources"] = {"available_MB": psutil.virtual_memory().available / 2 ** 20,
                            "disk_free_GB": shutil.disk_usage(str(ro.parent if ro.parent.exists() else ROOT)).free / 2 ** 30}
    except Exception as exc:                                              # pragma: no cover
        rep["resources"] = {"error": str(exc)}
    res = rep.get("resources", {})
    idt = rep["identity"]
    ok = (rep["git_clean"] and not rep["protocol"]["problems"] and not rep["manifest"]["problems_main"]
          and not rep["manifest"]["problems_pilot"] and rep["manifest"]["main_pilot_seed_overlap"] == 0
          and not rep["laplace_binding_problems"] and all(rep["kexp2_binding"].values())
          and all(v["ok"] for v in rep["calibration"].values()) and rep["seeds"]["PASS"] is True
          and idt.get("generator_equals_kexp2_at_150_15") is True and idt.get("fit_reproduces_G_bitwise") is True
          and not rep["run_output"]["exists"] and not rep["run_output"]["inside_repo"]
          and res.get("disk_free_GB", 0) >= 2 and res.get("available_MB", 0) >= 3000)
    rep["status"] = "PASS" if ok else "FAIL"
    (out / "preflight.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("status", "git_head", "git_clean", "identity")}, indent=1, default=str))
    print(json.dumps(rep["protocol"], indent=1))


def _guard(proto, require_frozen: bool):
    if git("status", "--porcelain"):
        sys.exit("REFUSED: dirty working tree")
    if G.check_laplace_binding():
        sys.exit(f"REFUSED: {G.check_laplace_binding()}")
    if require_frozen and check_protocol(proto):
        sys.exit(f"REFUSED: {check_protocol(proto)}")


def cmd_pilot(a):
    """Technical pilot on pilot seeds. Selections and accuracies are NOT computed."""
    proto = load_json(a.protocol)
    _guard(proto, require_frozen=True)
    out = Path(a.out)
    if out.exists() and not a.resume:
        sys.exit("REFUSED: output exists (use --resume)")
    rows = build_manifest(proto, "pilot")
    if check_manifest(proto, rows, "pilot"):
        sys.exit(f"REFUSED: {check_manifest(proto, rows, 'pilot')}")
    t0 = time.time()
    summ = G.execute(rows, real_job, out, workers=a.workers, gate_fn=gate, mem_available_mb=G._mem,
                     max_new_jobs=a.max_new_jobs)
    extra = {"protocol_sha256": sha256_bytes(Path(a.protocol).read_bytes()), "git_head": git("rev-parse", "HEAD"),
             "wall_s": time.time() - t0, "environment": environment(),
             "scope": "technical pilot on pilot seeds; selections NOT computed"}
    if summ["status"] == "COMPLETE":
        done, _ = read_done(out / "fits.jsonl")
        ok = [r for r in done.values() if r.get("status") == "OK"]
        first = {}
        for r in ok:
            first.setdefault(r["dataset_id"], r)
        reload_ok = []
        for r in first.values():
            rec = evaluate_saved_state(r, out / "states" / r["state_file"])
            reload_ok.append(rec.get("digest") == r.get("digest"))
        rr = random.Random(20261203).sample(sorted(done), min(a.n_rerun, len(done)))
        tmp = out / "rerun_check"
        tmp.mkdir(exist_ok=True)
        rerun = []
        for fid in rr:
            j = next(r for r in rows if r["fit_id"] == fid)
            rec = real_job(dict(j, _state_dir=str(tmp)))
            rerun.append({"fit_id": fid, "C_Q_equal": rec.get("C_Q") == done[fid].get("C_Q"),
                          "digest_equal": rec.get("digest") == done[fid].get("digest"),
                          "state_sha_equal": rec.get("state_sha256") == done[fid].get("state_sha256")})
        per_cond = {}
        for r in done.values():
            pc = per_cond.setdefault(r["cond"], {"fit_s": [], "lap_s": [], "job_s": [], "v2_peak_MB": [], "rss_MB": []})
            pc["fit_s"].append(float(r.get("runtime_s") or 0))
            pc["lap_s"].append(float(r.get("v2_seconds") or 0) + float(r.get("v1_seconds") or 0))
            pc["job_s"].append(float(r.get("job_seconds") or 0))
            pc["v2_peak_MB"].append(float(r.get("v2_peak_traced_MB") or 0))
            pc["rss_MB"].append(float(r.get("rss_MB_end") or 0))
        summary = {c: {k: {"mean": sum(v) / len(v), "max": max(v)} for k, v in pc.items()} for c, pc in per_cond.items()}
        extra.update(
            n_fit_ok=len(ok), n_fit_failed=len(done) - len(ok),
            n_v2_ok=sum(r.get("v2_status") == "OK" for r in ok),
            n_v1_ok=sum(r.get("v1_status") == "OK" for r in ok),
            v2_not_ok=[(r["fit_id"], r.get("v2_status")) for r in ok if r.get("v2_status") != "OK"],
            G1_all=all(bool(r.get("G1_pass")) for r in ok), data_equal_all=all(bool(r.get("data_equal")) for r in ok),
            certificate_max=max(float(r.get("Z_last_certificate_abs_dC") or 0) for r in ok),
            npz_reload_reproduces_digest=all(reload_ok), n_reload_checked=len(reload_ok),
            serial_rerun=rerun,
            serial_rerun_ok=all(x["C_Q_equal"] and x["digest_equal"] and x["state_sha_equal"] for x in rerun),
            timing_memory_by_condition=summary)
    print(json.dumps(finish(rows, out, summ, extra), indent=1, default=str))


def cmd_run(a):
    proto = load_json(a.protocol)
    probs = check_protocol(proto)
    if probs:
        sys.exit(f"REFUSED: {probs}")
    pre = load_json(a.preflight)
    if pre.get("status") != "PASS":
        sys.exit("REFUSED: preflight did not PASS")
    psha = sha256_bytes(Path(a.protocol).read_bytes())
    if pre.get("protocol", {}).get("sha256") != psha:
        sys.exit("REFUSED: preflight was not made with this frozen protocol")
    head = git("rev-parse", "HEAD")
    if pre.get("git_head") != head:
        sys.exit("REFUSED: preflight was made at another git head")
    if git("status", "--porcelain"):
        sys.exit("REFUSED: dirty working tree")
    out = Path(a.out)
    if out.exists() and not a.resume:
        sys.exit("REFUSED: output exists (use --resume)")
    if a.resume and (out / "run_events.jsonl").exists():
        first = json.loads((out / "run_events.jsonl").read_text(encoding="utf-8").splitlines()[0])
        if first.get("git_head") != head:
            sys.exit("REFUSED: resume at a different git head")
    rows = build_manifest(proto, "main")
    if manifest_sha(rows) != pre["manifest"]["sha256_main"]:
        sys.exit("REFUSED: manifest differs from the preflight")
    if a.only_conditions:
        unknown = set(a.only_conditions) - {c["cond"] for c in conditions(proto)}
        if unknown:
            sys.exit(f"REFUSED: unknown conditions {unknown}")
        # rows of other conditions that are already recorded are kept in the list (execute()
        # refuses records outside its manifest) but are never re-run; unrecorded rows of other
        # conditions are left out, i.e. not executed in this call.
        prev, _ = read_done(out / "fits.jsonl") if (out / "fits.jsonl").exists() else ({}, [])
        sub = [r for r in rows if r["cond"] in a.only_conditions or r["fit_id"] in prev]
    else:
        sub = rows
    summ = G.execute(sub, real_job, out, workers=a.workers, gate_fn=gate, mem_available_mb=G._mem)
    done, _ = read_done(out / "fits.jsonl")
    remaining = len(rows) - len(done)
    summ_all = dict(summ, n_manifest=len(rows), n_done=len(done), remaining=remaining,
                    status=("STOPPED" if summ["status"] == "STOPPED" else "COMPLETE" if remaining == 0 else "PARTIAL"),
                    conditions_done={c["cond"]: sum(1 for r in done.values() if r["cond"] == c["cond"])
                                     for c in conditions(proto)})
    s = finish(rows, out, summ_all, {"protocol_sha256": psha, "git_head": head,
                                     "manifest_sha256": manifest_sha(rows), "environment": environment()})
    print(json.dumps(s, indent=1, default=str))


def cmd_freeze(a):
    out = Path(a.out)
    if out.exists():
        sys.exit("REFUSED: frozen protocol file exists")
    if git("status", "--porcelain"):
        sys.exit("REFUSED: dirty working tree (commit the code first)")
    if G.check_laplace_binding():
        sys.exit(f"REFUSED: {G.check_laplace_binding()}")
    proto = load_json(a.protocol)
    proto["status"] = "FROZEN"
    proto["frozen_from"] = {"draft": str(a.protocol), "draft_sha256": sha256_bytes(Path(a.protocol).read_bytes()),
                            "git_head": git("rev-parse", "HEAD")}
    proto["code_sha256"] = {f_: G.file_sha_lf(f_) for f_ in FROZEN_CODE_FILES}   # LF-normalised
    proto["code_sha256_note"] = "SHA-256 of the file content with CRLF normalised to LF (checkout-independent)"
    proto["settings"] = json.loads(json.dumps(current_settings()))
    proto["manifest_sha256_main"] = manifest_sha(build_manifest(proto, "main"))
    proto["manifest_sha256_pilot"] = manifest_sha(build_manifest(proto, "pilot"))
    out.write_text(json.dumps(proto, indent=1), encoding="utf-8")
    print(sha256_bytes(out.read_bytes()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--protocol", required=True)
    m.add_argument("--out", required=True)
    q = sub.add_parser("seedscan")
    q.add_argument("--protocol", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--seed-roots", nargs="*", default=[])
    q.add_argument("--git-repo")
    p = sub.add_parser("preflight")
    p.add_argument("--protocol", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--run-out", required=True)
    p.add_argument("--seed-roots", nargs="*", default=[])
    p.add_argument("--git-repo")
    p.add_argument("--skip-identity", action="store_true")
    for name in ("pilot", "run"):
        s = sub.add_parser(name)
        s.add_argument("--protocol", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--workers", type=int, default=6)
        s.add_argument("--resume", action="store_true")
        if name == "pilot":
            s.add_argument("--max-new-jobs", type=int)
            s.add_argument("--n-rerun", type=int, default=4)
        else:
            s.add_argument("--preflight", required=True)
            s.add_argument("--only-conditions", nargs="*")
    f = sub.add_parser("freeze")
    f.add_argument("--protocol", required=True)
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    {"manifest": cmd_manifest, "seedscan": cmd_seedscan, "preflight": cmd_preflight, "pilot": cmd_pilot,
     "run": cmd_run, "freeze": cmd_freeze}[a.cmd](a)


if __name__ == "__main__":
    main()
