"""P0-2 MISSPEC-K runner (implementation only; nothing here has been executed on real data).

Reference: PR #180 r2 (712b2fa) priority_experiment_protocols.md section 2.

Modes (each refuses to overwrite an existing output directory)
  --plan OUT            write the manifests (1,600 wrong-arm fits, 1,200 correct-arm
                        rerun fits, 6 S4 fits) and their counts.  No data, no fit.
  --freeze OUT          write protocol.json (design, arms, reuse rule SHA-256, analysis
                        plan, code hashes, manifest hashes).  Commit it before anything else.
  --reuse-check OUT     run S1-S4 and write reuse_decision.json.  REQUIRES
                        --allow-generate (S3 regenerates the 60 K-exp2 datasets) and
                        --allow-em --confirm-s4-refit (S4 re-runs 6 fits).  Refuses if any
                        W1-W4 output exists.  Writes a RULE OUTCOME only; never approves.
  --execute OUT         run the 1,600 W1-W4 fits.  REQUIRES --allow-em
                        --confirm-misspec-k-wrong-arms-1600, a committed reuse_decision.json,
                        and a human reuse_approval.json consistent with it.
  --execute-correct-rerun OUT
                        run the 1,200 correct-arm fits.  Only if the human approval says
                        RERUN; REQUIRES --allow-em --confirm-correct-rerun-1200.  Never
                        started by any other mode.

Failure policy (as K-exp2): fail_fast; no retry, no seed change, no replacement fit, no
extra iterations; a failed fit is recorded once and never re-run; --resume only runs
fit_ids without a recorded row.

C_Q is the Q-based complete-data / ICL-type criterion, NOT Schwarz BIC.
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
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src", "tools/research_audit"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import k_exp2_design as kd  # noqa: E402
import misspec_k_design as md  # noqa: E402
import misspec_k_reuse as ru  # noqa: E402

N_WORKERS = 8
CONFIRM_WRONG = "--confirm-misspec-k-wrong-arms-1600"
CONFIRM_CORRECT = "--confirm-correct-rerun-1200"

# files whose hashes are frozen for THIS experiment (entry points; S1 covers K-exp2 code)
OWN_CODE_FILES = (
    "expfam/src/experimental/misspec_k_design.py",
    "tools/research_audit/misspec_k_reuse.py",
    "tools/research_audit/run_misspec_k.py",
    "tools/research_audit/analyze_misspec_k.py",
)

FIT_FIELDS = md.FIT_FIELDS

ANALYSIS_PLAN = {
    "unit": "independent generated dataset (series x K_TRUE x rep), 10 per arm x K_TRUE; inits are not replicates",
    "selection": "C_Q_bar(K) = mean over 2 inits; global argmin over K=1..10; ties within 1e-9 -> smallest K; all 20 fits required",
    "estimand": "Delta K = K_hat(arm) - K_hat(correct fit, same dataset); agreement with K_TRUE is descriptive only",
    "incomplete": "any needed fit FAILED or missing -> INCOMPLETE (listed); no imputation; denominator 10",
    "secondary": ["per-init selections (separate table)", "G, G+, M", "2 Delta l per step from the exact C_Q identity",
                  "Procrustes RMSE(Z) at K_TRUE (only if K-exp2 NPZ SHA-256 match; decided before freeze)",
                  "C_Lap for W1, W2, W4 (separate pre-registered step; not in this runner)"],
    "ci": "exact Clopper-Pearson 95% on counts / 10",
    "interpretation_limits": ["W2 is read only against W1 (centring within the misspecified Gaussian); not a causal claim about the intercept alone",
                              "a misspecified fit has no correct K", "C_Q is not Schwarz BIC", "lineage E scalar prototype"],
}


# ----------------------------------------------------------------------------- helpers

def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _own_blob(path: str) -> bytes | None:
    return git_show_bytes("HEAD", path)


def _own_clean(path: str) -> bool:
    return git("status", "--porcelain", "--", path) == ""


def own_code_hashes() -> dict:
    """sha256 of the committed (HEAD blob) bytes of this experiment's own code.  Line-ending
    independent (core.autocrlf); an uncommitted or modified file -> STOP."""
    out = {}
    for f in OWN_CODE_FILES:
        b = _own_blob(f)
        if b is None or not _own_clean(f):
            raise SystemExit(f"STOP: {f} is not committed or has local modifications")
        out[f] = hashlib.sha256(b).hexdigest()
    return out


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def git_head() -> str:
    return git("rev-parse", "HEAD")


def git_dirty() -> str:
    return git("status", "--porcelain")


def git_tracked(path: Path) -> bool:
    r = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(path)],
                       capture_output=True, text=True)
    return r.returncode == 0


def git_show_bytes(commit: str, path: str) -> bytes | None:
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{path}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def read_current_bytes(path: str) -> bytes | None:
    p = ROOT / path
    return p.read_bytes() if p.is_file() else None


def new_dir(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=False)       # STOP if the output already exists
    return out


def write_csv_new(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_json_new(path: Path, obj) -> str:
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n"
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return hashlib.sha256(text.encode()).hexdigest()


def runinfo(extra: dict | None = None) -> dict:
    info = {"git_head": git_head(), "git_dirty": bool(git_dirty()), **ru.current_env(),
            "own_code_sha256": own_code_hashes(), "design_version": md.DESIGN_VERSION,
            "reference_plan": md.REFERENCE_PLAN, "workers": N_WORKERS,
            "time": _dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    info.update(extra or {})
    return info


# ----------------------------------------------------------------------------- data / fit

def default_generate(series: str, k_true: int, rep: int, bern_table: dict | None):
    spec = kd.dataset_spec(series, md.REGIME, k_true, rep, bern_table)
    return kd.generate(spec)            # GeneratorStop / DesignStop propagate -> STOP


def default_fit(X, Y, job):
    from em_runner import run_em_experimental     # imported only when a real fit is authorised
    return run_em_experimental(
        X, Y, job["fit_family_x"], job["fit_family_y"], job["k"], L=md.L_MC, num_iter=md.NUM_ITER,
        numerics_mode="consistent", failure_policy="fail_fast", init_seed=job["init_seed"],
        mc_seed=job["mc_seed"], compute_strict_Q=True, mstep_q_diagnostic=True)


def default_validate(X, Y, job):
    from diagnostics import validate_xy
    validate_xy(X, Y, family_x=job["fit_family_x"], family_y=job["fit_family_y"])


class StateExists(RuntimeError):
    pass


def save_state_atomic(path: Path, arrays: dict) -> str:
    """Write an NPZ without ever replacing an existing file: unique temporary file in the same
    directory, fsync, hash, then rename.  Returns the full SHA-256.  An existing final file ->
    StateExists (the fit is recorded as FAILED; resume STOPs on orphans / leftovers)."""
    path = Path(path)
    if path.exists():
        raise StateExists(f"state file already exists: {path.name}")
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    with open(tmp, "xb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    digest = sha256_file(tmp)
    if path.exists():                     # re-check immediately before the rename
        raise StateExists(f"state file appeared during write: {path.name}")
    os.rename(tmp, path)
    return digest


def _finite(v) -> bool:
    return bool(np.all(np.isfinite(np.asarray(v, dtype=float))))


def integrity_failures(r: dict, job: dict) -> list[str]:
    """Reasons why a returned fit must be FAILED (empty = usable).  Under fail_fast the
    counters are structurally 0 (em_runner L.140, L.397); they are checked anyway."""
    bad = []
    q, cq, npar = float(r["Q_strict"]), float(r["bic"]), int(r["num_params"])
    if not (np.isfinite(q) and np.isfinite(cq)):
        bad.append("non-finite Q_strict or C_Q")
    if r.get("q_bic_failed"):
        bad.append("q_bic_failed")
    for key in ("F", "sigma", "w0", "w", "sigma_y_est", "Z_est"):
        if key not in r or not _finite(r[key]):
            bad.append(f"non-finite {key}")
    for key in ("retry_count", "replacement_count", "seed_rescue_count", "nan_count"):
        if int(r.get(key, 0) or 0) != 0:
            bad.append(f"{key}={r.get(key)}")
    if r.get("nan_occurred"):
        bad.append("nan_occurred")
    exp_p = md.expected_num_params(job["k"], job["fit_family_x"], job["fit_family_y"])
    if npar != exp_p:
        bad.append(f"num_params {npar} != expected {exp_p}")
    if np.isfinite(q) and np.isfinite(cq):
        diff = abs(-2.0 * q + npar * math.log(md.N) - cq)
        if diff > md.C_Q_RECOMPUTE_RTOL * max(1.0, abs(cq)):
            bad.append(f"C_Q recompute differs by {diff!r}")
    return bad


def fit_one(job: dict, bern_table: dict | None, state_dir: str | None, generate_fn=None, fit_fn=None,
            validate_fn=None) -> dict:
    """One fit.  Only the observed (preprocessed) X and Y reach the estimator.

    Status OK / FAILED (recorded once, never retried) / STOP_GENERATOR / STOP_DATA_HASH (the
    data could not be produced, or differ from the S3-verified hashes carried in
    job['expected_x_hash'/'expected_y_hash']; the row is the audit record and the run stops)."""
    generate_fn = generate_fn or default_generate
    fit_fn = fit_fn or default_fit
    validate_fn = validate_fn or default_validate
    t0 = time.perf_counter()
    row: dict = {f: "" for f in FIT_FIELDS}
    row.update({k: job[k] for k in FIT_FIELDS if k in job})
    row["worker_pid"] = os.getpid()
    try:
        ds = generate_fn(job["series"], job["k_true"], job["rep"], bern_table)
        X, Y = ds.X, ds.Y
        Xu, rec = md.preprocess(X, job["preprocess"])
    except Exception as exc:
        row.update(status="STOP_GENERATOR", failure_reason=f"{type(exc).__name__}: {str(exc)[:300]}",
                   runtime_s=round(time.perf_counter() - t0, 2))
        return row
    row.update(x_hash=kd.array_hash(X), y_hash=kd.array_hash(Y), x_used_hash=kd.array_hash(Xu),
               column_mean_hash=rec.get("column_mean_hash", ""))
    ex, ey = job.get("expected_x_hash"), job.get("expected_y_hash")
    if ex is not None and (row["x_hash"] != ex or row["y_hash"] != ey):
        row.update(status="STOP_DATA_HASH",
                   failure_reason=f"data hash differs from S3: x {row['x_hash']} vs {ex}; y {row['y_hash']} vs {ey}",
                   runtime_s=round(time.perf_counter() - t0, 2))
        return row
    try:
        validate_fn(Xu, Y, job)
        r = fit_fn(Xu, Y, job)
        q, cq, npar = float(r["Q_strict"]), float(r["bic"]), int(r["num_params"])
        recomputed = -2.0 * q + npar * math.log(md.N)
        hist = r.get("mstep_q_history") or []
        qa = [h["q_after"] for h in hist]
        bad = integrity_failures(r, job)
        ok = not bad
        row.update(
            status="OK" if ok else "FAILED",
            failure_reason="" if ok else "; ".join(bad),
            Q_strict=repr(q), C_Q=repr(cq), num_params=npar,
            C_Q_recomputed_absdiff=repr(abs(recomputed - cq)),
            w0_hat=repr(float(r["w0"])), w_hat=repr(float(r["w"])), sigma_y_hat=repr(float(r["sigma_y_est"])),
            retry_count=r["retry_count"], replacement_count=r["replacement_count"],
            seed_rescue_count=r["seed_rescue_count"], nan_count=r["nan_count"],
            q_after_last=repr(qa[-1]) if qa else "", q_after_prev=repr(qa[-2]) if len(qa) > 1 else "",
            q_rel_change_last=(repr(abs(qa[-1] - qa[-2]) / abs(qa[-2])) if len(qa) > 1 and qa[-2] != 0 else ""),
            mstep_q_decreases=sum(bool(h["decreased"]) for h in hist))
        if state_dir and ok:
            sp = Path(state_dir) / f"{job['fit_id']}.npz"
            row["state_sha256"] = save_state_atomic(sp, dict(
                F=r["F"], sigma=r["sigma"], w0=r["w0"], w=r["w"], var_z=r["var_z"], sigma_y=r["sigma_y_est"],
                Z_last=r["Z_est"], Z_mean=r["Z_samples"].mean(axis=2)))
            row["state_file"] = sp.name
    except Exception as exc:                        # recorded once; never retried
        row.update(status="FAILED", failure_reason=f"{type(exc).__name__}: {str(exc)[:300]}",
                   state_file="", state_sha256="")
    row["runtime_s"] = round(time.perf_counter() - t0, 2)
    return row


def load_records(out: Path, manifest: list[dict]) -> list[dict]:
    """Validated rows of an existing per_fit.csv (STOP on any inconsistency; never repaired)."""
    p = out / "per_fit.csv"
    if not p.exists():
        return []
    try:
        return md.check_fit_records(p.read_text(encoding="utf-8"), {m["fit_id"]: m for m in manifest})
    except md.RecordError as e:
        raise SystemExit(f"STOP: per_fit.csv integrity: {e}")


def check_states(state_dir: Path, rows: list[dict]) -> None:
    """Resume pre-check of saved states: no temporary leftovers, every OK row's NPZ exists with
    the recorded SHA-256, and no NPZ without an OK row (orphan of an interrupted run).
    Nothing is deleted, moved or repaired automatically."""
    ok_rows = {r["state_file"]: r for r in rows if r["status"] == md.STATUS_OK}
    if not state_dir.exists():
        if ok_rows:
            raise SystemExit("STOP: states directory missing but OK rows exist")
        return
    names = {p.name for p in state_dir.iterdir()}
    tmp = sorted(n for n in names if ".tmp-" in n)
    if tmp:
        raise SystemExit(f"STOP: temporary state files from an interrupted write: {tmp[:5]}")
    for name, r in ok_rows.items():
        if not name:
            raise SystemExit(f"STOP: OK row without state_file: {r['fit_id']}")
        if name not in names:
            raise SystemExit(f"STOP: state file missing: {name}")
        if sha256_file(state_dir / name) != r["state_sha256"]:
            raise SystemExit(f"STOP: state file SHA-256 differs from the record: {name}")
    orphans = sorted(n for n in names if n.endswith(".npz") and n not in ok_rows)
    if orphans:
        raise SystemExit(f"STOP: state files without an OK record (interrupted run): {orphans[:5]}")


def _worker(args):
    job, table, state_dir = args
    return fit_one(job, table, state_dir)


def run_jobs(jobs, table, out: Path, state_dir: Path | None, workers: int = N_WORKERS, mapper=None):
    """Each returned row is appended immediately.  A STOP_* row is written (audit record) and
    the run stops: remaining jobs are not started and the pool is terminated."""
    p = out / "per_fit.csv"
    if not p.exists():
        with open(p, "x", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIT_FIELDS, lineterminator="\n").writeheader()
    payload = [(j, table, str(state_dir) if state_dir else None) for j in jobs]

    def _consume(rows_iter):
        for row in rows_iter:
            _append(p, row)
            if row["status"] in md.STOP_STATUSES:
                return row
        return None

    if mapper is None:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, maxtasksperchild=50) as pool:
            stop = _consume(pool.imap_unordered(_worker, payload, chunksize=1))
            if stop is not None:
                pool.terminate()
    else:                                        # tests
        stop = _consume(map(mapper, payload))
    if stop is not None:
        raise SystemExit(f"STOP: {stop['status']} at {stop['fit_id']}: {stop['failure_reason']}")


def _append(p: Path, row: dict):
    with open(p, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=FIT_FIELDS, lineterminator="\n").writerow(row)
        f.flush()
        os.fsync(f.fileno())


# ----------------------------------------------------------------------------- modes

def plan(out: Path):
    new_dir(out)
    wrong, cor, s4 = md.build_wrong_manifest(), md.build_correct_rerun_manifest(), md.s4_refit_jobs()
    write_csv_new(out / "manifest_wrong_arms.csv", wrong)
    write_csv_new(out / "manifest_correct_rerun.csv", cor)
    write_csv_new(out / "s4_refit_jobs.csv", s4)
    counts = {"wrong_arm_fits": len(wrong), "correct_rerun_fits": len(cor), "s4_refits": len(s4),
              "datasets": len(md.datasets()),
              "per_arm": {a: sum(r["arm"] == a for r in wrong) for a in md.ARMS},
              "manifest_wrong_sha256": md.manifest_sha256(wrong),
              "manifest_correct_rerun_sha256": md.manifest_sha256(cor)}
    write_json_new(out / "plan_counts.json", counts)
    return counts


def build_protocol(now: str | None = None) -> dict:
    wrong, cor = md.build_wrong_manifest(), md.build_correct_rerun_manifest()
    return {
        "experiment_id": "misspec_k_p0_2", "status": "FROZEN_WHEN_COMMITTED",
        "design_version": md.DESIGN_VERSION, "reference_plan": md.REFERENCE_PLAN,
        "lineage": "E scalar (DualExpFamLSMConsistent, numerics_mode=consistent); prototype, not manuscript evidence",
        "criterion": "C_Q = -2 Q_strict + p ln n (Q-based complete-data / ICL-type; NOT Schwarz BIC)",
        "data": "K-exp2 regime a datasets regenerated from frozen seeds; S3 hash identity required",
        "regime": md.REGIME, "k_trues": md.K_TRUES, "reps": len(md.REPS), "k_candidates": md.K_CANDIDATES,
        "inits": len(md.INITS), "L": md.L_MC, "num_iter": md.NUM_ITER, "arms": md.ARMS,
        "correct_series": md.CORRECT_SERIES,
        "seeds": "data/init/mc seeds = K-exp2 rules (k_exp2_design.data_seed / init_seed / mc_seed); identical across arms (paired)",
        "n_wrong_arm_fits": len(wrong), "n_correct_rerun_fits": len(cor),
        "manifest_wrong_sha256": md.manifest_sha256(wrong), "manifest_correct_rerun_sha256": md.manifest_sha256(cor),
        "reuse_rule": ru.RULE, "reuse_rule_sha256": ru.RULE_SHA256,
        "failure_policy": "fail_fast; no retry / seed change / replacement / extra iterations; failures recorded once",
        "stop_rules": ["S3 data hash mismatch", "own code hash mismatch",
                       "dirty git tree incl. untracked (on --resume, untracked files inside the run's own output dir are allowed)",
                       "output exists without --resume", "reuse rule sha mismatch", "missing or inconsistent human approval",
                       "fit code (decision S1 file set) changed since the reuse decision",
                       "STOP_GENERATOR / STOP_DATA_HASH row (data not produced, or differ from S3)",
                       "per_fit.csv integrity (header, truncated / extra fields, duplicated / unknown fit_id, manifest fields, status)",
                       "NPZ integrity on resume (temporary leftovers, orphans, missing file, SHA-256 mismatch)",
                       "resume under another protocol or mode"],
        "analysis_plan": ANALYSIS_PLAN, "own_code_sha256": own_code_hashes(),
        "frozen_at": now or _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def freeze(out: Path) -> str:
    new_dir(out)
    return write_json_new(out / "protocol.json", build_protocol())


def load_protocol(path: Path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def check_protocol_matches_code(proto: dict) -> None:
    ru.check_rule_frozen(proto)
    cur = own_code_hashes()
    if proto["own_code_sha256"] != cur:
        bad = [f for f in OWN_CODE_FILES if proto["own_code_sha256"].get(f) != cur.get(f)]
        raise SystemExit(f"STOP: own code hash mismatch: {bad}")
    if proto["manifest_wrong_sha256"] != md.manifest_sha256(md.build_wrong_manifest()):
        raise SystemExit("STOP: wrong-arm manifest hash mismatch")
    if proto["manifest_correct_rerun_sha256"] != md.manifest_sha256(md.build_correct_rerun_manifest()):
        raise SystemExit("STOP: correct-rerun manifest hash mismatch")


def frozen_calibration(kexp2_protocol: dict) -> dict:
    """K-exp2 frozen Bernoulli-Y w0 table, checked against a fresh deterministic calibration."""
    table = {}
    for key, v in kexp2_protocol["calibration"].items():
        r, k = key.split("-K")
        table[(r, int(k))] = v
    fresh = kd.bernoulli_w0_table()
    if any(fresh[key]["w0"] != table[key]["w0"] for key in table):
        raise ru.ReuseStop("S3 STOP: calibration differs from the K-exp2 frozen table")
    return table


def reuse_check(out: Path, proto_path: Path, wrong_out: Path, allow_generate: bool, allow_em: bool,
                confirm_s4: bool, generate_fn=None, s4_fit_fn=None, ref_rows=None, kexp2_protocol=None,
                ref_runinfo=None, read_current=None, read_ref=None, read_worktree=None, is_clean=None,
                reference_files=None, now=None) -> dict:
    if not (allow_generate and allow_em and confirm_s4):
        raise SystemExit("STOP: --reuse-check needs --allow-generate --allow-em --confirm-s4-refit "
                         "(S3 regenerates data, S4 re-runs 6 fits); requires explicit human authorisation")
    proto, proto_sha = load_protocol(proto_path)
    check_protocol_matches_code(proto)
    dirty = git_dirty()                 # includes untracked files: an untracked module could be imported
    if dirty:
        raise SystemExit(f"STOP: git tree not clean (tracked or untracked changes):\n{dirty}")
    if Path(wrong_out).exists():
        raise SystemExit("STOP: W1-W4 output exists; the decision must precede every wrong-arm fit")
    new_dir(out)
    rule = ru.RULE
    if reference_files is None:         # identity of the reference files the decision is based on
        reference_files = {k: sha256_file(ROOT / rule[k]) for k in ("kexp2_per_fit", "kexp2_protocol", "kexp2_runinfo")}
    kexp2_protocol = kexp2_protocol or json.loads((ROOT / rule["kexp2_protocol"]).read_text(encoding="utf-8"))
    ref_runinfo = ref_runinfo or json.loads((ROOT / rule["kexp2_runinfo"]).read_text(encoding="utf-8"))
    if ref_rows is None:
        with open(ROOT / rule["kexp2_per_fit"], encoding="utf-8") as f:
            ref_rows = list(csv.DictReader(f))
    read_head = read_current or (lambda p: git_show_bytes("HEAD", p))
    read_ref = read_ref or (lambda p: git_show_bytes(rule["reference_commit"], p))
    read_wt = read_worktree or read_current_bytes
    clean = is_clean or (lambda p: git("status", "--porcelain", "--", p) == "")
    steps = {"S1": ru.s1_code(kexp2_protocol["code_sha256"], read_head, read_ref, rule["import_search_dirs"],
                              read_worktree=read_wt, is_clean=clean),
             "S2": ru.s2_env(ru.current_env(), ref_runinfo)}
    table = None
    if generate_fn is None:
        table = frozen_calibration(kexp2_protocol)
        generate_fn = lambda s, kt, rep: default_generate(s, kt, rep, table)  # noqa: E731
    try:
        ids = {md.dataset_id(*x) for x in md.datasets()}
        ref_h = ru.reference_hashes([r for r in ref_rows if r["dataset_id"] in ids])
        steps["S3"] = ru.s3_data(md.datasets(), md.dataset_id, generate_fn, kd.array_hash, ref_h)
    except ru.ReuseStop as e:            # audit record of the STOP; no decision is written
        write_json_new(out / "reuse_check_stop.json", {"stop": str(e), "steps_completed": steps,
                                                       "protocol_sha256": proto_sha, "git_head": git_head(),
                                                       "reference_files": reference_files})
        raise
    ref_by_id = {r["fit_id"]: r for r in ref_rows}
    def _real_s4_fit(job):
        row = fit_one(job, table, None)
        return {"status": row["status"], "Q_strict": row["Q_strict"], "C_Q": row["C_Q"]}
    fit_s4 = s4_fit_fn if s4_fit_fn is not None else _real_s4_fit
    steps["S4"] = ru.s4_refit(md.s4_refit_jobs(), fit_s4, ref_by_id)
    d = ru.build_decision(steps, proto_sha, git_head(), now, reference_files=reference_files)
    sha = ru.write_decision(out / "reuse_decision.json", d)
    write_json_new(out / "runinfo.json", runinfo({"mode": "reuse-check", "protocol_sha256": proto_sha,
                                                  "decision_sha256": sha}))
    return d


def _dirty_outside(out: Path | None) -> list[str]:
    """git status --porcelain lines, except untracked files inside ``out`` (this run's own
    output, which makes the tree dirty once a run has started; needed for --resume)."""
    lines = [ln for ln in git_dirty().splitlines() if ln.strip()]
    if out is None:
        return lines
    try:
        rel = Path(out).resolve().relative_to(ROOT.resolve()).as_posix().rstrip("/") + "/"
    except ValueError:
        return lines                                    # output outside the repository
    return [ln for ln in lines if not (ln.startswith("?? ") and (ln[3:].strip('"') + "/").startswith(rel))]


def _require_execute_preconditions(proto_path: Path, decision_path: Path, approval_path: Path,
                                   out: Path | None = None) -> dict:
    """``out`` is passed only on --resume: untracked files inside the run's own output dir are
    then tolerated; everything else must be clean."""
    proto, proto_sha = load_protocol(proto_path)
    check_protocol_matches_code(proto)
    dirty = _dirty_outside(out)
    if dirty:
        raise SystemExit("STOP: git tree not clean:\n" + "\n".join(dirty))
    for p in (proto_path, decision_path, approval_path):
        if not git_tracked(Path(p)):
            raise SystemExit(f"STOP: {p} must be committed before execution")
    d = json.loads(Path(decision_path).read_text(encoding="utf-8"))
    ru.validate_decision(d)
    if d["protocol_sha256"] != proto_sha:
        raise SystemExit("STOP: decision was made under a different protocol")
    approved = ru.check_approval(decision_path, json.loads(Path(approval_path).read_text(encoding="utf-8")))
    # the K-exp2 code that performs the fits must be the code the decision examined (S1 file set)
    changed = [r["file"] for r in d["steps"]["S1"].get("files", [])
               if _head_blob_sha(r["file"]) != r["sha256_head_blob"]]
    if changed:
        raise SystemExit(f"STOP: fit code changed since the reuse decision: {changed}")
    expected = {r["dataset_id"]: (r["x_hash"], r["y_hash"]) for r in d["steps"]["S3"]["datasets"]}
    if set(expected) != {md.dataset_id(*x) for x in md.datasets()}:
        raise SystemExit("STOP: decision S3 does not cover the 60 datasets")
    return {"proto_sha": proto_sha, "approved": approved, "expected_hashes": expected}


def _head_blob_sha(path: str) -> str | None:
    b = git_show_bytes("HEAD", path)
    return None if b is None else hashlib.sha256(b).hexdigest()


def execute(out: Path, proto_path: Path, decision_path: Path, approval_path: Path, allow_em: bool,
            confirm: bool, resume: bool, table=None, mapper=None):
    if not (allow_em and confirm):
        raise SystemExit(f"STOP: --execute needs --allow-em {CONFIRM_WRONG} (explicit human authorisation)")
    pre = _require_execute_preconditions(proto_path, decision_path, approval_path, out if resume else None)
    return _run(out, md.build_wrong_manifest(), pre, resume, table, mapper, "wrong_arms")


def execute_correct_rerun(out: Path, proto_path: Path, decision_path: Path, approval_path: Path,
                          allow_em: bool, confirm: bool, resume: bool, table=None, mapper=None):
    """Only after a human approved RERUN.  r2 2.8 fixes no order between this and the W1-W4 run
    (both follow the committed decision; neither reads the other); the analysis refuses the
    K-exp2 fits when the approval is RERUN (analyze_misspec_k)."""
    if not (allow_em and confirm):
        raise SystemExit(f"STOP: needs --allow-em {CONFIRM_CORRECT} (explicit human authorisation)")
    pre = _require_execute_preconditions(proto_path, decision_path, approval_path, out if resume else None)
    if pre["approved"] != "RERUN":
        raise SystemExit("STOP: the human approval is not RERUN; the correct arm is not re-run")
    return _run(out, md.build_correct_rerun_manifest(), pre, resume, table, mapper, "correct_rerun")


def _run(out, rows, pre, resume, table, mapper, label):
    proto_sha, approved = pre["proto_sha"], pre["approved"]
    if out.exists() and not resume:
        raise SystemExit("STOP: output exists; use --resume")
    if resume and out.exists():
        info_p = out / "runinfo.json"
        if info_p.exists():
            info = json.loads(info_p.read_text(encoding="utf-8"))
            if info.get("protocol_sha256") != proto_sha or info.get("mode") != label:
                raise SystemExit("STOP: resume under a different protocol or mode than the original run")
    out.mkdir(parents=True, exist_ok=True)
    recorded = load_records(out, rows)                       # header, ids, manifest fields, statuses
    stops = [r["fit_id"] for r in recorded if r["status"] in md.STOP_STATUSES]
    if stops:
        raise SystemExit(f"STOP: earlier STOP rows need a human decision before resuming: {stops[:5]}")
    check_states(out / "states", recorded)                   # NPZ leftovers / orphans / SHA-256
    (out / "states").mkdir(exist_ok=True)
    done = {r["fit_id"] for r in recorded}
    jobs = [dict(r, expected_x_hash=pre["expected_hashes"][r["dataset_id"]][0],
                 expected_y_hash=pre["expected_hashes"][r["dataset_id"]][1])
            for r in rows if r["fit_id"] not in done]
    if table is None:
        kp = json.loads((ROOT / ru.RULE["kexp2_protocol"]).read_text(encoding="utf-8"))
        table = frozen_calibration(kp)
    with open(out / "run_events.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                            "event": "resume" if done else "start", "label": label,
                            "already_recorded": len(done), "to_run": len(jobs), "git_head": git_head(),
                            "protocol_sha256": proto_sha, "approved_outcome": approved}) + "\n")
    if not (out / "runinfo.json").exists():
        write_json_new(out / "runinfo.json", runinfo({"mode": label, "protocol_sha256": proto_sha,
                                                      "n_fits_planned": len(rows)}))
    run_jobs(jobs, table, out, out / "states", mapper=mapper)
    return len(jobs)


def main():
    ap = argparse.ArgumentParser(description="P0-2 MISSPEC-K runner (see module docstring)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", type=Path)
    g.add_argument("--freeze", type=Path)
    g.add_argument("--reuse-check", type=Path)
    g.add_argument("--execute", type=Path)
    g.add_argument("--execute-correct-rerun", type=Path)
    ap.add_argument("--protocol", type=Path)
    ap.add_argument("--decision", type=Path)
    ap.add_argument("--approval", type=Path)
    ap.add_argument("--wrong-out", type=Path)
    ap.add_argument("--allow-generate", action="store_true")
    ap.add_argument("--allow-em", action="store_true")
    ap.add_argument("--confirm-s4-refit", action="store_true")
    ap.add_argument(CONFIRM_WRONG, dest="confirm_wrong", action="store_true")
    ap.add_argument(CONFIRM_CORRECT, dest="confirm_correct", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.plan:
        print(json.dumps(plan(a.plan), indent=2))
    elif a.freeze:
        print("protocol sha256", freeze(a.freeze))
    elif a.reuse_check:
        if not (a.protocol and a.wrong_out):
            raise SystemExit("--protocol and --wrong-out required")
        d = reuse_check(a.reuse_check, a.protocol, a.wrong_out, a.allow_generate, a.allow_em, a.confirm_s4_refit)
        print("rule outcome:", d["rule_outcome"], "(PENDING human gate H-P2; nothing started)")
    else:
        if not (a.protocol and a.decision and a.approval):
            raise SystemExit("--protocol, --decision and --approval required")
        if a.execute:
            execute(a.execute, a.protocol, a.decision, a.approval, a.allow_em, a.confirm_wrong, a.resume)
        else:
            execute_correct_rerun(a.execute_correct_rerun, a.protocol, a.decision, a.approval,
                                  a.allow_em, a.confirm_correct, a.resume)


if __name__ == "__main__":
    main()
