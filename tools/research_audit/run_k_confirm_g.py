"""Runner of confirmation experiment G (C_Q vs C_Lap v2 on NEW seeds).

Protocol: reports/k_selection_confirmation_G_20261202/protocol_G_DRAFT.json (until frozen).

One job = one fit (dataset, candidate K, init):
  1. MCEM fit with the UNCHANGED K-exp2 fit function (run_k_exp2_generalization.fit_one:
     run_em_experimental, L = 10, 10 iterations, consistent, fail_fast, init/mc seeds), which
     computes C_Q and saves the NPZ state;
  2. on the SAME saved state: C_Lap v1 and C_Lap v2 with the UNCHANGED Laplace v2 main
     evaluation function (run_laplace_v2_main.evaluate_state; starts Z_last, Z_mean).
No selection is computed here. Records are appended to fits.jsonl (fsync) keyed by fit_id;
resume re-runs only unrecorded fit_ids with their frozen seeds; FAILED fits are never re-run.

Subcommands
  manifest   write the main and pilot manifests (no fit)
  preflight  protocol / code / settings / seeds / calibration / resources checks (no fit)
  pilot      technical pilot on pilot seeds (no selection; technical checks only)
  run        main run; REFUSES unless the protocol is FROZEN and bound to the code, a PASS
             preflight with the same protocol sha and git head exists, the tree is clean
  freeze     write a FROZEN copy of a draft protocol with code hashes and settings (new file)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

N, D = 150, 15
R3_PROTOCOL = "reports/laplace_v2_design_20261202/protocol_v2_FROZEN.json"
R3_SHA = "268f83dc432232e1f344c18d3abe65efae4034504c6003198e4489655c85a54b"
KEXP2_PROTOCOL = "expfam/results/k_selection/k_exp2_generalization_20261125/protocol_v2/protocol.json"
# Laplace evaluator files whose sha256 must equal the r3 frozen values
LAPLACE_FILES = ("expfam/src/experimental/laplace_k_criterion.py",
                 "expfam/src/experimental/eval_utils.py",
                 "expfam/src/experimental/model_dual_expfam_consistent.py",
                 "expfam/src/experimental/laplace_k_criterion_v2.py",
                 "expfam/src/experimental/trust_region_mode.py",
                 "tools/research_audit/run_laplace_v2_main.py",
                 "tools/research_audit/laplace_v2_main_core.py",
                 "tools/research_audit/run_k_exp2_clap_comparison.py")
# generator / estimator files whose content (LF-normalised) must equal the K-exp2 freeze
KEXP2_FILES = ("expfam/src/experimental/k_exp2_design.py",
               "tools/research_audit/run_k_exp2_generalization.py",
               "expfam/src/experimental/data_generator_canonical.py",
               "expfam/src/experimental/matched_k_true_design.py",
               "expfam/src/experimental/em_runner.py",
               "expfam/src/experimental/model_dual_expfam_consistent.py",
               "expfam/src/experimental/model_dual_expfam_masked.py",
               "expfam/src/experimental/eval_utils.py",
               "expfam/src/model_dual_expfam_fixed.py",
               "expfam/src/model_dual_expfam.py",
               "expfam/src/model_expfam.py",
               "reproduction/src/model.py")
G_FILES = ("tools/research_audit/run_k_confirm_g.py",
           "tools/research_audit/k_confirm_g_stats.py",
           "tools/research_audit/analyze_k_confirm_g.py",
           "tools/research_audit/audit_k_confirm_g_independent.py",
           "tools/research_audit/design_check_G_20261202.py")
FROZEN_CODE_FILES = tuple(dict.fromkeys(LAPLACE_FILES + KEXP2_FILES + G_FILES))
PROGRAMMING_ERRORS = ("ImportError", "ModuleNotFoundError", "NameError", "AttributeError",
                      "TypeError", "KeyError", "SyntaxError", "IndentationError")
MEM_STOP_MB = 1500.0


# ------------------------------------------------------------------ small helpers
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha(rel: str) -> str:
    return sha256_bytes((ROOT / rel).read_bytes())


def file_sha_lf(rel: str) -> str:
    return sha256_bytes((ROOT / rel).read_bytes().replace(b"\r\n", b"\n"))


def git(*a) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()


def load_json(p) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def fsync_append(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# ------------------------------------------------------------------ design (from the protocol)
def active_cells(proto: dict) -> list[dict]:
    return [c for c in proto["design"]["cells"]]


def data_seed(proto: dict, series: str, k_true: int, rep: int, phase: str) -> int:
    s = proto["seeds"]
    return (int(s["data_seed_base"]) + int(s["phase_offset"][phase])
            + 100_000 * int(s["series_index"][series]) + 1_000 * int(k_true) + int(rep))


def fit_id(phase, series, regime, k_true, rep, k, t) -> str:
    return f"{'G' if phase == 'main' else 'GP'}-{series}-{regime}-KT{k_true}-r{rep}-k{k:02d}-t{t}"


def build_manifest(proto: dict, phase: str = "main") -> list[dict]:
    des = proto["design"]
    reps = range(des["replicates_per_cell"]) if phase == "main" else proto["pilot"]["reps"]
    ks = des["k_candidates"] if phase == "main" else proto["pilot"]["k_candidates"]
    rows = []
    for c in active_cells(proto):
        for rep in reps:
            ds = data_seed(proto, c["series"], c["k_true"], rep, phase)
            for k in ks:
                for t in range(des["n_inits"]):
                    rows.append(dict(
                        phase=phase, cell=c["cell"], role=c["role"],
                        fit_id=fit_id(phase, c["series"], c["regime"], c["k_true"], rep, k, t),
                        dataset_id=f"{'G' if phase == 'main' else 'GP'}-{c['series']}-{c['regime']}-KT{c['k_true']}-r{rep}",
                        series=c["series"], regime=c["regime"], k_true=int(c["k_true"]), rep=int(rep),
                        k=int(k), t=int(t), family_x=c["family_x"], family_y=c["family_y"],
                        data_seed=ds, init_seed=10 * ds + t, mc_seed=10 * ds + 5 + t))
    return rows


def manifest_sha(rows: list[dict]) -> str:
    keys = ("fit_id", "data_seed", "init_seed", "mc_seed")
    return sha256_bytes("\n".join("|".join(str(r[k]) for k in keys) for r in rows).encode())


def check_manifest(proto: dict, rows: list[dict], phase: str = "main") -> list[str]:
    """Structural checks of a manifest (counts, uniqueness, seed roles, pairing)."""
    p = []
    des = proto["design"]
    n_cells = len(active_cells(proto))
    nrep = des["replicates_per_cell"] if phase == "main" else len(proto["pilot"]["reps"])
    nk = len(des["k_candidates"] if phase == "main" else proto["pilot"]["k_candidates"])
    exp = n_cells * nrep * nk * des["n_inits"]
    if len(rows) != exp:
        p.append(f"manifest has {len(rows)} rows, expected {exp}")
    if len({r["fit_id"] for r in rows}) != len(rows):
        p.append("duplicate fit_id")
    data = {r["data_seed"] for r in rows}
    init = {r["init_seed"] for r in rows}
    mc = {r["mc_seed"] for r in rows}
    if (data & init) or (data & mc) or (init & mc):
        p.append("seed roles overlap (data / init / mc)")
    by_ds = {}
    for r in rows:
        by_ds.setdefault(r["dataset_id"], set()).add(r["data_seed"])
    if any(len(v) != 1 for v in by_ds.values()):
        p.append("a dataset has more than one data_seed")
    seed_owner = {}
    for r in rows:
        key = (r["series"], r["k_true"], r["rep"])
        seed_owner.setdefault(r["data_seed"], set()).add(key)
    if any(len(v) != 1 for v in seed_owner.values()):
        p.append("one data_seed used by different (series, K_TRUE, rep)")
    return p


# ------------------------------------------------------------------ protocol binding
def r3_settings() -> dict:
    return load_json(ROOT / R3_PROTOCOL)["settings"]


def current_settings() -> dict:
    """Scientific settings as implemented in the code (compared with the frozen protocol)."""
    import run_laplace_v2_main as rv
    import k_exp2_design as kd
    return {"laplace": json.loads(json.dumps(rv.current_settings())),
            "generator": {"N": kd.N, "D": kd.D, "L_MC": kd.L_MC, "NUM_ITER": kd.NUM_ITER,
                          "SIGMA_X_VAR": kd.SIGMA_X_VAR, "BERN_P_TARGET": kd.BERN_P_TARGET,
                          "W_REL": kd.W_REL, "K_REF": kd.K_REF,
                          "DESIGN_VERSION": kd.DESIGN_VERSION}}


def check_protocol(proto: dict) -> list[str]:
    """Problems that forbid the main run under this protocol (empty list = OK)."""
    probs = []
    if not str(proto.get("status", "")).startswith("FROZEN"):
        probs.append("protocol is not FROZEN")
    code = proto.get("code_sha256") or {}
    if set(code) != set(FROZEN_CODE_FILES):
        probs.append("protocol code_sha256 does not list exactly the frozen code files")
    for f_, h in code.items():
        if not (ROOT / f_).is_file() or file_sha(f_) != h:
            probs.append(f"code differs from the frozen hash: {f_}")
    if proto.get("settings") != json.loads(json.dumps(current_settings())):
        probs.append("scientific settings in code differ from the frozen settings")
    probs += check_laplace_binding()
    return probs


def check_laplace_binding() -> list[str]:
    """v1/v2 evaluator code and settings must equal the r3 freeze (no change allowed)."""
    probs = []
    if file_sha(R3_PROTOCOL) != R3_SHA:
        probs.append("r3 frozen protocol file changed")
        return probs
    r3 = load_json(ROOT / R3_PROTOCOL)
    for f_ in LAPLACE_FILES:
        if f_ in r3["code_sha256"] and file_sha(f_) != r3["code_sha256"][f_]:
            probs.append(f"Laplace evaluator code differs from r3: {f_}")
    import run_laplace_v2_main as rv
    if json.loads(json.dumps(rv.current_settings())) != r3["settings"]:
        probs.append("Laplace v2 settings differ from r3")
    return probs


def check_kexp2_binding() -> dict:
    """Generator/estimator content equals the K-exp2 freeze (LF-normalised, CRLF-safe)."""
    frozen = load_json(ROOT / KEXP2_PROTOCOL)["code_sha256"]
    return {f_: (frozen.get(f_) in (file_sha(f_), file_sha_lf(f_))) for f_ in KEXP2_FILES}


# ------------------------------------------------------------------ calibration / data
@functools.lru_cache(maxsize=None)
def bern_table():
    import run_k_exp2_clap_comparison as rc
    return rc.bern_table()          # frozen K-exp2 calibration table (used for generation)


def calibration_check(proto: dict) -> dict:
    import k_exp2_design as kd
    out = {}
    for c in active_cells(proto):
        if kd.SERIES[c["series"]][1] != "bernoulli":
            continue
        key = (c["regime"], int(c["k_true"]))
        cal = kd.calibrate_bernoulli_w0(kd.w_of(c["series"], c["regime"], c["k_true"]), c["k_true"])
        frozen = float(bern_table()[key]["w0"])
        out[f"{key[0]}-K{key[1]}"] = {"w0_frozen": frozen, "w0_recomputed": cal["w0"],
                                     "abs_diff": abs(cal["w0"] - frozen),
                                     "ok": abs(cal["w0"] - frozen) <= kd.CAL_TOL_W0_AGREE}
    return out


def regenerate(job: dict):
    import numpy as np
    import run_k_exp2_clap_comparison as rc
    ds = rc.regenerate(job["series"], job["regime"], int(job["k_true"]), int(job["rep"]),
                       int(job["data_seed"]), bern_table())
    return np.asarray(ds.X, float), np.asarray(ds.Y, float)


# ------------------------------------------------------------------ the real job
def evaluate_saved_state(job: dict, npz_path: Path) -> dict:
    """C_Lap v1 + v2 on the saved state with the unchanged r3 evaluation function."""
    import numpy as np
    import run_k_exp2_clap_comparison as rc
    import run_laplace_v2_main as rv
    import k_exp2_design as kd
    X, Y = regenerate(job)
    data_equal = (kd.array_hash(X) == job.get("x_hash") and kd.array_hash(Y) == job.get("y_hash"))
    st = rc.load_state(npz_path, int(job["k"]))
    model = rc.restore_model(job["series"], int(job["k"]), st, st["Z_last"])
    try:
        rec = rv.evaluate_state(model, X, Y, st["Z_last"], st["Z_mean"], int(job["k"]),
                                None, float("nan"))
    except Exception as exc:                                 # recorded once, never retried
        rec = dict(v2_status="ERROR", error=f"{type(exc).__name__}: {exc}", G1_pass=None)
    rec.pop("v1_repro_bitwise", None)                        # no official v1 record in G
    rec["v1_status"] = rec.pop("v1_status_repro", None)
    rec["v1_C_Lap"] = rec.pop("v1_C_Lap_repro", None)
    rec["v1_phi"] = rec.pop("v1_phi_repro", None)
    rec["data_equal"] = data_equal
    return rec


def real_job(job: dict) -> dict:
    """Fit (unchanged K-exp2 fit_one) then C_Lap on the same saved state."""
    import run_k_exp2_generalization as kg
    state_dir = Path(job["_state_dir"])
    kjob = {k: job[k] for k in ("fit_id", "dataset_id", "series", "regime", "k_true", "rep",
                                "k", "t", "family_x", "family_y", "data_seed", "init_seed",
                                "mc_seed")}
    t0 = time.perf_counter()
    row = kg.fit_one(kjob, bern_table(), str(state_dir))
    hist = row.pop("_hist", [])
    rec = {k: job[k] for k in ("phase", "cell", "role")}
    rec.update(row)
    rec["mstep_q_history"] = [{k: h[k] for k in ("iteration", "q_before", "q_after", "decreased")
                               if k in h} for h in hist]
    if row["status"] == "OK":
        p = state_dir / row["state_file"]
        rec["state_sha256"] = sha256_bytes(p.read_bytes())
        rec.update(evaluate_saved_state(dict(job, **row), p))
    else:
        rec.update(v2_status="NOT_RUN_FIT_FAILED", v1_status="NOT_RUN_FIT_FAILED", data_equal=None)
    rec["job_seconds"] = time.perf_counter() - t0
    return rec


def gate(rec: dict) -> str | None:
    """Technical stop gates (never scientific outcomes)."""
    if rec.get("status") == "FAILED" and str(rec.get("failure_reason", "")).split(":")[0] in PROGRAMMING_ERRORS:
        return f"runner exception in fit ({rec.get('failure_reason')})"
    if str(rec.get("error", "")).split(":")[0] in PROGRAMMING_ERRORS:
        return f"runner exception in evaluation ({rec.get('error')})"
    # numpy booleans are not identical to False: compare by truth value, None = not applicable
    if rec.get("data_equal") is not None and not bool(rec["data_equal"]):
        return "data hash differs between fit and C_Lap evaluation"
    if rec.get("G1_pass") is not None and not bool(rec["G1_pass"]):
        return "G1 (v2 Z_last start and v1 at the same mode disagree beyond tolerance)"
    return None


# ------------------------------------------------------------------ generic execution
def read_done(path: Path) -> tuple[dict, list[str]]:
    done, notes = {}, []
    if not path.exists():
        return done, notes
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                notes.append(f"ignored truncated trailing line {i + 1}")
                continue
            raise RuntimeError(f"corrupt line {i + 1} in {path} (not trailing)")
        if rec["fit_id"] in done:
            raise RuntimeError(f"fit recorded twice: {rec['fit_id']}")
        done[rec["fit_id"]] = rec
    return done, notes


def execute(rows: list[dict], job_fn: Callable[[dict], dict], out: Path, *, workers: int = 0,
            gate_fn: Callable[[dict], str | None] | None = gate,
            mem_available_mb: Callable[[], float] | None = None,
            max_new_jobs: int | None = None) -> dict:
    """Run every manifest row once (fit_id key). Never re-runs a recorded fit."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "states").mkdir(exist_ok=True)
    res = out / "fits.jsonl"
    ev = out / "run_events.jsonl"
    done, notes = read_done(res)
    if notes:
        res.write_text("".join(json.dumps(v, default=str) + "\n" for v in done.values()),
                       encoding="utf-8")
    ids = {r["fit_id"] for r in rows}
    if set(done) - ids:
        raise RuntimeError("results contain fit_ids that are not in the manifest")
    todo = [dict(r, _state_dir=str(out / "states")) for r in rows if r["fit_id"] not in done]
    fsync_append(ev, {"event": "start_or_resume", "time": time.time(), "git_head": git("rev-parse", "HEAD"),
                      "already_done": len(done), "to_do": len(todo), "notes": notes})
    stop, n_new, low = None, 0, 0

    def handle(rec):
        nonlocal stop
        fsync_append(res, rec)
        if gate_fn is not None and stop is None:
            v = gate_fn(rec)
            if v:
                stop = f"GATE: {v} ({rec.get('fit_id')})"

    if workers <= 0:
        for j in todo:
            if stop or (max_new_jobs is not None and n_new >= max_new_jobs):
                break
            handle(job_fn(j))
            n_new += 1
    else:
        it = iter(todo)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            running = set()
            while True:
                while (len(running) < workers and stop is None
                       and (max_new_jobs is None or n_new + len(running) < max_new_jobs)):
                    if mem_available_mb is not None:
                        low = low + 1 if mem_available_mb() < MEM_STOP_MB else 0
                        if low >= 2:
                            stop = "RESOURCE: available memory below limit"
                            break
                    j = next(it, None)
                    if j is None:
                        break
                    running.add(ex.submit(job_fn, j))
                if not running:
                    break
                fin, running = wait(running, return_when=FIRST_COMPLETED)
                for f in fin:
                    handle(f.result())
                    n_new += 1
    done, _ = read_done(res)
    remaining = len(rows) - len(done)
    status = "STOPPED" if stop else "COMPLETE" if remaining == 0 else "PARTIAL"
    summ = {"status": status, "stop_reason": stop, "n_manifest": len(rows), "n_done": len(done),
            "remaining": remaining, "new_this_call": n_new}
    fsync_append(ev, dict(summ, event="end", time=time.time()))
    return summ


FIT_CSV_DROP = ("mstep_q_history",)


def assemble(rows: list[dict], out: Path) -> list[dict]:
    """per_fit table in manifest order. Refuses an incomplete run."""
    done, notes = read_done(out / "fits.jsonl")
    missing = [r["fit_id"] for r in rows if r["fit_id"] not in done]
    if missing or notes or set(done) != {r["fit_id"] for r in rows}:
        raise RuntimeError(f"run not complete: {len(missing)} fits missing; notes={notes}")
    table = []
    for r in rows:
        rec = done[r["fit_id"]]
        for k in ("data_seed", "init_seed", "mc_seed", "k", "t", "k_true", "rep"):
            if int(rec[k]) != int(r[k]):
                raise RuntimeError(f"record differs from manifest: {r['fit_id']} {k}")
        table.append({k: v for k, v in rec.items() if k not in FIT_CSV_DROP and not k.startswith("_")})
    return table


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def finish(rows: list[dict], out: Path, summ: dict, extra: dict | None = None) -> dict:
    """Assemble per_fit.csv only when COMPLETE; record technical end-of-run checks."""
    s = dict(summ, **(extra or {}))
    if summ["status"] == "COMPLETE":
        table = assemble(rows, out)
        write_csv(out / "per_fit.csv", table)
        n_err = sum(r.get("v2_status") == "ERROR" for r in table)
        s.update(n_fit_failed=sum(r.get("status") != "OK" for r in table),
                 n_v2_error=n_err, T_error_rate_ok=(n_err <= 0.01 * len(table)),
                 per_fit_sha256=sha256_bytes((out / "per_fit.csv").read_bytes()))
    (out / "run_summary.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
    return s


# ------------------------------------------------------------------ seeds (existing records)
def seed_disjointness(proto: dict, roots: list[str], git_repo: str | None) -> dict:
    import design_check_G_20261202 as dc
    rows = build_manifest(proto, "main") + build_manifest(proto, "pilot")
    g = {r["data_seed"] for r in rows} | {r["init_seed"] for r in rows} | {r["mc_seed"] for r in rows}
    ex, nfiles = dc.existing_seeds(roots, Path(os.devnull))
    rep = {"roots": roots, "n_files": nfiles, "n_existing": len(ex), "n_overlap_worktrees": len(g & ex)}
    if git_repo:
        refs, vals = dc.git_ref_seeds(git_repo)
        rep.update(n_refs=refs["n_refs"], n_blobs=refs["n_blobs"], n_existing_git=len(vals),
                   n_overlap_git=len(g & vals))
    rep["PASS"] = rep["n_overlap_worktrees"] == 0 and rep.get("n_overlap_git", 0) == 0
    return rep


# ------------------------------------------------------------------ commands
def environment() -> dict:
    import numpy
    import scipy
    return {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "cpus": os.cpu_count(),
            "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                         "MKL_NUM_THREADS")}}


def cmd_manifest(a):
    proto = load_json(a.protocol)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ph in ("main", "pilot"):
        rows = build_manifest(proto, ph)
        write_csv(out / f"manifest_{ph}.csv", rows)
        print(ph, len(rows), manifest_sha(rows), check_manifest(proto, rows, ph))


def cmd_seedscan(a):
    """Seed disjointness of all G seeds (main + pilot) vs worktree CSVs and all git refs."""
    proto = load_json(a.protocol)
    rep = seed_disjointness(proto, a.seed_roots, a.git_repo)
    rep.update(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), git_head=git("rev-parse", "HEAD"),
               protocol_sha256=sha256_bytes(Path(a.protocol).read_bytes()),
               excluded="paths of G's own records (design_check_G_20261202.G_OWN_PATTERNS)")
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
    rep = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": git("rev-parse", "HEAD"),
           "git_clean": git("status", "--porcelain") == "",
           "protocol": {"path": str(a.protocol), "sha256": sha256_bytes(Path(a.protocol).read_bytes()),
                        "status": proto.get("status"), "problems": check_protocol(proto)},
           "manifest": {"n_main": len(rows), "sha256_main": manifest_sha(rows),
                        "problems_main": check_manifest(proto, rows, "main"),
                        "n_pilot": len(prow), "problems_pilot": check_manifest(proto, prow, "pilot"),
                        "main_pilot_seed_overlap": len(
                            ({r["data_seed"] for r in rows} | {r["init_seed"] for r in rows} | {r["mc_seed"] for r in rows})
                            & ({r["data_seed"] for r in prow} | {r["init_seed"] for r in prow} | {r["mc_seed"] for r in prow}))},
           "laplace_binding_problems": check_laplace_binding(),
           "kexp2_binding": check_kexp2_binding(),
           "calibration": calibration_check(proto),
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
    ok = (rep["git_clean"] and not rep["protocol"]["problems"] and not rep["manifest"]["problems_main"]
          and not rep["manifest"]["problems_pilot"] and rep["manifest"]["main_pilot_seed_overlap"] == 0
          and not rep["laplace_binding_problems"] and all(rep["kexp2_binding"].values())
          and all(v["ok"] for v in rep["calibration"].values()) and rep["seeds"]["PASS"] is True
          and not rep["run_output"]["exists"] and not rep["run_output"]["inside_repo"]
          and res.get("disk_free_GB", 0) >= 2 and res.get("available_MB", 0) >= 3000)
    rep["status"] = "PASS" if ok else "FAIL"
    (out / "preflight.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("status", "git_head", "git_clean")}, indent=1))
    print(json.dumps(rep["protocol"], indent=1))


def _mem():
    import psutil
    return psutil.virtual_memory().available / 2 ** 20


def cmd_pilot(a):
    """Technical pilot on pilot seeds. No selection is computed; values are not summarised."""
    proto = load_json(a.protocol)
    if git("status", "--porcelain"):
        sys.exit("REFUSED: dirty working tree")
    if check_laplace_binding():
        sys.exit(f"REFUSED: {check_laplace_binding()}")
    out = Path(a.out)
    if out.exists() and not a.resume:
        sys.exit("REFUSED: output exists (use --resume)")
    rows = build_manifest(proto, "pilot")
    if check_manifest(proto, rows, "pilot"):
        sys.exit(f"REFUSED: {check_manifest(proto, rows, 'pilot')}")
    t0 = time.time()
    summ = execute(rows, real_job, out, workers=a.workers, mem_available_mb=_mem,
                   max_new_jobs=a.max_new_jobs)
    extra = {"protocol_sha256": sha256_bytes(Path(a.protocol).read_bytes()),
             "git_head": git("rev-parse", "HEAD"), "wall_s": time.time() - t0,
             "environment": environment(),
             "scope": "technical pilot on pilot seeds; selections NOT computed"}
    if summ["status"] == "COMPLETE":
        done, _ = read_done(out / "fits.jsonl")
        ok = [r for r in done.values() if r.get("status") == "OK"]
        # (1) NPZ reload reproduces C_Lap v2 bitwise (one state per pilot dataset)
        first = {}
        for r in ok:
            first.setdefault(r["dataset_id"], r)
        reload_ok = []
        for r in first.values():
            rec = evaluate_saved_state(r, out / "states" / r["state_file"])
            reload_ok.append(rec.get("digest") == r.get("digest"))
        # (2) 4 fits re-run serially in a fresh directory: bitwise identical C_Q and C_Lap
        rr = random.Random(20261202).sample(sorted(done), min(4, len(done)))
        tmp = out / "rerun_check"
        tmp.mkdir(exist_ok=True)
        rerun = []
        for fid in rr:
            j = next(r for r in rows if r["fit_id"] == fid)
            rec = real_job(dict(j, _state_dir=str(tmp)))
            rerun.append({"fit_id": fid, "C_Q_equal": rec.get("C_Q") == done[fid].get("C_Q"),
                          "digest_equal": rec.get("digest") == done[fid].get("digest"),
                          "state_sha_equal": rec.get("state_sha256") == done[fid].get("state_sha256")})
        secs = [float(r.get("job_seconds", 0)) for r in done.values()]
        extra.update(
            n_fit_ok=len(ok), n_fit_failed=len(done) - len(ok),
            n_v2_ok=sum(r.get("v2_status") == "OK" for r in ok),
            n_v2_not_ok=[(r["fit_id"], r.get("v2_status")) for r in ok if r.get("v2_status") != "OK"],
            npz_reload_reproduces_digest=all(reload_ok), n_reload_checked=len(reload_ok),
            serial_rerun=rerun, serial_rerun_ok=all(x["C_Q_equal"] and x["digest_equal"] and x["state_sha_equal"] for x in rerun),
            job_seconds_mean=sum(secs) / len(secs), job_seconds_max=max(secs),
            projected_main_cpu_h=sum(secs) / len(secs) * len(build_manifest(proto, "main")) / 3600)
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
    summ = execute(rows, real_job, out, workers=a.workers, mem_available_mb=_mem)
    s = finish(rows, out, summ, {"protocol_sha256": psha, "git_head": head,
                                 "manifest_sha256": manifest_sha(rows), "environment": environment()})
    print(json.dumps(s, indent=1, default=str))


def cmd_freeze(a):
    """Write a FROZEN copy (new file) of a draft protocol with code hashes and settings."""
    out = Path(a.out)
    if out.exists():
        sys.exit("REFUSED: frozen protocol file exists")
    if git("status", "--porcelain"):
        sys.exit("REFUSED: dirty working tree (commit the code first)")
    if check_laplace_binding():
        sys.exit(f"REFUSED: {check_laplace_binding()}")
    proto = load_json(a.protocol)
    proto["status"] = "FROZEN"
    proto["frozen_from"] = {"draft": str(a.protocol), "draft_sha256": sha256_bytes(Path(a.protocol).read_bytes()),
                            "git_head": git("rev-parse", "HEAD")}
    proto["code_sha256"] = {f_: file_sha(f_) for f_ in FROZEN_CODE_FILES}
    proto["settings"] = json.loads(json.dumps(current_settings()))
    proto["manifest_sha256_main"] = manifest_sha(build_manifest(proto, "main"))
    out.write_text(json.dumps(proto, indent=1), encoding="utf-8")
    print(sha256_bytes(out.read_bytes()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--protocol", required=True)
    m.add_argument("--out", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--protocol", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--run-out", required=True)
    p.add_argument("--seed-roots", nargs="*", default=[])
    p.add_argument("--git-repo")
    for name in ("pilot", "run"):
        s = sub.add_parser(name)
        s.add_argument("--protocol", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--workers", type=int, default=6)
        s.add_argument("--resume", action="store_true")
        if name == "run":
            s.add_argument("--preflight", required=True)
        else:
            s.add_argument("--max-new-jobs", type=int, default=None,
                           help="technical resume check only: stop after this many new fits")
    q = sub.add_parser("seedscan")
    q.add_argument("--protocol", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--seed-roots", nargs="*", default=[])
    q.add_argument("--git-repo")
    f = sub.add_parser("freeze")
    f.add_argument("--protocol", required=True)
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    {"manifest": cmd_manifest, "preflight": cmd_preflight, "pilot": cmd_pilot,
     "run": cmd_run, "freeze": cmd_freeze, "seedscan": cmd_seedscan}[a.cmd](a)


if __name__ == "__main__":
    main()
