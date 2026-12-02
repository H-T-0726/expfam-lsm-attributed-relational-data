"""Laplace v2 MAIN evaluation runner for the 7,800 saved states (K-exp2 main10/conv40,
mixed-X regime b/a). Protocol: reports/laplace_v2_design_20261202/03_preregistration_protocol_DRAFT.md (r3).

Subcommands
  preflight  build and check the target set (counts, keys, full SHA-256 from manifests,
             duplicates, every NPZ hashed read-only, every dataset regenerated and hashed,
             v1 focus sets 56/48 and 35/29, code hashes, git state, resources). No evaluation.
  run        REFUSES unless --protocol has status starting with "FROZEN", --preflight is a
             PASS record made at the same git head, and the working tree is clean.
             Evaluates every unique state once (duplicates mapped), stop gates per result,
             resume supported, G3 re-execution, then assembles per_state.csv.

Nothing is written into existing result directories; NPZ are opened read-only; the official
v1 records are only read.
"""
from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src"):
    sys.path.insert(0, str(ROOT / _p))

import laplace_v2_main_core as core  # noqa: E402

BASE = ROOT / "expfam/results/k_selection/k_exp2_generalization_20261125"
REL = "expfam/results/k_selection/k_exp2_generalization_20261125"
EXPECTED = {"main10": 6000, "conv40": 600, "mixB": 600, "mixA": 600}
EXPECTED_FOCUS = {"incomplete": 56, "incomplete_unique": 48, "negcurv": 35, "negcurv_unique": 29}
N, D = 150, 15
V1_FILES = ("expfam/src/experimental/laplace_k_criterion.py",
            "expfam/src/experimental/eval_utils.py",
            "expfam/src/experimental/model_dual_expfam_consistent.py")
V1_SHA = {"expfam/src/experimental/laplace_k_criterion.py":
          "d96009f97704262dfd390236eb4a026b5546156016a04229471161654d07fcf9",
          "expfam/src/experimental/eval_utils.py":
          "29cf72cbbb4366db6e693b8f340fbb20295b08b75f7e1a3eb3f2f8bb0b209821",
          "expfam/src/experimental/model_dual_expfam_consistent.py":
          "c058bf87bae1f7890b9729e5106ad05df3ce04ef6e2ae3a3992a8106f97ba22c"}
V2_FILES = ("expfam/src/experimental/laplace_k_criterion_v2.py",
            "expfam/src/experimental/trust_region_mode.py",
            "tools/research_audit/laplace_v2_main_core.py",
            "tools/research_audit/run_laplace_v2_main.py")
STATE_DIRS = {"main10": "main/states", "conv40": "convergence_sensitivity/run/states",
              "mixB": "mixedx_highk_20261126/run/states",
              "mixA": "mixedx_regime_a_20261201/run/states"}
G3_N = 20
FROZEN_CODE_FILES = V1_FILES + (
    "expfam/src/experimental/laplace_k_criterion_v2.py",
    "expfam/src/experimental/trust_region_mode.py",
    "tools/research_audit/laplace_v2_main_core.py",
    "tools/research_audit/run_laplace_v2_main.py",
    "tools/research_audit/analyze_laplace_v2_main.py",
    "tools/research_audit/audit_laplace_v2_main_independent.py",
    "tools/research_audit/run_k_exp2_clap_comparison.py",
    "tools/research_audit/run_k_exp2_mixedx_highk.py",
    "tools/research_audit/run_k_exp2_mixedx_regime_a.py",
    "tools/research_audit/diag_k_completion_audit_20261201.py",
)


def current_settings():
    import dataclasses
    import laplace_k_criterion_v2 as v2
    import trust_region_mode as trm
    return {"v2_defaults": dict(v2.DEFAULTS),
            "trust_region_settings": dataclasses.asdict(trm.TRSettings())}


def check_protocol(proto: dict) -> list[str]:
    """Problems that forbid an evaluation under this protocol (empty list = OK)."""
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
    return probs


def read(p):
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fnum(x):
    try:
        x = str(x)
        if x.startswith("np.float64("):
            x = x[11:-1]
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def file_sha(rel):
    return core.sha256_file(ROOT / rel)


# ------------------------------------------------------------------ targets
def build_targets() -> list[dict]:
    rows = []
    man = {(r["source"], r["fit_id"]): r for r in read(BASE / "clap_comparison/protocol/manifest.csv")}
    ev = {(r["source"], r["fit_id"]): r for r in read(BASE / "clap_comparison/run/evaluations.csv")}
    if set(man) != set(ev):
        raise core.PreflightError("clap manifest and evaluations.csv key sets differ")
    full_main = {r["state_file"]: r["sha256"] for r in read(BASE / "main/states_sha256_manifest.csv")}
    full_conv = {r["state_file"]: r["sha256"]
                 for r in read(BASE / "convergence_sensitivity/run/states_sha256_manifest.csv")}
    pf_main = {r["fit_id"]: r for r in read(BASE / "main/per_fit.csv")}
    pf_conv = {r["fit_id"]: r for r in read(BASE / "convergence_sensitivity/run/per_fit.csv")}
    for key, m in sorted(man.items()):
        e = ev[key]
        src = key[0]
        full = (full_main if src == "main10" else full_conv)[m["state_file"]]
        if m["state_sha256"] != full:
            raise core.PreflightError(f"{key}: clap manifest sha != states manifest sha")
        pf = (pf_main if src == "main10" else pf_conv)[m["fit_id"]]
        if not full.startswith(pf["state_sha256"]):
            raise core.PreflightError(f"{key}: per_fit sha prefix mismatch")
        rows.append(dict(source=src, fit_id=m["fit_id"], dataset_id=m["dataset_id"],
                         series=m["series"], regime=m["regime"], k_true=int(m["k_true"]),
                         rep=int(m["rep"]), k=int(m["k"]), t=int(m["t"]),
                         state_rel=f"{STATE_DIRS[src]}/{m['state_file']}", state_sha256=full,
                         x_hash=m["x_hash"], y_hash=m["y_hash"], data_seed=int(m["data_seed"]),
                         C_Q=fnum(e["C_Q"]), v1_status=e["lap_status"],
                         v1_C_Lap=fnum(e["C_Lap"]), v1_min_eig=fnum(e["lap_min_eig_H"]),
                         v1_grad_inf=fnum(e["lap_grad_inf"])))
    for src, sub in (("mixB", "mixedx_highk_20261126"), ("mixA", "mixedx_regime_a_20261201")):
        mf = {r["state_file"]: r["sha256"] for r in read(BASE / sub / "states_sha256_manifest.csv")}
        for r in read(BASE / sub / "run/per_fit.csv"):
            if r.get("phase", "main") != "main":
                continue
            full = mf.get(f"run/states/{r['state_file']}")
            if full is None or full != r["state_sha256"]:
                raise core.PreflightError(f"{src} {r['fit_id']}: sha not in manifest or differs")
            rows.append(dict(source=src, fit_id=r["fit_id"], dataset_id=r["dataset_id"],
                             series="MX", regime="b" if src == "mixB" else "a",
                             k_true=int(r["k_true"]), rep=int(r["rep"]), k=int(r["k"]),
                             t=int(r["t"]), state_rel=f"{STATE_DIRS[src]}/{r['state_file']}",
                             state_sha256=full, x_hash=r["x_hash"], y_hash=r["y_hash"],
                             data_seed=int(r["data_seed"]), C_Q=fnum(r["C_Q"]),
                             v1_status=r["lap_status"], v1_C_Lap=fnum(r["C_Lap"]),
                             v1_min_eig=fnum(r["lap_min_eig_H"]),
                             v1_grad_inf=fnum(r["lap_grad_inf"])))
    return rows


def allowed_duplicate(a, b) -> bool:
    """Only the design-identical K_TRUE = 3 regime a/b states of main10."""
    return (a["source"] == b["source"] == "main10" and a["k_true"] == b["k_true"] == 3
            and {a["regime"], b["regime"]} == {"a", "b"}
            and all(a[f] == b[f] for f in ("series", "rep", "k", "t")))


def focus_sets(rows):
    """v1 focus sets from the official v1 records (pre-specified definitions)."""
    by = defaultdict(list)
    for r in rows:
        by[(r["source"], r["dataset_id"])].append(r)
    inc, neg = set(), set()
    for key, rs in by.items():
        bad = [r for r in rs if r["v1_status"] != "OK"]
        if bad:
            inc.add(key)
            if any(not (r["v1_min_eig"] > 0) for r in bad):
                neg.add(key)
    return by, inc, neg


def dataset_state_key(rs):
    return hashlib.sha256("".join(sorted(r["state_sha256"] for r in rs)).encode()).hexdigest()


# ------------------------------------------------------------------ restore / evaluate
@functools.lru_cache(maxsize=None)
def _bern_table():
    import run_k_exp2_clap_comparison as rc
    return rc.bern_table()


def regenerate(row):
    import run_k_exp2_clap_comparison as rc
    if row["source"] in ("main10", "conv40"):
        ds = rc.regenerate(row["series"], row["regime"], row["k_true"], row["rep"],
                           row["data_seed"], _bern_table())
    elif row["source"] == "mixB":
        import run_k_exp2_mixedx_highk as mx
        ds = mx.generate(row["k_true"], row["data_seed"])
    else:
        import run_k_exp2_mixedx_regime_a as ma
        ds = ma.generate_a(row["k_true"], row["data_seed"])
    return np.asarray(ds.X, float), np.asarray(ds.Y, float)


def restore(row, Z0, npz):
    import run_k_exp2_clap_comparison as rc
    if row["source"] in ("main10", "conv40"):
        st = {k: np.array(npz[k], float) for k in rc.STATE_KEYS}
        return rc.restore_model(row["series"], row["k"], st, Z0)
    import run_k_exp2_mixedx_highk as mx
    st = {k: np.array(npz[k], float) for k in ("F", "sigma", "w0", "w", "var_z")}
    return mx.restore(row["k"], st, Z0)


def evaluate_state(model, X, Y, Zl, Zm, k, official_status, official_C):
    """v1 recomputation (+certificate) and v2 with starts {Z_last, Z_mean}; protocol r3."""
    import tracemalloc
    import laplace_k_criterion as lk
    import laplace_k_criterion_v2 as v2
    n = Zl.shape[0]
    d_K = lk.loading_parameter_count(k, X.shape[1])
    t0 = time.perf_counter()
    r1 = lk.laplace_log_observed(model, X, Y, Zl)
    t1 = time.perf_counter() - t0
    c1 = lk.calc_C_Lap(r1, d_K=d_K, N=n)["C_Lap"] if r1.ok else float("nan")
    cert1 = float("nan")
    if r1.ok:
        phi, H, _, ld = v2._parts(model, X, Y, r1.Z_hat)
        _, c0 = v2._c_lap(phi, ld, n, k, d_K, n)
        Zp = r1.Z_hat + np.linalg.solve(H, lk.gradient(model, X, Y, r1.Z_hat).ravel()).reshape(n, k)
        php, _, _, ldp = v2._parts(model, X, Y, Zp)
        cert1 = abs(v2._c_lap(php, ldp, n, k, d_K, n)[1] - c0)
    tracemalloc.start()
    t0 = time.perf_counter()
    out = v2.evaluate(model, X, Y, {"Z_last": Zl, "Z_mean": Zm}, d_K=d_K, N=n)
    t2 = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    ps = out["per_start"]
    zl, zm = ps["Z_last"], ps["Z_mean"]
    both = zl["status"] == v2.OK and zm["status"] == v2.OK
    relation = ("SAME" if both and out.get("n_modes") == 1 else
                "DIFFERENT" if both else
                "ONE_OK" if out["status"] == v2.OK else "NONE_OK")
    same_v1 = bool(r1.ok and zl.get("Z_hat") is not None
                   and float(np.sqrt(np.mean((zl["Z_hat"] - r1.Z_hat) ** 2))) <= 1e-6)
    prim = ps.get(out.get("primary_start") or "", {})
    rec = dict(n=n, d_K=d_K,
               v1_status_repro=r1.status, v1_C_Lap_repro=c1,
               v1_repro_bitwise=bool(r1.status == official_status
                                     and (not r1.ok or c1 == official_C)),
               v1_phi_repro=r1.phi_at_mode, v1_certificate=cert1, v1_seconds=t1,
               v2_status=out["status"], v2_primary=out.get("primary_start"),
               v2_C_Lap=out["C_Lap"], v2_phi=out.get("phi"),
               v2_logdet=prim.get("logdet_H"), v2_ell_Lap=out.get("ell_Lap"),
               v2_convergence_type=prim.get("convergence_type"),
               mode_relation=relation, n_modes=out.get("n_modes"),
               modes_rms_dZ=(float(np.sqrt(np.mean((zl["Z_hat"] - zm["Z_hat"]) ** 2)))
                             if both else float("nan")),
               modes_abs_dphi=(abs(zl["phi"] - zm["phi"]) if both else float("nan")),
               rank_disagree=out.get("flag_rank_disagree"),
               ell_Lap_max_over_modes=out.get("ell_Lap_max_over_modes"),
               C_Lap_logsumexp_diag=out.get("C_Lap_logsumexp_diag"),
               flag_multimodal=out.get("flag_multimodal"),
               flag_weak_curvature=out.get("flag_weak_curvature"),
               flag_nonquadratic=out.get("flag_nonquadratic"),
               flag_saddle_encountered=out.get("flag_saddle_encountered"),
               same_mode_as_v1=same_v1,
               dC_Zlast_minus_v1=(zl.get("C_Lap", float("nan")) - c1),
               G1_tol=(max(1e-6, 2 * cert1) if r1.ok else float("nan")),
               v2_seconds=t2, v2_peak_traced_MB=peak)
    rec["G1_pass"] = (not same_v1) or abs(rec["dC_Zlast_minus_v1"]) <= rec["G1_tol"]
    for s in ("Z_last", "Z_mean"):
        p = ps[s]
        for key in ("status", "convergence_type", "iterations", "decrement_sq", "grad_inf",
                    "lambda_min", "lambda_max", "cond", "certificate_abs_dC", "cert_dphi",
                    "cert_dlogdet", "n_indefinite_iterates", "precision_limited", "phi",
                    "logdet_H", "ell_Lap", "C_Lap", "seconds", "error"):
            rec[f"{s}_{key}"] = p.get(key)
    rec["digest"] = hashlib.sha256(repr((out["C_Lap"], zl.get("C_Lap"), zm.get("C_Lap"),
                                         zl.get("phi"), zm.get("phi"))).encode()).hexdigest()
    return rec


def evaluate_job(job):
    """Top-level (picklable) evaluate function for the real data."""
    root = Path(job["_states_root"])
    p = root / job["state_rel"]
    sha_ok = core.sha256_file(p) == job["state_sha256"]
    base = dict(source=job["source"], fit_id=job["fit_id"], state_sha256=job["state_sha256"],
                npz_sha256_ok=sha_ok)
    if not sha_ok:
        return dict(base, data_equal=False, v2_status="NOT_RUN", v1_repro_bitwise=False,
                    G1_pass=False)
    import run_k_exp2_clap_comparison as rc
    X, Y = regenerate(job)
    data_ok = (rc.kd.array_hash(X) == job["x_hash"] and rc.kd.array_hash(Y) == job["y_hash"])
    with np.load(p, allow_pickle=False) as z:
        npz = {k: np.array(z[k]) for k in z.files}
    Zl, Zm = np.array(npz["Z_last"], float), np.array(npz["Z_mean"], float)
    model = restore(job, Zl, npz)
    try:
        rec = evaluate_state(model, X, Y, Zl, Zm, job["k"], job["v1_status"], job["v1_C_Lap"])
    except Exception as exc:                          # recorded once, never retried
        rec = dict(v2_status="ERROR", error=f"{type(exc).__name__}: {exc}",
                   v1_repro_bitwise=None, G1_pass=None)       # not checked; counted by gate T
    return dict(base, data_equal=data_ok, **rec)


def gate(rec):
    if not rec.get("npz_sha256_ok"):
        return "NPZ sha256"
    if not rec.get("data_equal"):
        return "data hash"
    if rec.get("v1_repro_bitwise") is False:
        return "R (v1 recomputation differs from the official record)"
    if rec.get("G1_pass") is False:
        return "G1"
    return None


# ------------------------------------------------------------------ commands
def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def states_roots(a):
    r = {s: Path(a.states_root) / REL for s in ("main10", "conv40", "mixB")}
    r["mixA"] = Path(a.states_root_mixA) / REL
    return r


def cmd_preflight(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": git("rev-parse", "HEAD"),
           "git_clean": git("status", "--porcelain") == "", "checks": {}}
    proto_ok = True
    if getattr(a, "protocol", None):
        proto = json.loads(Path(a.protocol).read_text(encoding="utf-8"))
        probs = check_protocol(proto)
        rep["protocol"] = {"path": str(a.protocol), "sha256": core.sha256_file(Path(a.protocol)),
                           "status": proto.get("status"), "problems": probs}
        proto_ok = not probs
    if getattr(a, "run_out", None):
        ro = Path(a.run_out).resolve()
        sep = {"exists": ro.exists(), "inside_k_exp2_results": str(BASE.resolve()) in str(ro),
               "inside_repo": str(ROOT.resolve()) in str(ro)}
        rep["checks"]["run_output_separation"] = sep
        proto_ok &= not any(sep.values())
    rows = build_targets()
    rep["checks"]["targets"] = core.check_targets(rows, EXPECTED,
                                                  allowed_duplicate=allowed_duplicate)
    dmap = core.duplicate_map(rows)
    by, inc, neg = focus_sets(rows)
    key_of = {k: dataset_state_key(rs) for k, rs in by.items()}
    focus = {"incomplete": len(inc), "incomplete_unique": len({key_of[k] for k in inc}),
             "negcurv": len(neg), "negcurv_unique": len({key_of[k] for k in neg})}
    rep["checks"]["focus_sets"] = dict(focus, expected=EXPECTED_FOCUS,
                                       ok=focus == EXPECTED_FOCUS)
    roots = states_roots(a)
    t0 = time.time()
    npz_problems = core.verify_npz(rows, lambda r: roots[r["source"]] / r["state_rel"])
    rep["checks"]["npz"] = {"problems": npz_problems[:20], "n_problems": len(npz_problems),
                            "seconds": round(time.time() - t0, 1)}
    import run_k_exp2_clap_comparison as rc
    bad_data = []
    for key, rs in sorted(by.items()):
        X, Y = regenerate(rs[0])
        if rc.kd.array_hash(X) != rs[0]["x_hash"] or rc.kd.array_hash(Y) != rs[0]["y_hash"]:
            bad_data.append(key)
    rep["checks"]["data_regeneration"] = {"datasets": len(by), "mismatch": bad_data}
    rep["checks"]["v1_code"] = {p: file_sha(p) == V1_SHA[p] for p in V1_FILES}
    rep["v2_code_sha256"] = {p: file_sha(p) for p in V2_FILES}
    try:
        import psutil
        rep["resources"] = {"cpu_count": os.cpu_count(),
                            "available_mb": psutil.virtual_memory().available / 2 ** 20}
    except ImportError:
        rep["resources"] = {"cpu_count": os.cpu_count()}
    rep["environment"] = {"python": platform.python_version(), "numpy": np.__version__,
                          "platform": platform.platform(),
                          "threads": {k: os.environ.get(k) for k in
                                      ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                       "MKL_NUM_THREADS")}}
    passed = (not npz_problems and not bad_data and focus == EXPECTED_FOCUS
              and all(rep["checks"]["v1_code"].values()) and proto_ok
              and (rep["git_clean"] or not getattr(a, "protocol", None)))
    rep["status"] = "PASS" if passed else "FAIL"
    core.write_csv(out / "targets.csv", rows)
    core.write_csv(out / "duplicates.csv", dmap)
    rep["targets_sha256"] = core.sha256_file(out / "targets.csv")
    (out / "preflight.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"status": rep["status"], "targets": rep["checks"]["targets"],
                      "focus": rep["checks"]["focus_sets"], "npz_problems": len(npz_problems),
                      "data_mismatch": len(bad_data)}, indent=1, default=str))
    return 0 if passed else 1


def cmd_run(a):
    proto = json.loads(Path(a.protocol).read_text(encoding="utf-8"))
    if not str(proto.get("status", "")).startswith("FROZEN"):
        sys.exit("REFUSED: protocol is not FROZEN (main evaluation needs a frozen protocol)")
    probs = check_protocol(proto)
    if probs:
        sys.exit(f"REFUSED: {probs}")
    pre = json.loads(Path(a.preflight).read_text(encoding="utf-8"))
    if pre.get("status") != "PASS":
        sys.exit("REFUSED: preflight did not PASS")
    if (pre.get("protocol") or {}).get("sha256") != core.sha256_file(Path(a.protocol)):
        sys.exit("REFUSED: preflight was not made with this frozen protocol")
    if pre["git_head"] != git("rev-parse", "HEAD") or git("status", "--porcelain"):
        sys.exit("REFUSED: git head differs from preflight or working tree not clean")
    if any(file_sha(p) != V1_SHA[p] for p in V1_FILES):
        sys.exit("REFUSED: v1 code changed")
    rows = build_targets()
    roots = states_roots(a)
    for r in rows:
        r["_states_root"] = str(roots[r["source"]])
    out = Path(a.out)
    if out.exists() and not a.resume:
        sys.exit("REFUSED: output directory exists (use --resume to continue the same run)")
    try:
        import psutil
        mem = lambda: psutil.virtual_memory().available / 2 ** 20  # noqa: E731
    except ImportError:
        mem = None
    summ = core.run(rows, evaluate_job, out, workers=a.workers, gate_fn=gate,
                    mem_available_mb=mem, mem_stop_mb=a.mem_stop_mb)
    summ["protocol_sha256"] = core.sha256_file(Path(a.protocol))
    summ["git_head"] = git("rev-parse", "HEAD")
    if summ["status"] == "COMPLETE":
        table = core.assemble(rows, out)
        core.write_csv(out / "per_state.csv", table)
        jobs = core.unique_jobs(rows)[:G3_N]
        done = {json.loads(x)["state_sha256"]: json.loads(x)
                for x in (out / "state_results.jsonl").read_text(encoding="utf-8").splitlines()}
        summ["G3_bitwise"] = all(evaluate_job(j)["digest"] == done[j["state_sha256"]]["digest"]
                                 for j in jobs)
        errs = sum(1 for v in done.values() if v.get("v2_status") == "ERROR")
        summ["T_error_rate_ok"] = errs <= 0.01 * len(done)
        summ["n_error"] = errs
    (out / "run_summary.json").write_text(json.dumps(summ, indent=1, default=str),
                                          encoding="utf-8")
    print(json.dumps(summ, indent=1, default=str))
    return 0 if summ["status"] == "COMPLETE" else 2


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "run"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--states-root", required=True)
        s.add_argument("--states-root-mixA", required=True)
        s.add_argument("--protocol", required=(name == "run"))
        if name == "preflight":
            s.add_argument("--run-out")
        if name == "run":
            s.add_argument("--preflight", required=True)
            s.add_argument("--workers", type=int, default=6)
            s.add_argument("--mem-stop-mb", type=float, default=1500.0)
            s.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    sys.exit(cmd_preflight(a) if a.cmd == "preflight" else cmd_run(a))


if __name__ == "__main__":
    main()
