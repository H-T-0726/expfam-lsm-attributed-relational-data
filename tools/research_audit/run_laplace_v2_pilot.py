"""Technical pilot of Laplace evaluator v2 on 100 saved states (NOT the main evaluation).

Protocol: reports/laplace_v2_design_20261202/06_pilot_protocol.md (+ pilot_protocol.json).
- Sampling (fixed, independent of v1 status): seed 20261202; per source a number of states
  proportional to its size (main10 76, conv40 8, mixB 8, mixA 8); within a source, states
  are shuffled and taken round-robin over K in a per-source random order. v1 failures are
  not targeted.
- Per state: v1 recomputed from Z_last (must equal the official record: status and C_Lap
  bitwise when OK), v2 with starts {Z_last, Z_mean} (primary = largest Phi), the v1 one-step
  certificate, wall time, peak traced memory.
- Gates: G1 same mode (rms dZ <= 1e-6, Z_last start) => |dC| <= max(1e-6, 2 * v1 certificate);
  G2 different modes recorded; G3 10 states re-run in a single process, bitwise equal.
- NO selection, NO dataset-level summary is computed (states are not complete datasets).

Usage:
  python tools/research_audit/run_laplace_v2_pilot.py --dry-run --out <dir>     # list only
  python tools/research_audit/run_laplace_v2_pilot.py --out <dir> --states-root <kexp2>
         --states-root-mixA <mixedx-a> --workers 6                             # Human Gate
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
import tracemalloc
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_k_completion_audit_20261201 as dg  # noqa: E402

SEED = 20261202
QUOTA = {"main10": 76, "conv40": 8, "mixB": 8, "mixA": 8}
V1_FILES = ("expfam/src/experimental/laplace_k_criterion.py",
            "expfam/src/experimental/eval_utils.py",
            "expfam/src/experimental/model_dual_expfam_consistent.py")
V2_FILES = ("expfam/src/experimental/laplace_k_criterion_v2.py",
            "expfam/src/experimental/trust_region_mode.py",
            "tools/research_audit/run_laplace_v2_pilot.py")
REL = "expfam/results/k_selection/k_exp2_generalization_20261125"


def sha(p):
    return hashlib.sha256((dg.ROOT / p).read_bytes()).hexdigest()


def sample():
    rows = dg.load_rows()
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["source"]][r["k"]].append(r)
    rng = random.Random(SEED)
    out = []
    for src in ("main10", "conv40", "mixB", "mixA"):
        pools = {k: sorted(v, key=lambda r: r["fit_id"]) for k, v in by[src].items()}
        for k in pools:
            rng.shuffle(pools[k])
        ks = sorted(pools)
        rng.shuffle(ks)          # random K order, so small quotas do not always miss K = 9, 10
        i = 0
        while len([o for o in out if o["source"] == src]) < QUOTA[src]:
            k = ks[i % len(ks)]
            if pools[k]:
                out.append(pools[k].pop())
            i += 1
    return out


def evaluate_pair(model, X, Y, Zl, Zm, k, official_status, official_C):
    """v1 recomputation + v1 certificate + v2 (two starts) + gate G1 for one state."""
    for p in ("expfam/src", "expfam/src/experimental", "reproduction/src"):
        if str(dg.ROOT / p) not in sys.path:
            sys.path.insert(0, str(dg.ROOT / p))
    import laplace_k_criterion as lk
    import laplace_k_criterion_v2 as v2
    n = Zl.shape[0]
    d = X.shape[1]
    d_K = lk.loading_parameter_count(k, d)
    t0 = time.perf_counter()
    r1 = lk.laplace_log_observed(model, X, Y, Zl)
    t1 = time.perf_counter() - t0
    c1 = lk.calc_C_Lap(r1, d_K=d_K, N=n)["C_Lap"] if r1.ok else float("nan")
    cert1 = float("nan")
    if r1.ok:
        phi, H, _, ld = v2._parts(model, X, Y, r1.Z_hat)
        _, c0 = v2._c_lap(phi, ld, n, k, d_K, n)
        Zp = r1.Z_hat + np.linalg.solve(H, lk.gradient(model, X, Y, r1.Z_hat).ravel()).reshape(n, k)
        phip, _, _, ldp = v2._parts(model, X, Y, Zp)
        cert1 = abs(v2._c_lap(phip, ldp, n, k, d_K, n)[1] - c0)
    tracemalloc.start()
    t0 = time.perf_counter()
    out = v2.evaluate(model, X, Y, {"Z_last": Zl, "Z_mean": Zm}, d_K=d_K, N=n)
    t2 = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    zl = out["per_start"]["Z_last"]
    same = bool(r1.ok and zl.get("Z_hat") is not None
                and float(np.sqrt(np.mean((zl["Z_hat"] - r1.Z_hat) ** 2))) <= 1e-6)
    rec = dict(k=k, v1_status_official=official_status, v1_status_repro=r1.status,
               v1_C_Lap_official=official_C, v1_C_Lap_repro=c1,
               v1_repro_bitwise=(r1.status == official_status
                                 and (not r1.ok or c1 == official_C)),
               v1_phi=r1.phi_at_mode, v1_certificate=cert1, v1_seconds=t1,
               v2_status=out["status"], v2_primary=out.get("primary_start"),
               v2_C_Lap_primary=out["C_Lap"], v2_phi_primary=out.get("phi"),
               v2_C_Lap_Z_last=zl.get("C_Lap"), v2_Z_last_status=zl["status"],
               same_mode_as_v1=same,
               dC_Z_last_minus_v1=(zl.get("C_Lap", float("nan")) - c1),
               G1_tol=max(1e-6, 2 * cert1) if r1.ok else float("nan"),
               n_modes=out.get("n_modes"), multimodal=out.get("flag_multimodal"),
               rank_disagree=out.get("flag_rank_disagree"),
               weak_curvature=out.get("flag_weak_curvature"),
               nonquadratic=out.get("flag_nonquadratic"),
               saddle_encountered=out.get("flag_saddle_encountered"),
               v2_seconds=t2, v2_peak_traced_MB=peak)
    for s_ in ("Z_last", "Z_mean"):
        p_ = out["per_start"][s_]
        for key in ("status", "convergence_type", "iterations", "decrement_sq", "grad_inf",
                    "lambda_min", "certificate_abs_dC", "n_indefinite_iterates", "phi"):
            rec[f"{s_}_{key}"] = p_.get(key)
    rec["G1_pass"] = (not same) or abs(rec["dC_Z_last_minus_v1"]) <= rec["G1_tol"]
    rec["_digest"] = hashlib.sha256(repr((out["C_Lap"], zl.get("C_Lap"),
                                          out["per_start"]["Z_mean"].get("C_Lap"))).encode()
                                    ).hexdigest()
    return rec


def one(job):
    model, X, Y, stt, data_ok = dg._restore_and_data(job, Path(job["states_root"]))
    with np.load(Path(job["states_root"]) / dg.STATE_SUB[job["source"]] / job["state_file"]) as z:
        Zl, Zm = np.array(z["Z_last"], float), np.array(z["Z_mean"], float)
    rec = evaluate_pair(model, np.asarray(X, float), np.asarray(Y, float), Zl, Zm, job["k"],
                        job["lap_status"], job["C_Lap"])
    return dict(source=job["source"], fit_id=job["fit_id"], k_true=job["k_true"],
                data_equal=data_ok, **rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--states-root")
    ap.add_argument("--states-root-mixA")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if not a.dry_run:
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=dg.ROOT,
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            sys.exit("STOP: working tree not clean (checked before writing any output)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = sample()
    dg.write(out / "pilot_manifest.csv",
             [{k: j[k] for k in ("source", "fit_id", "k", "k_true", "t", "state_file")}
              for j in jobs])
    info = {"n": len(jobs), "seed": SEED, "quota": QUOTA,
            "by_source_k": {f"{s}|{k}": sum(1 for j in jobs if j["source"] == s and j["k"] == k)
                            for s in QUOTA for k in range(1, 11)},
            "v1_file_sha256": {p: sha(p) for p in V1_FILES},
            "v2_file_sha256": {p: sha(p) for p in V2_FILES}}
    if a.dry_run:
        (out / "dry_run.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(json.dumps({"n": len(jobs), "sources": QUOTA}, indent=1))
        return
    roots = {s: str(Path(a.states_root) / REL) for s in ("main10", "conv40", "mixB")}
    roots["mixA"] = str(Path(a.states_root_mixA) / REL)
    for j in jobs:
        j["states_root"] = roots[j["source"]]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(one, jobs))
    rerun = [one(j) for j in jobs[:10]]                          # G3 single process
    g3 = all(x["_digest"] == y["_digest"] for x, y in zip(res[:10], rerun))
    dg.write(out / "pilot_results.csv", res)
    summ = dict(info, wall_s=round(time.time() - t0, 1),
                v1_repro_bitwise=sum(bool(r["v1_repro_bitwise"]) for r in res),
                G1_fail=[r["fit_id"] for r in res if not r["G1_pass"]],
                G2_different_mode=sum(r["v1_status_repro"] == "OK" and not r["same_mode_as_v1"]
                                      for r in res),
                G3_bitwise=g3,
                v2_status={s: sum(r["v2_status"] == s for r in res)
                           for s in {r["v2_status"] for r in res}},
                max_v2_seconds=max(r["v2_seconds"] for r in res),
                total_v2_cpu_s=sum(r["v2_seconds"] for r in res),
                max_peak_MB=max(r["v2_peak_traced_MB"] for r in res),
                v1_files_unchanged={p: sha(p) == info["v1_file_sha256"][p] for p in V1_FILES})
    (out / "pilot_summary.json").write_text(json.dumps(summ, indent=1, default=str),
                                            encoding="utf-8")
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
