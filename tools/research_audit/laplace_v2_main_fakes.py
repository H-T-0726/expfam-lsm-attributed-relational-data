"""FAKE data for testing the Laplace v2 main runner / analysis / audit (no research data).

A fake world = target rows + tiny NPZ files + a scenario JSON that fixes, per fit_id, the v2
outcome. `fake_evaluate` is top-level so that it can run in worker processes.
Score values satisfy the v2 formula with n = 10, d = 4 so the audit's A4 check is exercised.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

N_FAKE, D_FAKE = 10, 4


def dK(k):
    return k * D_FAKE - k * (k - 1) // 2


def score(phi, logdet, k):
    return -2.0 * (phi + 0.5 * N_FAKE * k * math.log(2 * math.pi) - 0.5 * logdet) + dK(k) * math.log(N_FAKE)


def curve(k_best, k, base=100.0):
    """Convex criterion curve with minimum at k_best (values in C units)."""
    return base + 7.0 * (k - k_best) ** 2


# dataset designs: name -> dict(k_true, regime, v2_best, v1_best, v1_fail, v2_fail, tie, ...)
DESIGNS = {
    "D1": dict(k_true=3, v1_best=3, v2_best=3),                       # normal, exact
    "D2": dict(k_true=3, v1_best=3, v2_best=3, tie_v2=(3, 4)),        # tie -> smaller K
    "D3": dict(k_true=4, v1_best=4, v2_best=4, v1_fail={(8, 0): ("NOT_STATIONARY", 0.5)}),
    "D4": dict(k_true=4, v1_best=4, v2_best=9,                        # new over-selection
               v1_fail={(9, 1): ("HESSIAN_NOT_PD", -0.03)}),
    "D5": dict(k_true=6, v1_best=5, v2_best=5),                       # under remains
    "D6": dict(k_true=2, v1_best=2, v2_best=2, v2_fail={(5, 1): "ERROR"}),
    "D7": dict(k_true=3, v1_best=3, v2_best=3, different_mode={(10, 0)}),
}


def make_world(tmp: Path):
    """Create NPZ + rows + scenario; D7 has a regime-b twin sharing every state (duplicate)."""
    states = tmp / "states"
    states.mkdir(parents=True, exist_ok=True)
    rows, scen = [], {}
    for name, des in DESIGNS.items():
        for regime in (("a", "b") if name == "D7" else ("a",)):
            ds = f"{name}-{regime}"
            for k in range(1, 11):
                for t in (0, 1):
                    fit = f"{ds}-k{k:02d}-t{t}"
                    shared = f"{name}-a-k{k:02d}-t{t}"           # twin uses regime-a file
                    p = states / f"{shared}.npz"
                    if not p.exists():
                        # tag = the state name itself: unique per file by construction and independent of
                        # PYTHONHASHSEED (hash(str) % 997 collided across datasets in some processes)
                        np.savez(p, Z_last=np.full((2, 2), k + 0.1 * t), tag=np.array([shared]))
                    sha = hashlib.sha256(p.read_bytes()).hexdigest()
                    v1s, v1me = des.get("v1_fail", {}).get((k, t), ("OK", 1.0))
                    v1c = curve(des["v1_best"], k) if v1s == "OK" else float("nan")
                    rows.append(dict(source="S", fit_id=fit, dataset_id=ds, series="O",
                                     regime=regime, k_true=des["k_true"], rep=0, k=k, t=t,
                                     state_rel=f"states/{shared}.npz", state_sha256=sha,
                                     x_hash="xh", y_hash="yh", data_seed=1, C_Q=curve(des["k_true"], k),
                                     v1_status=v1s, v1_C_Lap=v1c, v1_min_eig=v1me, v1_grad_inf=1e-9))
                    c2 = curve(des["v2_best"], k)
                    if "tie_v2" in des and k in des["tie_v2"]:
                        c2 = 100.0
                    logdet = 10.0 + k
                    phi = -(c2 - dK(k) * math.log(N_FAKE)) / 2.0 \
                        - 0.5 * N_FAKE * k * math.log(2 * math.pi) + 0.5 * logdet
                    scen[shared] = dict(
                        v2_status=des.get("v2_fail", {}).get((k, t), "OK"), phi=phi,
                        logdet=logdet, relation=("DIFFERENT" if (k, t) in des.get("different_mode", ())
                                                 else "SAME"))
    (tmp / "scenario.json").write_text(json.dumps(scen), encoding="utf-8")
    return rows


def fake_evaluate(job):
    root = Path(job["_root"])
    scen = json.loads((root / "scenario.json").read_text(encoding="utf-8"))
    p = root / job["state_rel"]
    ok = hashlib.sha256(p.read_bytes()).hexdigest() == job["state_sha256"]
    s = scen[Path(job["state_rel"]).stem]
    k = int(job["k"])
    status = s["v2_status"] if ok else "NOT_RUN"
    c = score(s["phi"], s["logdet"], k) if status == "OK" else float("nan")
    rec = dict(source=job["source"], fit_id=job["fit_id"], state_sha256=job["state_sha256"],
               npz_sha256_ok=ok, data_equal=True, n=N_FAKE, d_K=dK(k),
               v1_repro_bitwise=job.get("_force_R", True), G1_pass=True,
               v2_status=status, v2_C_Lap=c, v2_phi=s["phi"] if status == "OK" else float("nan"),
               v2_logdet=s["logdet"] if status == "OK" else float("nan"),
               v2_convergence_type="decrement" if status == "OK" else "",
               mode_relation=s["relation"] if status == "OK" else "NONE_OK",
               rank_disagree=False, same_mode_as_v1=True, v2_seconds=0.01,
               v2_peak_traced_MB=1.0, Z_last_status=status, Z_mean_status=status)
    rec["digest"] = hashlib.sha256(repr((c, status)).encode()).hexdigest()
    return rec
