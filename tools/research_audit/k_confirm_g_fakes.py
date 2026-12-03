"""FAKE job records for testing the experiment-G runner, analysis and audit (no fit, no data).

The scenario file <out>/scenario.json maps dataset_id -> spec:
  {"q": K*, "v2": K*, "v1": K*,             argmin of each criterion curve
   "fail_fit": [[k, t], ...],               MCEM FAILED fits
   "v2_not_ok": [[k, t], ...],              v2 status NOT_CONVERGED
   "tie_v2": true,                          v2 curve tied between K* and K*+1
   "init_split_q": true,                    C_Q argmin differs between inits, mean picks K*
   "data_equal_false": [[k, t]], "g1_false": [[k, t]], "prog_error": [[k, t]]}
Values are deterministic functions of the record, so reruns are bitwise identical.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

LN2PI = math.log(2 * math.pi)
N, D = 150, 15


def curve(k: int, kstar: int, t: int, base: float) -> float:
    return base + 50.0 * (k - kstar) ** 2 + 0.01 * t


def d_k(k):
    return k * D - k * (k - 1) // 2


def fake_job(job: dict) -> dict:
    out = Path(job["_state_dir"]).parent
    scen = json.loads((out / "scenario.json").read_text(encoding="utf-8"))
    sp = scen.get(job["dataset_id"], {})
    k, t, kt = int(job["k"]), int(job["t"]), int(job["k_true"])
    kt_q, kt_v2, kt_v1 = sp.get("q", kt), sp.get("v2", kt), sp.get("v1", kt)
    rec = {key: job[key] for key in ("phase", "cell", "role", "fit_id", "dataset_id", "series",
                                     "regime", "k_true", "rep", "k", "t", "family_x", "family_y",
                                     "data_seed", "init_seed", "mc_seed")}
    if [k, t] in sp.get("prog_error", []):
        rec.update(status="FAILED", failure_reason="TypeError: fake programming error",
                   v2_status="NOT_RUN_FIT_FAILED", v1_status="NOT_RUN_FIT_FAILED")
        return rec
    if [k, t] in sp.get("fail_fit", []):
        rec.update(status="FAILED", failure_reason="FloatingPointError: fake model failure",
                   v2_status="NOT_RUN_FIT_FAILED", v1_status="NOT_RUN_FIT_FAILED",
                   runtime_s=1.0, job_seconds=1.0, mstep_q_history=[])
        return rec
    cq = curve(k, kt_q, t, 1000.0)
    if sp.get("init_split_q") and k == kt_q + 1:
        cq = curve(k, kt_q, t, 1000.0) - (60.0 if t == 1 else -60.0)   # t=1 prefers K*+1
    npar = k * D + 3
    q = -(cq - npar * math.log(N)) / 2
    cq = -2 * q + npar * math.log(N)
    cl = curve(k, kt_v2, 0, 2000.0)
    if sp.get("tie_v2") and k == kt_v2 + 1:
        cl = curve(kt_v2, kt_v2, 0, 2000.0)
    logdet = 10.0 + k
    phi = -(cl - d_k(k) * math.log(N)) / 2 - N * k / 2 * LN2PI + 0.5 * logdet
    cl = -2 * (phi + N * k / 2 * LN2PI - 0.5 * logdet) + d_k(k) * math.log(N)
    st = Path(job["_state_dir"]) / f"{job['fit_id']}.npz"
    st.write_bytes(f"fake-state {job['fit_id']}".encode())
    v2s = "NOT_CONVERGED" if [k, t] in sp.get("v2_not_ok", []) else "OK"
    rec.update(
        status="OK", failure_reason="", Q_strict=repr(q), C_Q=repr(cq), num_params=npar,
        x_hash="x" + str(job["data_seed"]), y_hash="y" + str(job["data_seed"]),
        state_file=st.name, state_sha256=hashlib.sha256(st.read_bytes()).hexdigest(),
        runtime_s=1.0, job_seconds=1.0, mstep_q_decreases=0, mstep_q_history=[],
        v2_status=v2s, v2_C_Lap=cl if v2s == "OK" else float("nan"),
        v2_phi=phi, v2_logdet=logdet, v2_primary="Z_last", v2_convergence_type="decrement",
        v1_status="OK", v1_C_Lap=curve(k, kt_v1, 0, 2000.0),
        mode_relation="SAME", rank_disagree=False, flag_multimodal=False,
        flag_weak_curvature=k > kt, flag_nonquadratic=False, flag_saddle_encountered=False,
        Z_last_status=v2s, Z_mean_status="OK", Z_last_certificate_abs_dC=1e-9,
        Z_mean_certificate_abs_dC=1e-9, v2_seconds=0.5,
        data_equal=[k, t] not in sp.get("data_equal_false", []),
        G1_pass=[k, t] not in sp.get("g1_false", []),
        digest=hashlib.sha256(repr((cl, cq)).encode()).hexdigest())
    return rec
