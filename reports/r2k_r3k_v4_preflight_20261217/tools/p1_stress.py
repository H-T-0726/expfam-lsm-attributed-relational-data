"""P1 technical stress pilot for FORMAL R2-K / R3-K v4 (NOT a research result; never mixed with research data).

Runs 8 fits of the heaviest manifest condition (R2K, n 300, d 15, K_TRUE 9, K_fit 12, 40 iterations, C_Lap v2 at
states 10 / 20 / 40) on PILOT-ONLY datasets (rep 200..207; research reps are 0..9, earlier pilots used rep 100),
through EXACTLY the production path: run_formal_r2k_r3k_v4.fit_job -> run_formal_r2k_r3k.fit_job ->
run_formal_r1r3.fit_one -> formal_model.fit_formal, launched by formal_run_session_v3.run_session (the same
ProcessPoolExecutor, bounded submission, 8 workers, NPZ -> CSV commit order, BLAS threads = 1 set at import of
run_formal_r2k_r3k).  No frozen file is modified; output goes ONLY to this report directory (p1_results/run_p1/).

usage (repository root):  python reports/r2k_r3k_v4_preflight_20261217/tools/p1_stress.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/research_audit"))
import run_formal_r2k_r3k_v4 as v4  # noqa: E402  (also sets OMP/OPENBLAS/MKL/NUMEXPR threads = 1)
import run_formal_r2k_r3k as rk  # noqa: E402
import formal_run_session_v3 as sv3  # noqa: E402

D = v4.D
OUT = ROOT / "reports/r2k_r3k_v4_preflight_20261217/p1_results/run_p1"
P1_REPS = tuple(range(200, 208))
COND = ("R2K", "", 300, 15, 9, 12)   # exp, mode, n, d, K_TRUE, K_fit


def heaviest_manifest_condition() -> tuple:
    js = v4.jobs()
    top = max(js, key=lambda j: (int(j["n"]) * int(j["k"]), int(j["d"])))
    return top["exp"], top["mode"], int(top["n"]), int(top["d"]), int(top["k_true"]), int(top["k"])


def p1_jobs() -> list[dict]:
    exp, mode, n, d, kt, k = COND
    out = []
    for rep in P1_REPS:
        j = D._job(exp, mode, n, d, kt, rep, k, 0)
        j["fit_id"] = "P1STRESS-" + j["fit_id"]
        out.append(j)
    return out


def main() -> None:
    hv = heaviest_manifest_condition()
    if hv[2:] != COND[2:] or hv[0] != COND[0]:
        raise SystemExit(f"heaviest manifest condition {hv} differs from the planned P1 condition {COND}")
    js = p1_jobs()
    research = {int(j["data_seed"]) for j in v4.jobs()} | D.new_data_seeds()
    if any(int(j["data_seed"]) in research or int(j["rep"]) in D.REPS for j in js):
        raise SystemExit("P1 would use research data seeds")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists (write-once)")
    info = {"purpose": "P1 technical stress pilot (not a result)", "condition": COND, "reps": P1_REPS,
            "data_seeds": [int(j["data_seed"]) for j in js], "heaviest_manifest_condition": hv,
            "git_head": rk.rm._git("rev-parse", "HEAD"), "workers": rk.N_WORKERS,
            "start": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    print(json.dumps(info), flush=True)
    sv3.run_session(js, OUT, v4.fit_job, lambda j: None, resume=False, cap=len(js),
                    runinfo={**info, "note": "P1 stress pilot; same session code as production"})
    print("P1 finished", time.strftime("%Y-%m-%dT%H:%M:%S%z"), flush=True)


if __name__ == "__main__":
    main()
