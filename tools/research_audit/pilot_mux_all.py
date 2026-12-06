"""Technical pilot for MUX (Phase 1) and MUX-HET (Phase 3); 12 fits, 5 iterations each.  Not results.

P1  MUX data MX-PB-KT3-r0 (t0): arms A, B, C, D, R  (Poisson X, Gaussian X raw / standardised, mu 0 / mu est.)
    MUX data MX-BB-KT7-r0 (t0): arm B               (Bernoulli X + mu, larger K)
    data hashes must equal the frozen MUX preflight (same data and K across arms).
LEAK  held-out job MXH-BB-KT3-r0-B-t0: the fit is run twice, the second time with every held-out Y pair
    flipped (0 <-> 1).  No leakage <=> Z_samples, F, sigma, mu, w0, w identical bit for bit.
P3  MUX-HET data MH-KT7-r0 (t0): M1, M2, M3, M4 (per-column B/P/G + mu, no mu, all-Gaussian + mu, Y only).

usage: python pilot_mux_all.py OUT_DIR
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mux_comparison as rm  # noqa: E402
import run_mux_het as rh  # noqa: E402
import fair_x_design as fd  # noqa: E402
import mu_x_design as mx  # noqa: E402

PILOT_ITER = 5
RES = rm.ROOT / "expfam" / "results" / "mu_x_intercept_20261204"


def _p(job):
    return dict(job, num_iter=PILOT_ITER, fit_id=job["fit_id"] + f"-pilot{PILOT_ITER}")


def p1_jobs():
    m = {j["fit_id"]: j for j in mx.build_main_manifest()}
    ids = [f"MXM-PB-KT3-r0-{a}-t0" for a in "ABCDR"] + ["MXM-BB-KT7-r0-B-t0"]
    return [_p(m[i]) for i in ids]


def p3_jobs():
    import mu_x_hetero_design as hd
    m = {j["fit_id"]: j for j in hd.build_main_manifest()}
    return [_p(m[f"MHM-KT7-r0-{a}-t0"]) for a in ("M1", "M2", "M3", "M4")]


def run_p1(job):
    pre = {d["dataset_id"]: d for d in json.loads((RES / "mux" / "protocol" / "preflight.json").read_text())["datasets"]}
    return rm.fit_one(job, None, pre[job["dataset_id"]])


def run_p3(job):
    pre = {d["dataset_id"]: d for d in json.loads((RES / "mux_het" / "protocol" / "preflight.json").read_text())["datasets"]}
    return rh.fit_one(job, None, pre[job["dataset_id"]])


def run_leak(flip: bool):
    job = _p(next(j for j in mx.build_heldout_manifest() if j["fit_id"] == "MXH-BB-KT3-r0-B-t0"))
    d = mx.generate("BB", 3, 0, mx.calibration(3))
    test = fd.test_mask(int(job["data_seed"]))
    Y = d["Y"].copy()
    if flip:
        Y[test] = 1.0 - Y[test]
    r = rm.default_fit(d["X"], Y, job, fd.train_mask_from_test(test))
    return {k: np.asarray(r[k]) for k in ("Z_samples", "F", "sigma", "mu", "w0", "w")}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    with ProcessPoolExecutor(8) as ex:
        f1 = [ex.submit(run_p1, j) for j in p1_jobs()]
        f3 = [ex.submit(run_p3, j) for j in p3_jobs()]
        fl = [ex.submit(run_leak, False), ex.submit(run_leak, True)]
        r1 = [f.result() for f in f1]
        r3 = [f.result() for f in f3]
        a, b = (f.result() for f in fl)
    leak = {k: bool(np.array_equal(a[k], b[k])) for k in a}
    rm.write_csv_new(out / "pilot_mux.csv", r1, rm.FIELDS)
    rm.write_csv_new(out / "pilot_het.csv", r3, rh.FIELDS)
    summary = {"fits": len(r1) + len(r3) + 2, "elapsed_s": round(time.time() - t0, 1),
               "leakage_check_identical": leak, "no_leakage": all(leak.values()),
               "status": {r["fit_id"]: [r["status"], r["failure_reason"], r["mstep_q_decreases"], r["runtime_s"]]
                          for r in r1 + r3},
               "same_data_across_arms": len({(r["x_hash"], r["y_hash"]) for r in r1[:5]}) == 1,
               "git_head": rm._git("rev-parse", "HEAD")}
    with open(out / "pilot_summary.json", "x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
