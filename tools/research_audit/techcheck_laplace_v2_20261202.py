"""Technical verification of Laplace evaluator v2 on SYNTHETIC data only (no research states).

Fixed before running:
- families: P/B, G/B, G/P (scalar X) and mixed G5/B5/P5 / B; n = 150, d = 15, K_TRUE = 3,
  seeds 0 and 1 (fresh synthetic draws inside this script).
- fitted K in {3, 6, 10}: theta = true F padded with small extra columns (0.05 * N(0,1)) to
  mimic an over-dimensioned fit; w, w0 = generating values; sigma = generating variances.
- starts: "Z_last" = true Z padded with 0.1 * N(0,1) columns + 0.05 noise; "Z_mean" =
  Z_last + 0.1 * N(0,1).
- per evaluation: v1 (laplace_log_observed from Z_last) and v2 (both starts); status, C_Lap,
  iterations, wall time, peak traced memory (tracemalloc), flags.
- Purpose: timing/memory at nK = 1,500 and behaviour in over-dimensioned states. Thresholds
  are NOT tuned on these results; they are reported to support the protocol proposal.
"""
from __future__ import annotations

import json
import math
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src", "tools/research_audit"):
    sys.path.insert(0, str(ROOT / _p))
import laplace_k_criterion as lk          # noqa: E402
import laplace_k_criterion_v2 as v2       # noqa: E402
from test_laplace_v2 import make_model    # noqa: E402

OUT = ROOT / "expfam/results/k_selection/laplace_v2_design_20261202/techcheck"
MIX = ["gaussian"] * 5 + ["bernoulli"] * 5 + ["poisson"] * 5
CASES = [("poisson", "bernoulli", None), ("gaussian", "bernoulli", None),
         ("gaussian", "poisson", None), ("gaussian", "bernoulli", MIX)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    n, d, kt = 150, 15, 3
    for fx, fy, fl in CASES:
        tag = "MX" if fl else f"{fx[0].upper()}{fy[0].upper()}"
        for seed in (0, 1):
            w = 0.25 if fy == "poisson" else 0.8
            w0 = -0.5 if fy == "poisson" else -1.5
            m_true, X, Y, Z = make_model(fx, fy, n=n, d=d, k=kt, seed=100 + seed, w=w, w0=w0,
                                         fscale=0.6, family_x_list=fl)
            rng = np.random.default_rng(500 + seed)
            for k in (3, 6, 10):
                m, _, _, _ = make_model(fx, fy, n=n, d=d, k=k, seed=100 + seed, w=w, w0=w0,
                                        fscale=0.6, family_x_list=fl)
                F = np.hstack([m_true.params["F"], 0.05 * rng.standard_normal((d, k - kt))])
                m.params.update({"F": F, "sigma": m_true.params["sigma"].copy()})
                Zl = np.hstack([Z, 0.1 * rng.standard_normal((n, k - kt))]) \
                    + 0.05 * rng.standard_normal((n, k))
                Zm = Zl + 0.1 * rng.standard_normal((n, k))
                dK = lk.loading_parameter_count(k, d)
                t0 = time.perf_counter()
                r1 = lk.laplace_log_observed(m, X, Y, Zl)
                t1 = time.perf_counter() - t0
                tracemalloc.start()
                t0 = time.perf_counter()
                out = v2.evaluate(m, X, Y, {"Z_last": Zl, "Z_mean": Zm}, d_K=dK, N=float(n))
                t2 = time.perf_counter() - t0
                peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
                tracemalloc.stop()
                c1 = (lk.calc_C_Lap(r1, d_K=dK, N=float(n))["C_Lap"] if r1.ok
                      else float("nan"))
                ps = out["per_start"]
                rows.append(dict(
                    case=tag, seed=seed, k=k, nK=n * k,
                    v1_status=r1.status, v1_grad_inf=r1.grad_inf, v1_min_eig=r1.min_eigenvalue_H,
                    v1_C_Lap=c1, v1_seconds=round(t1, 3),
                    v2_status=out["status"], v2_primary=out.get("primary_start"),
                    v2_C_Lap=out["C_Lap"], dC_v2_minus_v1=out["C_Lap"] - c1,
                    v2_seconds_both_starts=round(t2, 3), v2_peak_traced_MB=round(peak, 1),
                    n_modes=out.get("n_modes"), multimodal=out.get("flag_multimodal"),
                    rank_disagree=out.get("flag_rank_disagree"),
                    weak_curv=out.get("flag_weak_curvature"),
                    nonquad=out.get("flag_nonquadratic"),
                    saddle_enc=out.get("flag_saddle_encountered"),
                    **{f"{s}_{key}": ps[s].get(key) for s in ("Z_last", "Z_mean")
                       for key in ("status", "convergence_type", "iterations", "decrement_sq",
                                   "grad_inf", "lambda_min", "certificate_abs_dC",
                                   "n_indefinite_iterates", "n_hard_case", "seconds")}))
                print(rows[-1]["case"], seed, k, r1.status, out["status"],
                      f"{rows[-1]['dC_v2_minus_v1']:.3g}", t1, t2, round(peak, 1), flush=True)
    import csv
    with open(OUT / "techcheck_synthetic.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summ = {"n": len(rows),
            "v1_status": {s: sum(r["v1_status"] == s for r in rows)
                          for s in {r["v1_status"] for r in rows}},
            "v2_status": {s: sum(r["v2_status"] == s for r in rows)
                          for s in {r["v2_status"] for r in rows}},
            "max_v2_seconds_both_starts": max(r["v2_seconds_both_starts"] for r in rows),
            "max_v2_peak_traced_MB": max(r["v2_peak_traced_MB"] for r in rows),
            "note": "synthetic data only; thresholds not tuned on these results"}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
