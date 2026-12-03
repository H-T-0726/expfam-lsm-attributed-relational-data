"""Signal normalisation check for experiment H (read-only; no fit, no criterion).

Regenerates the 50 main datasets of H from the frozen protocol r1.1 (same generator call as the run,
run_k_nd_h.generate) and records, per dataset:

  - f_scale^2 = 0.5 d / K_TRUE and the column norms^2 of F (each must equal f_scale^2: Q has orthonormal columns)
  - row norms^2 ||f_l||^2 (signal of attribute l: Var(eta_il) = ||f_l||^2 because z_i ~ N(0, I_K))
      mean over l (must be exactly 0.5 for every dataset), sd, min, max
  - theoretical sd of ||f_l||^2 for a uniformly random orthonormal Q:
      ||q_l||^2 ~ Beta(K/2, (d-K)/2)  =>  Var(||f_l||^2) = (d-K) / (2K(d+2))
  - empirical Var(eta_il) averaged over l, Poisson E[X_l] = exp(||f_l||^2/2) (mean over l), empirical mean of X
  - edge density of Y (upper triangle)

Usage: python tools/research_audit/k_nd_h_signal_check_20261203.py --protocol <r1.1> --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "expfam/src/experimental"))


def main() -> None:
    import numpy as np
    import run_k_nd_h as H

    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    proto = json.loads(Path(a.protocol).read_text(encoding="utf-8"))
    rows = H.build_manifest(proto, "main")
    seen = {}
    for r in rows:
        seen.setdefault(r["dataset_id"], r)
    out = []
    for did, r in seen.items():
        n, d, k = int(r["n"]), int(r["d"]), int(r["k_true"])
        ds = H.generate(n, d, k, r["data_seed"])
        F, Z, X, Y = ds.F, ds.Z, ds.X, ds.Y
        rn = np.sum(F ** 2, axis=1)
        cn = np.sum(F ** 2, axis=0)
        eta = Z @ F.T
        iu = np.triu_indices(n, 1)
        s2 = 0.5 * d / k
        out.append(dict(
            dataset_id=did, cond=r["cond"], n=n, d=d, k_true=k, data_seed=r["data_seed"],
            f_scale_sq=s2, col_norm_sq_min=float(cn.min()), col_norm_sq_max=float(cn.max()),
            row_norm_sq_mean=float(rn.mean()), row_norm_sq_sd=float(rn.std(ddof=0)),
            row_norm_sq_min=float(rn.min()), row_norm_sq_max=float(rn.max()),
            row_norm_sq_sd_theory=math.sqrt((d - k) / (2 * k * (d + 2))),
            total_signal_sq=float(rn.sum()),
            var_eta_mean_over_cols=float(eta.var(axis=0, ddof=0).mean()),
            poisson_EX_mean_over_cols=float(np.mean(np.exp(rn / 2.0))),
            X_mean=float(X.mean()), Y_density=float(Y[iu].mean()),
        ))
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    keys = list(out[0])
    with open(od / "h_signal_by_dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    summ = {}
    for c in dict.fromkeys(o["cond"] for o in out):
        g = [o for o in out if o["cond"] == c]
        summ[c] = {
            "n": g[0]["n"], "d": g[0]["d"], "f_scale_sq": g[0]["f_scale_sq"],
            "max_abs_col_norm_sq_minus_f_scale_sq": max(max(abs(o["col_norm_sq_min"] - o["f_scale_sq"]),
                                                            abs(o["col_norm_sq_max"] - o["f_scale_sq"])) for o in g),
            "max_abs_row_norm_sq_mean_minus_0.5": max(abs(o["row_norm_sq_mean"] - 0.5) for o in g),
            "total_signal_sq_(=0.5d)": g[0]["total_signal_sq"],
            "row_norm_sq_sd_mean_over_datasets": float(np.mean([o["row_norm_sq_sd"] for o in g])),
            "row_norm_sq_sd_theory": g[0]["row_norm_sq_sd_theory"],
            "row_norm_sq_min_over_datasets": min(o["row_norm_sq_min"] for o in g),
            "row_norm_sq_max_over_datasets": max(o["row_norm_sq_max"] for o in g),
            "var_eta_mean_over_cols_mean": float(np.mean([o["var_eta_mean_over_cols"] for o in g])),
            "poisson_EX_mean_over_cols_mean": float(np.mean([o["poisson_EX_mean_over_cols"] for o in g])),
            "X_mean_mean": float(np.mean([o["X_mean"] for o in g])),
            "Y_density_mean": float(np.mean([o["Y_density"] for o in g])),
        }
    meta = {"protocol_sha256": hashlib.sha256(Path(a.protocol).read_bytes()).hexdigest(),
            "n_datasets": len(out), "by_condition": summ}
    (od / "h_signal_summary.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
