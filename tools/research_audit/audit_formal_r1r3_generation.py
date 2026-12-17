"""Pre-execution audit of the R1 / R3 generating distributions (true parameters and frozen data only; NO fit).

usage: python audit_formal_r1r3_generation.py
output (write-once): expfam/results/formal_r1r3_20261207/audit_20261208/generation_by_cell_family.csv
Reads formal_r1r3_design (unchanged).  Per cell (experiment, regime, mode, K_TRUE, d, X set) and column family:
loading scale, the true eta over the 10 research datasets, Bernoulli saturation, Poisson rates, how often the true
eta is outside the bounds that the ESTIMATOR applies internally (Poisson eta clipped to [-20, 10]; Bernoulli variance
floor 1e-8 <=> |eta| > 18.42), extreme observations, an independent adaptive-quadrature check of the per-column
expected information, and the concentration of the per-node information (share carried by the top 10% of nodes).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_r1r3 as rr3  # noqa: E402

r3d, rd = rr3.r3d, rr3.rd
OUT = rr3.OUT / "audit_20261208"


def info_quad(fam: str, mu: float, s: float) -> float:
    """E[A''(mu + s xi)] s^2 / phi by adaptive quadrature (independent of the fixed grid of formal_robust_design)."""
    def f(x):
        return float(rd.a2(fam, np.array([mu + s * x]))[0]) * np.exp(-x * x / 2) / np.sqrt(2 * np.pi)
    pts = [-mu / s] if abs(mu / s) < 12 else None
    v, _ = integrate.quad(f, -12, 12, points=pts, limit=2000, epsabs=1e-13, epsrel=1e-13)
    return v * s * s / rd.phi(fam)


def cells() -> list[dict]:
    seen, out = set(), []
    for exp in ("R1A", "R1B", "R3"):
        for j in r3d.manifest(exp):
            if j["how"] == "yonly":
                continue
            key = (j["study"], j["regime"], j.get("mode", ""), j["k_true"], j["d"], j["xset"])
            if key not in seen:
                seen.add(key)
                out.append(j)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    rows = []
    for j in cells():
        t = r3d.job_target(j)
        per = {}
        for rep in r3d.REPS:
            d = r3d.job_data(dict(j, rep=rep))
            eta = d["mu"][None, :] + d["Z"] @ d["F"].T
            for c, fam in enumerate(d["fams"]):
                s = float(np.linalg.norm(d["F"][c]))
                a = rd.a2(fam, eta[:, c]) / rd.phi(fam) * s * s          # per-node information of the column
                srt = np.sort(a)[::-1]
                p = per.setdefault(fam, {"eta": [], "x": [], "top10": [], "s": [], "mu": [], "qerr": [], "colmean": [],
                                         "rankF": int(np.linalg.matrix_rank(d["F"]))})
                p["eta"].append(eta[:, c])
                p["x"].append(d["X"][:, c])
                p["top10"].append(srt[: len(srt) // 10].sum() / srt.sum())
                p["colmean"].append(d["X"][:, c].mean())
                if rep == 0:
                    p["s"].append(s)
                    p["mu"].append(float(d["mu"][c]))
                    p["qerr"].append(abs(info_quad(fam, float(d["mu"][c]), s) / t - 1))
        for fam, p in per.items():
            eta, x = np.concatenate(p["eta"]), np.concatenate(p["x"])
            row = {"study": j["study"], "regime": j["regime"], "mode": j.get("mode", ""), "k_true": j["k_true"],
                   "d": j["d"], "xset": j["xset"], "family": fam, "n_cols": len(p["s"]), "col_target": t,
                   "rank_F": p["rankF"], "s_min": min(p["s"]), "s_max": max(p["s"]),
                   "info_quad_max_rel_err": max(p["qerr"]), "eta_q001": np.quantile(eta, 0.001),
                   "eta_q01": np.quantile(eta, 0.01), "eta_q50": np.quantile(eta, 0.5),
                   "eta_q99": np.quantile(eta, 0.99), "eta_q999": np.quantile(eta, 0.999), "eta_min": eta.min(),
                   "eta_max": eta.max(), "top10pct_node_info_share_mean": float(np.mean(p["top10"])),
                   "top10pct_node_info_share_max": float(np.max(p["top10"])), "x_max": x.max(),
                   "col_mean_min": float(np.min(p["colmean"])), "col_mean_max": float(np.max(p["colmean"]))}
            if fam == "bernoulli":
                pr = expit(eta)
                row.update(frac_p_outside_01_99=float(np.mean((pr < 0.01) | (pr > 0.99))),
                           frac_p_outside_001_999=float(np.mean((pr < 0.001) | (pr > 0.999))),
                           frac_estimator_bound=float(np.mean(np.abs(eta) > 18.42)))
            elif fam == "poisson":
                lam = np.exp(eta)
                row.update(rate_q50=np.quantile(lam, 0.5), rate_q99=np.quantile(lam, 0.99),
                           rate_q999=np.quantile(lam, 0.999), rate_max=lam.max(), frac_zero_obs=float(np.mean(x == 0)),
                           frac_estimator_bound=float(np.mean((eta > 10) | (eta < -20))))
            else:
                row.update(frac_estimator_bound=0.0)
            rows.append(row)
    df = pd.DataFrame(rows)
    with open(OUT / "generation_by_cell_family.csv", "x", newline="", encoding="utf-8") as f:
        df.to_csv(f, index=False, lineterminator="\n")
    print(len(df), "rows")


if __name__ == "__main__":
    main()
