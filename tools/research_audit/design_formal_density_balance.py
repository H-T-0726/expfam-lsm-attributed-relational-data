"""Design-time feasibility tables for the proposed FORMAL DENS (Y density) / BAL (X-Y information balance) experiments.

NO fit, NO inference: true parameters and the existing generator only (formal_r1r3_design latent Z / uniform matrices
of the R1 datasets, K_TRUE 3 / 7 / 9, reps 0..9, n 150, d 15).  Writes write-once CSVs to
expfam/results/formal_density_balance_design_20261212/feasibility/ that the design report quotes.

usage: python tools/research_audit/design_formal_density_balance.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
import formal_r1r3_design as r3d  # noqa: E402
import formal_robust_design as rd  # noqa: E402

OUT = ROOT / "expfam" / "results" / "formal_density_balance_design_20261212" / "feasibility"
K_LIST = (3, 7, 9)
DENS = (0.02, 0.05, 0.10, 0.20, 0.50)
Y_LEVELS = (2.0, 8.0)            # plus the reference I_Y(K) = 16.36 (regime I)
X_LEVELS = (0.5, 2.0, 8.0)
IY_MATCH = 8.0                   # DENS-M arm: per-direction Y information held at 8 across densities
D = 15


def w0_of(k: int, w: float, dens: float) -> float:
    return brentq(lambda a: r3d._y_moments(k, a, w)[0] - dens, -60.0, 20.0, xtol=1e-13, rtol=1e-13)


def iy(k: int, w: float, dens: float) -> float:
    return r3d.y_info(k, w0_of(k, w, dens), w)


def w_for(k: int, dens: float, target: float, hi: float = 8.0) -> float:
    if iy(k, hi, dens) < target:
        return float("nan")
    return brentq(lambda w: iy(k, w, dens) - target, 0.01, hi, xtol=1e-12)


def graph_stats(k: int, w0: float, w: float) -> dict:
    """Mean over the 10 R1 datasets of graph and node-level Y-information statistics at the true parameters."""
    acc = []
    for rep in r3d.REPS:
        lat = r3d.latent(k, rep)
        Z, n = lat["Z"], lat["Z"].shape[0]
        P = expit(w0 + w * Z @ Z.T)
        up = np.triu(np.ones((n, n), bool), 1)
        Y = np.zeros((n, n))
        Y[up] = lat["uy"][up] < P[up]
        Y = Y + Y.T
        deg = Y.sum(1)
        nc, lab = connected_components(Y, directed=False)
        A = P * (1 - P)
        np.fill_diagonal(A, 0.0)
        JYi = w * w * np.einsum("ij,ja,jb->iab", A, Z, Z)       # conditional per-node Y information (true Z_-i, theta)
        ev = np.linalg.eigvalsh(JYi)
        acc.append({"density_obs": Y[up].mean(), "mean_degree": deg.mean(), "isolated": (deg == 0).sum(),
                    "degree_le1": (deg <= 1).sum(), "components": nc, "giant_frac": np.bincount(lab).max() / n,
                    "degree_cv": deg.std() / deg.mean(),
                    "jy_nodemean_eigmin": np.linalg.eigvalsh(JYi.mean(0)).min(),
                    "jy_nodemean_eigmax": np.linalg.eigvalsh(JYi.mean(0)).max(),
                    "jy_node_eigmin_median": np.median(ev[:, 0]), "jy_node_eigmin_p10": np.quantile(ev[:, 0], 0.1),
                    "jy_node_eigmin_min": ev[:, 0].min(), "frac_node_eigmin_lt1": (ev[:, 0] < 1).mean(),
                    "pred_rmse_yo": rd.predicted_rmse(Z, [], [], np.zeros((0, k)), w0, w, use_x=False)["pred_rmse"]})
    return pd.DataFrame(acc).mean().to_dict()


# ------------------------------------------------------------------------------------------------ plans
R1A_CSV = ROOT / "expfam/results/formal_r1r3_20261207/r1a/run/per_fit.csv"
R1B2_CSV = ROOT / "expfam/results/formal_r1r3_20261207/r1b_v2/run/per_fit.csv"
REF = "ref"          # Y level I_Y(K) = 16.36 (regime I), the R1A / R1B v2 baseline
BASE = (0.2, 2.0, REF)   # (density, lambda_x, Y level) of the R1A regime I / R1B v2 datasets
WALL_RATIO = 310 / 41    # CPU h per wall h with 8 workers (R2-K / R3-K estimate)
NPZ_MB = {"Z": 72 / 1080, "K": 622 / 2940}   # MB per fit from the R1A / R1B v2 states directories


def _z_cells(ks, dens_new, dens_arms, dm_dens, dm_arms, bal_arms, bal_yo, extra=()):
    cells = set()
    for k in ks:
        for d in dens_new:
            cells |= {("DENS", d, 2.0, "wK", a, k) for a in dens_arms}
        for d in dm_dens:
            cells |= {("DENS-M", d, 2.0, 8.0, a, k) for a in dm_arms}
        for x in X_LEVELS:
            for y in (2.0, 8.0, REF):
                if (0.2, x, y) != BASE:
                    cells |= {("BAL", 0.2, x, y, a, k) for a in bal_arms}
        cells |= {("BAL", 0.2, None, y, "YO", k) for y in bal_yo}
        cells |= {c[:5] + (k,) for c in extra}
    # DENS-M at density 0.2 / I_Y 8 is the BAL (2, 8) cell: same data and fits, counted once
    return cells


def _k_cells(ks, dens, bal, arm="P-COR"):
    return {("DENS", d, 2.0, "wK", arm, k) for d in dens for k in ks} | \
           {("BAL", 0.2, x, y, arm, k) for (x, y) in bal for k in ks}


PLANS = {
    "minimal": dict(z=dict(ks=(3, 9), dens_new=(0.02, 0.05, 0.5), dens_arms=("P-COR", "P-FG", "YO"),
                           dm_dens=(0.05, 0.5), dm_arms=("P-COR", "YO"), bal_arms=("P-COR",), bal_yo=(2.0, 8.0)),
                    k=[dict(ks=(3, 9), dens=(0.02, 0.05), bal=((8.0, 2.0), (2.0, 8.0)))]),
    "recommended": dict(z=dict(ks=(3, 7, 9), dens_new=(0.02, 0.05, 0.1, 0.5),
                               dens_arms=("P-COR", "P-FG", "M-COR", "M-FG", "YO"), dm_dens=(0.05, 0.5),
                               dm_arms=("P-COR", "P-FG", "YO"), bal_arms=("P-COR", "P-FG"), bal_yo=(2.0, 8.0)),
                        k=[dict(ks=(3, 7, 9), dens=(0.02, 0.05), bal=((8.0, 2.0), (2.0, 8.0), (0.5, REF)))]),
}
PLANS["extended"] = dict(
    z=dict(PLANS["recommended"]["z"],
           extra=[("BAL", 0.2, 8.0, 10.36, a, 0) for a in ("P-COR", "P-FG")] + [("BAL", 0.2, None, 10.36, "YO", 0)]
           + [("BAL", 0.2, x, y, a, 0) for x in (0.5, 2.0, 4.0) for y in (2.0, 8.0, REF)
              if (0.2, x, y) != BASE for a in ("M-COR", "M-FG")]),
    k=PLANS["recommended"]["k"] + [dict(ks=(3, 7, 9), dens=(0.1, 0.5), bal=((0.5, 2.0), (0.5, 8.0), (2.0, 2.0),
                                                                          (8.0, 8.0), (8.0, REF), (8.0, 10.36)))],
    k_fg=[dict(ks=(3, 7, 9), dens=(0.02, 0.05), bal=(), arm="P-FG")])


def plans() -> pd.DataFrame:
    a = pd.read_csv(R1A_CSV)
    zsec = a[a.regime == "I"].groupby(["arm", "k_true"]).runtime_s.median().to_dict()
    b = pd.read_csv(R1B2_CSV)
    ksec = b[b.regime == "I"].groupby(["arm", "k"]).runtime_s.median().to_dict()
    rows = []
    for name, p in PLANS.items():
        z = _z_cells(**p["z"])
        kc = set()
        for spec in p["k"] + p.get("k_fg", []):
            kc |= _k_cells(**spec)
        z_fits = 20 * len(z)
        z_cpu = sum(20 * zsec[(c[4], c[5])] for c in z) / 3600
        k_fits = sum(20 * len(r3d.candidates(c[5])) for c in kc)
        k_cpu = sum(20 * sum(ksec[(c[4], kk)] for kk in r3d.candidates(c[5])) for c in kc) / 3600
        ks = sorted({c[5] for c in z})
        z_arms = sorted({c[4] for c in z} | {"P-COR"})
        reuse_z = 20 * len(ks) * len([x for x in z_arms if x in ("P-COR", "P-FG", "M-COR", "M-FG", "YO")])
        reuse_k = sum(20 * len(r3d.candidates(k)) for k in sorted({c[5] for c in kc}) for _ in
                      sorted({c[4] for c in kc}))
        cpu = z_cpu + k_cpu
        rows.append({"plan": name, "z_cells": len(z), "z_new_fits": z_fits, "k_cells": len(kc), "k_new_fits": k_fits,
                     "new_fits": z_fits + k_fits, "reused_r1a_fits": reuse_z, "reused_r1b_v2_fits": reuse_k,
                     "cpu_h": round(cpu, 1), "wall_h_8_workers": round(cpu / WALL_RATIO, 1),
                     "wall_h_range": f"{cpu / WALL_RATIO * 0.85:.0f}-{cpu / WALL_RATIO * 1.5:.0f}",
                     "npz_gb": round((z_fits * NPZ_MB["Z"] + k_fits * NPZ_MB["K"]) / 1000, 2)})
    return pd.DataFrame(rows)


def predicted_rows() -> list[dict]:
    """Predicted RMSE at the TRUE parameters (rd.predicted_rmse: conditional per-node precision, other z_j and theta
    known) for the P set and YO, mean over the 10 R1 datasets.  A design-time reference, not a result."""
    out = []
    for k in K_LIST:
        wk, ref = r3d.y_calibration("I", k)["w"], r3d.y_target("I", k)
        conds = [("DENS", d, 2.0, wk, w0_of(k, wk, d), iy(k, wk, d)) for d in DENS]
        for d in (0.05, 0.5):
            w = w_for(k, d, IY_MATCH)
            conds.append(("DENS-M", d, 2.0, w, w0_of(k, w, d), IY_MATCH))
        for x in X_LEVELS:
            for y in (2.0, 8.0, ref):
                w = wk if y == ref else w_for(k, 0.2, y)
                conds.append(("BAL", 0.2, x, w, w0_of(k, w, 0.2), y))
        for block, dens, lam, w, w0, iyv in conds:
            pr, py = [], []
            for rep in r3d.REPS:
                Z = r3d.latent(k, rep)["Z"]
                g = r3d.x_data(k, rep, "P", D, lam * k / D)
                pr.append(rd.predicted_rmse(Z, g["fams"], g["mu"], g["F"], w0, w)["pred_rmse"])
                py.append(rd.predicted_rmse(Z, [], [], np.zeros((0, k)), w0, w, use_x=False)["pred_rmse"])
            out.append({"block": block, "k_true": k, "density": dens, "lambda_x": lam, "iy_per_direction": iyv,
                        "total_per_direction": lam + iyv, "x_over_y": lam / iyv, "w": w, "w0": w0,
                        "pred_rmse_p": float(np.mean(pr)), "pred_rmse_yo": float(np.mean(py)),
                        "pred_yo_minus_p": float(np.mean(py) - np.mean(pr))})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    pl = plans()
    pl.to_csv(OUT / "plan_counts.csv", index=False, lineterminator="\n")
    print(pl.to_string())
    rows = []
    for k in K_LIST:
        wk = r3d.y_calibration("I", k)["w"]
        ref = r3d.y_target("I", k)
        for dens in DENS:     # DENS main: w fixed at w_K, w0 sets density
            w0 = w0_of(k, wk, dens)
            rows.append({"design": "DENS (w = w_K fixed)", "k_true": k, "density": dens, "w": wk, "w0": w0,
                         "iy_per_direction": iy(k, wk, dens), **graph_stats(k, w0, wk)})
        for dens in (0.05, 0.20, 0.50):   # DENS-M: I_Y = 8 fixed
            w = w_for(k, dens, IY_MATCH)
            w0 = w0_of(k, w, dens)
            rows.append({"design": "DENS-M (I_Y = 8 fixed)", "k_true": k, "density": dens, "w": w, "w0": w0,
                         "iy_per_direction": iy(k, w, dens), **graph_stats(k, w0, w)})
        for dens in DENS:     # can I_Y(K) = 16.36 be held at every density?
            w = w_for(k, dens, ref)
            rows.append({"design": "I_Y = 16.36 at every density (rejected)", "k_true": k, "density": dens, "w": w,
                         "w0": w0_of(k, w, dens) if np.isfinite(w) else float("nan"),
                         "iy_per_direction": ref if np.isfinite(w) else float("nan")})
        for t in Y_LEVELS:    # BAL Y levels at density 0.2
            w = w_for(k, 0.2, t)
            w0 = w0_of(k, w, 0.2)
            rows.append({"design": "BAL Y level (density 0.2)", "k_true": k, "density": 0.2, "w": w, "w0": w0,
                         "iy_per_direction": t, **graph_stats(k, w0, w)})
    pd.DataFrame(rows).to_csv(OUT / "y_conditions.csv", index=False, lineterminator="\n")

    xr = []
    for k in K_LIST:
        for name in ("P", "M"):
            lam_ok = [lam for lam in np.arange(0.25, 8.01, 0.25)
                      if all(np.isfinite(s[2]) for s in r3d.set_spec(name, D, lam * k / D))]
            for lam in X_LEVELS + (4.0,):
                t = lam * k / D
                spec = r3d.set_spec(name, D, t)
                unmatched = sum(not np.isfinite(s[2]) for s in spec)
                rec = {"k_true": k, "xset": name, "lambda_x": lam, "column_target_t": t, "unmatched_columns": unmatched,
                       "max_feasible_lambda_x": max(lam_ok), "s_max_used": max(s[2] for s in spec if np.isfinite(s[2]))}
                if not unmatched:
                    jx, xm, zf = [], [], []
                    for rep in r3d.REPS:
                        g = r3d.x_data(k, rep, name, D, t)
                        e = np.linalg.eigvalsh(rd.sample_jx(g["fams"], g["mu"], g["F"], r3d.latent(k, rep)["Z"]))
                        jx.append(e)
                        xm.append(g["X"][:, [c for c, f in enumerate(g["fams"]) if f == "poisson"]].max())
                        zf.append((g["X"] == 0).mean())
                    jx = np.array(jx)
                    rec.update(pop_jx_per_direction=float(np.trace(r3d.population_jx(spec, r3d.frame(
                        r3d.dataset_seed(k, 0), D, k))) / k), sample_jx_eigmin_mean=jx[:, 0].mean(),
                        sample_jx_eigmax_mean=jx[:, -1].mean(), poisson_x_max_max=max(xm), x_zero_frac=np.mean(zf))
                xr.append(rec)
    pd.DataFrame(xr).to_csv(OUT / "x_levels.csv", index=False, lineterminator="\n")
    pd.DataFrame(predicted_rows()).to_csv(OUT / "predicted_rmse_true_params.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(rows).round(3).to_string())
    print(pd.DataFrame(xr).round(3).to_string())


if __name__ == "__main__":
    main()
