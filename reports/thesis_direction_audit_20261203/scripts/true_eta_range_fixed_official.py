"""True-eta range of the fixed_official generator (Exp1-Exp4), signed, with counts against
the legacy (C lineage) numerical thresholds.  No fitting.  Run from the repository root:

    python reports/thesis_direction_audit_20261203/scripts/true_eta_range_fixed_official.py OUT.csv

Seeds and settings are copied from expfam/src/run_fixed_official_exp{1_bic_full,2_n_sweep,
3_d_sweep,4_scen_ab,4_scen_c}.py (K_TRUE = 3; Exp4 C has 30 trials).
Thresholds (expfam/src/model_expfam.py, model_dual_expfam.py):
  Poisson mean/curvature: exp(clip(eta, -20, 10));  Bernoulli curvature floor s(1-s) >= 1e-8
  (|eta| > 18.42);  Bernoulli log-likelihood S clipped to [1e-10, 1-1e-10] (|eta| > 23.03).
"""
import csv
import sys
import numpy as np

sys.path.insert(0, "expfam/src")
sys.path.insert(0, "reproduction/src")
from data_generator_expfam import generate_dual_data  # noqa: E402

SC = {"A": ("poisson", "bernoulli"), "B": ("gaussian", "poisson"), "C": ("bernoulli", "gaussian")}
OFF = {"A": 0, "B": 1000, "C": 2000}


def jobs():
    for s in "ABC":
        for t in range(10):
            yield "Exp1", s, 150, 15, 4000 + OFF[s] + t * 100
        for n in [50, 100, 150, 200, 250, 300]:
            for t in range(10):
                yield "Exp2", s, n, 15, 5000 + OFF[s] + t * 1000 + n + 15
        for d in [5, 10, 15, 20, 25, 30]:
            for t in range(10):
                yield "Exp3", s, 150, d, 5000 + OFF[s] + t * 1000 + 150 + d
        for t in range(30 if s == "C" else 10):
            yield "Exp4", s, 150, 15, 6000 + OFF[s] + t * 100


def main(out):
    agg = {}
    for e, s, n, d, seed in jobs():
        fx, fy = SC[s]
        D = generate_dual_data(n=n, d=d, k=3, seed=seed, family_x=fx, family_y=fy)
        ex = D["Z"] @ D["F"].T
        ey = (D["w0"] + D["w"] * (D["Z"] @ D["Z"].T))[np.triu_indices(n, 1)]
        a = agg.setdefault((e, s), dict(exp=e, scenario=s, true_x=fx, true_y=fy, n_datasets=0,
                                        eta_x_min=np.inf, eta_x_max=-np.inf, eta_y_min=np.inf, eta_y_max=-np.inf,
                                        x_poisson_outside_m20_10=0, x_bern_abs_gt_18_42=0, x_bern_abs_gt_23_03=0,
                                        y_poisson_outside_m20_10=0, y_bern_abs_gt_18_42=0, y_bern_abs_gt_23_03=0))
        a["n_datasets"] += 1
        a["eta_x_min"] = min(a["eta_x_min"], ex.min()); a["eta_x_max"] = max(a["eta_x_max"], ex.max())
        a["eta_y_min"] = min(a["eta_y_min"], ey.min()); a["eta_y_max"] = max(a["eta_y_max"], ey.max())
        for side, eta, fam in (("x", ex, fx), ("y", ey, fy)):
            if fam == "poisson":
                a[f"{side}_poisson_outside_m20_10"] += int(((eta < -20) | (eta > 10)).sum())
            if fam == "bernoulli":
                a[f"{side}_bern_abs_gt_18_42"] += int((np.abs(eta) > 18.42).sum())
                a[f"{side}_bern_abs_gt_23_03"] += int((np.abs(eta) > 23.03).sum())
    rows = list(agg.values())
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main(sys.argv[1])
