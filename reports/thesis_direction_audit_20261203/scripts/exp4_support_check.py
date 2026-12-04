"""Exp4 (fixed_official) support check and conditional-objective boundedness check.
No fitting.  Run from the repository root:
    python reports/thesis_direction_audit_20261203/scripts/exp4_support_check.py OUTDIR

1. support: for every Exp4 dataset (A, B: 10 trials; C: 30), count observed values outside the
   support of each fitted family (Bernoulli {0,1}; Poisson {0,1,2,...}; Gaussian R).
   Y counted on the upper triangle (i<j) used by the likelihood.
2. boundedness (illustration, NOT the actual fits): with the TRUE Z plugged in, the conditional
   objective of the canonical log-likelihood in the natural parameter,
       g(theta) = sum [ t * eta(theta) - A(eta(theta)) ],   eta linear in theta,
   is concave; it is unbounded above iff its recession function r(dir) > 0 for some direction
   (r(dir) < 0 for all dir != 0  =>  a finite maximiser exists).
     Bernoulli:  r(dir) = sum [ t * e - max(0, e) ]          (e = eta(dir) without offset)
     Poisson  :  r(dir) = sum t * e  if all e <= 0, else -inf
   Y:  theta = (w0, w), eta = w0 + w * z_i'z_j.  Directions on a fine circle grid.
   X:  per column l, theta = f_l (k = 3), eta = f_l' z_i.  Random unit directions.
   A positive r found on the grid PROVES unboundedness for that (dataset, true Z); not finding one
   does not prove boundedness (grid search).
"""
import csv
import sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, "expfam/src")
sys.path.insert(0, "reproduction/src")
from data_generator_expfam import generate_dual_data  # noqa: E402

SC = {"A": ("poisson", "bernoulli", 6000, 10), "B": ("gaussian", "poisson", 7000, 10),
      "C": ("bernoulli", "gaussian", 8000, 30)}
FAMS = ("gaussian", "bernoulli", "poisson")


def out_of_support(v, fam):
    if fam == "bernoulli":
        return int(np.sum((v != 0) & (v != 1))), int(np.sum((v < 0) | (v > 1)))
    if fam == "poisson":
        return int(np.sum((v < 0) | (v != np.round(v)))), int(np.sum(v < 0))
    return 0, 0


def recession_max(T, E, fam):
    """T: (m,) targets, E: (m, ndir) eta per direction. Returns max_r over directions."""
    if fam == "bernoulli":
        r = (T[:, None] * E - np.maximum(0.0, E)).sum(0)
    else:
        r = np.where((E <= 1e-12).all(0), (T[:, None] * E).sum(0), -np.inf)
    return float(r.max())


def main(outdir):
    rng = np.random.default_rng(0)
    th = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
    dirs_y = np.stack([np.cos(th), np.sin(th)])            # (2, 3600) -> (a, b)
    dirs_x = rng.normal(size=(3, 4000))
    dirs_x /= np.linalg.norm(dirs_x, axis=0)
    rows = []
    for s, (tx, ty, base, ntr) in SC.items():
        acc = defaultdict(lambda: defaultdict(float))
        for t in range(ntr):
            D = generate_dual_data(n=150, d=15, k=3, seed=base + t * 100, family_x=tx, family_y=ty)
            X, Y, Z = D["X"], D["Y"], D["Z"]
            iu = np.triu_indices(150, 1)
            y = Y[iu]
            sij = (Z @ Z.T)[iu]
            for side, vals, fams in (("X", X.ravel(), FAMS), ("Y", y, FAMS)):
                for fam in fams:
                    a = acc[(side, fam)]
                    o1, o2 = out_of_support(vals, fam)
                    a["n_values"] += vals.size
                    a["n_out_of_support"] += o1
                    a["n_outside_hull"] += o2   # Bernoulli: outside [0,1]; Poisson: negative
                    a["n_datasets"] += 1
                    if fam == "gaussian":
                        continue
                    if side == "Y":
                        E = dirs_y[0][None, :] + sij[:, None] * dirs_y[1][None, :]
                        a["n_unbounded_trueZ"] += recession_max(y, E, fam) > 1e-9
                    else:
                        E = Z @ dirs_x                                   # (n, ndir)
                        unb = sum(recession_max(X[:, l], E, fam) > 1e-9 for l in range(X.shape[1]))
                        a["n_cols_unbounded_trueZ"] += unb
                        a["n_cols"] += X.shape[1]
        for (side, fam), a in acc.items():
            rows.append(dict(scenario=s, true_x=tx, true_y=ty, side=side, fitted_family=fam,
                             n_datasets=int(a["n_datasets"]), n_values=int(a["n_values"]),
                             n_out_of_support=int(a["n_out_of_support"]),
                             frac_out_of_support=round(a["n_out_of_support"] / a["n_values"], 4),
                             n_outside_hull=int(a["n_outside_hull"]),
                             n_datasets_unbounded_trueZ=("" if side == "X" or fam == "gaussian" else int(a["n_unbounded_trueZ"])),
                             n_cols_unbounded_trueZ=("" if side == "Y" or fam == "gaussian" else f'{int(a["n_cols_unbounded_trueZ"])}/{int(a["n_cols"])}')))
    with open(f"{outdir}/exp4_support_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main(sys.argv[1])
