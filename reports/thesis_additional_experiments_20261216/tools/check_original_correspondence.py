"""Deterministic correspondence check (no EM, no MCEM, no research data): at FIXED (Z, F, Sigma, mu, w0, w) compare the
E-step gradient g_i and precision A_i of
  (a) the formal-model estimator class DualExpFamLSMInterceptConsistent (Gaussian X + mu, Bernoulli Y),
  (b) the original-paper Python reproduction LatentStructuralModel (reproduction/src/model.py: paper Eq. 22/23 with
      the printed 1/2 on the Y terms, no mu: it is fed X - mu),
  (c) closed formulas written here:
      g_i = -z_i + F^T S^-1 (x_i - mu - F z_i) + c * w * sum_{j!=i} (y_ij - s_ij) z_j
      A_i =  I   + F^T S^-1 F                + c * w^2 sum_{j!=i} s_ij (1 - s_ij) z_j z_j^T,   s_ij = sigmoid(w0 + w z_i^T z_j)
      with c = 1 (adopted derivation, no extra 1/2) and c = 1/2 (printed paper equations).
Both classes return the gradient of -ln f (Newton convention), so g is compared as  impl = -g.
usage: python check_original_correspondence.py <repo root>  -> prints JSON (max abs differences)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "expfam/src/experimental"))
sys.path.insert(0, str(ROOT / "expfam/src"))
sys.path.insert(0, str(ROOT / "reproduction/src"))
from model import LatentStructuralModel  # noqa: E402
from model_dual_expfam_intercept import DualExpFamLSMInterceptConsistent  # noqa: E402


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def formulas(X, Y, Z, F, S, mu, w0, w, i, c):
    Si = np.linalg.inv(S)
    s = sig(w0 + w * Z @ Z[i])
    m = np.arange(len(Z)) != i
    g = -Z[i] + F.T @ Si @ (X[i] - mu - F @ Z[i]) + c * w * (Z[m].T @ (Y[i, m] - s[m]))
    A = np.eye(Z.shape[1]) + F.T @ Si @ F + c * w ** 2 * (Z[m].T * (s[m] * (1 - s[m]))) @ Z[m]
    return g, A


def main():
    rng = np.random.default_rng(20261216)
    n, d, k = 12, 4, 2
    Z = rng.standard_normal((n, k))
    F = rng.standard_normal((d, k))
    S = np.diag(rng.uniform(0.5, 1.5, d))
    mu = rng.standard_normal(d)
    w0, w = -0.4, 0.8
    X = mu + Z @ F.T + rng.standard_normal((n, d))
    U = (rng.random((n, n)) < 0.4).astype(float)
    Y = np.triu(U, 1)
    Y = Y + Y.T
    fm = DualExpFamLSMInterceptConsistent(n, d, k, L=1, family_x="gaussian", family_y="bernoulli", estimate_mu=True)
    fm.initialize_params(seed=0)
    fm.params.update(F=F, sigma=S, mu=mu, w0=w0, w=w)
    rp = LatentStructuralModel(n, d, k, L=1)
    out = {"n": n, "d": d, "k": k}
    diffs = {"formal_vs_c1_grad": 0.0, "formal_vs_c1_prec": 0.0, "repro_vs_chalf_grad": 0.0,
             "repro_vs_chalf_prec": 0.0, "formal_vs_chalf_grad": 0.0}
    for i in range(n):
        g1, A1 = formulas(X, Y, Z, F, S, mu, w0, w, i, 1.0)
        gh, Ah = formulas(X, Y, Z, F, S, mu, w0, w, i, 0.5)
        gf = np.asarray(fm._calc_gradient(X, Y, Z, F, S, 1.0, w0, w, i), float).ravel()
        Af = np.asarray(fm._calc_precision_matrix(Z, F, S, 1.0, w0, w, i), float)
        gr = np.asarray(rp._calc_gradient(X - mu, Y, Z, F, S, 1.0, w0, w, i), float).ravel()
        Ar = np.asarray(rp._calc_precision_matrix(Z, F, S, 1.0, w0, w, i), float)
        diffs["formal_vs_c1_grad"] = max(diffs["formal_vs_c1_grad"], float(np.max(np.abs(gf + g1))))
        diffs["formal_vs_c1_prec"] = max(diffs["formal_vs_c1_prec"], float(np.max(np.abs(Af - A1))))
        diffs["repro_vs_chalf_grad"] = max(diffs["repro_vs_chalf_grad"], float(np.max(np.abs(gr + gh))))
        diffs["repro_vs_chalf_prec"] = max(diffs["repro_vs_chalf_prec"], float(np.max(np.abs(Ar - Ah))))
        diffs["formal_vs_chalf_grad"] = max(diffs["formal_vs_chalf_grad"], float(np.max(np.abs(gf + gh))))
    out.update(diffs)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
