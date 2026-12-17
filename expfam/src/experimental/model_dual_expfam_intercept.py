"""Attribute intercept mu_x for the objective-consistent lineage-E models.

Status (2026-12-07): ESTIMATOR OF THE FORMAL MODEL.  The researcher adopted the mu_x model with per-column
families (Gaussian / Bernoulli / Poisson) as the formal model (AGENTS.md section 1, RESEARCH_MASTER section 24);
this module is its estimator (entry point: formal_model.fit_formal).  Introduced as a trial in PR #195; the
computation is unchanged since then (only this docstring was updated).  The file stays in experimental/
(promotion of the code location is pending).
Verified: unit tests (test_model_dual_expfam_intercept.py, test_formal_model.py); mu fixed at 0 reproduces
the frozen lineage-E records bit for bit; synthetic experiments only (n = 150, families G/B/P, FORMAL-MAIN).
NOT verified: real data; convergence (fixed iteration counts; the Adam M-step does not guarantee a monotone
Q, KNOWN_ISSUES KI-024); families other than G/B/P; automatic family selection (not part of the model).

Model
-----
    x_ic ~ ExpFam_c( eta_ic = mu_c + f_c^T z_i ),   c = 1..d,   c(l) in {gaussian, bernoulli, poisson}

The original paper (Mikawa et al. 2024) has mu_x; the Python reproduction and lineage E set it to 0.
This module restores the per-column intercept for the three canonical families.  Y, the prior and the
E-step algorithm are unchanged.

Design
------
* mu enters ONLY through the natural parameter of X.  The existing classes compute eta = F z and pass it
  to the hooks ``_mean_function_x`` / ``_variance_function_x``; the mixin adds mu inside those hooks, so
  the E-step gradient and precision, the Laplace evaluator (laplace_k_criterion._scores) and the existing
  Adam F-update all become mu-aware without being copied.  The X log-likelihood computes eta itself in
  the parent classes and is overridden here (same formulas, eta = Z F^T + mu).
* ``estimate_mu=False`` keeps mu = 0 and delegates every M-step to the parent class: the model is then the
  existing lineage-E model, evaluated through hooks that add an all-zero vector.  Whether that is
  bit-identical to the parent is a verification target (V0), not an assumption.
* ``estimate_mu=True``:
    - all-Gaussian X: closed form [mu, F] = (sum_l X^T Zt_l)(sum_l Zt_l^T Zt_l)^{-1}, Zt = [1, Z];
      Sigma from the residual X - 1 mu^T - Z F^T (same floor as the parent);
    - otherwise: the parent's Adam (same hyper-parameters, same stopping rule) run jointly on [mu, F].
      Adam is kept on purpose: the comparison "with vs without mu" then changes the parameterisation
      only, not the optimiser.  It is a fixed-budget ascent step (50 iterations), not a solver to the
      M-step optimum; V2 measures the remaining gap.
* initial mu (``mu_init``): canonical link of the column mean, computed from X only by
  ``link_of_column_means``.

Parameter count: the intercept adds d parameters, independent of K (``intercept_parameter_count``).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from model_dual_expfam_consistent import (  # noqa: E402
    DualExpFamLSMConsistent,
    DualExpFamLSMPerColumnConsistent,
)
from objective_consistent_numerics import (  # noqa: E402
    bernoulli_log_likelihood,
    poisson_log_likelihood,
)

MU_INIT_CLIP = 1e-3          # column means are clipped to [c, 1-c] (Bernoulli) / [c, inf) (Poisson)


def link_of_column_means(X: np.ndarray, families: list[str]) -> np.ndarray:
    """mu_c^0 = g_c(mean of column c): identity / logit / log (canonical links), from X only."""
    m = np.asarray(X, float).mean(axis=0)
    out = np.empty_like(m)
    for c, fam in enumerate(families):
        if fam == "gaussian":
            out[c] = m[c]
        elif fam == "bernoulli":
            p = min(max(m[c], MU_INIT_CLIP), 1.0 - MU_INIT_CLIP)
            out[c] = np.log(p / (1.0 - p))
        elif fam == "poisson":
            out[c] = np.log(max(m[c], MU_INIT_CLIP))
        else:
            raise ValueError(f"unsupported family {fam!r}")
    return out


def intercept_parameter_count(d: int, estimate_mu: bool) -> int:
    """Extra free parameters contributed by mu_x (K-independent)."""
    return int(d) if estimate_mu else 0


class _InterceptXMixin:
    """Adds mu_x to eta_x through the X hooks; M-step for [mu, F]."""

    estimate_mu: bool = False

    # ---- set-up -------------------------------------------------------------------------------------
    def _setup_intercept(self, estimate_mu: bool, mu_init) -> None:
        self.estimate_mu = bool(estimate_mu)
        mu0 = np.zeros(self.d) if mu_init is None else np.asarray(mu_init, float).reshape(self.d).copy()
        if not np.all(np.isfinite(mu0)):
            raise ValueError("mu_init must be finite")
        if not self.estimate_mu and np.any(mu0 != 0.0):
            raise ValueError("a fixed non-zero mu is not supported: the parent M-step assumes mu = 0")
        self._mu_init = mu0

    def initialize_params(self, true_params=None, seed=None):
        super().initialize_params(true_params=true_params, seed=seed)
        self.params["mu"] = self._mu_init.copy()

    def _mu(self) -> np.ndarray:
        mu = self.params.get("mu") if hasattr(self, "params") and self.params else None
        return np.zeros(self.d) if mu is None else mu

    def _families(self) -> list[str]:
        return list(getattr(self, "family_x_list", None) or [self.family_x] * self.d)

    # ---- hooks: eta_x -> eta_x + mu -----------------------------------------------------------------
    def _mean_function_x(self, eta_x):
        return super()._mean_function_x(np.asarray(eta_x) + self._mu())

    def _variance_function_x(self, eta_x):
        return super()._variance_function_x(np.asarray(eta_x) + self._mu())

    # ---- M-step -------------------------------------------------------------------------------------
    def _all_gaussian_x(self) -> bool:
        return all(f == "gaussian" for f in self._families())

    def _x_weights(self, sigma) -> np.ndarray:
        """Score weights 1/sigma_c^2 for Gaussian columns in the mixed (Adam) path, else 1 (as the parents)."""
        if hasattr(self, "_x_weight_vector") and not self._all_gaussian_x():
            return self._x_weight_vector(sigma)
        return np.ones(self.d)

    def calc_F(self, X, Z_samples):
        if not self.estimate_mu:
            return super().calc_F(X, Z_samples)
        mu, F = self._calc_mu_F(X, Z_samples)
        self.params["mu"] = mu
        return F

    def _calc_mu_F(self, X, Z_samples):
        n, k, L = Z_samples.shape
        if self._all_gaussian_x():
            XZ = np.zeros((self.d, k + 1))
            ZZ = np.zeros((k + 1, k + 1))
            for s in range(L):
                Zt = np.hstack([np.ones((n, 1)), Z_samples[:, :, s]])
                XZ += X.T @ Zt
                ZZ += Zt.T @ Zt
            try:
                B = XZ @ np.linalg.inv(ZZ)
            except np.linalg.LinAlgError:
                B = XZ @ np.linalg.pinv(ZZ)
            return B[:, 0].copy(), B[:, 1:].copy()
        return self._calc_mu_F_adam(X, Z_samples)

    def _calc_mu_F_adam(self, X, Z_samples, max_iter=50, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8,
                        tol=1e-6):
        """The parent's Adam (same constants and stopping rule) on P = [mu | F], shape (d, k+1)."""
        n, k, L = Z_samples.shape
        wvec = self._x_weights(self.params["sigma"])
        P = np.hstack([self.params["mu"].reshape(-1, 1), self.params["F"]]).astype(float)
        m = np.zeros_like(P)
        v = np.zeros_like(P)
        for t in range(1, max_iter + 1):
            grad = np.zeros_like(P)
            for s in range(L):
                Zt = np.hstack([np.ones((n, 1)), Z_samples[:, :, s]])
                eta = Zt @ P.T                                   # mu + Z F^T
                resid = (X - self._raw_mean_x(eta)) * wvec[None, :]
                grad += resid.T @ Zt
            grad /= L
            g = -grad
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * g ** 2
            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)
            P_new = P - lr * m_hat / (np.sqrt(v_hat) + eps)
            if np.max(np.abs(P_new - P)) < tol:
                P = P_new
                break
            P = P_new
        return P[:, 0].copy(), P[:, 1:].copy()

    def _raw_mean_x(self, eta_full):
        """Mean function of the parent class at a FULL natural parameter (mu already included)."""
        return super(_InterceptXMixin, self)._mean_function_x(eta_full)

    def calc_sigma(self, X, Z_samples, F):
        if not self.estimate_mu:
            return super().calc_sigma(X, Z_samples, F)
        n, k, L = Z_samples.shape
        mu = self.params["mu"]
        fams = self._families()
        g = np.array([c for c, f in enumerate(fams) if f == "gaussian"], dtype=int)
        if self._all_gaussian_x():
            sigma_sum = np.zeros((self.d, self.d))
            for s in range(L):
                resid = X - mu[None, :] - Z_samples[:, :, s] @ F.T
                sigma_sum += resid.T @ resid
            sigma = sigma_sum / (L * n)
            sigma = np.diag(np.diag(sigma))
            return np.maximum(sigma, 1e-6 * np.eye(self.d))     # same floor as the parent
        diag = np.ones(self.d)
        if len(g):
            ss = np.zeros(len(g))
            for s in range(L):
                resid = X[:, g] - mu[None, g] - (Z_samples[:, :, s] @ F.T)[:, g]
                ss += np.mean(resid ** 2, axis=0)
            diag[g] = np.maximum(ss / L, 1e-6)
        return np.diag(diag)


class DualExpFamLSMInterceptConsistent(_InterceptXMixin, DualExpFamLSMConsistent):
    """Scalar X family + intercept mu_x (objective-consistent numerics)."""

    def __init__(self, n, d, k, L=10, family_x="gaussian", family_y="bernoulli", sigma_y=1.0,
                 train_mask=None, estimate_mu=False, mu_init=None):
        super().__init__(n=n, d=d, k=k, L=L, family_x=family_x, family_y=family_y, sigma_y=sigma_y,
                         train_mask=train_mask)
        self._setup_intercept(estimate_mu, mu_init)

    def calc_log_likelihood_X(self, X, Z_samples, F):
        _, _, L = Z_samples.shape
        mu = self._mu()
        ll = 0.0
        for sample in range(L):
            eta_x = Z_samples[:, :, sample] @ F.T + mu
            if self.family_x == "gaussian":
                sigma_diag = np.maximum(np.diag(self.params["sigma"]), 1e-8)
                resid = X - eta_x
                ln_p = (-0.5 * resid ** 2 / sigma_diag - 0.5 * np.log(sigma_diag)
                        - 0.5 * np.log(2.0 * np.pi))
            elif self.family_x == "bernoulli":
                ln_p = bernoulli_log_likelihood(X, eta_x)
            else:
                ln_p = poisson_log_likelihood(X, eta_x)
            ll += float(np.sum(ln_p))
        return ll / L

    def __repr__(self):
        return (f"DualExpFamLSMInterceptConsistent(n={self.n}, d={self.d}, k={self.k}, "
                f"family_x='{self.family_x}', family_y='{self.family}', estimate_mu={self.estimate_mu})")


class DualExpFamLSMPerColumnInterceptConsistent(_InterceptXMixin, DualExpFamLSMPerColumnConsistent):
    """Per-column X families + intercept mu_x (formal model, verified on synthetic data only; objective-consistent numerics)."""

    def __init__(self, n, d, k, L=10, family_x_list=None, family_y="bernoulli", sigma_y=1.0,
                 train_mask=None, estimate_mu=False, mu_init=None):
        super().__init__(n=n, d=d, k=k, L=L, family_x_list=family_x_list, family_y=family_y,
                         sigma_y=sigma_y, train_mask=train_mask)
        self._setup_intercept(estimate_mu, mu_init)

    def calc_log_likelihood_X(self, X, Z_samples, F):
        _, _, L = Z_samples.shape
        mu = self._mu()
        sigma = self.params["sigma"]
        g, b, p = self._col_idx["gaussian"], self._col_idx["bernoulli"], self._col_idx["poisson"]
        ll = 0.0
        for sample in range(L):
            eta_x = Z_samples[:, :, sample] @ F.T + mu
            if len(g):
                variance = np.maximum(np.diag(sigma)[g], 1e-8)
                resid = X[:, g] - eta_x[:, g]
                ll += float(np.sum(-0.5 * resid ** 2 / variance - 0.5 * np.log(variance)
                                   - 0.5 * np.log(2.0 * np.pi)))
            if len(b):
                ll += float(np.sum(bernoulli_log_likelihood(X[:, b], eta_x[:, b])))
            if len(p):
                ll += float(np.sum(poisson_log_likelihood(X[:, p], eta_x[:, p])))
        return ll / L

    def __repr__(self):
        counts = {f: len(idx) for f, idx in self._col_idx.items() if len(idx)}
        return (f"DualExpFamLSMPerColumnInterceptConsistent(n={self.n}, d={self.d}, k={self.k}, "
                f"family_x_cols={counts}, family_y='{self.family}', estimate_mu={self.estimate_mu})")
