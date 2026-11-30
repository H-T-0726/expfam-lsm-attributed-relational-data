"""AF9: element-wise X observation mask for the generic per-column model,
the masked Hard-Q selector, and a masked Laplace predictive for held-out X.

Lineage: E-consistent per-column + PR #129 generic model (experimental
prototype; not adoptable for the manuscript).  Adopted equations (no extra
1/2).  Nothing in the parent classes is changed; this module subclasses them.

Mathematics (M_X = x_mask, 1 = the entry is observed for training)
------------------------------------------------------------------
Observed-data complete log density at fixed theta = {F, sigma, w0, w}:

    Phi(Z) = sum_i log N(z_i; 0, var_z I)
           + sum_{(i,l): M_il = 1} log p_{c_l}(x_il | eta_il = f_l^T z_i)
           + sum_{i<j: pair observed} log p_Y(y_ij | w0 + w z_i^T z_j)

Held-out entries (M_il = 0) are absent from the likelihood: they are NOT
zero-filled observations.  Every X-dependent term of the MCEM is masked:

    E-step gradient   sum_l M_il (T(x_il) - A'_l(eta_il)) / phi_l f_l
    E-step precision  sum_l M_il A''_l(eta_il) / phi_l f_l f_l^T
    M-step loading    sum_i M_il (T(x_il) - A'_l(eta_il)) / phi_l z_i
    Gaussian variance sigma_l^2 = mean over observed rows of (x - eta)^2
    X log-likelihood  sum over observed entries only (base measure included)

The model never reads a held-out value: every method first replaces the
held-out entries with 0 (``_xw``), so a held-out value cannot reach any
number (pinned by the canary tests).

Held-out predictive (log score of a proper pmf / density):

    log p(x_il | X_obs, Y_obs, theta-hat)
        ~= log (1/S) sum_s p_{c_l}(x_il | f_l^T z_i^(s)),
    z_i^(s) ~ N(z_hat_i, [H^{-1}]_ii)  (marginal of the joint Laplace
    approximation N(Z_hat, H^{-1}) of p(Z | X_obs, Y_obs, theta-hat)).

theta is plugged in (not integrated).  Both count candidates are proper pmfs
on the same support {0, 1, 2, ...}, so their held-out log scores are directly
comparable (a proper scoring rule), unlike in-sample Q values built on
different approximate posteriors.
"""

from __future__ import annotations

import json
import math
from functools import partial
from typing import Any

import numpy as np
from scipy.special import logsumexp

from family_specs import GaussianSpec, NotEvaluable
from family_selection_multisupport import (
    ColumnGateMS, SelectorStop, loading_digest, score_candidate, select_column,
    support_group_of)
from model_dual_expfam_generic import (
    DualExpFamLSMGeneric, informed_init, run_em_generic)

AF9_XMASK_VERSION = "af9-xmask-v1"


# --------------------------------------------------------------------------
# masked model
# --------------------------------------------------------------------------

class DualExpFamLSMGenericXMasked(DualExpFamLSMGeneric):
    """Generic per-column model with an element-wise X observation mask."""

    def __init__(self, n, d, k, L=10, *, column_specs, family_y="bernoulli",
                 sigma_y=1.0, train_mask=None, x_mask=None):
        if x_mask is None:
            raise ValueError("x_mask is required (use all-True for no mask)")
        xm = np.asarray(x_mask, dtype=bool)
        if xm.shape != (n, d):
            raise ValueError(f"x_mask shape {xm.shape} != ({n}, {d})")
        if np.any(xm.sum(axis=0) == 0):
            raise ValueError("an X column has no observed entry")
        self.x_mask = xm.copy()
        self._xm_f = xm.astype(np.float64)
        self._xw_src = None
        self._xw_val = None
        super().__init__(n=n, d=d, k=k, L=L, column_specs=column_specs,
                         family_y=family_y, sigma_y=sigma_y,
                         train_mask=train_mask)

    # held-out entries -> 0 before anything reads X
    def _xw(self, X):
        if self._xw_src is X and self._xw_val is not None:
            return self._xw_val
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.shape != self.x_mask.shape:
            raise ValueError("X shape does not match x_mask")
        self._xw_val = np.where(self.x_mask, Xa, 0.0)
        self._xw_src = X
        return self._xw_val

    def sufficient_statistics(self, X):
        return super().sufficient_statistics(self._xw(X))

    # ---- E-step ------------------------------------------------------
    def _calc_gradient(self, X, Y, Z, F, sigma, var_z, w0, w, i):
        z_i = Z[i, :]
        t_i = self.sufficient_statistics(X)[i, :]
        term1 = -(1.0 / var_z) * z_i
        eta_x_i = F @ z_i
        residual_x = (t_i - self._mean_function_x(eta_x_i)) * self._xm_f[i, :]
        term2 = F.T @ (residual_x * self._x_weight_vector(sigma))
        eta_y = w0 + w * (Z @ z_i)
        mu_y = self._mean_function(eta_y)
        residual_y = self._y_score_estep(Y[i, :], mu_y) * self._mask_f[i, :]
        term3 = w * (Z.T @ residual_y)
        return -(term1 + term2 + term3)

    def _calc_precision_matrix(self, Z, F, sigma, var_z, w0, w, i):
        z_i = Z[i, :]
        k = Z.shape[1]
        term1 = (1.0 / var_z) * np.eye(k)
        eta_x_i = F @ z_i
        curv = (self._variance_function_x(eta_x_i) * self._x_weight_vector(sigma)
                * self._xm_f[i, :])
        term2 = F.T @ (F * curv[:, None])
        eta_y = w0 + w * (Z @ z_i)
        var_y = self._variance_function(eta_y) * self._mask_f[i, :]
        term3 = (w ** 2) * (Z.T @ np.diag(var_y) @ Z)      # parent's expression (bitwise)
        return term1 + term2 + term3

    # ---- M-step ------------------------------------------------------
    def calc_F(self, X, Z_samples):
        if self._all_gaussian:
            raise NotImplementedError("AF9 masked model: all-Gaussian closed form "
                                      "is not masked (not used in AF9)")
        return self._calc_F_adam_weighted(X, Z_samples)

    def _calc_F_adam_weighted(self, X, Z_samples, max_iter=50, lr=0.01,
                              beta1=0.9, beta2=0.999, eps=1e-8, tol=1e-6):
        n, k, L = Z_samples.shape
        TX = self.sufficient_statistics(X)
        F = self.params["F"].copy()
        sigma = self.params["sigma"]
        wvec = self._x_weight_vector(sigma)
        m = np.zeros_like(F)
        v = np.zeros_like(F)
        for t in range(1, max_iter + 1):
            grad = np.zeros_like(F)
            for l in range(L):
                Z_l = Z_samples[:, :, l]
                eta_x = Z_l @ F.T
                residual = ((TX - self._mean_function_x(eta_x)) * wvec[None, :]
                            * self._xm_f)
                grad += residual.T @ Z_l
            grad /= L
            g = -grad
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * g ** 2
            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)
            F_new = F - lr * m_hat / (np.sqrt(v_hat) + eps)
            if np.max(np.abs(F_new - F)) < tol:
                return F_new
            F = F_new
        return F

    def calc_sigma(self, X, Z_samples, F):
        n, k, L = Z_samples.shape
        Xw = self._xw(X)
        sigma_diag = np.ones(self.d)
        g = self._col_idx["gaussian"]
        if len(g):
            mg = self._xm_f[:, g]
            ss = np.zeros(len(g))
            for l in range(L):
                resid = Xw[:, g] - (Z_samples[:, :, l] @ F.T)[:, g]
                ss += np.sum(mg * resid ** 2, axis=0) / mg.sum(axis=0)
            sigma_diag[g] = np.maximum(ss / L, 1e-6)
        return np.diag(sigma_diag)

    def calc_log_likelihood_X(self, X, Z_samples, F):
        _, _, L = Z_samples.shape
        Xw = self._xw(X)
        sigma = self.params["sigma"]
        ll = 0.0
        for sample in range(L):
            eta_x = Z_samples[:, :, sample] @ F.T
            for spec, idx in self._spec_groups:
                mk = self._xm_f[:, idx]
                if isinstance(spec, GaussianSpec):
                    variance = np.maximum(np.diag(sigma)[idx], 1e-8)
                    resid = Xw[:, idx] - eta_x[:, idx]
                    lp = (-0.5 * resid ** 2 / variance - 0.5 * np.log(variance)
                          - 0.5 * np.log(2.0 * np.pi))
                else:
                    lp = spec.log_prob(Xw[:, idx], eta_x[:, idx])
                ll += float(np.sum(lp * mk))
        return ll / L


def masked_factory(x_mask):
    return partial(DualExpFamLSMGenericXMasked, x_mask=np.asarray(x_mask, bool))


def run_em_xmasked(X, Y, *, column_specs, x_mask, family_y="bernoulli", k, L=5,
                   num_iter=8, seed, newton_alpha=0.5, train_mask=None):
    """``run_em_generic`` (unchanged loop) with the masked model."""
    return run_em_generic(X, Y, column_specs=list(column_specs), family_y=family_y,
                          k=k, L=L, num_iter=num_iter, seed=seed,
                          newton_alpha=newton_alpha, compute_strict_Q=True,
                          model_factory=masked_factory(x_mask),
                          train_mask=train_mask)


# --------------------------------------------------------------------------
# masked Hard-Q (the AF2 hybrid selector restricted to observed entries)
# --------------------------------------------------------------------------

def gate_columns_masked(X, x_mask, registry, priority) -> list[ColumnGateMS]:
    gates = []
    for col in range(X.shape[1]):
        x = np.asarray(X, float)[np.asarray(x_mask, bool)[:, col], col]
        group = support_group_of(x)
        cands = tuple(priority[group])
        adm = tuple(c for c in cands if registry[c].in_support(x))
        inadm = tuple(c for c in cands if c not in adm)
        gates.append(ColumnGateMS(col, group, cands, adm, inadm))
    return gates


def score_columns_masked(X, x_mask, Z_samples, gates, registry, loading_inits, route):
    out = []
    for g in gates:
        obs = np.asarray(x_mask, bool)[:, g.column]
        x = np.asarray(X, float)[obs, g.column]
        Zs = Z_samples[obs]
        recs = [score_candidate(x, Zs, registry[c], loading_inits[g.column], g.column,
                                route=route) for c in g.admissible]
        out.append(select_column(recs, g.group_candidates))
    return out


class FamilySelectingXMasked(DualExpFamLSMGenericXMasked):
    """``FamilySelectingGenericLSM`` with observed-entry candidate scoring."""

    def __init__(self, *, gates, registry, route, **kwargs):
        super().__init__(**kwargs)
        self.gates = list(gates)
        self.registry = registry
        self.route = route
        self.selection_trace: list[dict[str, Any]] = []
        self.last_selections = []
        self._iteration = 0

    def calc_F(self, X, Z_samples):
        self._iteration += 1
        loadings = self.params["F"]
        amb = [g for g in self.gates if g.is_ambiguous]
        selections = score_columns_masked(self._xw(X), self.x_mask, Z_samples, amb,
                                          self.registry, loadings, self.route)
        specs = list(self.column_specs)
        winners = {}
        for g, sel in zip(amb, selections):
            row = {"iteration": self._iteration, "column": g.column,
                   "previous_candidate": specs[g.column].candidate_model,
                   "status": sel.status}
            if sel.status != "SELECTED":
                row["failure_reason"] = sel.failure_reason
                self.selection_trace.append(row)
                raise SelectorStop(f"exploration iteration {self._iteration}, "
                                   f"column {g.column}: {sel.failure_reason}")
            winner = [r for r in sel.records if r.candidate_model == sel.selected][0]
            winners[g.column] = winner
            specs[g.column] = self.registry[sel.selected]
            row.update({
                "selected_candidate": sel.selected, "runner_up": sel.runner_up,
                "changed": sel.selected != row["previous_candidate"],
                "margin_neg2": sel.margin_neg2,
                "all_candidates_converged": all(r.converged for r in sel.records),
                "max_candidate_grad_inf": max(r.gradient_inf for r in sel.records),
                "candidate_scores_json": json.dumps(
                    {r.candidate_model: r.score for r in sel.records}),
                "n_obs": int(sel.records[0].n_obs),
                "selected_loading_sha256": loading_digest(winner.loading)})
            self.selection_trace.append(row)
        self.last_selections = selections
        self.reassign_specs(specs)
        F = np.array(DualExpFamLSMGenericXMasked.calc_F(self, X, Z_samples),
                     dtype=np.float64, copy=True)
        for col, winner in winners.items():
            F[col, :] = winner.loading
        return F


def run_hard_q_xmasked(X, Y, *, x_mask, k, registry, priority, start="START_FIRST",
                       L=5, exploration_num_iter=8, refit_num_iter=8, search_seed,
                       refit_seed, newton_alpha=0.5, route, train_mask,
                       family_y="bernoulli") -> dict[str, Any]:
    """AF2 hybrid (exploration with A-type updates, then a fixed refit),
    every X term restricted to observed entries.  Statement order follows
    ``run_generic_exploration`` / ``run_generic_hybrid``."""
    from family_selection_multisupport import start_assignment
    n, d = X.shape
    gates = gate_columns_masked(X, x_mask, registry, priority)
    init = start_assignment(gates, start)
    rng = np.random.default_rng(search_seed)
    model = FamilySelectingXMasked(
        gates=gates, registry=registry, route=route, n=n, d=d, k=k,
        L=L, column_specs=[registry[c] for c in init], family_y=family_y,
        train_mask=train_mask, x_mask=x_mask)
    model.initialize_params(true_params=None, seed=search_seed)
    informed_init(model, Y, family_y)
    Z = model.params["Z"].copy()
    F = model.params["F"].copy()
    sigma = model.params["sigma"].copy()
    w0 = float(model.params["w0"])
    w = float(model.params["w"])
    for iteration in range(1, exploration_num_iter + 1):
        Z_samples = np.zeros((n, k, L))
        for sample in range(L):
            model.params.update(dict(Z=Z.copy(), F=F, sigma=sigma, w0=w0, w=w))
            Z_new = model.calc_eta_newton(X, Y, rng=rng, max_iter=10, alpha=newton_alpha)
            Z_samples[:, :, sample] = Z_new
            Z = Z_new.copy()
        if not np.all(np.isfinite(Z_samples)):
            raise SelectorStop(f"exploration E-step non-finite at iteration {iteration}")
        Z_samples = model.scale_Z(Z_samples)
        Z = Z_samples[:, :, -1].copy()
        F = model.calc_F(X, Z_samples)
        sigma = model.calc_sigma(X, Z_samples, F)
        w0 = float(model.calc_w0(Y, Z_samples, w0, w, max_iter=50))
        w = float(model.calc_w(Y, Z_samples, w0, w, max_iter=50))
    selected = model.candidate_models()
    refit = run_em_xmasked(X, Y, column_specs=[registry[c] for c in selected],
                           x_mask=x_mask, family_y=family_y, k=k, L=L,
                           num_iter=refit_num_iter, seed=refit_seed,
                           newton_alpha=newton_alpha, train_mask=train_mask)
    return {"gates": gates, "start_models": init, "selected_models": selected,
            "selection_trace": list(model.selection_trace),
            "exploration_estep_backtracks": int(model.estep_backtracks),
            "refit": refit}


# --------------------------------------------------------------------------
# masked log joint, gradient, negative Hessian (Bernoulli Y)
# --------------------------------------------------------------------------

def _theta(model):
    p = model.params
    return (np.asarray(p["F"], float), np.asarray(p["sigma"], float),
            float(p["w0"]), float(p["w"]), float(p["var_z"]))


def _x_terms(model, X, Z):
    """Per-entry (log p, score/phi, curvature/phi), each multiplied by M_X."""
    F, sigma, _, _, _ = _theta(model)
    Xw = model._xw(X)
    eta = Z @ F.T
    n, d = eta.shape
    lp = np.zeros((n, d))
    sc = np.zeros((n, d))
    cv = np.zeros((n, d))
    for spec, idx in model._spec_groups:
        if isinstance(spec, GaussianSpec):
            v = np.maximum(np.diag(sigma)[idx], 1e-8)
            r = Xw[:, idx] - eta[:, idx]
            lp[:, idx] = -0.5 * r ** 2 / v - 0.5 * np.log(2.0 * np.pi * v)
            sc[:, idx] = r / v
            cv[:, idx] = 1.0 / v
        else:
            lp[:, idx] = spec.log_prob(Xw[:, idx], eta[:, idx])
            sc[:, idx] = spec.sufficient_statistic(Xw[:, idx]) - spec.mean_statistic(eta[:, idx])
            cv[:, idx] = spec.variance_statistic(eta[:, idx])
    m = model._xm_f
    return lp * m, sc * m, cv * m


def _y_terms(model, Y, Z):
    if model.family != "bernoulli":
        raise NotImplementedError("AF9 masked Laplace: Bernoulli Y only")
    _, _, w0, w, _ = _theta(model)
    eta = w0 + w * (Z @ Z.T)
    mk = model._mask_f
    lp = (Y * eta - np.logaddexp(0.0, eta)) * mk
    p = 1.0 / (1.0 + np.exp(-eta))
    return lp, (Y - p) * mk, p * (1.0 - p) * mk


def log_joint(model, X, Y, Z) -> float:
    F, sigma, w0, w, var_z = _theta(model)
    n, k = Z.shape
    lpx, _, _ = _x_terms(model, X, Z)
    lpy, _, _ = _y_terms(model, Y, Z)
    val = (-(n * k / 2.0) * math.log(2.0 * math.pi * var_z) - np.sum(Z ** 2) / (2.0 * var_z)
           + float(np.sum(lpx)) + 0.5 * float(np.sum(lpy)))      # lpy symmetric, diag 0
    if not math.isfinite(val):
        raise FloatingPointError("masked log joint is not finite")
    return float(val)


def gradient(model, X, Y, Z) -> np.ndarray:
    F, _, _, w, var_z = _theta(model)
    _, sx, _ = _x_terms(model, X, Z)
    _, ry, _ = _y_terms(model, Y, Z)
    return -Z / var_z + sx @ F + w * (ry @ Z)


def negative_hessian(model, X, Y, Z) -> np.ndarray:
    F, _, _, w, var_z = _theta(model)
    _, _, cx = _x_terms(model, X, Z)
    _, ry, cy = _y_terms(model, Y, Z)
    n, k = Z.shape
    blocks = (w * w) * cy[:, :, None, None] * Z[None, :, :, None] * Z[:, None, None, :]
    blocks -= w * ry[:, :, None, None] * np.eye(k)[None, None]
    diag = (np.eye(k)[None] / var_z + np.einsum("la,il,lb->iab", F, cx, F)
            + (w * w) * np.einsum("ij,ja,jb->iab", cy, Z, Z))
    idx = np.arange(n)
    blocks[idx, idx] = diag
    return blocks.transpose(0, 2, 1, 3).reshape(n * k, n * k)


def find_mode(model, X, Y, Z0, *, grad_tol=1e-6, max_iter=200):
    """Damped full Newton on the masked log joint (monotone ascent)."""
    Z = np.array(Z0, float, copy=True)
    n, k = Z.shape
    value = log_joint(model, X, Y, Z)
    it = 0
    for it in range(1, max_iter + 1):
        g = gradient(model, X, Y, Z)
        if float(np.max(np.abs(g))) <= grad_tol:
            it -= 1
            break
        H = negative_hessian(model, X, Y, Z)
        try:
            step = np.linalg.solve(H, g.ravel())
            if float(step @ g.ravel()) <= 0.0:
                raise np.linalg.LinAlgError("not an ascent direction")
        except np.linalg.LinAlgError:
            step = g.ravel().copy()
        step = step.reshape(n, k)
        alpha = 1.0
        moved = False
        while alpha > 1e-12:
            trial = Z + alpha * step
            try:
                tv = log_joint(model, X, Y, trial)
            except (FloatingPointError, NotEvaluable):
                tv = -math.inf
            if tv >= value:
                Z, value, moved = trial, tv, True
                break
            alpha *= 0.5
        if not moved:
            break
    g = gradient(model, X, Y, Z)
    H = negative_hessian(model, X, Y, Z)
    H = 0.5 * (H + H.T)
    eig = np.linalg.eigvalsh(H)
    g_inf = float(np.max(np.abs(g)))
    if g_inf > grad_tol:
        status = "NOT_STATIONARY"
    elif eig[0] <= 0.0:
        status = "HESSIAN_NOT_PD"
    else:
        status = "OK"
    return {"Z_hat": Z, "H": H, "status": status, "grad_inf": g_inf,
            "min_eig_H": float(eig[0]), "iterations": int(it), "log_joint": value}


# --------------------------------------------------------------------------
# held-out predictive
# --------------------------------------------------------------------------

def _entry_logp(model, j, x, eta):
    spec = model.column_specs[j]
    if isinstance(spec, GaussianSpec):
        v = max(float(np.diag(model.params["sigma"])[j]), 1e-8)
        return -0.5 * (x - eta) ** 2 / v - 0.5 * np.log(2.0 * np.pi * v)
    return spec.log_prob(np.full_like(eta, float(x)), eta)


def heldout_predictive(model, X, mode, entries, eps_by_row: dict[int, np.ndarray]):
    """Laplace-marginal predictive and plug-in log score for held-out entries.

    entries: iterable of (i, j).  eps_by_row[i]: (S, K) standard normals shared
    by every model scored on the same split (common random numbers).
    Returns one dict per entry.
    """
    if mode["status"] not in ("OK", "NOT_STATIONARY") or mode["min_eig_H"] <= 0.0:
        raise FloatingPointError(f"predictive needs a PD Hessian (status {mode['status']})")
    F = np.asarray(model.params["F"], float)
    Zh = mode["Z_hat"]
    n, k = Zh.shape
    Sigma = np.linalg.inv(mode["H"])
    out = []
    for (i, j) in entries:
        S_ii = Sigma[i * k:(i + 1) * k, i * k:(i + 1) * k]
        S_ii = 0.5 * (S_ii + S_ii.T)
        Lc = np.linalg.cholesky(S_ii)
        draws = Zh[i][None, :] + eps_by_row[i] @ Lc.T
        eta_s = draws @ F[j]
        x = float(X[i, j])
        lps = _entry_logp(model, j, x, eta_s)
        S = lps.size
        lpd = float(logsumexp(lps) - math.log(S))
        w = np.exp(lps - lps.max())
        mc_var = float(np.var(w, ddof=1) / (S * np.mean(w) ** 2))   # delta method
        plug = float(_entry_logp(model, j, x, np.array([Zh[i] @ F[j]]))[0])
        if not (math.isfinite(lpd) and math.isfinite(plug)):
            raise FloatingPointError(f"non-finite predictive at ({i},{j})")
        out.append({"i": int(i), "j": int(j), "x": x, "lpd": lpd, "lpd_mc_var": mc_var,
                    "plugin_logp": plug, "eta_hat": float(Zh[i] @ F[j])})
    return out


# --------------------------------------------------------------------------
# X split
# --------------------------------------------------------------------------

def make_x_split(n, d, seed, *, test_per_col, count_cols, n_folds):
    """Per column: ``test_per_col`` random rows -> test; for count columns the
    remaining rows are cut into ``n_folds`` equal validation folds.

    Returns (test_mask (n,d) bool, fold_id (n,d) int: fold index for count
    columns' non-test entries, -1 otherwise)."""
    rng = np.random.default_rng(seed)
    test = np.zeros((n, d), bool)
    fold = np.full((n, d), -1, int)
    for j in range(d):
        perm = rng.permutation(n)
        test[perm[:test_per_col], j] = True
        if j in count_cols:
            rest = perm[test_per_col:]
            if len(rest) % n_folds:
                raise ValueError("non-test rows not divisible by n_folds")
            for f, part in enumerate(np.split(rest, n_folds)):
                fold[part, j] = f
    return test, fold


__all__ = ["AF9_XMASK_VERSION", "DualExpFamLSMGenericXMasked", "masked_factory",
           "run_em_xmasked", "gate_columns_masked", "score_columns_masked",
           "FamilySelectingXMasked", "run_hard_q_xmasked", "log_joint", "gradient",
           "negative_hessian", "find_mode", "heldout_predictive", "make_x_split"]
