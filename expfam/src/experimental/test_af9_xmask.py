"""Unit tests for AF9 (af9_xmask): X mask, leakage canaries, derivatives,
predictive normalisation, split, and regression to the unmasked code.

Run from the repository root:
    python -m pytest -q expfam/src/experimental/test_af9_xmask.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import af9_xmask as ax                                                   # noqa: E402
from data_generator_multisupport import generate_multisupport_data      # noqa: E402
from family_selection_multisupport import (ROUTE_TRUST_EXACT,           # noqa: E402
                                           run_generic_hybrid)
from family_specs import GROUP_COUNT, PRIMARY_PRIORITY, build_primary_registry  # noqa: E402
from model_dual_expfam_generic import calc_Q_strict_generic, run_em_generic  # noqa: E402

TRUE = ["gaussian"] * 3 + ["poisson"] * 3 + ["cmp_nu2p0"] * 3
TAU = [1.0] * 3 + [2.0] * 6
N, K = 30, 3


def _reg():
    reg = build_primary_registry()
    prio = {g: tuple(v) for g, v in PRIMARY_PRIORITY.items()}
    prio[GROUP_COUNT] = ("poisson", "cmp_nu2p0")
    return reg, prio


@pytest.fixture(scope="module")
def data():
    reg, prio = _reg()
    ds = generate_multisupport_data(n=N, k=K, seed=777001, column_specs=[reg[m] for m in TRUE],
                                    tau=TAU, w0=-1.0, w=1.0)
    rng = np.random.default_rng(777002)
    ymask = rng.random((N, N)) < 0.5
    ymask = np.triu(ymask, 1)
    ymask = ymask | ymask.T
    test, fold = ax.make_x_split(N, 9, 777003, test_per_col=6, count_cols=range(3, 9), n_folds=3)
    xmask = ~test & ~(fold == 0)
    return ds, reg, prio, ymask, xmask, test, fold


def _fit(X, Y, xmask, ymask, assign, reg, iters=2, seed=5):
    return ax.run_em_xmasked(X, Y, column_specs=[reg[c] for c in assign], x_mask=xmask, k=K, L=3,
                             num_iter=iters, seed=seed, train_mask=ymask)


# ---------------------------------------------------------------- regression
def test_full_mask_equals_unmasked_generic(data):
    ds, reg, _, ymask, _, _, _ = data
    full = np.ones((N, 9), bool)
    a = _fit(ds.X, ds.Y, full, ymask, TRUE, reg)
    b = run_em_generic(ds.X, ds.Y, column_specs=[reg[c] for c in TRUE], family_y="bernoulli",
                       k=K, L=3, num_iter=2, seed=5, train_mask=ymask)
    assert np.array_equal(a["Z_samples"], b["Z_samples"])
    assert np.array_equal(a["F"], b["F"])
    assert np.array_equal(a["sigma"], b["sigma"])
    assert a["Q_strict"] == pytest.approx(b["Q_strict"], abs=1e-9)


def test_full_mask_hard_q_equals_af2_hybrid(data):
    ds, reg, prio, ymask, _, _, _ = data
    full = np.ones((N, 9), bool)
    a = ax.run_hard_q_xmasked(ds.X, ds.Y, x_mask=full, k=K, registry=reg, priority=prio, L=3,
                              exploration_num_iter=2, refit_num_iter=2, search_seed=11,
                              refit_seed=12, route=ROUTE_TRUST_EXACT, train_mask=ymask)
    b = run_generic_hybrid(ds.X, ds.Y, k=K, registry=reg, priority=prio, start="START_FIRST",
                           L=3, exploration_num_iter=2, refit_num_iter=2, search_seed=11,
                           refit_seed=12, route=ROUTE_TRUST_EXACT, train_mask=ymask)
    assert a["selected_models"] == b["exploration"]["selected_models"]
    sa = [t["candidate_scores_json"] for t in a["selection_trace"]]
    sb = [t["candidate_scores_json"] for t in b["exploration"]["selection_trace"]]
    assert sa == sb
    assert np.array_equal(a["refit"]["Z_samples"], b["refit"]["Z_samples"])


# ---------------------------------------------------------------- leakage canaries
@pytest.mark.parametrize("canary", ["nan", "large"])
def test_heldout_values_never_reach_fit(data, canary):
    ds, reg, prio, ymask, xmask, _, _ = data
    Xc = ds.X.copy()
    if canary == "nan":
        Xc[~xmask] = np.nan
    else:
        Xc[~xmask] = 997.0
    a = _fit(ds.X, ds.Y, xmask, ymask, TRUE, reg)
    b = _fit(Xc, ds.Y, xmask, ymask, TRUE, reg)
    for key in ("Z_samples", "F", "sigma"):
        assert np.array_equal(a[key], b[key]), key
    assert a["Q_strict"] == b["Q_strict"]
    ha = ax.run_hard_q_xmasked(ds.X, ds.Y, x_mask=xmask, k=K, registry=reg, priority=prio, L=3,
                               exploration_num_iter=2, refit_num_iter=1, search_seed=3,
                               refit_seed=4, route=ROUTE_TRUST_EXACT, train_mask=ymask)
    hb = ax.run_hard_q_xmasked(Xc, ds.Y, x_mask=xmask, k=K, registry=reg, priority=prio, L=3,
                               exploration_num_iter=2, refit_num_iter=1, search_seed=3,
                               refit_seed=4, route=ROUTE_TRUST_EXACT, train_mask=ymask)
    assert ha["selected_models"] == hb["selected_models"]
    assert [t["candidate_scores_json"] for t in ha["selection_trace"]] == \
           [t["candidate_scores_json"] for t in hb["selection_trace"]]
    ma = ax.find_mode(a["model"], ds.X, ds.Y, a["Z_samples"][:, :, -1])
    mb = ax.find_mode(b["model"], Xc, ds.Y, b["Z_samples"][:, :, -1])
    assert np.array_equal(ma["Z_hat"], mb["Z_hat"])


def test_mask_changes_fit(data):
    """Sanity: the mask is actually applied (a different mask gives a different fit)."""
    ds, reg, _, ymask, xmask, _, _ = data
    a = _fit(ds.X, ds.Y, xmask, ymask, TRUE, reg)
    b = _fit(ds.X, ds.Y, np.ones_like(xmask), ymask, TRUE, reg)
    assert not np.array_equal(a["F"], b["F"])


# ---------------------------------------------------------------- derivatives
@pytest.fixture(scope="module")
def fitted(data):
    ds, reg, _, ymask, xmask, _, _ = data
    res = _fit(ds.X, ds.Y, xmask, ymask, TRUE, reg)
    return res["model"], ds, xmask, ymask, res


def test_log_joint_equals_strict_q_L1(fitted):
    model, ds, _, _, res = fitted
    Z = res["Z_samples"][:, :, -1]
    p = model.params
    q = calc_Q_strict_generic(ds.X, ds.Y, Z[:, :, None], p["F"], p["sigma"], p["var_z"],
                              p["w0"], p["w"], model)
    assert ax.log_joint(model, ds.X, ds.Y, Z) == pytest.approx(q, rel=1e-12, abs=1e-9)


def test_masked_x_loglik_is_sum_over_observed(fitted):
    model, ds, xmask, _, res = fitted
    Z = res["Z_samples"][:, :, -1]
    F = model.params["F"]
    eta = Z @ F.T
    tot = 0.0
    for j, spec in enumerate(model.column_specs):
        obs = xmask[:, j]
        if j < 3:
            v = model.params["sigma"][j, j]
            r = ds.X[obs, j] - eta[obs, j]
            tot += np.sum(-0.5 * r ** 2 / v - 0.5 * np.log(2 * np.pi * v))
        else:
            tot += np.sum(spec.log_prob(ds.X[obs, j], eta[obs, j]))
    assert model.calc_log_likelihood_X(ds.X, Z[:, :, None], F) == pytest.approx(tot, rel=1e-12)


def test_gradient_and_hessian_fd(fitted):
    model, ds, _, _, res = fitted
    Z = res["Z_samples"][:, :, -1].copy()
    g = ax.gradient(model, ds.X, ds.Y, Z)
    H = ax.negative_hessian(model, ds.X, ds.Y, Z)
    h = 1e-5
    rng = np.random.default_rng(0)
    for _ in range(12):
        i, a = int(rng.integers(N)), int(rng.integers(K))
        Zp, Zm = Z.copy(), Z.copy()
        Zp[i, a] += h
        Zm[i, a] -= h
        fd = (ax.log_joint(model, ds.X, ds.Y, Zp) - ax.log_joint(model, ds.X, ds.Y, Zm)) / (2 * h)
        assert fd == pytest.approx(g[i, a], rel=1e-5, abs=1e-6)
        col = -(ax.gradient(model, ds.X, ds.Y, Zp) - ax.gradient(model, ds.X, ds.Y, Zm)).ravel() / (2 * h)
        assert np.allclose(col, H[:, i * K + a], rtol=1e-4, atol=1e-5)
    assert np.allclose(H, H.T, atol=1e-10)


def test_estep_matches_masked_log_joint(fitted):
    model, ds, _, _, res = fitted
    Z = res["Z_samples"][:, :, -1].copy()
    p = model.params
    g = ax.gradient(model, ds.X, ds.Y, Z)
    H = ax.negative_hessian(model, ds.X, ds.Y, Z)
    for i in (0, 7, 19):
        ge = model._calc_gradient(ds.X, ds.Y, Z, p["F"], p["sigma"], p["var_z"], p["w0"], p["w"], i)
        assert np.allclose(-ge, g[i], rtol=1e-10, atol=1e-10)
        A = model._calc_precision_matrix(Z, p["F"], p["sigma"], p["var_z"], p["w0"], p["w"], i)
        assert np.allclose(A, H[i * K:(i + 1) * K, i * K:(i + 1) * K], rtol=1e-10, atol=1e-10)


def test_mstep_loading_gradient_fd(fitted):
    model, ds, xmask, _, res = fitted
    Zs = res["Z_samples"]
    F = model.params["F"].copy()
    wvec = model._x_weight_vector(model.params["sigma"])
    TX = model.sufficient_statistics(ds.X)
    grad = np.zeros_like(F)
    for l in range(Zs.shape[2]):
        eta = Zs[:, :, l] @ F.T
        grad += (((TX - model._mean_function_x(eta)) * wvec * model._xm_f).T @ Zs[:, :, l])
    grad /= Zs.shape[2]
    h = 1e-6
    for (j, a) in [(0, 1), (4, 0), (7, 2), (8, 1)]:
        Fp, Fm = F.copy(), F.copy()
        Fp[j, a] += h
        Fm[j, a] -= h
        fd = (model.calc_log_likelihood_X(ds.X, Zs, Fp) - model.calc_log_likelihood_X(ds.X, Zs, Fm)) / (2 * h)
        assert fd == pytest.approx(grad[j, a], rel=1e-5, abs=1e-6)


def test_masked_sigma(fitted):
    model, ds, xmask, _, res = fitted
    Zs = res["Z_samples"]
    F = model.params["F"]
    sig = model.calc_sigma(ds.X, Zs, F)
    for j in range(3):
        obs = xmask[:, j]
        v = np.mean([np.mean((ds.X[obs, j] - (Zs[:, :, l] @ F.T)[obs, j]) ** 2)
                     for l in range(Zs.shape[2])])
        assert sig[j, j] == pytest.approx(v, rel=1e-12)


# ---------------------------------------------------------------- predictive
def test_predictive_is_normalised_and_matches_direct_mc(fitted):
    model, ds, xmask, _, res = fitted
    mode = ax.find_mode(model, ds.X, ds.Y, res["Z_samples"][:, :, -1])
    assert mode["status"] == "OK" and mode["min_eig_H"] > 0
    rng = np.random.default_rng(1)
    eps = {i: rng.standard_normal((200, K)) for i in range(N)}
    i = int(np.where(~xmask[:, 7])[0][0])
    for j in (4, 7):
        tot = 0.0
        Xg = ds.X.copy()
        for x in range(0, 300):
            Xg[i, j] = x
            tot += np.exp(ax.heldout_predictive(model, Xg, mode, [(i, j)], eps)[0]["lpd"])
        assert tot == pytest.approx(1.0, abs=1e-8)
    # direct MC with an explicit loop
    Sigma = np.linalg.inv(mode["H"])[i * K:(i + 1) * K, i * K:(i + 1) * K]
    Lc = np.linalg.cholesky(0.5 * (Sigma + Sigma.T))
    spec = model.column_specs[7]
    vals = [np.exp(spec.log_prob(np.array([ds.X[i, 7]]),
                                 np.array([(mode["Z_hat"][i] + Lc @ e) @ model.params["F"][7]]))[0])
            for e in eps[i]]
    got = ax.heldout_predictive(model, ds.X, mode, [(i, 7)], eps)[0]["lpd"]
    assert got == pytest.approx(np.log(np.mean(vals)), rel=1e-10)


def test_predictive_independent_of_heldout_value_in_fit(fitted):
    """The predictive for (i, j) depends on x_ij only through the scored value."""
    model, ds, xmask, ymask, res = fitted
    i, j = [(a, b) for a in range(N) for b in range(3, 9) if not xmask[a, b]][0]
    Xc = ds.X.copy()
    Xc[i, j] = 500.0
    m1 = ax.find_mode(model, ds.X, ds.Y, res["Z_samples"][:, :, -1])
    m2 = ax.find_mode(model, Xc, ds.Y, res["Z_samples"][:, :, -1])
    assert np.array_equal(m1["Z_hat"], m2["Z_hat"])


# ---------------------------------------------------------------- split
def test_split_properties():
    t, f = ax.make_x_split(75, 9, 42, test_per_col=15, count_cols=range(3, 9), n_folds=3)
    assert t.sum(axis=0).tolist() == [15] * 9
    for j in range(3, 9):
        assert [(f[:, j] == q).sum() for q in range(3)] == [20, 20, 20]
        assert not np.any(t[:, j] & (f[:, j] >= 0))
        assert np.all(t[:, j] | (f[:, j] >= 0))
    assert np.all(f[:, :3] == -1)
    t2, f2 = ax.make_x_split(75, 9, 42, test_per_col=15, count_cols=range(3, 9), n_folds=3)
    assert np.array_equal(t, t2) and np.array_equal(f, f2)
    t3, _ = ax.make_x_split(75, 9, 43, test_per_col=15, count_cols=range(3, 9), n_folds=3)
    assert not np.array_equal(t, t3)


def test_mask_validation():
    reg, _ = _reg()
    with pytest.raises(ValueError):
        ax.DualExpFamLSMGenericXMasked(n=5, d=2, k=1, column_specs=[reg["poisson"]] * 2,
                                       x_mask=np.zeros((5, 2), bool))
    with pytest.raises(ValueError):
        ax.DualExpFamLSMGenericXMasked(n=5, d=2, k=1, column_specs=[reg["poisson"]] * 2,
                                       x_mask=np.ones((4, 2), bool))
