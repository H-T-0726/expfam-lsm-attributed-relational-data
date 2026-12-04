"""V0, V1, V2, V4 for the attribute-intercept trial (model_dual_expfam_intercept, em_runner_intercept).

V0  mu = 0 (estimate_mu=False) reproduces the existing lineage-E model bit for bit
    (model hooks, M-step, X log-likelihood, Laplace pieces, and the whole MCEM loop).
V1  finite-difference checks with mu != 0: E-step gradient / precision, Laplace gradient / Hessian,
    gradient and Hessian of Q_X with respect to (mu_c, f_c), for G / B / P and per-column mixed X, with a
    pair mask.
V2  M-step: Gaussian closed form = least squares and a stationary point of Q_X; Bernoulli / Poisson
    joint Adam on (mu, F) increases Q_X and stays below an independent scipy optimum.
V4  parameter count (+d, K-independent) and the strict Q / Laplace pieces see mu.
(V3, estimation on mu != 0 data, is a small MCEM run: tools/research_audit/verify_mu_x_intercept.py.)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

import em_runner  # noqa: E402
import em_runner_intercept as eri  # noqa: E402
import laplace_k_criterion as lk  # noqa: E402
import model_dual_expfam_consistent as mc  # noqa: E402
import model_dual_expfam_intercept as mi  # noqa: E402
import mu_x_design as mx  # noqa: E402
from eval_utils import calc_Q_dual_strict_exp  # noqa: E402

FAMS = ("gaussian", "bernoulli", "poisson")
MIXED = ["gaussian", "bernoulli", "poisson", "bernoulli", "poisson"]


def _data(fams, n=8, seed=0):
    rng = np.random.default_rng(seed)
    d = len(fams)
    X = np.empty((n, d))
    for c, f in enumerate(fams):
        X[:, c] = (rng.normal(1.5, 1.0, n) if f == "gaussian" else
                   rng.integers(0, 2, n) if f == "bernoulli" else rng.poisson(3.0, n))
    Y = np.triu(rng.integers(0, 2, (n, n)), 1).astype(float)
    Y = Y + Y.T
    m = np.triu(rng.random((n, n)) < 0.8, 1)
    mask = m | m.T
    return X, Y, mask


def _model(fams, *, estimate_mu, n=8, k=2, mask=None, mu=None, seed=1, intercept=True):
    d = len(fams)
    kw = dict(n=n, d=d, k=k, L=3, family_y="bernoulli", train_mask=mask)
    if intercept:
        extra = dict(estimate_mu=estimate_mu, mu_init=mu)
        model = (mi.DualExpFamLSMInterceptConsistent(family_x=fams[0], **kw, **extra) if len(set(fams)) == 1
                 and len(fams) != len(MIXED) else
                 mi.DualExpFamLSMPerColumnInterceptConsistent(family_x_list=list(fams), **kw, **extra))
    else:
        model = (mc.DualExpFamLSMConsistent(family_x=fams[0], **kw) if len(set(fams)) == 1
                 and len(fams) != len(MIXED) else
                 mc.DualExpFamLSMPerColumnConsistent(family_x_list=list(fams), **kw))
    model.initialize_params(seed=seed)
    rng = np.random.default_rng(seed + 100)
    model.params["F"] = 0.4 * rng.standard_normal((d, k))
    model.params["sigma"] = np.diag(rng.uniform(0.5, 2.0, d))
    model.params["w0"], model.params["w"] = -0.8, 0.6
    return model


CASES = [[f] * 4 for f in FAMS] + [MIXED]
IDS = ["gaussian", "bernoulli", "poisson", "mixed"]


# ------------------------------------------------------------------------------------------- V0
@pytest.mark.parametrize("fams", CASES, ids=IDS)
def test_v0_model_pieces_bit_identical_at_mu_zero(fams):
    X, Y, mask = _data(fams)
    a = _model(fams, estimate_mu=False, mask=mask, intercept=False)
    b = _model(fams, estimate_mu=False, mask=mask, intercept=True)
    p = a.params
    Z = np.random.default_rng(5).standard_normal((8, 2))
    Zs = np.random.default_rng(6).standard_normal((8, 2, 3))
    for i in range(8):
        assert np.array_equal(a._calc_gradient(X, Y, Z, p["F"], p["sigma"], 1.0, -0.8, 0.6, i),
                              b._calc_gradient(X, Y, Z, p["F"], p["sigma"], 1.0, -0.8, 0.6, i))
        assert np.array_equal(a._calc_precision_matrix(Z, p["F"], p["sigma"], 1.0, -0.8, 0.6, i),
                              b._calc_precision_matrix(Z, p["F"], p["sigma"], 1.0, -0.8, 0.6, i))
    assert a.calc_log_likelihood_X(X, Zs, p["F"]) == b.calc_log_likelihood_X(X, Zs, p["F"])
    Fa, Fb = a.calc_F(X, Zs), b.calc_F(X, Zs)
    assert np.array_equal(Fa, Fb)
    assert np.array_equal(a.calc_sigma(X, Zs, Fa), b.calc_sigma(X, Zs, Fb))
    assert np.array_equal(lk.gradient(a, X, Y, Z), lk.gradient(b, X, Y, Z))
    assert np.array_equal(lk.negative_hessian(a, X, Y, Z), lk.negative_hessian(b, X, Y, Z))
    assert lk.complete_log_density(a, X, Y, Z) == lk.complete_log_density(b, X, Y, Z)


@pytest.mark.parametrize("fam", FAMS)
def test_v0_whole_mcem_bit_identical_at_mu_zero(fam):
    rng = np.random.default_rng(11)
    n, d, k = 30, 5, 2
    X = (rng.normal(0, 1, (n, d)) if fam == "gaussian" else
         rng.integers(0, 2, (n, d)).astype(float) if fam == "bernoulli" else rng.poisson(2.0, (n, d)).astype(float))
    Y = np.triu(rng.integers(0, 2, (n, n)), 1).astype(float)
    Y = Y + Y.T
    kw = dict(L=3, num_iter=3, numerics_mode="consistent", failure_policy="fail_fast", compute_strict_Q=True,
              mstep_q_diagnostic=True, init_seed=21, mc_seed=26)
    r0 = em_runner.run_em_experimental(X, Y, fam, "bernoulli", k, **kw)
    r1 = eri.run_em_intercept(X, Y, fam, "bernoulli", k, estimate_mu=False, **kw)
    for key in ("Z_samples", "F", "sigma"):
        assert np.array_equal(r0[key], r1[key]), key
    for key in ("w0", "w", "Q_strict", "bic", "num_params"):
        assert r0[key] == r1[key], key
    assert r0["mstep_q_history"] == r1["mstep_q_history"]
    assert np.array_equal(r1["mu"], np.zeros(d)) and r1["num_params_with_mu"] == r1["num_params"]
    assert em_runner.build_model is not None and em_runner.build_model.__module__ == "em_runner"


def test_v0_fixed_nonzero_mu_rejected():
    with pytest.raises(ValueError):
        mi.DualExpFamLSMInterceptConsistent(n=5, d=2, k=1, family_x="poisson", estimate_mu=False,
                                            mu_init=[0.1, 0.0])


# ------------------------------------------------------------------------------------------- V1
def _fd_grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        e = np.zeros_like(x)
        e[idx] = h
        g[idx] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def _mu_model(fams, mask):
    mu = np.random.default_rng(9).uniform(-1.0, 1.0, len(fams))
    m = _model(fams, estimate_mu=True, mask=mask, mu=mu)
    return m, mu


@pytest.mark.parametrize("fams", CASES, ids=IDS)
def test_v1_estep_gradient_and_precision(fams):
    X, Y, mask = _data(fams)
    m, _ = _mu_model(fams, mask)
    p = m.params
    Z = np.random.default_rng(3).standard_normal((8, 2))
    for i in range(8):
        def phi_zi(zi, i=i):
            Z2 = Z.copy()
            Z2[i] = zi
            return lk.complete_log_density(m, X, Y, Z2)
        grad = -m._calc_gradient(X, Y, Z, p["F"], p["sigma"], p["var_z"], p["w0"], p["w"], i)
        assert np.allclose(grad, _fd_grad(phi_zi, Z[i].copy()), rtol=1e-6, atol=1e-6)

        def g_zi(zi, i=i):
            Z2 = Z.copy()
            Z2[i] = zi
            return m._calc_gradient(X, Y, Z2, p["F"], p["sigma"], p["var_z"], p["w0"], p["w"], i)
        A = m._calc_precision_matrix(Z, p["F"], p["sigma"], p["var_z"], p["w0"], p["w"], i)
        J = np.column_stack([(g_zi(Z[i] + h) - g_zi(Z[i] - h)) / 2e-6 for h in 1e-6 * np.eye(2)])
        assert np.allclose(A, J, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("fams", CASES, ids=IDS)
def test_v1_laplace_gradient_and_hessian(fams):
    X, Y, mask = _data(fams)
    m, _ = _mu_model(fams, mask)
    Z = np.random.default_rng(4).standard_normal((8, 2))
    g = lk.gradient(m, X, Y, Z)
    assert np.allclose(g, _fd_grad(lambda z: lk.complete_log_density(m, X, Y, z), Z.copy()), rtol=1e-6, atol=1e-6)
    H = lk.negative_hessian(m, X, Y, Z)
    Hfd = -np.column_stack([((lk.gradient(m, X, Y, Z + h.reshape(Z.shape)) -
                              lk.gradient(m, X, Y, Z - h.reshape(Z.shape))) / 2e-6).ravel()
                            for h in 1e-6 * np.eye(Z.size)])
    assert np.allclose(H, Hfd, rtol=1e-5, atol=1e-5)


def _qx_manual_grad_hess(fams, X, Zs, F, mu, sigma):
    """Independent analytic gradient / Hessian of Q_X in theta_c = (mu_c, f_c)."""
    n, k, L = Zs.shape
    grads, hess = [], []
    for c, f in enumerate(fams):
        g = np.zeros(k + 1)
        H = np.zeros((k + 1, k + 1))
        phi = sigma[c, c] if f == "gaussian" else 1.0
        for s in range(L):
            Zt = np.hstack([np.ones((n, 1)), Zs[:, :, s]])
            eta = mu[c] + Zs[:, :, s] @ F[c]
            mean = eta if f == "gaussian" else 1 / (1 + np.exp(-eta)) if f == "bernoulli" else np.exp(eta)
            curv = np.ones(n) if f == "gaussian" else mean * (1 - mean) if f == "bernoulli" else mean
            g += Zt.T @ (X[:, c] - mean) / phi
            H -= (Zt * curv[:, None]).T @ Zt / phi
        grads.append(g / L)
        hess.append(H / L)
    return grads, hess


@pytest.mark.parametrize("fams", CASES, ids=IDS)
def test_v1_qx_gradient_and_hessian_in_mu_f(fams):
    X, _, mask = _data(fams)
    m, mu = _mu_model(fams, mask)
    F, sigma = m.params["F"], m.params["sigma"]
    Zs = np.random.default_rng(8).standard_normal((8, 2, 3))

    def qx(theta, c):
        mu2, F2 = mu.copy(), F.copy()
        mu2[c], F2[c] = theta[0], theta[1:]
        m.params["mu"] = mu2
        try:
            return m.calc_log_likelihood_X(X, Zs, F2)
        finally:
            m.params["mu"] = mu
    grads, hess = _qx_manual_grad_hess(fams, X, Zs, F, mu, sigma)
    for c in range(len(fams)):
        th = np.concatenate([[mu[c]], F[c]])
        assert np.allclose(grads[c], _fd_grad(lambda t, c=c: qx(t, c), th.copy()), rtol=1e-6, atol=1e-6)
        Hfd = np.column_stack([(_qx_grad_at(fams, X, Zs, F, mu, sigma, c, th + h) -
                                _qx_grad_at(fams, X, Zs, F, mu, sigma, c, th - h)) / 2e-6
                               for h in 1e-6 * np.eye(len(th))])
        assert np.allclose(hess[c], Hfd, rtol=1e-5, atol=1e-6)
        assert np.all(np.linalg.eigvalsh(hess[c]) <= 1e-10)       # concave in theta_c


def _qx_grad_at(fams, X, Zs, F, mu, sigma, c, th):
    mu2, F2 = mu.copy(), F.copy()
    mu2[c], F2[c] = th[0], th[1:]
    return _qx_manual_grad_hess(fams, X, Zs, F2, mu2, sigma)[0][c]


# ------------------------------------------------------------------------------------------- V2
def test_v2_gaussian_closed_form_is_least_squares_and_stationary():
    fams = ["gaussian"] * 4
    X, _, mask = _data(fams, n=20)
    m = _model(fams, estimate_mu=True, n=20, mask=mask, mu=np.zeros(4))
    Zs = np.random.default_rng(12).standard_normal((20, 2, 3))
    F = m.calc_F(X, Zs)
    mu = m.params["mu"]
    Zt = np.vstack([np.hstack([np.ones((20, 1)), Zs[:, :, s]]) for s in range(3)])
    B = np.linalg.lstsq(Zt, np.vstack([X] * 3), rcond=None)[0].T
    assert np.allclose(B[:, 0], mu, atol=1e-10) and np.allclose(B[:, 1:], F, atol=1e-10)
    sig = m.calc_sigma(X, Zs, F)
    resid = np.vstack([X - mu - Zs[:, :, s] @ F.T for s in range(3)])
    assert np.allclose(np.diag(sig), np.maximum((resid ** 2).mean(0), 1e-6))
    grads, _ = _qx_manual_grad_hess(fams, X, Zs, F, mu, sig)
    assert max(np.abs(g).max() for g in grads) < 1e-8


def _scipy_column_opt(f, x, Zs, th0):
    n, k, L = Zs.shape
    Zt = [np.hstack([np.ones((n, 1)), Zs[:, :, s]]) for s in range(L)]

    def negq(th):
        val, g = 0.0, np.zeros_like(th)
        for z in Zt:
            eta = z @ th
            A = np.logaddexp(0, eta) if f == "bernoulli" else np.exp(eta)
            mean = 1 / (1 + np.exp(-eta)) if f == "bernoulli" else np.exp(eta)
            val += np.sum(x * eta - A)
            g += z.T @ (x - mean)
        return -val / L, -g / L
    r = minimize(negq, th0, jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 2000})
    return -r.fun


@pytest.mark.parametrize("fam", ["bernoulli", "poisson"])
def test_v2_adam_mstep_increases_qx_and_respects_optimum(fam):
    fams = [fam] * 4
    X, _, mask = _data(fams, n=30, seed=3)
    m = _model(fams, estimate_mu=True, n=30, mask=mask, mu=mi.link_of_column_means(X, fams))
    Zs = np.random.default_rng(13).standard_normal((30, 2, 3))
    F0, mu0 = m.params["F"].copy(), m.params["mu"].copy()
    q0 = m.calc_log_likelihood_X(X, Zs, F0)
    F1 = m.calc_F(X, Zs)
    q1 = m.calc_log_likelihood_X(X, Zs, F1)
    assert q1 > q0 and not np.array_equal(m.params["mu"], mu0)
    q_opt = 0.0
    for c in range(4):
        q_opt += _scipy_column_opt(fam, X[:, c], Zs, np.concatenate([[mu0[c]], F0[c]]))
    assert q1 <= q_opt + 1e-8                                 # Adam is a fixed-budget ascent, not the optimum


# ------------------------------------------------------------------------------------------- V4
def test_v4_parameter_count_and_q_sees_mu():
    assert mi.intercept_parameter_count(15, True) == 15 and mi.intercept_parameter_count(15, False) == 0
    assert lk.loading_parameter_count(3, 15) + 15 - (lk.loading_parameter_count(7, 15) + 15) == \
        lk.loading_parameter_count(3, 15) - lk.loading_parameter_count(7, 15)        # +d cancels across K
    fams = ["poisson"] * 4
    X, Y, mask = _data(fams)
    m, mu = _mu_model(fams, mask)
    Zs = np.random.default_rng(14).standard_normal((8, 2, 1))
    p = m.params
    q_mu = calc_Q_dual_strict_exp(X, Y, Zs, p["F"], p["sigma"], p["var_z"], p["w0"], p["w"], m)
    eta = mu + Zs[:, :, 0] @ p["F"].T
    from scipy.special import gammaln
    manual_x = float(np.sum(X * eta - np.exp(eta) - gammaln(X + 1)))
    m.params["mu"] = np.zeros(4)
    q_0 = calc_Q_dual_strict_exp(X, Y, Zs, p["F"], p["sigma"], p["var_z"], p["w0"], p["w"], m)
    eta0 = Zs[:, :, 0] @ p["F"].T
    manual_x0 = float(np.sum(X * eta0 - np.exp(eta0) - gammaln(X + 1)))
    assert np.isclose(q_mu - q_0, manual_x - manual_x0, rtol=1e-10, atol=1e-8)


def test_v4_runner_reports_mu_and_count():
    rng = np.random.default_rng(15)
    n, d, k = 30, 4, 2
    X = rng.poisson(3.0, (n, d)).astype(float)
    Y = np.triu(rng.integers(0, 2, (n, n)), 1).astype(float)
    Y = Y + Y.T
    r = eri.run_em_intercept(X, Y, "poisson", "bernoulli", k, estimate_mu=True, L=3, num_iter=2,
                             numerics_mode="consistent", failure_policy="fail_fast", init_seed=1, mc_seed=6)
    assert r["num_params_with_mu"] == r["num_params"] + d
    assert np.allclose(r["mu_init"], np.log(X.mean(0))) and not np.array_equal(r["mu"], r["mu_init"])


# ------------------------------------------------------------------------------------------- design
def test_design_generator_and_manifest():
    w0 = mx.calibration(3)
    a = mx.generate("PB", 3, 0, w0)
    b = mx.generate("PB", 3, 0, w0)
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["Y"], b["Y"])
    assert not mx.check_data("PB", a["X"], a["Y"])
    bb = mx.generate("BB", 7, 4, mx.calibration(7))
    assert not mx.check_data("BB", bb["X"], bb["Y"])
    assert np.allclose(a["mu"], np.linspace(np.log(0.5), np.log(8.0), 15))
    main, held = mx.build_main_manifest(), mx.build_heldout_manifest()
    assert len(main) == 200 and len(held) == 40 and len({j["fit_id"] for j in main + held}) == 240
    for t in mx.INITS:
        seeds = {(j["init_seed"], j["mc_seed"]) for j in main if j["dataset_id"] == "MX-BB-KT3-r2" and j["t"] == t}
        assert len(seeds) == 1
    main_seeds = {mx.data_seed(s, kt, r) for s in mx.SERIES for kt in mx.K_TRUES for r in mx.REPS}
    ver_seeds = {mx.data_seed(s, kt, r, mx.VERIFY_SEED_BASE) for s in mx.SERIES for kt in mx.K_TRUES for r in mx.REPS}
    import fair_x_design as fd
    import k_exp2_design as kd
    other = ({fd.data_seed(s, kt, r) for s in fd.SERIES for kt in fd.K_TRUES for r in fd.REPS} |
             {kd.data_seed(s, kt, r) for s in kd.SERIES for kt in kd.K_TRUES for r in range(kd.N_REPLICATES)})
    assert not (main_seeds & ver_seeds) and not (main_seeds & other) and not (ver_seeds & other)
