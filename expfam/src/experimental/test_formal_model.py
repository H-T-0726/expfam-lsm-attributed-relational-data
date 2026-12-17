"""Tests of the formal-model front end (formal_model.py): it must not change any computation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import em_runner_intercept as eri  # noqa: E402
import formal_model as fm  # noqa: E402
from em_runner import run_em_experimental  # noqa: E402


def _data(fams, family_y="bernoulli", n=30, k=2, seed=3):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, k))
    F = rng.standard_normal((len(fams), k)) * 0.6
    eta = 0.3 + Z @ F.T
    X = np.empty_like(eta)
    for c, f in enumerate(fams):
        X[:, c] = (rng.binomial(1, 1 / (1 + np.exp(-eta[:, c]))) if f == "bernoulli" else
                   rng.poisson(np.exp(eta[:, c])) if f == "poisson" else eta[:, c] + rng.standard_normal(n))
    G = -1.0 + Z @ Z.T
    Y = np.zeros((n, n))
    iu = np.triu_indices(n, 1)
    if family_y == "bernoulli":
        Y[iu] = rng.binomial(1, 1 / (1 + np.exp(-G[iu])))
    elif family_y == "poisson":
        Y[iu] = rng.poisson(np.exp(0.2 * G[iu]))
    else:
        Y[iu] = G[iu] + rng.standard_normal(len(iu[0]))
    return X.astype(float), Y + Y.T


def _same(a, b):
    for key in ("Z_samples", "Z_est", "F", "mu", "w0", "w", "Q_strict", "bic"):
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key


@pytest.mark.parametrize("fams,fy", [(["poisson"] * 5, "bernoulli"), (["bernoulli", "poisson", "gaussian"] * 2,
                                                                       "gaussian"), (["gaussian"] * 4, "poisson")])
def test_front_end_is_the_intercept_estimator(fams, fy):
    X, Y = _data(fams, fy)
    single = len(set(fams)) == 1
    kw = dict(family_x=fams[0]) if single else dict(family_x_list=fams)
    a = fm.fit_formal(X, Y, fy, 2, estimate_mu=True, num_iter=3, init_seed=11, mc_seed=16, **kw)
    b = eri.run_em_intercept(X, Y, fams[0] if single else "gaussian", fy, 2, estimate_mu=True,
                             family_x_list=None if single else fams, fix_x=False, L=10, num_iter=3,
                             numerics_mode="consistent", failure_policy="fail_fast", init_seed=11, mc_seed=16,
                             compute_strict_Q=True, mstep_q_diagnostic=True, train_mask=None)
    _same(a, b)
    assert np.any(a["mu"] != 0)


def test_restricted_model_reproduces_parent_estimator():
    X, Y = _data(["poisson"] * 5)
    a = fm.fit_formal(X, Y, "bernoulli", 2, family_x="poisson", estimate_mu=False, num_iter=3, init_seed=7,
                      mc_seed=12)
    b = run_em_experimental(X, Y, "poisson", "bernoulli", 2, L=10, num_iter=3, numerics_mode="consistent",
                            failure_policy="fail_fast", init_seed=7, mc_seed=12, compute_strict_Q=True,
                            mstep_q_diagnostic=True)
    for key in ("Z_samples", "Z_est", "F", "w0", "w", "Q_strict", "bic"):
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key
    assert np.all(a["mu"] == 0)


def test_parameter_counts():
    c = fm.parameter_counts(3, ["gaussian"] * 2 + ["poisson"] * 13, "gaussian")
    assert c["k_dependent_loadings"] == 3 * 15 - 3
    assert c == {**c, "intercept_mu": 15, "gaussian_x_variances": 2, "y_w0_w": 2, "y_sigma2": 1}
    assert c["total"] == 42 + 15 + 2 + 2 + 1
    r = fm.parameter_counts(3, ["poisson"] * 15, "bernoulli", estimate_mu=False)
    assert r["intercept_mu"] == 0 and r["total"] == 42 + 2
    # only the loadings depend on K
    a, b = fm.parameter_counts(4, ["poisson"] * 15, "bernoulli"), fm.parameter_counts(5, ["poisson"] * 15, "bernoulli")
    assert a["k_free_total"] == b["k_free_total"]


def test_rejects_families_outside_the_formal_model():
    X, Y = _data(["poisson"] * 3)
    with pytest.raises(ValueError):
        fm.fit_formal(X, Y, "nb", 2, family_x="poisson", num_iter=1, init_seed=1, mc_seed=2)
    with pytest.raises(ValueError):
        fm.fit_formal(X, Y, "bernoulli", 2, family_x_list=["poisson", "categorical", "poisson"], num_iter=1,
                      init_seed=1, mc_seed=2)
    with pytest.raises(ValueError):
        fm.fit_formal(X, Y, "bernoulli", 2, num_iter=1, init_seed=1, mc_seed=2)
