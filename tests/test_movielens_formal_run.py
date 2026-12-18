"""Leak / design tests of the MovieLens formal-model runner (synthetic fits + training-side real-data invariants)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "research_audit"), str(ROOT / "expfam" / "src" / "experimental")]
import analyze_movielens_formal as am  # noqa: E402
import formal_model as fmod  # noqa: E402
import movielens_formal_prep as mp  # noqa: E402
import run_movielens_formal as rmf  # noqa: E402


def _synthetic(seed=1, n=20):
    g = np.random.default_rng(seed)
    Z = g.standard_normal((n, 2))
    X = np.column_stack([(g.random((n, 15)) < 0.4).astype(float), g.standard_normal(n)])
    X[0, :15] = 1
    X[1, :15] = 0
    Y = np.triu(g.poisson(np.exp(1.0 + 0.3 * Z @ Z.T)), 1).astype(float)
    Y = Y + Y.T
    m = np.triu(g.random((n, n)) < 0.2, 1)
    test = m | m.T
    return X, Y, test


def _fit(X, Y, cond, train_mask=None, iters=2):
    kw = rmf.fit_kwargs(cond)
    return fmod.fit_formal(X, Y, kw["family_y"], 2, family_x=kw["family_x"], family_x_list=kw["family_x_list"],
                           estimate_mu=kw["estimate_mu"], num_iter=iters, init_seed=11, mc_seed=12,
                           train_mask=train_mask, fix_x=kw["fix_x"])


@pytest.mark.parametrize("cond", rmf.CONDS)
def test_hidden_values_do_not_change_the_fit(cond):
    """Same seeds, only the hidden pairs' Y values changed -> bit-identical estimates (the estimator honours
    train_mask in init, E-step, M-step and Q)."""
    X, Y, test = _synthetic()
    Y2 = Y.copy()
    g = np.random.default_rng(5)
    noise = np.triu(g.integers(0, 50, Y.shape), 1).astype(float)
    Y2[test] = (noise + noise.T)[test]
    assert not np.array_equal(Y, Y2)
    a, b = _fit(X, Y, cond, ~test), _fit(X, Y2, cond, ~test)
    for k in ("Z_samples", "F", "mu", "w0", "w", "Q_strict"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), (cond, k)


def test_m0_does_not_use_x():
    """M0 (F fixed at 0, mu not estimated): replacing X by unrelated values leaves the latent samples and the Y
    parameters bit-identical, i.e. M0 is a relation-only model."""
    X, Y, test = _synthetic()
    g = np.random.default_rng(9)
    Xr = np.column_stack([(g.random(X[:, :15].shape) < 0.7).astype(float), 5 * g.standard_normal(len(X))])
    a, b = _fit(X, Y, "M0", ~test), _fit(Xr, Y, "M0", ~test)
    for k in ("Z_samples", "w0", "w"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
    assert np.all(np.asarray(a["F"]) == 0)


def test_scoring_pairs_upper_once_zeros_included():
    test = mp.pair_test_mask(0)
    pairs = am.UP & test
    assert pairs.sum() == 990 and not pairs.diagonal().any() and not (pairs & pairs.T).any()
    tgt = np.zeros((100, 100))
    pred = np.ones((100, 100))
    s = am.score(pred, tgt, pairs)
    assert s["n_pairs"] == 990 and s["rmse"] == 1.0 and s["mae"] == 1.0


def test_baselines_use_training_pairs_only():
    g = np.random.default_rng(0)
    cnt = g.integers(20, 60, 100)
    Y = np.triu(g.poisson(5, (100, 100)), 1).astype(float)
    Y = Y + Y.T
    test = mp.pair_test_mask(2)
    Y2 = Y.copy()
    Y2[test] += 1000
    tp = am.UP & ~test
    b1 = mp.baselines({"count_train": cnt, "Y_train": Y}, train_pairs=tp)
    b2 = mp.baselines({"count_train": cnt, "Y_train": Y2}, train_pairs=tp)
    for k in ("IND_S", "IND", "CONST"):
        assert np.array_equal(b1[k], b2[k]), k


def test_jobs_conditions_and_seeds():
    js, pj = rmf.manifest(), rmf.pilot_manifest()
    assert len(js) == 240 and len(pj) == 8 and len({j["fit_id"] for j in js}) == 240
    assert not {j["fit_id"] for j in js} & {j["fit_id"] for j in pj}
    assert not {(j["init_seed"], j["mc_seed"]) for j in js} & {(j["init_seed"], j["mc_seed"]) for j in pj}
    # the 4 conditions of a split and init share seeds (paired comparison)
    for s in (0, 17):
        for t in (0, 1):
            assert len({(j["init_seed"], j["mc_seed"]) for j in js if j["split"] == s and j["t"] == t}) == 1
    assert rmf.X_NAMES[-1] == "year_z" and len(rmf.X_NAMES) == 16
    assert not set(rmf.X_EXCLUDED) & set(rmf.X_NAMES)
    assert rmf.fit_kwargs("M0")["fix_x"] and not rmf.fit_kwargs("M0")["estimate_mu"]
    assert rmf.fit_kwargs("M1")["family_x"] == "gaussian" and rmf.fit_kwargs("M1")["estimate_mu"]
    assert rmf.fit_kwargs("M2")["family_x_list"] == rmf.FAMS_PER_COLUMN and rmf.fit_kwargs("M2")["family_y"] == "poisson"
    assert rmf.fit_kwargs("M3")["family_x_list"] == rmf.FAMS_PER_COLUMN and rmf.fit_kwargs("M3")["family_y"] == "gaussian"


@pytest.mark.skipif(not (ROOT / "expfam" / "data" / "ml-100k.zip").exists(), reason="local MovieLens zip absent")
def test_real_split_training_side_invariants():
    d = rmf.data(3)
    tr = mp.split_train(3)
    assert d["X"].shape == (100, 16) and np.array_equal(d["movie_ids"], tr["movie_ids"])
    assert np.all(d["Y_fit"][d["test"]] == 0)
    assert np.array_equal(d["Y_fit"][~d["test"]], tr["Y_train"][~d["test"]].astype(float))
    assert np.array_equal(d["train_mask"], ~d["test"]) and not d["test"].diagonal().any()
    ck = rmf.checks()
    assert ck["ok"], ck["problems"]
