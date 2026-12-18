"""MovieLens formal prep: scoring / baseline / mask units and a synthetic 2-iteration fit per condition.
No MovieLens fit is run (not approved); the real-data preprocessing invariants are checked by `selftest`."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "research_audit"))
import movielens_formal_prep as mp  # noqa: E402


def test_pair_mask_is_symmetric_and_20_percent():
    m = mp.pair_test_mask(3)
    assert np.array_equal(m, m.T) and not m.diagonal().any() and np.triu(m, 1).sum() == 990
    assert not np.array_equal(m, mp.pair_test_mask(4))


def test_score_and_baselines():
    g = np.random.default_rng(0)
    cnt = g.integers(20, 60, 100)
    Y = np.triu(g.poisson(5, (100, 100)), 1).astype(float)
    Y = Y + Y.T
    b = mp.baselines({"count_train": cnt, "Y_train": Y})
    up = np.triu(np.ones((100, 100), bool), 1)
    assert abs(b["IND_S"][up].sum() - Y[up].sum()) < 1e-6
    s = mp.score(b["COPY"], Y, up)
    assert s["rmse"] == 0 and s["n_pairs"] == 4950


def test_predict_mean_identity_and_log_link():
    Zs = np.zeros((4, 2, 3))
    assert np.allclose(mp.predict_mean("poisson", Zs, np.log(7.0), 1.0), 7.0)
    assert np.allclose(mp.predict_mean("gaussian", Zs, 2.0, 1.0), 2.0)


def test_synthetic_fit_each_condition():
    g = np.random.default_rng(1)
    n = 20
    Z = g.standard_normal((n, 2))
    X = np.column_stack([(g.random((n, 3)) < 0.4).astype(float), g.standard_normal(n)])
    Y = np.triu(g.poisson(np.exp(1.0 + 0.3 * Z @ Z.T)), 1).astype(float)
    Y = Y + Y.T
    fams = ["bernoulli"] * 3 + ["gaussian"]
    for cond in mp.CONDITIONS:
        out = mp.fit_arrays(X, Y, cond, fams, init_seed=1, mc_seed=2, num_iter=2, k=2)
        assert out["status"] == "OK", (cond, out["failure_reason"])
        assert out["pred"].shape == (n, n) and np.all(np.isfinite(out["pred"]))
