"""Tests of the FORMAL-ROBUST design and of the C2R snapshot wrapper (toy data; no research fit)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parents[2] / "tools" / "research_audit"))

import formal_main_design as fm  # noqa: E402
import formal_model as fmod  # noqa: E402
import formal_robust_design as rd  # noqa: E402
import k_exp2_design as kd  # noqa: E402


@pytest.mark.parametrize("k", [3, 7])
@pytest.mark.parametrize("name", list(rd.XSET_FAMS))
def test_expected_information_matched(name, k):
    U = rd.tight_frame(np.random.default_rng(1), rd.D_X, k)
    fams, mu, F = rd.loadings(name, k, U)
    s = np.linalg.norm(F, axis=1)
    assert np.all(np.isfinite(s)) and s.max() <= rd.S_MAX
    eig = np.linalg.eigvalsh(rd.population_jx(fams, mu, F))
    assert np.allclose(eig, rd.KAPPA, rtol=1e-6)


@pytest.mark.parametrize("k", [3, 7])
def test_tight_frame(k):
    U = rd.tight_frame(np.random.default_rng(5), rd.D_X, k)
    assert np.allclose(np.linalg.norm(U, axis=1), 1.0)
    assert np.allclose(U.T @ U, rd.D_X / k * np.eye(k), atol=1e-6)


def test_mu_is_stratified_over_each_family_range():
    for name, fams in rd.XSET_FAMS.items():
        spec = rd.xset_spec(name, 3)
        for fam in set(fams):
            m = sorted(x[1] for x in spec if x[0] == fam)
            lo, hi = rd.FAM_RANGE[fam]
            assert m[0] < lo + (hi - lo) / 2 < m[-1] or len(m) == 1
            assert lo <= m[0] and m[-1] <= hi


def test_manifests_and_budget():
    sizes = {e: len(rd.manifest(e)) for e in ("B2", "C2R", "NS", "DIAG")}
    assert sizes == {"B2": 320, "C2R": 256, "NS": 320, "DIAG": 8}
    assert sizes["B2"] <= 320 and sizes["C2R"] <= 256 and sizes["NS"] <= 384 and sizes["DIAG"] <= 16
    assert sum(sizes.values()) + rd.CAPS["PILOT"] <= rd.CAPS["TOTAL"]
    for e in sizes:
        ids = [j["fit_id"] for j in rd.manifest(e)]
        assert len(ids) == len(set(ids))


def test_b2_every_arm_uses_ten_columns_and_shares_z_y():
    d = rd.gen("B2", 3, 0)
    for xs in d["xsets"].values():
        assert xs["X"].shape == (150, rd.D_X)
    xs = list(d["xsets"].values())
    assert not np.array_equal(xs[0]["X"], xs[1]["X"])
    assert np.allclose(d["Y"], d["Y"].T)


def test_new_seeds_are_new():
    s = rd.new_data_seeds()
    assert not s & fm.new_data_seeds()
    old = {kd.data_seed(se, kt, r) for se in kd.SERIES for kt in range(1, 11) for r in range(20)}
    assert not s & old
    inits = {kd.init_seed(x, t) for x in s for t in (0, 1)} | {kd.mc_seed(x, t) for x in s for t in (0, 1)}
    assert not inits & s


def test_c2r_uses_the_first_two_datasets_by_seed():
    for series in rd.C2R_SERIES:
        for kt in (3, 7):
            seeds = sorted(kd.data_seed(series, kt, r) for r in range(10))
            assert [kd.data_seed(series, kt, r) for r in rd.C2R_REPS] == seeds[:2]


def _toy(seed=3, n=30, d=6, k=2):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, k))
    F = rng.standard_normal((d, k)) * 0.5
    X = rng.poisson(np.exp(0.3 + Z @ F.T)).astype(float)
    P = 1 / (1 + np.exp(-(-1.0 + Z @ Z.T)))
    Y = np.triu(rng.binomial(1, P), 1).astype(float)
    return X, Y + Y.T


@pytest.mark.parametrize("estimate_mu", [True, False])
def test_snapshot_wrapper_changes_nothing(estimate_mu):
    import run_formal_robust as rr
    X, Y = _toy()
    kw = dict(family_x="poisson", estimate_mu=estimate_mu, init_seed=11, mc_seed=12)
    plain2 = fmod.fit_formal(X, Y, "bernoulli", 2, num_iter=2, **kw)
    plain4 = fmod.fit_formal(X, Y, "bernoulli", 2, num_iter=4, **kw)
    r, snaps = rr.fit_with_snapshots(X, Y, "bernoulli", 2, num_iter=4, snap_at=(2,), **kw)
    assert set(snaps) == {2}
    for key in ("Q_strict", "bic", "w0", "w"):
        assert float(r[key]) == float(plain4[key])
    assert np.array_equal(r["Z_samples"], plain4["Z_samples"])
    m, zs = snaps[2]
    assert np.array_equal(zs, plain2["Z_samples"])
    ev = rr.eval_state(m, zs, X, Y, 2, estimate_mu, clap=False)
    assert ev["Q_strict"] == float(plain2["Q_strict"])
    assert ev["C_Q"] == float(plain2["bic"])
    assert ev["C_Q_with_mu"] == float(plain2["bic_with_mu"])
    assert float(m.params["w"]) == float(plain2["w"]) and float(m.params["w0"]) == float(plain2["w0"])
    assert np.array_equal(m.params["mu"], plain2["mu"])
    assert np.array_equal(m.params["F"], plain2["F"])
    # the wrapper leaves the estimator classes as they were
    import em_runner_intercept as eri
    assert eri.DualExpFamLSMInterceptConsistent.__module__ == "model_dual_expfam_intercept"
