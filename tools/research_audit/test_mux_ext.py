"""Tests for MUX-EXT (design + runner helpers).  Toy fits only (n = 30, few iterations); no experimental MCEM."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
sys.path.insert(0, str(ROOT / "tools" / "research_audit"))
import em_runner_intercept as eri  # noqa: E402
import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import mu_x_design as mx  # noqa: E402
import mu_x_design_r2 as mx2  # noqa: E402
import mu_x_ext_design as xd  # noqa: E402
import mu_x_hetero_design as hd  # noqa: E402
import run_mux_ext as rx  # noqa: E402


def test_manifests_and_budget():
    assert {e: len(f()) for e, f in xd.MANIFESTS.items()} == {"ABL": 90, "YD": 72, "KSEL": 48, "ITER": 16}
    ids = [j["fit_id"] for f in xd.MANIFESTS.values() for j in f()]
    assert len(ids) == len(set(ids)) == 226
    assert len(rx.pilot_jobs()) == 10 and 226 + 10 <= rx.FIT_CAP


def test_new_seeds_disjoint_from_all_previous_including_derived():
    old = ({mx.data_seed(s, kt, r) for s in mx.SERIES for kt in mx.K_TRUES for r in mx.REPS}
           | {mx.data_seed(s, kt, r, mx.VERIFY_SEED_BASE) for s in mx.SERIES for kt in mx.K_TRUES for r in mx.REPS}
           | {mx2.data_seed(s, kt, r) for s in mx2.SERIES for kt in mx2.K_TRUES for r in mx2.REPS}
           | {hd.data_seed(kt, r) for kt in hd.K_TRUES for r in hd.REPS}
           | {fd.data_seed(s, kt, r) for s in fd.SERIES for kt in fd.K_TRUES for r in fd.REPS}
           | {kd.data_seed(s, kt, r) for s in kd.SERIES for kt in kd.K_TRUES for r in range(kd.N_REPLICATES)})
    new = xd.all_new_data_seeds()
    assert len(new) == 2 * 2 * 3 + 2 * 2 * 2 and not (new & old)
    der = lambda s: {kd.init_seed(d, t) for d in s for t in (0, 1)} | {kd.mc_seed(d, t) for d in s for t in (0, 1)} \
        | {fd.mask_seed(d) for d in s}                                                           # noqa: E731
    assert not (der(new) & der(old)) and not (der(new) & old) and not (new & der(old))


def test_abl_reuses_het_jobs_seeds_and_masks():
    het = {(j["dataset_id"], j["t"]): j for j in hd.build_main_manifest() if j["arm"] == "M1"}
    for j in xd.abl_manifest():
        h = het[(j["dataset_id"], j["t"])]
        assert (j["data_seed"], j["init_seed"], j["mc_seed"], j["mask_seed"]) == \
            (h["data_seed"], h["init_seed"], h["mc_seed"], h["mask_seed"])
    assert xd.abl_columns("M5") == list(range(5, 10)) and xd.abl_columns("M8") == list(range(10))
    assert xd.abl_families("M7") == ["poisson"] * 5 + ["gaussian"] * 5


def test_iter_rule_and_seeds_match_frozen_jobs():
    it = xd.it_manifest()
    orig = {j["fit_id"]: j for j in mx.build_main_manifest() + mx2.build_main_manifest()}
    for j in it:
        o = orig[j["source_fit_id"]]
        assert j["num_iter"] == 80 and int(o["num_iter"]) == 40 and o["rep"] == 0 and o["t"] == 0
        assert all(j[k] == o[k] for k in ("data_seed", "init_seed", "mc_seed", "fit_family_x", "estimate_mu",
                                          "preprocess", "k"))
    assert sorted({j["arm"] for j in it}) == ["B", "D"] and len({j["source_phase"] for j in it}) == 2


def test_yd_generator():
    for fy in xd.YD_FAMILIES:
        d = xd.yd_generate(fy, 3, 0)
        assert not xd.yd_check(fy, d["X"], d["Y"])
        assert np.array_equal(d["X"], xd.yd_generate(fy, 3, 0)["X"])
        assert np.allclose(d["mu"], hd.true_mu())
    p = xd.yd_generate("poisson", 7, 0)
    yu = p["Y"][np.triu_indices(150, 1)]
    assert abs(yu.mean() - 1.0) < 0.1 and xd.yd_w("poisson", 7) == 0.12
    assert abs(kd.poisson_y_mean_by_quadrature(xd.yd_w0("poisson", 7), 0.12, 7) - 1.0) < 1e-9


def test_heldout_scores_match_scipy_for_single_sample():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((20, 2, 1))
    test = fd.test_mask(123, n=20)
    eta = 0.3 + 0.5 * (Z[:, :, 0] @ Z[:, :, 0].T)
    Yg = eta + rng.standard_normal((20, 20))
    Yg = np.triu(Yg, 1) + np.triu(Yg, 1).T
    iu = np.where(np.triu(test, 1))
    g = xd.heldout_gaussian_logscore(Yg, test, Z, 0.3, 0.5, 1.7)
    assert np.isclose(g, stats.norm.logpdf(Yg[iu], eta[iu], 1.7).mean())
    Yp = np.triu(rng.poisson(np.exp(eta)), 1).astype(float)
    Yp = Yp + Yp.T
    p = xd.heldout_poisson_logscore(Yp, test, Z, 0.3, 0.5)
    assert np.isclose(p, stats.poisson.logpmf(Yp[iu], np.exp(eta[iu])).mean())


def _toy(fy, seed=0, n=30):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.integers(0, 2, (n, 2)), rng.poisson(2.0, (n, 2)), rng.normal(1.0, 1.0, (n, 2))]).astype(float)
    Y = rng.normal(0, 1, (n, n)) if fy == "gaussian" else rng.poisson(1.0, (n, n)).astype(float)
    Y = np.triu(Y, 1)
    return X, Y + Y.T


def test_no_leak_gaussian_and_poisson_y_toy():
    fams = ["bernoulli"] * 2 + ["poisson"] * 2 + ["gaussian"] * 2
    for fy in ("gaussian", "poisson"):
        X, Y = _toy(fy, 1)
        rng = np.random.default_rng(4)
        t = np.triu(rng.random(Y.shape) < 0.2, 1)
        test = t | t.T
        kw = dict(estimate_mu=True, family_x_list=fams, L=3, num_iter=3, numerics_mode="consistent",
                  failure_policy="fail_fast", init_seed=3, mc_seed=8, train_mask=~test & ~np.eye(30, dtype=bool))
        a = eri.run_em_intercept(X, Y, "gaussian", fy, 2, **kw)
        Y2 = Y.copy()
        Y2[test] = Y2[test] + 5.0
        b = eri.run_em_intercept(X, Y2, "gaussian", fy, 2, **kw)
        for k in ("Z_samples", "F", "mu", "sigma", "w0", "w", "sigma_y_est"):
            assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), (fy, k)


def test_capture_does_not_change_computation_and_matches_shorter_run():
    X, Y = _toy("gaussian", 2)
    Y = (Y > 0).astype(float)
    fams = ["bernoulli"] * 2 + ["poisson"] * 2 + ["gaussian"] * 2
    kw = dict(estimate_mu=True, family_x_list=fams, L=3, numerics_mode="consistent", failure_policy="fail_fast",
              init_seed=5, mc_seed=6)
    plain4 = eri.run_em_intercept(X, Y, "gaussian", "bernoulli", 2, num_iter=4, **kw)
    with rx._Capture(2) as cap:
        cap4 = eri.run_em_intercept(X, Y, "gaussian", "bernoulli", 2, num_iter=4, **kw)
    plain2 = eri.run_em_intercept(X, Y, "gaussian", "bernoulli", 2, num_iter=2, **kw)
    assert np.array_equal(plain4["Z_samples"], cap4["Z_samples"]) and np.array_equal(plain4["mu"], cap4["mu"])
    assert np.array_equal(cap.snap["Z_samples"], plain2["Z_samples"]) and np.array_equal(cap.snap["mu"], plain2["mu"])
    assert cap.snap["calc_w0"] == float(plain2["w0"]) and cap.snap["calc_w"] == float(plain2["w"])
    import model_dual_expfam_intercept as mi
    assert "calc_sigma" not in mi.DualExpFamLSMPerColumnInterceptConsistent.__dict__      # restored


def test_reading_direction():
    assert rx.reading("rmse_c_mean", 0.01, 0.1, "M5", "M1") == "M1 better"
    assert rx.reading("rmse_c_mean", -0.1, -0.01, "M5", "M1") == "M5 better"
    assert rx.reading("heldout_logscore", 0.01, 0.1, "Y1", "Y2") == "Y1 better"
    assert rx.reading("heldout_logscore", -0.1, -0.01, "Y1", "Y2") == "Y2 better"
    assert rx.reading("rmse_c_mean", -0.1, 0.1, "a", "b") == "no clear difference"


def test_contrast_counts_and_incomplete():
    rows = []
    for ds in ("d1", "d2", "d3"):
        for arm, v in (("A", 0.5), ("B", 0.4)):
            for t in ("0", "1"):
                rows.append(dict(dataset_id=ds, arm=arm, t=t, status="OK", rmse_c_mean=str(v), k_true="3"))
    rows[0]["status"] = "FAILED"                       # d1 A t0 failed -> d1 uses only t1
    rows[1]["status"] = "FAILED"                       # d1 A t1 failed -> d1 incomplete
    s, per = rx.contrast(rows, "A", "B", "rmse_c_mean", "K3", lambda r: True)
    assert s["n"] == 2 and s["incomplete"] == 1 and s["n_second_better"] == 2 and s["reading_boot"] == "B better"
