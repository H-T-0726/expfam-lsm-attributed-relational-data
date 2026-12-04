"""Tests for MUX-R2 / MUX-HET designs and runners (no experimental MCEM; tiny toy fits only)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
sys.path.insert(0, str(ROOT / "tools" / "research_audit"))
import em_runner_intercept as eri  # noqa: E402
import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import mu_x_design as mx  # noqa: E402
import mu_x_design_r2 as mx2  # noqa: E402
import mu_x_hetero_design as hd  # noqa: E402
import run_mux_het as rh  # noqa: E402


def _all_data_seeds():
    return {
        "mux": {mx.data_seed(s, kt, r) for s in mx.SERIES for kt in mx.K_TRUES for r in mx.REPS},
        "v3": {mx.data_seed(s, kt, r, mx.VERIFY_SEED_BASE) for s in mx.SERIES for kt in mx.K_TRUES for r in mx.REPS},
        "r2": {mx2.data_seed(s, kt, r) for s in mx2.SERIES for kt in mx2.K_TRUES for r in mx2.REPS},
        "het": {hd.data_seed(kt, r) for kt in hd.K_TRUES for r in hd.REPS},
        "fairx": {fd.data_seed(s, kt, r) for s in fd.SERIES for kt in fd.K_TRUES for r in fd.REPS},
        "kexp2_misspeck": {kd.data_seed(s, kt, r) for s in kd.SERIES for kt in kd.K_TRUES
                           for r in range(kd.N_REPLICATES)},
    }


INTENDED_REUSE = {("fairx", "kexp2_misspeck")}       # FAIR-X PB reuses K-exp2 series A data by design


def test_seed_sets_disjoint_including_derived_seeds():
    sets = _all_data_seeds()
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (a, b) not in INTENDED_REUSE:
                assert not (sets[a] & sets[b]), (a, b)
    derived = {n: {f(ds, t) for ds in s for t in (0, 1) for f in (kd.init_seed, kd.mc_seed)} | {fd.mask_seed(ds) for ds in s}
               for n, s in sets.items()}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (a, b) not in INTENDED_REUSE:
                assert not (derived[a] & derived[b]), (a, b)


def test_r2_is_mux_design_with_new_seeds_only():
    m1, m2 = mx.build_main_manifest(), mx2.build_main_manifest()
    assert len(m2) == 200 and len(mx2.build_heldout_manifest()) == 40
    strip = lambda j: {k: v for k, v in j.items() if k not in ("fit_id", "dataset_id", "data_seed", "init_seed",
                                                                 "mc_seed", "mask_seed")}
    assert [strip(j) for j in m1] == [strip(j) for j in m2]
    a = mx2.generate("PB", 3, 0, mx2.calibration(3))
    b = mx.generate("PB", 3, 0, mx.calibration(3), base=mx2.SEED_BASE)
    assert np.array_equal(a["X"], b["X"]) and a["seed"] == mx2.SEED_BASE + 30
    assert all(j["fit_id"].startswith("MRM-") for j in m2)


def test_r2_runner_rebinds_design():
    import importlib
    import run_mux_comparison as rm
    orig = rm.mx
    try:
        importlib.import_module("run_mux_r2")
        assert rm.mx is mx2 and "tools/research_audit/run_mux_r2.py" in rm.OWN_CODE
    finally:
        rm.mx = orig
        sys.modules.pop("run_mux_r2", None)


def test_het_generator_and_manifest():
    d = hd.generate(3, 0, hd.calibration(3))
    assert not hd.check_data(d["X"], d["Y"])
    assert np.array_equal(d["X"], hd.generate(3, 0, hd.calibration(3))["X"])
    assert np.allclose(d["mu"][:5], np.linspace(-2.5, 1.0, 5)) and np.allclose(d["mu"][10:], np.linspace(-1, 3, 5))
    g = d["X"][:, 10:] - d["eta_x"][:, 10:]
    assert abs(g.std() - 1.0) < 0.1
    main, held = hd.build_main_manifest(), hd.build_heldout_manifest()
    assert len(main) == 80 and len(held) == 20 and len({j["fit_id"] for j in main + held}) == 100
    s = hd.x_information_share(d["F"], d["eta_x"])
    assert abs(s["bernoulli"] + s["poisson"] + s["gaussian"] - 1) < 1e-12


def _toy(seed=0, n=30):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.integers(0, 2, (n, 2)), rng.poisson(2.0, (n, 2)), rng.normal(1.0, 1.0, (n, 2))]).astype(float)
    Y = np.triu(rng.integers(0, 2, (n, n)), 1).astype(float)
    return X, Y + Y.T


def test_y_only_ignores_x():
    X, Y = _toy()
    fams = ["bernoulli"] * 2 + ["poisson"] * 2 + ["gaussian"] * 2
    kw = dict(estimate_mu=False, family_x_list=fams, fix_x=True, L=3, num_iter=3, numerics_mode="consistent",
              failure_policy="fail_fast", init_seed=3, mc_seed=8)
    a = eri.run_em_intercept(X, Y, "gaussian", "bernoulli", 2, **kw)
    X2 = X.copy()
    X2[:, :2] = 1 - X2[:, :2]
    X2[:, 2:4] = X2[:, 2:4] * 3
    X2[:, 4:] = -X2[:, 4:]
    b = eri.run_em_intercept(X2, Y, "gaussian", "bernoulli", 2, **kw)
    assert np.array_equal(a["Z_samples"], b["Z_samples"]) and np.all(a["F"] == 0)


def test_heldout_mask_no_leak_toy():
    X, Y = _toy(1)
    fams = ["bernoulli"] * 2 + ["poisson"] * 2 + ["gaussian"] * 2
    rng = np.random.default_rng(4)
    t = np.triu(rng.random(Y.shape) < 0.2, 1)
    test = t | t.T
    kw = dict(estimate_mu=True, family_x_list=fams, L=3, num_iter=3, numerics_mode="consistent",
              failure_policy="fail_fast", init_seed=3, mc_seed=8, train_mask=~test & ~np.eye(30, dtype=bool))
    a = eri.run_em_intercept(X, Y, "gaussian", "bernoulli", 2, **kw)
    Y2 = Y.copy()
    Y2[test] = 1 - Y2[test]
    b = eri.run_em_intercept(X, Y2, "gaussian", "bernoulli", 2, **kw)
    for k in ("Z_samples", "F", "mu", "sigma", "w0", "w"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k


def test_het_fit_one_rows(tmp_path):
    jobs = {j["fit_id"]: j for j in hd.build_main_manifest() + hd.build_heldout_manifest()}

    def fake(X, Y, job, train_mask=None):
        k = int(job["k"])
        Zs = np.random.default_rng(int(job["init_seed"])).standard_normal((150, k, 10))
        return dict(Z_est=Zs[:, :, -1], Z_samples=Zs, F=np.ones((15, k)), sigma=np.eye(15), mu=np.full(15, 0.1),
                    w0=-1.0, w=1.0, Q_strict=-1.0, num_params=1, num_params_with_mu=16,
                    mstep_q_history=[{"q_after": -2.0, "q_before": -3.0, "decreased": False},
                                     {"q_after": -1.0, "q_before": -2.0, "decreased": False}])
    r = rh.fit_one(jobs["MHM-KT3-r0-M1-t0"], str(tmp_path), None, fake)
    assert r["status"] == "OK" and r["mu_rmse_poisson"] and r["F_rmse_gaussian"] and r["state_sha256"]
    r3 = rh.fit_one(jobs["MHM-KT3-r0-M3-t0"], None, None, fake)
    assert r3["mu_rmse_gaussian"] and r3["mu_rmse_poisson"] == ""
    r4 = rh.fit_one(jobs["MHM-KT3-r0-M4-t0"], None, None, fake)
    assert r4["F_rmse_gaussian"] == "" and r4["mu_rmse_gaussian"] == ""
    h = rh.fit_one(jobs["MHH-KT7-r0-M3-t0"], None, None, fake)
    assert h["heldout_logscore"]

    def nan_fit(*a, **k):
        out = fake(*a, **k)
        out["F"] = np.full((15, int(a[2]["k"])), np.nan)
        return out
    f = rh.fit_one(jobs["MHM-KT3-r0-M1-t1"], None, None, nan_fit)
    assert f["status"] == "FAILED" and "non-finite F" in f["failure_reason"]


def test_reading_direction():
    assert rh.reading("rmse_c_mean", 0.01, 0.1) == "second better"
    assert rh.reading("rmse_c_mean", -0.1, -0.01) == "first better"
    assert rh.reading("heldout_logscore", 0.01, 0.1) == "first better"
