"""Tests for the FAIR-X design and runner (fake fits only; no MCEM is run here)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
sys.path.insert(0, str(ROOT / "tools" / "research_audit"))
import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import run_fair_x_comparison as rf  # noqa: E402


def test_manifest_counts_and_pairing():
    main, held = fd.build_main_manifest(), fd.build_heldout_manifest()
    assert len(main) == 640 and len(held) == 80
    assert len({j["fit_id"] for j in main + held}) == 720
    # the arms of one dataset / init share data, init and MC seeds (paired)
    for t in fd.INITS:
        seeds = {(j["data_seed"], j["init_seed"], j["mc_seed"]) for j in main
                 if j["dataset_id"] == "FX-PB-KT3-r0" and j["t"] == t}
        assert len(seeds) == 1
    # init and MC seeds of the two budgets are the same (paired budgets)
    a = [j for j in main if j["dataset_id"] == "FX-BB-KT7-r4" and j["arm"] == "GS" and j["t"] == 1]
    assert len(a) == 2 and a[0]["init_seed"] == a[1]["init_seed"] and a[0]["mc_seed"] == a[1]["mc_seed"]


def test_seeds():
    assert fd.data_seed("PB", 3, 2) == kd.data_seed("A", 3, 2)
    bb = {fd.data_seed("BB", kt, r) for kt in fd.K_TRUES for r in fd.REPS}
    kex = {kd.data_seed(s, kt, r) for s in kd.SERIES for kt in kd.K_TRUES for r in range(kd.N_REPLICATES)}
    assert not bb & kex and len(bb) == 20
    ds = fd.data_seed("BB", 3, 0)
    assert fd.mask_seed(ds) not in {fd.init_seed(ds, t) for t in fd.INITS} | {fd.mc_seed(ds, t) for t in fd.INITS}


def test_fit_families():
    m = {(j["series"], j["arm"]): j["fit_family_x"] for j in fd.build_main_manifest()}
    assert m[("PB", "COR")] == "poisson" and m[("BB", "COR")] == "bernoulli"
    assert all(m[(s, a)] == "gaussian" for s in fd.SERIES for a in ("GS", "GC", "GR"))
    assert all(j["fit_family_y"] == "bernoulli" for j in fd.build_main_manifest())


def test_preprocess():
    X = np.random.default_rng(0).poisson(2.0, size=(150, 15)).astype(float)
    S, C, R = fd.preprocess(X, "standardize"), fd.preprocess(X, "center"), fd.preprocess(X, "none")
    assert np.allclose(S.mean(0), 0) and np.allclose(S.std(0), 1)
    assert np.allclose(C.mean(0), 0) and np.allclose(C, X - X.mean(0))
    assert R is X
    X[:, 0] = 1.0
    with pytest.raises(fd.DesignStop):
        fd.preprocess(X, "standardize")


def test_procrustes():
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((150, 3))
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    assert fd.procrustes_rmse(Z @ Q, Z, True) < 1e-12
    assert fd.procrustes_rmse(Z @ Q, Z, False) < 1e-12
    shifted = Z @ Q + 0.7                                  # translation: removed only when centring
    assert fd.procrustes_rmse(shifted, Z, True) < 1e-12
    assert fd.procrustes_rmse(shifted, Z, False) > 0.1


def test_masks():
    t = fd.test_mask(fd.data_seed("PB", 3, 0))
    assert np.array_equal(t, t.T) and not t.diagonal().any()
    assert np.triu(t, 1).sum() == round(0.2 * 150 * 149 / 2)
    tr = fd.train_mask_from_test(t)
    assert not (tr & t).any() and not tr.diagonal().any()
    assert np.array_equal(t, fd.test_mask(fd.data_seed("PB", 3, 0)))


def test_heldout_score_matches_brute_force():
    rng = np.random.default_rng(2)
    n, k, L = 12, 2, 3
    Y = rng.integers(0, 2, (n, n)).astype(float)
    Y = np.triu(Y, 1); Y = Y + Y.T
    test = np.zeros((n, n), bool); test[0, 1:5] = True; test = test | test.T
    Zs = rng.standard_normal((n, k, L))
    w0, w = -0.5, 0.8
    s = []
    for j in range(1, 5):
        p = [1 / (1 + np.exp(-(w0 + w * Zs[0, :, l] @ Zs[j, :, l]))) for l in range(L)]
        lik = [pl if Y[0, j] == 1 else 1 - pl for pl in p]
        s.append(np.log(np.mean(lik)))
    assert abs(fd.heldout_bernoulli_logscore(Y, test, Zs, w0, w) - np.mean(s)) < 1e-12


def _fake_fit(ok=True):
    def f(X, Y, job, train_mask=None):
        n, k = X.shape[0], int(job["k"])
        rng = np.random.default_rng(int(job["init_seed"]))
        Zs = rng.standard_normal((n, k, 10))
        if not ok:
            raise FloatingPointError("fake failure")
        return dict(Z_est=Zs[:, :, -1], Z_samples=Zs, F=np.zeros((X.shape[1], k)), sigma=np.eye(X.shape[1]),
                    w0=-1.0, w=1.0, Q_strict=-1.0, q_bic_failed=False, nan_count=0, retry_count=0,
                    replacement_count=0, seed_rescue_count=0,
                    mstep_q_history=[{"q_after": -2.0, "decreased": False}, {"q_after": -1.0, "decreased": False}])
    return f


def test_fit_one_records(tmp_path):
    jobs = {j["fit_id"]: j for j in fd.build_main_manifest() + fd.build_heldout_manifest()}
    r = rf.fit_one(jobs["FXM-BB-KT3-r0-GS-t0-it10"], str(tmp_path), None, _fake_fit())
    assert r["status"] == "OK" and r["state_sha256"] and float(r["rmse_c_mean"]) > 0
    assert r["x_used_hash"] != r["x_hash"]                 # standardised input reached the fit
    h = rf.fit_one(jobs["FXH-PB-KT3-r0-COR-t0-it40"], str(tmp_path), None, _fake_fit())
    assert h["status"] == "OK" and h["heldout_logscore"] and h["n_test_pairs"] == round(0.2 * 150 * 149 / 2)
    f = rf.fit_one(jobs["FXM-PB-KT3-r0-COR-t1-it40"], str(tmp_path), None, _fake_fit(ok=False))
    assert f["status"] == "FAILED" and "fake failure" in f["failure_reason"] and not f["state_file"]
    s = rf.fit_one(jobs["FXM-PB-KT3-r1-COR-t1-it40"], None, {"x_hash": "x", "y_hash": "y"}, _fake_fit())
    assert s["status"] == "STOP_DATA_HASH"


def test_paired_analysis_keeps_incomplete():
    rows = []
    for rep, (cor, gs) in enumerate([(0.2, 0.3), (0.2, 0.25), (0.3, 0.2)]):
        for t in ("0", "1"):
            for arm, v in (("COR", cor), ("GS", gs)):
                rows.append(dict(dataset_id=f"d{rep}", series="PB", k_true="3", arm=arm, t=t, num_iter="40",
                                 status="OK", rmse_c_mean=repr(v)))
    rows.append(dict(dataset_id="d3", series="PB", k_true="3", arm="COR", t="0", num_iter="40", status="FAILED",
                     rmse_c_mean=""))
    rows.append(dict(dataset_id="d3", series="PB", k_true="3", arm="GS", t="0", num_iter="40", status="OK",
                     rmse_c_mean="0.5"))
    per, summ = rf.paired(rows, "GS", 40, "rmse_c_mean", [("PB", 3)])
    s = summ[0]
    assert s["n"] == 3 and s["incomplete"] == 1 and s["count_D_pos"] == 2
    assert abs(s["mean_D"] - (0.1 + 0.05 - 0.1) / 3) < 1e-12
    assert any(p["status"] == "INCOMPLETE" for p in per)


def test_reading_rule():
    assert rf.reading(0.01, 0.2) == "COR better"
    assert rf.reading(-0.2, -0.01) == "comparator better"
    assert rf.reading(-0.1, 0.1) == "no clear difference"
