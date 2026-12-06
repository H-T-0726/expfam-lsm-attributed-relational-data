"""Tests for the MUX runner (fake fits only; no MCEM)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
sys.path.insert(0, str(ROOT / "tools" / "research_audit"))
import mu_x_design as mx  # noqa: E402
import run_mux_comparison as rm  # noqa: E402


def _fake(ok=True):
    def f(X, Y, job, train_mask=None):
        n, k = X.shape[0], int(job["k"])
        if not ok:
            raise FloatingPointError("fake failure")
        Zs = np.random.default_rng(int(job["init_seed"])).standard_normal((n, k, 10))
        mu = np.full(X.shape[1], 0.3) if job["estimate_mu"] else np.zeros(X.shape[1])
        return dict(Z_est=Zs[:, :, -1], Z_samples=Zs, F=np.zeros((X.shape[1], k)), sigma=np.eye(X.shape[1]),
                    mu=mu, w0=-1.0, w=1.0, Q_strict=-1.0, q_bic_failed=False, num_params=42,
                    num_params_with_mu=57 if job["estimate_mu"] else 42,
                    mstep_q_history=[{"q_after": -2.0, "decreased": False}, {"q_after": -1.0, "decreased": False}])
    return f


def test_fit_one_rows(tmp_path):
    jobs = {j["fit_id"]: j for j in mx.build_main_manifest() + mx.build_heldout_manifest()}
    b = rm.fit_one(jobs["MXM-PB-KT3-r0-B-t0"], str(tmp_path), None, _fake())
    assert b["status"] == "OK" and b["mu_rmse"] and b["state_sha256"]
    r = rm.fit_one(jobs["MXM-PB-KT3-r0-R-t0"], None, None, _fake())
    assert r["status"] == "OK" and r["mu_rmse"] == ""                       # Gaussian arms: no mu error
    h = rm.fit_one(jobs["MXH-BB-KT7-r1-D-t0"], None, None, _fake())
    assert h["heldout_logscore"] and h["n_test_pairs"] == round(0.2 * 150 * 149 / 2)
    f = rm.fit_one(jobs["MXM-BB-KT3-r0-A-t1"], None, None, _fake(ok=False))
    assert f["status"] == "FAILED" and "fake failure" in f["failure_reason"]
    s = rm.fit_one(jobs["MXM-BB-KT3-r0-A-t1"], None, {"x_hash": "x", "y_hash": "y"}, _fake())
    assert s["status"] == "STOP_DATA_HASH"


def test_paired_keeps_failures_incomplete():
    rows = []
    for rep, (b, d) in enumerate([(0.2, 0.3), (0.25, 0.2)]):
        for t in ("0", "1"):
            rows += [dict(dataset_id=f"x{rep}", series="PB", k_true="3", arm="B", t=t, status="OK", rmse_c_mean=repr(b)),
                     dict(dataset_id=f"x{rep}", series="PB", k_true="3", arm="D", t=t, status="OK", rmse_c_mean=repr(d))]
    rows += [dict(dataset_id="x2", series="PB", k_true="3", arm="B", t="0", status="FAILED", rmse_c_mean=""),
             dict(dataset_id="x2", series="PB", k_true="3", arm="D", t="0", status="OK", rmse_c_mean="0.4")]
    per, summ = rm.paired(rows, "D", "B", "rmse_c_mean", [("PB", 3)])
    assert summ[0]["n"] == 2 and summ[0]["incomplete"] == 1 and summ[0]["count_D_pos"] == 1
    assert abs(summ[0]["mean_D"] - (0.1 - 0.05) / 2) < 1e-12


def test_reading():
    assert rm.reading(0.01, 0.1) == "first-arm better"
    assert rm.reading(-0.1, -0.01) == "second-arm better"
    assert rm.reading(-0.1, 0.1) == "no clear difference"
