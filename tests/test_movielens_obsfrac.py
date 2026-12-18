"""Design / leak tests of the (prepared, not run) MovieLens observation-fraction experiment."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "research_audit"), str(ROOT / "expfam" / "src" / "experimental")]
import formal_model as fmod  # noqa: E402
import movielens_formal_prep as mp  # noqa: E402
import run_movielens_formal as rmf  # noqa: E402
import run_movielens_obsfrac as rof  # noqa: E402

EYE = np.eye(100, dtype=bool)


@pytest.mark.parametrize("s", [0, 2, 29])
def test_masks_nested_sized_disjoint_from_hidden(s):
    test = mp.pair_test_mask(s)
    prev = None
    for f in (0.1, 0.2, 0.4, 0.8):
        m = rof.train_mask(s, f)
        assert np.array_equal(m, m.T) and not m.diagonal().any()
        assert (m & rof.UP).sum() == rof.N_KEEP[f]
        assert not (m & test).any()
        if prev is not None:
            assert np.all(prev <= m)
        prev = m
    assert np.array_equal(rof.train_mask(s, 0.8), ~test & ~EYE)


def test_masks_do_not_read_any_rating_value(monkeypatch):
    rof.train_order.cache_clear()

    def boom(*a, **k):
        raise AssertionError("rating data read")
    for name in ("split_train", "eval_Y", "corpus"):
        monkeypatch.setattr(mp, name, boom)
    m = rof.train_mask(7, 0.1)
    assert (m & rof.UP).sum() == 495
    rof.train_order.cache_clear()


def test_manifest_and_seeds():
    js = rof.manifest()
    assert len(js) == 540 and len({j["fit_id"] for j in js}) == 540
    for j in js:
        sd = mp.seeds(j["split"], j["t"])
        assert (j["init_seed"], j["mc_seed"]) == (sd["init_seed"], sd["mc_seed"])
        assert j["cond"] in ("M0", "M1", "M2") and j["obs_frac"] in (0.4, 0.2, 0.1)


def test_unobserved_values_do_not_change_a_synthetic_fit():
    """n = 100 synthetic Poisson-Y data with the real 10 % mask of split 0: changing every value outside the
    mask (hidden and dropped training pairs) leaves the fit bit-identical."""
    g = np.random.default_rng(3)
    Z = g.standard_normal((100, 3)) * 0.5
    X = np.column_stack([(g.random((100, 15)) < 0.3).astype(float), g.standard_normal(100)])
    Y = np.triu(g.poisson(np.exp(1.0 + 0.5 * Z @ Z.T)), 1).astype(float)
    Y = Y + Y.T
    m = rof.train_mask(0, 0.1)
    Y2 = Y.copy()
    noise = np.triu(g.integers(0, 80, Y.shape), 1).astype(float)
    Y2[~m] = (noise + noise.T)[~m]
    tm = m | EYE
    kw = rmf.fit_kwargs("M2")
    out = []
    for y in (rof.apply_mask(Y, m), rof.apply_mask(Y2, m), Y, Y2):
        out.append(fmod.fit_formal(X, y, kw["family_y"], 3, family_x=kw["family_x"],
                                   family_x_list=kw["family_x_list"], estimate_mu=kw["estimate_mu"], num_iter=2,
                                   init_seed=1, mc_seed=2, train_mask=tm, fix_x=kw["fix_x"]))
    for r in out[1:]:
        for k in ("Z_samples", "F", "mu", "w0", "w", "Q_strict"):
            assert np.array_equal(np.asarray(out[0][k]), np.asarray(r[k])), k


def test_fit_job_wrapper_uses_masked_data_and_restores(monkeypatch):
    seen = {}

    def fake(job, tmpdir, expected):
        d = rmf.data(job["split"])
        seen["n_obs"] = int((d["train_mask"] & rof.UP).sum())
        seen["y_out"] = float(np.abs(d["Y_fit"][~d["train_mask"]]).sum())
        return {"fit_id": job["fit_id"], "status": "OK"}
    monkeypatch.setattr(rmf, "fit_job", fake)
    monkeypatch.setattr(rof, "hashes", lambda s, f: {"train_mask_sha256": "x"})
    orig = rmf.data
    monkeypatch.setattr(rof, "data_frac", lambda s, f: {
        "train_mask": rof.train_mask(s, f) | EYE, "Y_fit": rof.apply_mask(np.ones((100, 100)), rof.train_mask(s, f))})
    row = rof.fit_job(rof._job(0, 0.2, "M2", 0), None, None)
    assert seen == {"n_obs": 990, "y_out": 0.0} and row["obs_frac"] == 0.2
    assert rmf.data is orig


@pytest.mark.skipif(not (rmf.PDIR / "expected_hashes.json").exists() or not mp.mlv.ZIP_PATH.exists(),
                    reason="needs the local MovieLens zip and the frozen ML-FORMAL protocol")
def test_frac80_data_is_the_frozen_main_run_data():
    exp = json.loads((rmf.PDIR / "expected_hashes.json").read_text())
    for s in (0, 2):
        hs = rof.hashes(s, 0.8)
        e = exp[f"ML-s{s:02d}-M2-t0"]
        assert all(hs[k] == e[k] for k in e)


@pytest.mark.skipif(not mp.mlv.ZIP_PATH.exists(), reason="needs the local MovieLens zip")
def test_fit_job_wrapper_with_real_data_frac(monkeypatch):
    """Unmocked data_frac inside the patched rmf.data (the v1 RecursionError): the wrapper must see the masked
    real data and restore rmf.data."""
    seen = {}

    def fake(job, tmpdir, expected):
        d = rmf.data(job["split"])
        seen["n_obs"] = int((d["train_mask"] & rof.UP).sum())
        seen["y_out"] = float(np.abs(d["Y_fit"][~d["train_mask"]]).sum())
        seen["diag"] = bool(d["train_mask"].diagonal().all())
        return {"fit_id": job["fit_id"], "status": "OK"}
    monkeypatch.setattr(rmf, "fit_job", fake)
    orig = rmf.data
    row = rof.fit_job(rof._job(1, 0.1, "M0", 0), None, None)
    assert seen == {"n_obs": 495, "y_out": 0.0, "diag": True} and rmf.data is orig
    assert row["train_mask_sha256"] == rof.hashes(1, 0.1)["train_mask_sha256"]
