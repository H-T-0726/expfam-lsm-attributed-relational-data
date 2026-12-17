"""Tests of FORMAL Y-MISSPEC (no research fit; the technical fits use pilot data, rep 100, 2 iterations).

python -m pytest tools/research_audit/test_formal_y_misspec.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_formal_y_misspec as ay  # noqa: E402
import run_formal_y_misspec as ym  # noqa: E402

Y = ym.Y
ADDED = {"fit_id", "sub", "ym_arm", "family_y", "correct_fit_id", "true_family_y", "n"}


def test_manifest_and_pairing():
    js = Y.manifest()
    assert len(js) == 80 == len({j["fit_id"] for j in js})
    assert len({(j["sub"], j["data_seed"]) for j in js}) == 40
    corr = {j["fit_id"]: j for j in Y.a2_correct_jobs() + Y.r1a_correct_jobs()}
    assert len(corr) == 80
    for j in js:
        c = corr[j["correct_fit_id"]]
        assert j["family_y"] == "gaussian" and int(j["num_iter"]) == 40 and j["k"] == j["k_true"]
        assert {k: v for k, v in j.items() if k not in ADDED} == {k: v for k, v in c.items() if k not in ADDED}
    assert {j["family_y"] for j in Y.a2_correct_jobs()} == {"poisson"}
    assert {j["fit_family_x"] for j in Y.a2_correct_jobs()} == {"poisson"}
    assert {j["xset"] for j in Y.r1a_correct_jobs()} == {"P"} and {j["regime"] for j in Y.r1a_correct_jobs()} == {"I"}


def test_pilot_not_research():
    for j in Y.pilot_jobs():
        assert j["rep"] == Y.PILOT_REP and j["rep"] not in Y.REPS and j["family_y"] == "gaussian"
        assert j["data_seed"] not in (ym.fm.new_data_seeds() | ym.r3d.new_data_seeds())
    assert all(j["rep"] == 0 and j["_reproduce"] for j in ym._repro_jobs())


class _Sentinel(Exception):
    pass


def _record(calls):
    def fake(X, Yo, family_y, k, **kw):
        calls.append(family_y)
        raise _Sentinel("stop")
    return fake


@pytest.mark.parametrize("sub", ["YM-P", "YM-B"])
def test_only_family_y_is_swapped(monkeypatch, sub):
    calls = []
    monkeypatch.setattr(ym.fmod, "fit_formal", _record(calls))
    job = next(j for j in Y.pilot_jobs() if j["sub"] == sub)
    orig = ym.rr3.fmod
    row = ym.fit_job(job, None, None, 2)
    assert calls == ["gaussian"] and row["status"] == "FAILED" and "_Sentinel" in row["failure_reason"]
    assert ym.rr3.fmod is orig and row["family_y"] == "gaussian"
    calls.clear()
    rj = next(j for j in ym._repro_jobs() if j["sub"] == sub)
    ym.fit_job(rj, None, None, 2)
    assert calls == ["poisson" if sub == "YM-P" else "bernoulli"]


@pytest.mark.parametrize("sub", ["YM-P", "YM-B"])
def test_technical_fit_on_pilot_data(tmp_path, sub):
    job = next(j for j in Y.pilot_jobs() if j["sub"] == sub)
    row = ym.fit_job(job, str(tmp_path), None, 2)
    assert row["status"] == "OK", row["failure_reason"]
    assert np.isfinite(float(row["rmse_c_mean"])) and float(row["sigma_y_hat"]) > 0
    assert row.get("heldout_logscore", "") == "" and row["family_y"] == "gaussian" and int(row["num_iter"]) == 2
    assert (tmp_path / row["state_file"]).exists()


def test_execute_and_pilot_refuse_without_approval():
    if not (ym.PDIR / "protocol.json").exists():
        with pytest.raises(FileNotFoundError):
            ym.cmd_execute(False)
        with pytest.raises(FileNotFoundError):
            ym.cmd_pilot()
        return
    if not (ym.PDIR / "APPROVAL.txt").exists():
        with pytest.raises(ym.rm.Stop):
            ym.cmd_execute(False)
        with pytest.raises(ym.rm.Stop):
            ym.cmd_pilot()
        assert not ym.RUN.exists() and not ym.PILOT_DIR.exists()


def test_frozen_protocol_verifies_if_present():
    if not (ym.PDIR / "protocol.json").exists():
        pytest.skip("not frozen yet")
    p = json.loads((ym.PDIR / "protocol.json").read_text())
    assert ym.verify_frozen(p) == [] and p["git_dirty"] == "" and p["expected_new_fits"] == 80
    assert p["pairing"]["checks"]["data_hash_mismatch"] == [] and p["pairing"]["init_independence"]["ok"]


def _fake(rng, fail=None):
    new, corr = [], {s: {} for s in Y.SUBEXP}
    for j in Y.manifest():
        base = 0.2 + 0.01 * j["rep"]
        shift = 0.05 if j["sub"] == "YM-P" else (-0.01 if j["rep"] % 2 else 0.02)
        new.append({**j, "status": "FAILED" if j["fit_id"] == fail else "OK",
                    "rmse_c_mean": repr(base + shift + 0.001 * j["t"]), "w_hat": "0.5", "sigma_y_hat": "1.1",
                    "mstep_q_decreases": "0"})
        corr[j["sub"]][j["correct_fit_id"]] = {"status": "OK", "rmse_c_mean": repr(base + 0.001 * j["t"]),
                                              "w_hat": "0.12", "mstep_q_decreases": "1"}
    return pd.DataFrame(new), corr


def test_analysis_on_fake_fits(tmp_path):
    new, corr = _fake(np.random.default_rng(0))
    rep = ay.analyse(new, corr, tmp_path / "an")
    assert rep["missing"] == [] and rep["extra"] == [] and rep["excluded_datasets"] == 0
    con = pd.read_csv(tmp_path / "an" / "contrasts.csv")
    p = con[(con.level == "primary") & (con["sub"] == "YM-P")]
    assert len(p) == 2 and np.allclose(p.mean_delta, 0.05) and (p.n_wrong_worse == 10).all()
    b = con[(con.level == "primary") & (con["sub"] == "YM-B") & (con.k_true.astype(str) == "3")].iloc[0]
    assert (b.n_datasets, b.n_wrong_worse, b.n_wrong_better) == (10, 5, 5)
    assert np.isclose(b.mean_delta, 0.005) and b.t_ci_low < 0.005 < b.t_ci_high
    assert len(con) == 6
    for f in ("per_fit_paired.csv", "per_dataset.csv", "descriptive.csv", "excluded.csv"):
        assert (tmp_path / "an" / f).exists()


def test_analysis_excludes_failed_dataset_only(tmp_path):
    fail = Y.manifest()[0]["fit_id"]
    new, corr = _fake(np.random.default_rng(0), fail=fail)
    rep = ay.analyse(new, corr, None)
    assert rep["excluded_datasets"] == 1
    c = pd.DataFrame(rep["contrasts"])
    first = Y.manifest()[0]
    row = c[(c.level == "primary") & (c["sub"] == first["sub"]) & (c.k_true.astype(str) == str(first["k_true"]))]
    assert int(row.n_datasets.iloc[0]) == 9
