"""Tests of FORMAL R2-K / R3-K protocol v4 (plan B); no research fit.

python -m pytest tools/research_audit/test_formal_r2k_r3k_v4.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_formal_r2k_r3k_v4 as av4  # noqa: E402
import run_formal_r2k_r3k_v4 as v4  # noqa: E402

D, rk, rm = v4.D, v4.rk, v4.rm


def test_manifest_is_v3_without_d5_and_applicable():
    js = v4.jobs()
    assert len(js) == 1600 and len({j["fit_id"] for j in js}) == 1600
    assert {int(j["d"]) for j in js} == {15, 60} and {int(j["n"]) for j in js} == {75, 150, 300}
    fields, v3rows = v4._v3_manifest_rows()
    by = {r["fit_id"]: r for r in v3rows}
    assert all(all(str(j[k]) == by[j["fit_id"]][k] for k in fields) for j in js)
    assert len(v3rows) - len(js) == 800 and all(r["d"] == "5" for r in v3rows if r["fit_id"] not in
                                                {j["fit_id"] for j in js})
    ap = v4.applicability(js)
    assert ap and all(r["applicable"] for r in ap)
    assert all(r["k_fit_le_d"] and r["k_gen_le_d"] and r["p_K"] == r["p_F_generic"] > 0 for r in ap)
    assert sum(r["fits"] for r in ap) == 1600
    assert max(int(j["k"]) - int(j["d"]) for j in js) == -3
    # the excluded d = 5 cells are exactly the ones with K_fit > d somewhere in their candidate set
    v3ap = v4.applicability(D.manifest())
    assert {(r["exp"], r["mode"], r["d"], r["k_true"]) for r in v3ap if not r["applicable"]} == \
        {("R3K", m, 5, kt) for m in ("A", "B") for kt in (3, 7, 9)}


def test_p_f_formula():
    assert v4.p_f(12, 5) == 15 and 12 * 5 - 66 == -6       # p_K negative, p_F capped at d(d+1)/2
    assert all(v4.p_f(k, 15) == k * 15 - k * (k - 1) // 2 for k in range(1, 16))
    assert v4.p_f(6, 5) == 15 == 6 * 5 - 15                  # K = d + 1: equal by coincidence


def test_seeds_and_pilot_not_research():
    js = v4.jobs()
    m = {}
    for j in js:
        m.setdefault((j["data_seed"], j["t"]), set()).add((j["init_seed"], j["mc_seed"]))
    assert len({j["data_seed"] for j in js}) == 90 and len(m) == 180 and all(len(v) == 1 for v in m.values())
    assert len({next(iter(v)) for v in m.values()}) == 180
    for j in v4.pilot_jobs():
        assert j["rep"] == rk.PILOT_REP and j["rep"] not in D.REPS and j["data_seed"] not in D.new_data_seeds()
        assert int(j["d"]) == 60 and int(j["k"]) == 12


def test_manifest_bytes_equal_v3_subset(tmp_path):
    fields, _ = v4._v3_manifest_rows()
    p = tmp_path / "manifest.csv"
    rm.write_csv_new(p, v4.jobs(), fields)
    assert rk.sha_lf(p) == v4._sha_bytes(v4._manifest_bytes_from_v3())


def test_execute_and_pilot_refuse_without_approval():
    if not (v4.PDIR / "protocol.json").exists():
        with pytest.raises(FileNotFoundError):
            v4.cmd_execute(False)
        return
    assert not (v4.PDIR / "APPROVAL.txt").exists() or "APPROVED-BY-RESEARCHER" in (v4.PDIR / "APPROVAL.txt").read_text(
        encoding="utf-8-sig")
    if not (v4.PDIR / "APPROVAL.txt").exists():
        with pytest.raises(rm.Stop):
            v4.cmd_execute(False)
        with pytest.raises(rm.Stop):
            v4.cmd_pilot()
        assert not (rk.OUT / "run").exists() and not v4.PILOT_DIR.exists()


def test_frozen_v4_verifies_if_present():
    if not (v4.PDIR / "protocol.json").exists():
        pytest.skip("not frozen yet")
    p = json.loads((v4.PDIR / "protocol.json").read_text())
    assert rk.verify_frozen(p, v4.PDIR) == []
    assert p["expected_new_fits"] == 1600 and p["manifest_sha256"] == rm.manifest_sha(v4.jobs())
    assert p["supersedes"]["sha256"].startswith("9141b253") and p["git_dirty"] == ""
    assert all(p["support_files_copied_from_v3"].values()) and p["applicability"]["all_applicable"]


def _fake(rng):
    rows = []
    for j in v4.jobs() + list(D.baseline_jobs()):
        r = {**j, "status": "OK", "failure_reason": "", "runtime_s": 1.0, "mstep_q_decreases": 0, "peak_mem_mb": 1.0,
             "state_file": "", "state_sha256": ""}
        for s in D.STATES:
            e = abs(j["k"] - j["k_true"])
            r[f"C_Q_{s}"] = 1000 + 10 * (e if j["k"] >= j["k_true"] else 2 * e) + rng.random()
            r[f"C_Lap_{s}"] = 1000 + 10 * e + rng.random()
            bad = j["exp"] == "R2K" and j["n"] == 75 and j["k_true"] == 9 and j["k"] == 12 and j["rep"] < 2
            r[f"C_Lap_status_{s}"] = "NO_OK_START" if bad else "OK"
            r[f"rmse_c_mean_{s}"] = 0.3
        rows.append(r)
    return pd.DataFrame(rows)


def test_analysis_on_fake_fits(tmp_path):
    df = _fake(np.random.default_rng(0))
    sel = av4.ak.selection(df)
    tab = av4.ak.tally(sel)
    assert sorted(sel.cond.unique()) == ["A-d15", "A-d60", "B-d15", "B-d60", "n075", "n150", "n300"]
    t = tab[(tab.cond == "n075") & (tab.k_true == 9) & (tab.criterion == "C_Lap") & (tab.iter == 40)].iloc[0]
    assert (t.n_planned, t.n_incomplete, t.correct) == (10, 2, 8)
    comp = av4.comparisons(sel)
    assert not comp.comparison.str.contains("d05").any()
    assert {"n075 vs n150", "n300 vs n150", "n300 vs n075", "A-d60 vs A-d15", "B-d60 vs B-d15",
            "A-d60 vs B-d60"} <= set(comp.comparison)
    assert av4.ak.PAIRS is not av4.PAIRS_V4                   # the frozen v3 PAIRS object is restored
    new = df[df.exp.isin(["R2K", "R3K"]) & ~df.fit_id.isin(D.reuse_map())]
    rep = av4.integrity(new, {j["fit_id"] for j in v4.jobs()}, tmp_path / "none", tmp_path / "x.csv",
                        tmp_path / "p.json")
    assert rep["missing"] == [] and rep["extra"] == [] and rep["planned"] == 1600


def test_f_rank_diagnostic(tmp_path):
    rng = np.random.default_rng(1)
    F_full, F_def = rng.standard_normal((60, 9)), np.c_[rng.standard_normal((60, 8)), np.zeros(60)]
    for name, F in (("a.npz", F_full), ("b.npz", F_def)):
        np.savez(tmp_path / name, F=F, F_10=F, F_20=F)
    new = pd.DataFrame([{"fit_id": "a", "status": "OK", "state_file": "a.npz", "exp": "R3K", "mode": "A", "n": 150,
                         "d": 60, "k_true": 9, "k": 9},
                        {"fit_id": "b", "status": "OK", "state_file": "b.npz", "exp": "R3K", "mode": "A", "n": 150,
                         "d": 60, "k_true": 9, "k": 9}])
    fr = av4.f_rank_rows(new, tmp_path)
    assert len(fr) == 6 and fr[fr.fit_id == "a"].rank_deficient.sum() == 0 and fr[fr.fit_id == "b"].rank_deficient.all()
    s = av4.f_rank_summary(fr)
    assert int(s[s.state == 40].rank_deficient.iloc[0]) == 1
