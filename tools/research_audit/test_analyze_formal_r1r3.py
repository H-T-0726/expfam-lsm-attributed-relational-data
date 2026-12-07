"""The pre-specified R1 / R3 analysis on SYNTHETIC per_fit tables with a known answer (no fit, no research data)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_formal_r1r3 as an  # noqa: E402

r3d = an.r3d


def _fake(exp, rmse):
    rows = []
    for j in r3d.manifest(exp):
        rows.append({**j, "status": "OK", "rmse_c_mean": rmse(j), "runtime_s": 10.0 + j["d"], "mstep_q_decreases": 0})
    return pd.DataFrame(rows)


def test_statistics_helpers():
    assert an.mcnemar_exact(0, 0) == 1.0
    assert np.isclose(an.mcnemar_exact(0, 8), 2 * 0.5 ** 8)
    lo, hi = an.wilson(10, 10)
    assert 0.72 < lo < 0.73 and np.isclose(hi, 1.0)
    s = an.slope([1, 2, 3, 4], [1.0, 3.0, 5.0, 7.0])
    assert np.isclose(s["slope"], 2.0)


def test_r1a_recovers_planted_effects(tmp_path):
    rng = np.random.default_rng(0)
    noise = {(k, r): rng.normal(0, 0.002) for k in r3d.R1_K for r in r3d.REPS}
    base = {"P-COR": 0.25, "P-FG": 0.26, "M-COR": 0.25, "M-FG": 0.255, "YO": 0.28}

    def rmse(j):
        return base[j["arm"]] + 0.003 * j["k_true"] + noise[(j["k_true"], j["rep"])] + (0.05 if j["regime"] == "T" else 0)
    df = _fake("R1A", rmse)
    info = pd.DataFrame([{"regime": reg, "k_true": k, "rep": r, "xset": x, "pred_rmse": 0.23}
                         for reg in ("I", "T") for k in r3d.R1_K for r in r3d.REPS for x in ("P", "M", "none")])
    out = an.analyze_r1a(df, info, tmp_path)
    con = pd.read_csv(tmp_path / "r1a_contrasts.csv")
    c = con[(con.regime == "I") & (con.contrast == "P-FG - P-COR")]
    assert len(c) == 9 and np.allclose(c["mean"], 0.01) and (c.n_pos == 10).all()
    tr = pd.read_csv(tmp_path / "r1a_k_trend.csv")
    t = tr[(tr.regime == "I") & (tr.arm == "P-COR") & (tr.y == "rmse")].iloc[0]
    assert abs(t.slope - 0.003) < 5e-4 and t.n == 90
    ti = pd.read_csv(tmp_path / "r1a_regime_T_vs_I.csv")
    assert set(ti.k_true) == {1, 5, 9} and np.allclose(ti["mean"], 0.05)
    assert out["gap_slope_ci_contains_0"]["P-COR"] is False


def test_r1b_selection_tally_and_tests(tmp_path):
    rows = []
    for j in r3d.manifest("R1B"):
        kt, k = j["k_true"], j["k"]
        best_q = kt + 1 if j["arm"] == "P-FG" else kt          # planted: FG over-selects by one with C_Q
        best_l = kt
        r = {**j, "status": "OK", "rmse_c_mean": 0.3, "runtime_s": 1.0, "mstep_q_decreases": 0}
        for it in (10, 20):
            r[f"C_Q_{it}"] = 100.0 + 10 * abs(k - best_q) + 0.1 * j["t"]
            r[f"C_Lap_{it}"] = 50.0 + 10 * abs(k - best_l)
            r[f"C_Lap_status_{it}"] = "OK"
        rows.append(r)
    df = pd.DataFrame(rows)
    out = an.analyze_r1b(df, tmp_path)
    tab = pd.read_csv(tmp_path / "r1b_selection_tally.csv")
    cor = tab[(tab.arm == "P-COR") & (tab.criterion == "C_Q") & (tab.iter == 20) & (tab.regime == "I")]
    assert len(cor) == 9 and (cor.correct == 10).all()
    fg = tab[(tab.arm == "P-FG") & (tab.criterion == "C_Q") & (tab.iter == 20)]
    assert (fg.over == 10).all() and (fg.correct == 0).all()
    assert (tab[(tab.arm == "P-FG") & (tab.criterion == "C_Lap")].correct == 10).all()
    tests = {t["comparison"]: t for t in out["tests"]}
    assert tests["P-COR vs P-FG (C_Q)"]["n_datasets"] == 80 and tests["P-COR vs P-FG (C_Q)"]["a_only"] == 80
    assert tests["P-COR vs P-FG (C_Q)"]["p_holm"] < 1e-10
    assert tests["C_Lap vs C_Q (P-COR)"]["p_exact"] == 1.0
    assert out["iter10_vs_20_same_selection"] == 1.0


def test_r1b_incomplete_when_a_candidate_is_missing(tmp_path):
    rows = []
    for j in r3d.manifest("R1B"):
        if j["fit_id"] == "R1B-I-KT5-r0-P-COR-k08-t1":
            continue
        r = {**j, "status": "OK", "rmse_c_mean": 0.3, "runtime_s": 1.0, "mstep_q_decreases": 0}
        for it in (10, 20):
            r[f"C_Q_{it}"] = float(abs(j["k"] - j["k_true"]))
            r[f"C_Lap_{it}"] = float(abs(j["k"] - j["k_true"]))
            r[f"C_Lap_status_{it}"] = "OK"
        rows.append(r)
    an.analyze_r1b(pd.DataFrame(rows), tmp_path)
    sel = pd.read_csv(tmp_path / "r1b_selection.csv")
    s = sel[(sel.dataset_id == "KT5-r0") & (sel.arm == "P-COR") & (sel.regime == "I")]
    assert (s.outcome == "incomplete").all()


def test_r3_uses_the_r1a_rows_and_separates_modes(tmp_path):
    def rmse(j):
        gain = {"A": 0.02 * np.log(j["d"] / 15), "B": 0.0}[j.get("mode", "A")]
        return 0.25 - gain + (0.01 if j["arm"].endswith("FG") else 0.0) + 0.001 * j["rep"]
    r3 = _fake("R3", rmse)
    r1a = _fake("R1A", lambda j: (0.30 if j["arm"] == "YO" else 0.25) + (0.01 if j["arm"].endswith("FG") else 0.0)
                + 0.001 * j["rep"])
    out = an.analyze_r3(r3, r1a, pd.DataFrame(), tmp_path)
    assert out["n_reused_r1a_rows"] == 200
    s = pd.read_csv(tmp_path / "r3_arm_summary.csv")
    assert set(s[s["mode"] == "A"].d) == {5, 10, 15, 30, 60} and set(s[s["mode"] == "B"].d) == {5, 10, 15, 30, 60}
    assert len(s[(s["mode"] == "A") & (s.d == 15)]) == 2 * 7
    tr = pd.read_csv(tmp_path / "r3_d_trend.csv")
    a = tr[(tr["mode"] == "A") & (tr.arm == "P-COR") & (tr.k_true == 3)].iloc[0]
    b = tr[(tr["mode"] == "B") & (tr.arm == "P-COR") & (tr.k_true == 3)].iloc[0]
    assert abs(a.slope + 0.02) < 1e-6 and abs(b.slope) < 1e-6
    ab = pd.read_csv(tmp_path / "r3_mode_A_vs_B.csv")
    assert 15 not in set(ab.d)
    con = pd.read_csv(tmp_path / "r3_contrasts.csv")
    yo = con[(con.contrast == "YO - P-COR") & (con["mode"] == "A") & (con.d == 15)]
    assert np.allclose(yo["mean"], 0.05)
