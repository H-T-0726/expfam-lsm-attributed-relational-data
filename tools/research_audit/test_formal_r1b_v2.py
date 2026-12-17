"""R1B protocol v2 and the analysis additions: manifest identity with v1, R1A twins, and the analysis on SYNTHETIC
tables with a known answer.  No fit, no research data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_formal_r1r3_v2 as a2  # noqa: E402

r3d, v2, rb2 = a2.r3d, a2.v2, a2.rb2


def test_v2_manifest_is_v1_with_40_iterations():
    m1, m2 = r3d.manifest("R1B"), v2.manifest()
    assert len(m2) == len(m1) == 2940 and len({j["fit_id"] for j in m2}) == 2940
    drop = ("fit_id", "num_iter", "protocol_version")
    for a, b in zip(m1, m2):
        assert {k: v for k, v in a.items() if k not in drop} == {k: v for k, v in b.items() if k not in drop}
        assert b["num_iter"] == 40 and a["num_iter"] == 20 and b["fit_id"] == "R1B2-" + a["fit_id"][4:]
    assert not {j["fit_id"] for j in m2} & {j["fit_id"] for j in m1}


def test_v1_design_constants_are_untouched_by_import():
    assert r3d.R1B_ITER == 20 and r3d.R1B_SNAPSHOTS == (10,)


def test_r1a_twins_have_the_same_job():
    tw = v2.r1a_twin_map()
    assert len(tw) == (9 + 9 + 3 + 2) * 10 * 2
    r1a = {j["fit_id"]: j for j in r3d.manifest("R1A")}
    m2 = {j["fit_id"]: j for j in v2.manifest()}
    for a, b in tw.items():
        ja, jb = m2[a], r1a[b]
        for key in ("regime", "k_true", "rep", "k", "d", "xset", "how", "t", "num_iter", "data_seed", "init_seed",
                    "mc_seed"):
            assert ja[key] == jb[key], key


def test_v2_fields_cover_the_three_states():
    for s in (10, 20, 40):
        assert f"C_Q_{s}" in rb2.FIELDS and f"C_Lap_status_{s}" in rb2.FIELDS


def _fake(best):
    rows = []
    for j in v2.manifest():
        r = {**j, "status": "OK", "mstep_q_decreases": 0}
        for it in v2.STATES:
            b = best(j, it)
            r[f"C_Q_{it}"] = 100.0 + 10 * abs(j["k"] - b) + 0.1 * j["t"]
            r[f"C_Lap_{it}"] = 50.0 + 10 * abs(j["k"] - j["k_true"])
            r[f"C_Lap_status_{it}"] = "OK"
            r[f"rmse_c_mean_{it}"] = 0.25
        rows.append(r)
    return pd.DataFrame(rows)


def test_truncation_dependence_is_detected(tmp_path):
    # planted: with C_Q, P-COR under-selects by one at iterations 10 and 20 and is correct at 40
    df = _fake(lambda j, it: j["k_true"] - 1 if (j["arm"] == "P-COR" and it < 40 and j["k_true"] > 1) else j["k_true"])
    out = a2.analyze_r1b_v2(df, tmp_path)
    tr = pd.read_csv(tmp_path / "r1b2_truncation.csv")
    s = tr[(tr.arm == "P-COR") & (tr.criterion == "C_Q") & (tr.regime == "I") & (tr.k_true >= 2)]
    assert (s.changed_20_vs_40 == 10).all() and np.allclose(s.mean_shift_20_to_40, 1.0)
    assert (tr[tr.criterion == "C_Lap"].changed_20_vs_40 == 0).all()
    t = pd.read_csv(tmp_path / "r1b2_confirmatory_tests.csv")
    row = t[(t.iter == 40) & (t.comparison == "C_Lap vs C_Q (P-COR)")].iloc[0]
    assert row.p_exact == 1.0 and bool(row.truncation_dependent)
    assert out["truncation_dependent"]["C_Lap vs C_Q (P-COR)"] is True
    tab = pd.read_csv(tmp_path / "r1b2_selection_tally.csv")
    c = tab[(tab.arm == "P-COR") & (tab.criterion == "C_Q") & (tab.regime == "I") & (tab.k_true >= 2)]
    assert (c[c.iter == 40].correct == 10).all() and (c[c.iter == 20].under == 10).all()


def test_stable_selection_is_not_flagged(tmp_path):
    df = _fake(lambda j, it: j["k_true"] + 1 if j["arm"] == "P-FG" else j["k_true"])
    r1a = pd.DataFrame([{"fit_id": j["fit_id"], "rmse_c_mean": 0.25} for j in r3d.manifest("R1A")])
    out = a2.analyze_r1b_v2(df, tmp_path, r1a)
    assert out["datasets_changed_20_vs_40"] == 0
    assert out["truncation_dependent"] == {"C_Lap vs C_Q (P-COR)": False, "P-COR vs P-FG (C_Q)": False}
    assert out["tests_primary"][1]["a_only"] == 80 and out["tests_primary"][1]["p_holm"] < 1e-10
    assert out["r1a_twins_compared"] == 460 and out["r1a_twins_max_abs_diff_rmse"] == 0.0


def test_r3_trend_excludes_d_below_k(tmp_path):
    def rmse(j):
        bad = 0.2 if j["d"] < j["k_true"] else 0.0            # planted: the d < K cell is off the line
        return 0.25 - 0.02 * np.log(j["d"] / 15) * (j["mode"] == "A") + bad + 0.001 * j["rep"]
    r3 = pd.DataFrame([{**j, "status": "OK", "rmse_c_mean": rmse(j)} for j in r3d.manifest("R3")])
    r1a = pd.DataFrame([{**j, "mode": "A", "status": "OK", "rmse_c_mean": 0.25 + 0.001 * j["rep"]}
                        for j in r3d.manifest("R1A")])
    a2.r3_supplement(r3, r1a, tmp_path)
    tr = pd.read_csv(tmp_path / "r3_d_trend_d_ge_k.csv")
    a7 = tr[(tr["mode"] == "A") & (tr.k_true == 7) & (tr.arm == "P-COR")].iloc[0]
    a3 = tr[(tr["mode"] == "A") & (tr.k_true == 3) & (tr.arm == "P-COR")].iloc[0]
    assert a7.excluded_d == "[5]" and a3.excluded_d == "[]"
    assert abs(a7.slope + 0.02) < 1e-6 and abs(a3.slope + 0.02) < 1e-6
    assert len(pd.read_csv(tmp_path / "r3_stress_cells.csv")) == 2
