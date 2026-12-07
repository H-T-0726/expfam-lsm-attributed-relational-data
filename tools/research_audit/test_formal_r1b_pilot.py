"""P80 pilot: manifest and decision rule on SYNTHETIC tables (no fit)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_r1b_pilot as rp  # noqa: E402

pd_, r3d = rp.pd_, rp.r3d


def test_manifest():
    m = pd_.manifest()
    assert len(m) == 112 and len({j["fit_id"] for j in m}) == 112
    assert not {j["data_seed"] for j in m} & r3d.new_data_seeds()
    assert {j["k"] for j in m if j["k_true"] == 9} == set(range(6, 13))
    assert all(j["num_iter"] == 80 for j in m)
    for s in pd_.STATES:
        assert f"C_Lap_status_{s}" in rp.FIELDS and f"C_Q_{s}" in rp.FIELDS


def _fake(best, fail=()):
    rows = []
    for j in pd_.manifest():
        r = {**j, "status": "FAILED" if j["fit_id"] in fail else "OK", "runtime_s": 1.0, "mstep_q_decreases": 0}
        for it in pd_.STATES:
            r[f"C_Q_{it}"] = 100.0 + 10 * abs(j["k"] - best(j, it)) + 0.1 * j["t"]
            r[f"C_Lap_{it}"] = 50.0 + 10 * abs(j["k"] - j["k_true"])
            r[f"C_Lap_status_{it}"] = "OK"
            r[f"w_{it}"] = 1.0
        rows.append(r)
    return pd.DataFrame(rows)


def test_decision_v2_when_40_equals_80():
    res = rp.analyze(_fake(lambda j, it: j["k_true"] - 1 if it <= 20 else j["k_true"]))
    assert res["decision"] == "V2_40_ITERATIONS" and res["evaluable_pairs"] == 16
    s = res["selection"]
    assert (s[(s.criterion == "C_Q") & (s.iter == 20)].k_selected == s[(s.criterion == "C_Q") & (s.iter == 20)].k_true - 1).all()


def test_decision_v3_when_one_cell_differs():
    res = rp.analyze(_fake(lambda j, it: j["k_true"] - 1 if (it <= 40 and j["k_true"] == 9 and j["rep"] == 101
                                                              and j["arm"] == "P-FG") else j["k_true"]))
    assert res["decision"] == "V3_80_ITERATIONS" and len(res["pairs_differing_40_vs_80"]) == 1


def test_failed_fit_makes_the_cell_not_evaluable():
    res = rp.analyze(_fake(lambda j, it: j["k_true"], fail={"P80-I-KT9-r100-P-COR-k12-t0"}))
    assert res["decision"] == "V2_40_ITERATIONS" and res["evaluable_cq_cells"] == 7
    three = {f"P80-I-KT{k}-r{r}-{a}-k{k:02d}-t0" for k, r, a in ((5, 100, "P-COR"), (5, 101, "P-COR"), (9, 100, "P-FG"))}
    assert rp.analyze(_fake(lambda j, it: j["k_true"], fail=three))["decision"] == "INCONCLUSIVE"


def test_q_history_summary():
    df = _fake(lambda j, it: j["k_true"])
    q = {i: np.concatenate([np.linspace(-100, -10, 40), np.full(40, -10.0)]) for i in df.fit_id}
    f = rp.analyze(df, q)["fits"]
    assert np.allclose(f.q_rise_40_to_80, -10 - np.linspace(-100, -10, 40)[30:].mean())
