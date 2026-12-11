"""Tests for KSEL-C (design, seeds, selection rules, McNemar).  No experimental MCEM."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
sys.path.insert(0, str(ROOT / "tools" / "research_audit"))
import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import mu_x_design as mx  # noqa: E402
import mu_x_design_r2 as mx2  # noqa: E402
import mu_x_ext_design as xd  # noqa: E402
import mu_x_hetero_design as hd  # noqa: E402
import mu_x_ksel_confirm_design as cd  # noqa: E402
import run_ksel_confirm as rk  # noqa: E402


def test_manifest():
    m = cd.manifest()
    assert len(m) == 480 and len({j["fit_id"] for j in m}) == 480
    assert len({j["dataset_id"] for j in m}) == 40
    for did in {j["dataset_id"] for j in m}:      # every dataset: 3 K x 2 arms x 2 inits, same data seed
        js = [j for j in m if j["dataset_id"] == did]
        assert len(js) == 12 and len({j["data_seed"] for j in js}) == 1
        assert {(j["arm"], j["t"]) for j in js} == {("A", 0), ("A", 1), ("B", 0), ("B", 1)}
    assert 480 + len(rk.PILOT_IDS) <= cd.FIT_CAP == 488


def test_seeds_disjoint_from_all_previous():
    old = ({mx.data_seed(s, kt, r) for s in mx.SERIES for kt in mx.K_TRUES for r in mx.REPS}
           | {mx.data_seed(s, kt, r, mx.VERIFY_SEED_BASE) for s in mx.SERIES for kt in mx.K_TRUES for r in mx.REPS}
           | {mx2.data_seed(s, kt, r) for s in mx2.SERIES for kt in mx2.K_TRUES for r in mx2.REPS}
           | {hd.data_seed(kt, r) for kt in hd.K_TRUES for r in hd.REPS}
           | {fd.data_seed(s, kt, r) for s in fd.SERIES for kt in fd.K_TRUES for r in fd.REPS}
           | {kd.data_seed(s, kt, r) for s in kd.SERIES for kt in kd.K_TRUES for r in range(kd.N_REPLICATES)}
           | xd.all_new_data_seeds())
    new = cd.all_data_seeds()
    assert len(new) == 40 and not (new & old)
    der = lambda s: {kd.init_seed(d, t) for d in s for t in (0, 1)} | {kd.mc_seed(d, t) for d in s for t in (0, 1)}  # noqa: E731
    assert not (der(new) & der(old)) and not (der(new) & old) and not (new & der(old))


def test_generator_deterministic_and_nonzero_mu():
    a, b = cd.generate("PB", 7, 3), cd.generate("PB", 7, 3)
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["Y"], b["Y"])
    assert np.any(np.abs(a["mu"]) > 0.1)
    yu = a["Y"][np.triu_indices(150, 1)]
    assert 0.12 < yu.mean() < 0.3


def _rows(vals, kt=3, did="d"):
    rows = []
    for arm, per_k in vals.items():
        for k, (v0, v1) in per_k.items():
            for t, v in ((0, v0), (1, v1)):
                rows.append(dict(dataset_id=did, arm=arm, k=str(k), t=str(t), k_true=str(kt), series="PB",
                                 status="OK", C_Q=str(v), C_Lap=str(v), C_Lap_status="OK"))
    return rows


def test_selection_rule_mean_over_inits_and_ties():
    rows = _rows({"A": {2: (10, 10), 3: (9, 10), 4: (10.4, 10.4)}, "B": {2: (5, 5), 3: (5, 5), 4: (6, 6)}})
    s = rk.selections(rows)
    a = s[("d", "A", "C_Q")]
    assert a["K_hat"] == 3 and a["outcome"] == "correct"          # means 10, 9.5, 10.4
    assert a["K_hat_min_over_inits"] == 3 and a["K_hat_t1"] == 2
    assert s[("d", "B", "C_Q")]["K_hat"] == 2                      # tie 5 = 5 -> smaller K


def test_incomplete_when_any_fit_fails():
    rows = _rows({"A": {2: (1, 1), 3: (2, 2), 4: (3, 3)}, "B": {2: (1, 1), 3: (2, 2), 4: (3, 3)}})
    rows[0]["status"] = "FAILED"
    rows[-1]["C_Lap_status"] = "NOT_STATIONARY"
    s = rk.selections(rows)
    assert s[("d", "A", "C_Q")]["outcome"] == "INCOMPLETE" and s[("d", "B", "C_Q")]["outcome"] != "INCOMPLETE"
    assert s[("d", "B", "C_Lap")]["outcome"] == "INCOMPLETE"


def test_mcnemar_direction():
    sel = {}
    for i in range(10):
        sel[(f"d{i}", "A", "C_Q")] = {"outcome": "over"}
        sel[(f"d{i}", "B", "C_Q")] = {"outcome": "correct" if i < 8 else "over"}
    b, c, p = rk.mcnemar(sel, "C_Q", [f"d{i}" for i in range(10)])
    assert (b, c) == (8, 0) and abs(p - 0.5 ** 8) < 1e-12
