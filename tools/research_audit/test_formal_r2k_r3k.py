"""Minimal tests of the R2-K / R3-K design, runner glue and pre-specified analysis (no research fit).

python -m pytest tools/research_audit/test_formal_r2k_r3k.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_r2k_r3k as run  # noqa: E402

D, r3d, kd = run.D, run.r3d, run.kd


def test_counts_and_ids():
    man = D.manifest()
    assert len(man) == 2400 <= D.CAP
    assert len({j["fit_id"] for j in man}) == len(man)
    assert len(D.reuse_map()) == 1200 and len(set(D.reuse_map().values())) == 400
    assert len(D.r3_twin_map()) == 160
    assert all(j["num_iter"] == 40 and j["clap"] and j["arm"] == "P-COR" for j in man)
    for kt in D.K_LIST:
        ks = {j["k"] for j in man if j["k_true"] == kt}
        assert ks == set(r3d.candidates(kt))


def test_n150_identical_to_r1r3_generator():
    for j in D.baseline_jobs()[::53] + [x for x in D.manifest() if x["exp"] == "R3K"][::211]:
        a = D.job_data(j)
        b = r3d.job_data(dict(j, study="R1" if j["exp"] == "R2K" else "R3" + j["mode"]))
        for key in ("X", "Y", "Z", "F", "mu"):
            assert np.array_equal(a[key], b[key])


def test_n_changes_only_n():
    a = D.job_data(D._job("R2K", "", 75, 15, 7, 0, 7, 0))
    b = D.job_data(D._job("R2K", "", 300, 15, 7, 0, 7, 0))
    assert a["X"].shape == (75, 15) and b["X"].shape == (300, 15) and b["Y"].shape == (300, 300)
    assert (a["w0"], a["w"]) == (b["w0"], b["w"])
    assert np.array_equal(a["mu"], b["mu"])
    assert np.allclose(np.linalg.norm(a["F"], axis=1), np.linalg.norm(b["F"], axis=1))


def test_runner_copy_with_exp_r1b_gets_same_data():
    """fit_job hands fit_one dict(job, exp='R1B'): the data must not change (smoke attempt 1 failure)."""
    for j in (D._job("R2K", "", 300, 15, 9, 100, 12, 0), D._job("R3K", "B", 150, 5, 9, 100, 12, 0)):
        a, b = D.job_data(j), D.job_data(dict(j, exp="R1B"))
        assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["Y"], b["Y"])
        assert D.col_target(j) == D.col_target(dict(j, exp="R1B"))


def test_seeds_disjoint_and_pilot_separate():
    s = D.new_data_seeds()
    assert len(s) == 60 and not (s & r3d.new_data_seeds())
    assert D.dataset_seed(300, 9, run.PILOT_REP) not in s


@pytest.mark.parametrize("mode,d,kt", [("A", 5, 9), ("B", 5, 9), ("A", 60, 9), ("B", 60, 3)])
def test_all_cells_matched(mode, d, kt):
    spec = r3d.set_spec("P", d, r3d.column_target("R3" + mode, kt, d))
    assert all(np.isfinite(s[2]) for s in spec)


# ---------------------------------------------------------------------------------------------- analysis
def _fake(rng, outcome_by_cell):
    """per_fit-like rows: C at candidate k = |k - k_sel|; k_sel chosen per dataset."""
    rows = []
    for (exp, mode, n, d), kt, rep, ksel in outcome_by_cell:
        for k in r3d.candidates(kt):
            for t in (0, 1):
                j = D._job(exp, mode, n, d, kt, rep, k, t)
                r = {**j, "status": "OK", "runtime_s": 1.0}
                for s in D.STATES:
                    r[f"C_Q_{s}"] = abs(k - ksel) + 0.01 * rng.random()
                    r[f"C_Lap_{s}"] = abs(k - kt) + 0.01 * rng.random()
                    r[f"C_Lap_status_{s}"] = "OK"
                rows.append(r)
    return pd.DataFrame(rows)


def test_analysis_selection_and_pairing():
    import analyze_formal_r2k_r3k as an
    rng = np.random.default_rng(0)
    cells = []
    for c in D.conditions():
        for kt in D.K_LIST:
            for rep in D.REPS:
                cells.append((c, kt, rep, kt - 1 if (kt == 9 and rep < 3 and c[2] == 75) else kt))
    df = _fake(rng, cells)
    sel = an.selection(df)
    t = sel[(sel.criterion == "C_Q") & (sel.iter == 40)]
    assert len(t) == len(D.conditions()) * 30
    u = t[(t.exp == "R2K") & (t.n == 75) & (t.k_true == 9)]
    assert (u.outcome == "under").sum() == 3
    assert (sel[sel.criterion == "C_Lap"].outcome == "correct").all()
    tab = an.tally(sel)
    row = tab[(tab.exp == "R2K") & (tab.n == 75) & (tab.k_true == 9) & (tab.criterion == "C_Q") & (tab.iter == 40)]
    assert int(row.under.iloc[0]) == 3 and int(row.correct.iloc[0]) == 7
    comp = an.comparisons(sel)
    r = comp[(comp.comparison == "n075 vs n150") & (comp.k_true == 9) & (comp.criterion == "C_Q") & (comp.iter == 40)]
    assert r.pairing.iloc[0] == "unpaired" and int(r.a_correct.iloc[0]) == 7
    r = comp[(comp.comparison == "A-d05 vs A-d15")]
    assert (r.pairing == "paired").all()


def test_incomplete_when_a_candidate_failed():
    import analyze_formal_r2k_r3k as an
    rng = np.random.default_rng(1)
    df = _fake(rng, [(("R2K", "", 300, 15), 3, 0, 3)])
    df.loc[df.index[0], "status"] = "FAILED"
    sel = an.selection(df)
    assert (sel.outcome == "incomplete").all()
