"""PROPOSED / DRAFT analysis for R2-K / R3-K protocol v4 (plan B).  NOT FROZEN.

Uses the frozen v3 analysis functions of analyze_formal_r2k_r3k (selection, tally, _compare, comparisons, truncation,
q1, information_relation, runtime) UNCHANGED.  Only two things differ:
  * PAIRS: the pairs that involve d = 5 are removed (they have no data under plan B):
      kept   n075 vs n150, n300 vs n150, n300 vs n075 (unpaired); A-d60 vs A-d15, B-d60 vs B-d15, A-d60 vs B-d60 (paired)
  * integrity / twins: planned set = the v4 manifest (d != 5).
`selftest` runs the whole pipeline in memory on FAKE fits (no research fit, writes nothing).

usage: python analyze_formal_r2k_r3k_v4_DRAFT.py selftest --tools <r2k3k tools/research_audit>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DROP_D = 5


def setup(tools: Path):
    sys.path.insert(0, str(tools))
    import analyze_formal_r2k_r3k as ak  # noqa: E402
    ak.PAIRS = [p for p in ak.PAIRS if f"d{DROP_D:02d}" not in p[0] and f"d{DROP_D:02d}" not in p[1]]
    return ak


def fake_rows(ak, rng) -> pd.DataFrame:
    D = ak.D
    jobs = [j for j in D.manifest() if int(j["d"]) != DROP_D] + list(D.baseline_jobs())
    rows = []
    for j in jobs:
        r = {**j, "status": "OK", "runtime_s": 1.0, "mstep_q_decreases": 0}
        for s in D.STATES:
            err = abs(j["k"] - j["k_true"])
            r[f"C_Q_{s}"] = 1000 + 10 * (err if j["k"] >= j["k_true"] else 2 * err) + rng.random()
            r[f"C_Lap_{s}"] = 1000 + 10 * err + rng.random()
            # fake evaluator failures in one cell, to exercise the 'incomplete' path
            bad = j["exp"] == "R2K" and j["n"] == 75 and j["k_true"] == 9 and j["k"] == 12 and j["rep"] < 2
            r[f"C_Lap_status_{s}"] = "NO_OK_START" if bad else "OK"
            r[f"rmse_c_mean_{s}"] = 0.3
        rows.append(r)
    return pd.DataFrame(rows)


def selftest(ak) -> dict:
    df = fake_rows(ak, np.random.default_rng(0))
    sel = ak.selection(df)
    tab = ak.tally(sel)
    comp = ak.comparisons(sel)
    trunc = ak.truncation(sel)
    conds = sorted(sel.cond.unique())
    t = tab[(tab.cond == "n075") & (tab.k_true == 9) & (tab.criterion == "C_Lap") & (tab.iter == 40)].iloc[0]
    out = {"conds": conds, "selection_rows": len(sel), "comparisons": sorted(comp.comparison.unique()),
           "n075_K9_C_Lap": {"n_planned": int(t.n_planned), "incomplete": int(t.n_incomplete), "correct": int(t.correct)},
           "all_other_correct": bool(tab[~((tab.cond == "n075") & (tab.k_true == 9) & (tab.criterion == "C_Lap"))]
                                     .eval("correct == n_planned").all()),
           "truncation_rows": len(trunc), "q1": ak.q1(tab)["C_Q"]["evaluated"]}
    assert conds == ["A-d15", "A-d60", "B-d15", "B-d60", "n075", "n150", "n300"], conds
    assert not any("d05" in c for c in out["comparisons"])
    assert out["n075_K9_C_Lap"] == {"n_planned": 10, "incomplete": 2, "correct": 8}
    assert out["all_other_correct"]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest"])
    ap.add_argument("--tools", required=True)
    a = ap.parse_args()
    import json
    print(json.dumps(selftest(setup(Path(a.tools))), indent=1, default=str))
