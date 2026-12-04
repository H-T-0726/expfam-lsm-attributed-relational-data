"""Fake-data tests for secondary_misspec_k.py (no MCEM, no real data)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import secondary_misspec_k as sm  # noqa: E402
import misspec_k_design as md  # noqa: E402


def test_procrustes_rotation_invariant_and_zero():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((50, 3))
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    assert sm.procrustes_rmse(Z @ Q, Z) < 1e-12
    assert sm.procrustes_rmse(Z + 1.0, Z) > 0.5          # no centring


def _vals(curve):
    return {(k, t): curve[k] for k in md.K_CANDIDATES for t in md.INITS}


def test_select_clap_argmin_tie_and_incomplete():
    c = {k: (k - 4) ** 2 for k in md.K_CANDIDATES}
    assert sm.select_clap(_vals(c), 4)["K_hat"] == 4
    c2 = dict(c)
    c2[5] = c2[4] + 1e-12                                  # tie within 1e-9 -> smaller K
    c2[3] = c2[4]
    assert sm.select_clap(_vals(c2), 4)["K_hat"] == 3
    v = _vals(c)
    v[(7, 1)] = None
    s = sm.select_clap(v, 4)
    assert s["K_hat"] == "INCOMPLETE" and "K7t1" in s["not_ok"]
    v = _vals(c)
    v[(2, 0)] = float("nan")
    assert sm.select_clap(v, 4)["K_hat"] == "INCOMPLETE"


def test_analyse_delta_and_counts():
    man = md.build_wrong_manifest()
    evals, correct = [], {}
    for m in man:
        if m["arm"] not in sm.CLAP_ARMS:
            continue
        kt = m["k_true"]
        shift = 1 if m["arm"] == "W1" else 0
        evals.append({"fit_id": m["fit_id"], "v2_status": "OK", "v2_C_Lap": repr(float((m["k"] - kt - shift) ** 2))})
        correct[m["kexp2_fit_id"]] = float((m["k"] - kt) ** 2)
    # one W4 evaluation fails -> that dataset INCOMPLETE
    bad = next(e for e in evals if e["fit_id"].startswith("MK-W4"))
    bad["v2_status"] = "NO_OK_START"
    res = sm.analyse([], evals, correct, [], None)
    s = {(r["arm"], r["k_true"]): r for r in res["summary"]}
    assert s[("W1", 3)]["larger"] == 10 and s[("W1", 3)]["same"] == 0
    assert s[("W2", 7)]["same"] == 10
    w4 = [r for r in res["summary"] if r["arm"] == "W4"]
    assert sum(r["incomplete"] for r in w4) == 1
    assert all(r["n"] == 10 for r in res["summary"])


def test_rmse_pairing():
    rows = []
    for arm, a in md.ARMS.items():
        for kt in md.K_TRUES:
            for rep in md.REPS:
                ds = md.dataset_id(a["data_series"], kt, rep)
                for t in md.INITS:
                    rows.append({"arm": arm, "dataset_id": ds, "t": t, "status": "OK", "rmse_z_mean": "0.5"})
    for s in md.CORRECT_SERIES:
        for kt in md.K_TRUES:
            for rep in md.REPS:
                for t in md.INITS:
                    st = "NOT_AVAILABLE" if (s == "C" and rep == 0) else "OK"
                    rows.append({"arm": md.CORRECT_ARM, "dataset_id": md.dataset_id(s, kt, rep), "t": t,
                                 "status": st, "rmse_z_mean": "0.25"})
    r = {(x["arm"], x["k_true"]): x for x in sm.analyse_rmse(rows)}
    assert math.isclose(r[("W1", 3)]["diff_mean"], 0.25) and r[("W1", 3)]["n_pairs"] == 10
    assert r[("W3", 7)]["missing"] == 1 and r[("W3", 7)]["n_pairs"] == 9
