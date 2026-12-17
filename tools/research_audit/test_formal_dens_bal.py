"""Minimal tests of the FORMAL DENS / BAL design, runner glue and pre-specified analysis (no research fit).

python -m pytest tools/research_audit/test_formal_dens_bal.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_formal_dens_bal as an  # noqa: E402
import run_formal_dens_bal as run  # noqa: E402

DB, r3d, fd = run.DB, run.r3d, run.rr3.fd


def test_counts_maps_and_dedup():
    man = DB.manifest()
    assert len(man) == 4340 == run.CAP and len({j["fit_id"] for j in man}) == len(man)
    assert sum(j["kind"] == "K" for j in man) == 2000 and sum(j["kind"] == "Z" for j in man) == 2340
    ids = {j["fit_id"] for j in man}
    zk = DB.zk_map()
    assert len(zk) == 300 and set(zk.values()) <= ids and not (set(zk) & ids)      # never run twice
    assert len(DB.r1a_map()) == 300 and len(DB.r1b2_map()) == 400
    assert len(DB.virtual_z_jobs()) == (len(DB.Z_CELLS) + len(DB.BASE_Z)) * 3 * 10 * 2
    assert all(j["num_iter"] == 40 for j in man)
    assert all(j["clap"] == (j["kind"] == "K") for j in man)
    for j in man:
        if j["kind"] == "K":
            assert j["k"] in r3d.candidates(j["k_true"]) and j["arm"] == "P-COR"
        else:
            assert j["k"] == j["k_true"]


def test_baseline_bit_identical_to_r1_and_no_new_seed():
    for k in DB.K_LIST:
        for rep in (0, 9):
            for xset in ("P", "M"):
                a = DB.data(k, rep, "D020", xset, 2.0)
                assert np.array_equal(a["Y"], r3d.y_data(k, rep, "I")["Y"])
                assert np.array_equal(a["X"], r3d.x_data(k, rep, xset, 15, r3d.column_target("R1", k, 15, "I"))["X"])
    assert DB.new_data_seeds() == set()
    assert {j["data_seed"] for j in DB.manifest()} == {r3d.dataset_seed(k, r) for k in DB.K_LIST for r in DB.REPS}
    assert all(j["rep"] == DB.PILOT_REP and j["rep"] not in DB.REPS for j in run.pilot_jobs())


def test_y_conditions_hit_targets_and_dens_is_nested():
    for k in DB.K_LIST:
        for y, (kind, level, dens) in DB.Y_CONDS.items():
            c = DB.y_cal(k, y)
            assert abs(c["density"] - dens) < 1e-8
            if kind == "iy":
                assert abs(c["iy"] - level) < 1e-5
            else:
                assert c["w"] == r3d.y_calibration("I", k)["w"]
    Y = [DB.y_data(9, 3, y)["Y"] for y in ("D002", "D005", "D010", "D020", "D050")]
    assert all((Y[i] <= Y[i + 1]).all() for i in range(4))


def test_x_levels_feasible_for_p_set():
    for k in DB.K_LIST:
        for lam in (0.5, 2.0, 8.0):
            assert all(np.isfinite(s[2]) for s in r3d.set_spec("P", 15, DB.col_target(lam, k)))


def test_z_path_equals_k_path_at_k_true():
    """Tiny version of the R1A / R1B v2 identity (2 iterations, pilot data): the K path must not change the fit."""
    j = DB._job("Z", "PILOT", "D005", 2.0, "P-COR", 3, DB.PILOT_REP, 3, 0)
    zr = run.fit_job(j, None, None, num_iter=2, snapshots=(1,))
    kr = run.fit_job(dict(j, kind="K", clap=False), None, None, num_iter=2, snapshots=(1,))
    for c in ("rmse_c_mean", "Q_strict", "C_Q", "w0_hat", "w_hat", "mu_hat", "f_rownorm_hat", "x_hash", "y_hash"):
        assert zr[c] == kr[c], c


def test_node_errors_partition_the_primary_rmse():
    rng = np.random.default_rng(0)
    Z, Zh = rng.standard_normal((150, 4)), rng.standard_normal((150, 4))
    e = an.node_errors(Zh, Z)
    assert np.isclose(np.sqrt(e.mean() / 4), fd.procrustes_rmse(Zh, Z, True))


def _fake_new(rng):
    rows = []
    for j in DB.manifest():
        r = {**j, "status": "OK", "rmse_c_mean": 0.3 + 0.01 * rng.random(), "runtime_s": 1.0, "state_file": "",
             "state_sha256": "", "mstep_q_decreases": 0}
        if j["kind"] == "K":
            for s in DB.STATES:
                r[f"C_Q_{s}"] = abs(j["k"] - j["k_true"]) + 0.01 * rng.random()
                r[f"C_Lap_{s}"] = abs(j["k"] - j["k_true"]) + 0.01 * rng.random()
                r[f"C_Lap_status_{s}"] = "NO_OK_START" if (j["cell"] == "Y2-X8" and j["k"] == 12) else "OK"
        rows.append(r)
    return pd.DataFrame(rows)


def test_analysis_on_fake_fits():
    rng = np.random.default_rng(1)
    z, k = an.load(_fake_new(rng))
    assert len(z) == len(DB.virtual_z_jobs()) and (z.status != "MISSING").all()
    assert set(z.source) == {"this_run", "R1A"} and (z[z.source == "R1A"].cell == an.BASE_CELL).all()
    assert len(k) == 2000 + 400
    sel = an.ak.selection(k)
    tab = an.ak.tally(sel)
    assert (tab.n_planned == 10).all()
    t = tab[(tab["mode"] == "Y2-X8") & (tab.k_true == 9) & (tab.criterion == "C_Lap") & (tab.iter == 40)].iloc[0]
    assert t.n_incomplete == 10 and t.incomplete_clap_not_ok == 10 and t.success_rate_planned == 0
    q = tab[(tab["mode"] == "Y2-X8") & (tab.k_true == 9) & (tab.criterion == "C_Q") & (tab.iter == 40)].iloc[0]
    assert q.correct == 10
    comp = an.k_comparisons(sel)
    r = comp[(comp.comparison == "Y2-X8 vs Y8-X2") & (comp.k_true == 9) & (comp.criterion == "C_Lap")
             & (comp.iter == 40) & (comp.scope == "selectable")].iloc[0]
    assert r.n_a == 0 and r.excluded_pairs == 10
    c = an.z_contrasts(z)
    assert {"within_cell", "cell_vs_baseline", "interaction"} <= set(c.type)
    assert (c[c.type == "cell_vs_baseline"].n_datasets == 10).all()
