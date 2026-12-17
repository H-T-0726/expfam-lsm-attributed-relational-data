"""Minimal tests of FORMAL DENS-M K selection (design, runner glue, pre-specified analysis); no research fit.

python -m pytest tools/research_audit/test_formal_dens_m_k.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_formal_dens_m_k as an  # noqa: E402
import run_formal_dens_m_k as run  # noqa: E402

DB, DM, r3d, dbal = run.DB, run.DM, run.r3d, run.dbal


def test_counts_ids_and_twins():
    man = DM.manifest()
    assert len(man) == 400 == DM.CAP and len({j["fit_id"] for j in man}) == 400
    assert all(j["fit_id"].startswith("DMK-M005-X2-P-COR-") and j["kind"] == "K" and j["clap"] for j in man)
    assert all(j["k"] in r3d.candidates(j["k_true"]) and j["num_iter"] == 40 for j in man)
    assert {(j["k_true"], j["rep"], j["t"]) for j in man} == {(k, r, t) for k in (3, 7, 9) for r in range(10)
                                                              for t in (0, 1)}
    dn = set(pd.read_csv(dbal.OUT / "run" / "per_fit.csv").fit_id)
    assert not ({j["fit_id"] for j in man} & dn)
    tw = DM.z_twin_map()
    assert len(tw) == 60 and set(tw.values()) <= dn


def test_same_data_and_seeds_as_dens_bal_m005():
    pre = json.loads((dbal.PDIR / "preflight.json").read_text())
    for kt, rep, ycond, xset, lam in DM.data_keys()[:6] + DM.data_keys()[-3:]:
        g = DB.data(kt, rep, ycond, xset, lam)
        key = DB.pkey({"k_true": kt, "rep": rep, "ycond": ycond, "xset": xset, "lam": lam})
        assert (run.kd.array_hash(g["X"]), run.kd.array_hash(g["Y"])) == (pre[key]["x_hash"], pre[key]["y_hash"])
    for j in DM.manifest():
        z = DB._job("Z", "DENS-M", "M005", 2.0, "P-COR", j["k_true"], j["rep"], j["k_true"], j["t"])
        assert (j["data_seed"], j["init_seed"], j["mc_seed"]) == (z["data_seed"], z["init_seed"], z["mc_seed"])
    assert DM.new_data_seeds() == set()
    c = DB.y_cal(9, "M005")
    assert abs(c["density"] - 0.05) < 1e-8 and abs(c["iy"] - 8.0) < 1e-5


def test_k_path_runs_on_pilot_data_and_equals_z_path():
    """Technical check on PILOT data (rep 100, never research data), 2 iterations: the K path evaluates C_Lap and
    leaves the fit identical to the Z path."""
    j = DM._job("DENS-M", "M005", 2.0, "P-COR", 3, DB.PILOT_REP, 3, 0)
    assert j["rep"] not in DB.REPS
    kr = run.fit_job(j, None, None, num_iter=2, snapshots=(1,))
    zr = run.fit_job(dict(j, kind="Z", clap=False), None, None, num_iter=2, snapshots=(1,))
    assert kr["status"] == "OK" and zr["status"] == "OK"
    assert any(c.startswith("C_Lap_status") and v == "OK" for c, v in kr.items())          # C_Lap evaluated
    assert not any(c.startswith("C_Lap_status") and v == "OK" for c, v in zr.items())      # Z path: no C_Lap
    assert kr["protocol_version"] == run.PROTOCOL_VERSION
    for c in ("rmse_c_mean", "Q_strict", "C_Q", "w0_hat", "w_hat", "mu_hat", "x_hash", "y_hash"):
        assert kr[c] == zr[c], c


def _fake_new(rng):
    rows = []
    for j in DM.manifest():
        r = {**j, "status": "OK", "rmse_c_mean": 0.4, "runtime_s": 1.0, "state_file": "", "state_sha256": "",
             "mstep_q_decreases": 0, "q_rel_change_last": 1e-3, "Q_strict": -1000.0, "C_Q": 2000.0, "w0_hat": 0.0,
             "w_hat": 1.0, "mu_hat": "[]", "f_rownorm_hat": "[]", "x_hash": "", "y_hash": ""}
        for s in DM.STATES:
            q = -1000.0 - 5.0 * abs(j["k"] - j["k_true"]) + rng.random()
            pen = (j["k"] * DB.D - j["k"] * (j["k"] - 1) // 2) * np.log(DB.N)
            r[f"Q_strict_{s}"] = q
            r[f"C_Q_{s}"] = -2 * q + pen
            r[f"C_Lap_{s}"] = abs(j["k"] - j["k_true"]) + 0.01 * rng.random()
            r[f"C_Lap_status_{s}"] = "NO_OK_START" if (j["k_true"] == 9 and j["k"] == 12 and j["rep"] < 3) else "OK"
        rows.append(r)
    return pd.DataFrame(rows)


def test_analysis_on_fake_fits():
    new = _fake_new(np.random.default_rng(0))
    k = an.k_table(new)
    assert len(k) == 400 + 3 * 400 + 400 and set(k["mode"]) == {an.TARGET, "Y8-X2", "D005-X2", "D002-X2", "D020-X2"}
    sel = an.ak.selection(k)
    tab = an.ak.tally(sel)
    t = tab[(tab["mode"] == an.TARGET) & (tab.k_true == 9) & (tab.criterion == "C_Lap") & (tab.iter == 40)].iloc[0]
    assert t.n_planned == 10 and t.incomplete_clap_not_ok == 3 and t.correct == 7
    comp = an.comparisons(sel)
    p = comp[(comp.role == "primary") & (comp.k_true == 9) & (comp.criterion == "C_Lap") & (comp.iter == 40)
             & (comp.scope == "selectable")].iloc[0]
    assert p.comparison == "M005-X2 vs Y8-X2" and p.excluded_pairs == 3
    _, bs = an.decomposition(k)
    assert set(bs.cell) == {an.TARGET, "Y8-X2"} and (bs[bs.cell == an.TARGET].n == 10).all()
    tw = an.z_twins(new)
    assert len(tw) == 60 and (tw.status == "compared").all()
