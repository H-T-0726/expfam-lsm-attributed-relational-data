"""Structural tests of the FORMAL-MAIN design (no fits)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fair_x_design as fd  # noqa: E402
import formal_main_design as fm  # noqa: E402
import k_exp2_design as kd  # noqa: E402


def test_manifest_sizes_within_caps():
    tot = 0
    for e in fm.PLANNED:
        m = fm.manifest(e)
        assert len(m) == fm.PLANNED[e] <= fm.CAPS[e]
        tot += len(m)
    assert tot + fm.PILOT_CAP <= 4168 <= fm.ABSOLUTE_CAP


def test_new_seeds_disjoint_from_old_and_roles():
    new = fm.new_data_seeds()
    old = {fd.data_seed(s, kt, r) for s in fd.SERIES for kt in (3, 7) for r in range(10)}
    old |= {kd.data_seed(s, kt, r) for s in kd.SERIES for kt in kd.K_TRUES for r in range(10)}
    assert not (new & old)
    for e in fm.PLANNED:
        m = fm.manifest(e)
        data = {j["data_seed"] for j in m} | {int(s) for s in new}
        init = {j["init_seed"] for j in m}
        mc = {j["mc_seed"] for j in m}
        assert not (init & mc) and not (data & init) and not (data & mc)


def test_reused_data_identical_and_mu_redraw_keeps_z_f_y():
    a0, a1 = fm.a1_data("PB", 3, 0, False), fm.a1_data("PB", 3, 0, True)
    ref = fd.generate("PB", 3, 0, float(fd.calibration(3)["w0"]))
    assert np.array_equal(a0["X"], ref.X) and np.array_equal(a0["Y"], ref.Y)
    for key in ("Z", "F", "Y"):
        assert np.array_equal(a0[key], a1[key])
    assert not np.array_equal(a0["X"], a1["X"])
    assert np.allclose(a1["mu"], np.linspace(np.log(0.5), np.log(8.0), 15))


def test_b1_and_a2_data_rules():
    d = fm.b1_data(3, 0)
    assert d["X"].shape == (150, 30) and np.all(np.isin(d["X"][:, :10], (0, 1)))
    assert np.all(d["X"][:, 10:20] == np.round(d["X"][:, 10:20]))
    assert sorted(fm.B1_SETS["S_M10"]) == fm.B1_SETS["S_M10"] and len(fm.B1_SETS["S_M20"]) == 20
    p = fm.a2_data("P", "gaussian", 3, 0)
    g = fm.a2_data("Gm", "gaussian", 3, 0)
    assert fm.A2_Y["P"]["w"] == fm.A2_Y["Gm"]["w"]
    assert np.all(p["Y"] == np.round(p["Y"])) and np.allclose(g["Y"], g["Y"].T)
