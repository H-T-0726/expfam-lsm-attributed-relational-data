"""Tests of the FORMAL R1 / R3 design (generator, calibration, information control, seeds, manifests).  No research fit."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

import fair_x_design as fd  # noqa: E402
import formal_main_design as fm  # noqa: E402
import formal_r1r3_design as r3d  # noqa: E402
import formal_robust_design as rd  # noqa: E402
import k_exp2_design as kd  # noqa: E402


@pytest.mark.parametrize("k", [1, 2, 5, 9])
def test_y_calibration_density_and_per_direction_information(k):
    c = r3d.y_calibration("I", k)
    assert abs(c["density_quad"] - r3d.DENSITY) < 1e-8
    assert abs(c["info_quad"] - r3d.y_target("I", 3)) < 1e-6 * c["info_quad"]


def test_k_ref_reproduces_the_b2_y_rule():
    for reg in ("I", "T"):
        c = r3d.y_calibration(reg, 3)
        assert c["w"] == 1.0 and c["w0"] == float(fd.calibration(3)["w0"])


@pytest.mark.parametrize("k", [1, 5, 9])
def test_regime_t_fixes_total_y_information(k):
    c = r3d.y_calibration("T", k)
    assert abs(c["info_quad"] * k - r3d.y_target("I", 3) * 3) < 1e-5 * c["info_quad"] * k


def test_empirical_per_direction_y_information_is_flat_in_regime_i():
    vals = []
    for k in (1, 5, 9):
        lat = r3d.latent(k, 0)
        y = r3d.y_data(k, 0, "I")
        p = rd.predicted_rmse(lat["Z"], [], [], np.zeros((0, k)), y["w0"], y["w"], use_x=False)
        vals.append(p["y_trace_node_mean"] / k)
    assert max(vals) / min(vals) < 1.1


@pytest.mark.parametrize("k", [1, 3, 9])
@pytest.mark.parametrize("name", ["P", "M"])
def test_r1_regime_i_x_information_is_kappa_identity(k, name):
    j = next(j for j in r3d.manifest("R1A") if j["k_true"] == k and j["xset"] == name and j["regime"] == "I")
    d = r3d.job_data(j)
    J = r3d.population_jx(d["spec"], d["U"])
    assert np.allclose(J, r3d.KAPPA * np.eye(k), atol=1e-5)
    assert np.linalg.matrix_rank(d["F"]) == k


@pytest.mark.parametrize("k", [1, 9])
def test_r1_regime_t_fixes_total_x_information(k):
    j = next(j for j in r3d.manifest("R1A") if j["k_true"] == k and j["regime"] == "T" and j["xset"] == "P")
    d = r3d.job_data(j)
    assert np.isclose(np.trace(r3d.population_jx(d["spec"], d["U"])), r3d.KAPPA * r3d.K_REF, rtol=1e-5)


@pytest.mark.parametrize("d", [5, 10, 30, 60])
@pytest.mark.parametrize("k", [3, 7])
def test_r3_modes(d, k):
    ja = next(j for j in r3d.manifest("R3") if j["mode"] == "A" and j["d"] == d and j["k_true"] == k
              and j["xset"] == "P")
    jb = next(j for j in r3d.manifest("R3") if j["mode"] == "B" and j["d"] == d and j["k_true"] == k
              and j["xset"] == "P")
    da, db = r3d.job_data(ja), r3d.job_data(jb)
    Ja, Jb = r3d.population_jx(da["spec"], da["U"]), r3d.population_jx(db["spec"], db["U"])
    assert np.isclose(np.trace(Ja), r3d.KAPPA * k * d / 15, rtol=1e-5)       # per-column information fixed
    assert np.isclose(np.trace(Jb), r3d.KAPPA * k, rtol=1e-5)                # total information fixed
    assert np.linalg.matrix_rank(da["F"]) == min(d, k)
    assert np.array_equal(da["Z"], db["Z"]) and np.array_equal(da["Y"], db["Y"])


def test_mu_does_not_depend_on_which_columns_are_added():
    for name in ("P", "B", "G"):
        means = [np.mean([s[1] for s in r3d.set_spec(name, d, 0.4)]) for d in r3d.R3_D]
        assert np.allclose(means, means[0])
    for d in r3d.R3_D:
        spec = r3d.set_spec("M", d, 0.4)
        for fam in ("bernoulli", "poisson", "gaussian"):
            m = [s[1] for s in spec if s[0] == fam]
            lo, hi = rd.FAM_RANGE[fam]
            assert np.isclose(np.mean(m), (lo + hi) / 2)


def test_r3_d15_reuse_is_the_same_data_as_r1a():
    r1 = {j["fit_id"]: j for j in r3d.manifest("R1A")}
    for k in r3d.R3_K:
        for arm in ("P-COR", "M-FG"):
            jr1 = r1[f"R1A-I-KT{k}-r0-{arm}-t0"]
            ja = dict(jr1, study="R3A", mode="A")
            d1, d3 = r3d.job_data(jr1), r3d.job_data(ja)
            assert np.array_equal(d1["X"], d3["X"]) and np.array_equal(d1["Y"], d3["Y"])
    assert len(r3d.r3_reuse_map()) == 200
    r3 = {j["fit_id"] for j in r3d.manifest("R3")}
    assert not set(r3d.r3_reuse_map()) & r3


def test_regime_t_is_paired_with_regime_i():
    a = r3d.job_data(next(j for j in r3d.manifest("R1A") if j["fit_id"] == "R1A-I-KT5-r0-P-COR-t0"))
    b = r3d.job_data(next(j for j in r3d.manifest("R1A") if j["fit_id"] == "R1A-T-KT5-r0-P-COR-t0"))
    assert np.array_equal(a["Z"], b["Z"]) and np.array_equal(a["U"], b["U"])
    assert not np.array_equal(a["Y"], b["Y"])


def test_candidates_are_symmetric_except_the_lower_bound():
    assert r3d.candidates(1) == (1, 2, 3, 4)
    assert r3d.candidates(5) == (2, 3, 4, 5, 6, 7, 8)
    assert r3d.candidates(9) == (6, 7, 8, 9, 10, 11, 12)


def test_manifests_sizes_and_uniqueness():
    sizes = {e: len(r3d.manifest(e)) for e in ("R1A", "R1B", "R3")}
    assert sizes == {"R1A": 1080, "R1B": 2940, "R3": 1880}
    for e, n in sizes.items():
        ids = [j["fit_id"] for j in r3d.manifest(e)]
        assert len(ids) == len(set(ids)) and n <= r3d.CAPS[e]


def test_seeds_are_new():
    s = r3d.new_data_seeds()
    assert not s & rd.new_data_seeds() and not s & fm.new_data_seeds()
    old = {kd.data_seed(se, kt, r) for se in kd.SERIES for kt in range(1, 11) for r in range(20)}
    assert not s & old
    inits = {kd.init_seed(x, t) for x in s for t in (0, 1)} | {kd.mc_seed(x, t) for x in s for t in (0, 1)}
    assert not inits & s
    smoke = {r3d.dataset_seed(k, r) for k in r3d.R1_K for r in (100, 101)}
    assert not smoke & s


def test_x_support():
    j = next(j for j in r3d.manifest("R3") if j["xset"] == "M" and j["d"] == 60 and j["k_true"] == 7)
    d = r3d.job_data(j)
    for c, fam in enumerate(d["fams"]):
        col = d["X"][:, c]
        if fam == "bernoulli":
            assert set(np.unique(col)) <= {0.0, 1.0}
        if fam == "poisson":
            assert np.all(col >= 0) and np.all(col == np.round(col))
