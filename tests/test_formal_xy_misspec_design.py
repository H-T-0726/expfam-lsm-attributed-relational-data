"""Design-level tests for FORMAL XY-MISSPEC (cell D); no fit is run."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "research_audit"), str(ROOT / "expfam" / "src" / "experimental")]

import formal_xy_misspec_design as XY  # noqa: E402
import formal_y_misspec_design as Y  # noqa: E402


def test_manifest_size_and_balance():
    js = XY.manifest()
    assert len(js) == XY.CAP == 80 and len({j["fit_id"] for j in js}) == 80
    for sub in XY.SUBEXP:
        for k in XY.K_LIST:
            assert sum(j["sub"] == sub and j["k_true"] == k for j in js) == 20


def test_d_differs_from_c_only_in_x_family():
    cj = {j["fit_id"]: j for j in Y.manifest()}
    for j in XY.manifest():
        c = cj[j["c_fit_id"]]
        diff = {k for k in c if str(c[k]) != str(j[k])}
        assert diff <= set(XY.X_FIELDS[j["sub"]]) | set(XY.OWN_FIELDS)
        assert j["family_y"] == "gaussian"
        assert (j["fit_family_x"] if j["sub"] == "YM-P" else j["how"]) == "gaussian"


def test_d_differs_from_b_only_in_family_y():
    bj = XY.b_jobs()
    for j in XY.manifest():
        b = bj[j["b_fit_id"]]
        assert {k for k in b if str(b[k]) != str(j[k])} <= {"fit_id", "family_y"}
        assert b.get("family_y", "bernoulli") != "gaussian"


def test_pilot_not_research_data():
    research = {j["data_seed"] for j in XY.manifest()}
    for p in XY.pilot_jobs():
        assert p["rep"] not in XY.REPS and p["data_seed"] not in research
