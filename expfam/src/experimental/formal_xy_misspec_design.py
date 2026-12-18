"""FORMAL XY-MISSPEC (designed 2026-12-18, approved by the researcher on 2026-12-18 in the session instruction):
the 4th cell D of the 2 x 2 (X family) x (Y family) specification design.

  A  X correct (Poisson) + Y correct           existing: A2 F1 (YM-P) / R1A P-COR (YM-B)
  B  X Gaussian         + Y correct           existing: A2 FG (YM-P) / R1A P-FG (YM-B)
  C  X correct (Poisson) + Y Gaussian          existing: FORMAL Y-MISSPEC (formal_y_misspec_20261216)
  D  X Gaussian         + Y Gaussian          NEW (this design, 80 fits)

Each D job = the existing C job with ONLY the fitted X family changed to Gaussian (mu estimated, as in B), which is
also the existing B job with ONLY family_y changed to Gaussian.  Same data_seed (data and generating Z / F / mu),
mask (YM-P: A2 80 % training pairs; YM-B: all pairs), init_seed, mc_seed, K = K_TRUE, 40 iterations, L = 10,
estimator (formal_model.fit_formal, unchanged) and Z metric (rmse_c_mean, fair_x_design.procrustes_rmse).
Pure design functions (no inference).
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import formal_main_design as fm  # noqa: E402
import formal_r1r3_design as r3d  # noqa: E402
import formal_y_misspec_design as Y  # noqa: E402

DESIGN_VERSION = "formal-xy-misspec-v1"
CAP = 80
PILOT_REP = 101          # never research data (research reps 0-9; the Y-MISSPEC pilot used rep 100)
K_LIST, REPS, INITS, ITER = Y.K_LIST, Y.REPS, Y.INITS, Y.ITER
SUBEXP = {"YM-P": {"true_family_y": "poisson", "B_source": "A2 FG (ycond P, X poisson)", "new_arm": "FG-GY"},
          "YM-B": {"true_family_y": "bernoulli", "B_source": "R1A P-FG (regime I, set P)", "new_arm": "P-FG-GY"}}
# fields that legitimately differ between D and C (X family) and between D and B (Y family)
X_FIELDS = {"YM-P": ("fit_family_x", "arm"), "YM-B": ("how", "arm")}
OWN_FIELDS = ("fit_id", "sub", "ym_arm", "correct_fit_id", "b_fit_id", "c_fit_id", "true_family_y", "n", "xy_cell")


def b_fit_id(a_fit_id: str) -> str:
    return a_fit_id.replace("-P-COR-", "-P-FG-").replace("-F1-", "-FG-")


def _from_c(c: dict) -> dict:
    a_id = c["correct_fit_id"]
    j = dict(c)
    if c["sub"] == "YM-P":
        j.update(fit_family_x="gaussian", arm="FG")
    else:
        j.update(how="gaussian", arm="P-FG")
    j.update(fit_id="XYD-" + b_fit_id(a_id), ym_arm=SUBEXP[c["sub"]]["new_arm"], correct_fit_id=a_id,
             b_fit_id=b_fit_id(a_id), c_fit_id=c["fit_id"], xy_cell="D")
    return j


def manifest() -> list[dict]:
    return [_from_c(c) for c in Y.manifest()]


def b_jobs() -> dict:
    a2 = {j["fit_id"]: j for j in fm.manifest("A2")}
    r1 = {j["fit_id"]: j for j in r3d.manifest("R1A")}
    return {j["b_fit_id"]: (a2 if j["sub"] == "YM-P" else r1)[j["b_fit_id"]] for j in manifest()}


def data_for(job: dict) -> dict:
    return Y.data_for(job)


def pilot_jobs() -> list[dict]:
    """Technical pilot on PILOT datasets (rep 101, never research data): one D fit per sub-experiment, K_TRUE 7."""
    out = []
    for p in Y.pilot_jobs():
        j = _from_c(dict(p, correct_fit_id=p["correct_fit_id"]))
        if p["sub"] == "YM-P":
            ds = fm.a2_seed("P", "poisson", 7, PILOT_REP)
            j.update(rep=PILOT_REP, data_seed=ds, **fm._seeds(ds, 0), dataset_id=f"A2-P-XP-KT7-r{PILOT_REP}")
        else:
            j.update(rep=PILOT_REP, **r3d._seeds(7, PILOT_REP, 0))
        j["fit_id"] = f"PILOT-XYD-{p['sub']}-KT7-r{PILOT_REP}-t0"
        out.append(j)
    return out
