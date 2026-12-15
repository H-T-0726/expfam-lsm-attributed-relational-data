"""FORMAL Y-MISSPEC (designed 2026-12-16, researcher decision of 2026-12-16): relation-side (Y) family misspecification.

Question: with the attribute side X fitted with its correct family + mu, how much does fitting the relation Y with the
Gaussian family (identity link, constant variance, sigma_Y^2 estimated) instead of its generating family change the
recovery of Z?  The contrast includes the family, the (canonical) link / conditional-mean structure and the variance
function; it is the effect of using an observation model suited to the relational data, NOT a family-only effect.

Pure design functions (no inference).  Two sub-experiments, each paired with EXISTING correct-Y fits (not re-run):
  YM-P  true Y Poisson (A2 condition 'P': w 0.12, E[lambda] ~ 1), X 15 Poisson columns + mu (A2 'P-poisson' series),
        80 % training pairs (A2 test mask), n 150, K_TRUE 3 / 7.  Correct arm: the A2 F1 fits (formal_main_20261207/a2).
        New arm 'F1-GY': the same job with family_y = 'gaussian' (run_formal_main.fit_one, unchanged).
  YM-B  true Y Bernoulli (R1 regime I: density 0.20), X 15 Poisson columns + mu (R1 set P), all pairs, n 150,
        K_TRUE 3 / 7.  Correct arm: the R1A P-COR fits (formal_r1r3_20261207/r1a).  New arm 'P-COR-GY': the same job
        fitted through run_formal_r1r3.fit_one with family_y = 'gaussian' (the only change, see the runner).
Each new fit = the correct fit's job with ONLY family_y changed: same data (data_seed), mask, init_seed, mc_seed, K,
40 iterations, L = 10, X family + mu, estimator (formal_model.fit_formal, frozen), Z metric (rmse_c_mean: centred
orthogonal Procrustes RMSE of the posterior-mean Z, fair_x_design.procrustes_rmse).  The family-specific informed
initial (w0, w) of em_runner (moment matching on the observed pairs of the fitted family) is part of each fitted model
and necessarily differs; the initial Z and F (initialize_params with init_seed) are the same.
K is known (K_fit = K_TRUE): C_Lap v2 does not support Gaussian Y and no new evaluator is developed.
New fits: 2 sub-experiments x 2 K_TRUE x 10 datasets x 2 inits = 80.
Planned AFTER the correct-arm results (A2, R1A) were known: recorded in the protocol.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import formal_main_design as fm  # noqa: E402
import formal_r1r3_design as r3d  # noqa: E402

DESIGN_VERSION = "formal-y-misspec-v1"
K_LIST = (3, 7)
REPS = tuple(range(10))
INITS = (0, 1)
ITER = 40
CAP = 80
PILOT_REP = 100
FIT_FAMILY_Y = "gaussian"
SUBEXP = {"YM-P": {"true_family_y": "poisson", "source": "A2 F1 (ycond P, X poisson)", "new_arm": "F1-GY"},
          "YM-B": {"true_family_y": "bernoulli", "source": "R1A P-COR (regime I, set P)", "new_arm": "P-COR-GY"}}


def a2_correct_jobs() -> list[dict]:
    return [j for j in fm.manifest("A2") if j["ycond"] == "P" and j["arm"] == "F1" and j["fit_family_x"] == "poisson"
            and j["k_true"] in K_LIST]


def r1a_correct_jobs() -> list[dict]:
    return [j for j in r3d.manifest("R1A") if j["arm"] == "P-COR" and j["regime"] == "I" and j["k_true"] in K_LIST]


def _ymp(j: dict) -> dict:
    return dict(j, fit_id="YMP-" + j["fit_id"], sub="YM-P", ym_arm="F1-GY", family_y=FIT_FAMILY_Y,
                correct_fit_id=j["fit_id"], true_family_y="poisson", n=fm.N)


def _ymb(j: dict) -> dict:
    return dict(j, fit_id="YMB-" + j["fit_id"], sub="YM-B", ym_arm="P-COR-GY", family_y=FIT_FAMILY_Y,
                correct_fit_id=j["fit_id"], true_family_y="bernoulli", n=r3d.N)


def manifest() -> list[dict]:
    return [_ymp(j) for j in a2_correct_jobs()] + [_ymb(j) for j in r1a_correct_jobs()]


def pair_map() -> dict:
    """new fit_id -> existing correct-Y fit_id (same job except family_y)."""
    return {j["fit_id"]: j["correct_fit_id"] for j in manifest()}


def data_for(job: dict) -> dict:
    return fm.data_for(job) if job["sub"] == "YM-P" else r3d.job_data(job)


def pilot_jobs() -> list[dict]:
    """Technical pilot on PILOT datasets (rep 100, never research data): one fit per sub-experiment, K_TRUE 7."""
    out = []
    a = next(j for j in a2_correct_jobs() if j["k_true"] == 7 and j["rep"] == 0 and j["t"] == 0)
    ds = fm.a2_seed("P", "poisson", 7, PILOT_REP)
    out.append(dict(_ymp(dict(a, rep=PILOT_REP, data_seed=ds, **fm._seeds(ds, 0),
                              dataset_id=f"A2-P-XP-KT7-r{PILOT_REP}")),
                    fit_id=f"PILOT-YMP-KT7-r{PILOT_REP}-t0"))
    b = next(j for j in r1a_correct_jobs() if j["k_true"] == 7 and j["rep"] == 0 and j["t"] == 0)
    sb = r3d._seeds(7, PILOT_REP, 0)
    out.append(dict(_ymb(dict(b, rep=PILOT_REP, **sb)), fit_id=f"PILOT-YMB-KT7-r{PILOT_REP}-t0"))
    return out
