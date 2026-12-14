"""FORMAL DENS-M K selection (designed 2026-12-14, NOT executed): does the K-selection accuracy differ between relation
densities when the mean per-direction Y information is the same (I_Y = 8)?  Pure design functions (no inference).

Researcher request (2026-12-14): n = 150, d = 15, K_TRUE 3 / 7 / 9, density 0.05, X information (lambda_x) 2, Y
information 8, Poisson X (fitted with the correct family + mu, P-COR), Bernoulli Y, 10 datasets, 2 inits, 40
iterations, C_Q and C_Lap v2, candidates max(1, K_TRUE - 3) .. K_TRUE + 3 (same as R1B v2 / DENS / BAL).  Data and
seeds shared with FORMAL DENS / BAL (and therefore with R1): the cell is DENS / BAL condition M005 (formal_dens_bal_design
Y_CONDS['M005'], w and w0 solved for density 0.05 and I_Y 8), X set P at lambda 2.  Paired comparisons by dataset
(same Z, same uniforms, same X) with the existing K cells:
  primary   M005-X2 vs Y8-X2   (I_Y 8 at density 0.05 vs 0.2; Y8-X2 = DENS / BAL K cell)
  secondary M005-X2 vs D005-X2 (density 0.05: I_Y 8 vs w = w_K), vs D020-X2 (R1B v2 baseline), vs D002-X2
The density-0.5 point (M050, I_Y 8) is NOT in this plan (not authorised; cost in protocol 'not_in_plan').

Fit path: the R1B v2 / DENS-BAL K path (formal_dens_bal_design + run_formal_dens_bal.fit_job): states 10 / 20 / 40, C_Q
and C_Lap v2 at each.  The existing DENS / BAL M005 P-COR Z fits (k = K_TRUE, 40 iterations) are NOT reusable for
selection: they have no states 10 / 20 and no C_Lap.  The 60 new K fits with k = K_TRUE run the same job (data, seeds,
estimator, 40 iterations) as those Z fits and must reproduce them bit for bit (R1A / R1B v2 identity, 420 / 420); this is
reported as a reproducibility check ('z_twins'), not used as a result.
fit_id: 'DMK-' + the DENS / BAL K fit_id pattern ('DBK-M005-X2-P-COR-KT{K}-r{rep}-k{k}-t{t}' -> 'DMK-...').
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import formal_dens_bal_design as DB  # noqa: E402
import formal_r1r3_design as r3d  # noqa: E402

DESIGN_VERSION = "formal-dens-m-k-v1"
CELL = ("DENS-M", "M005", 2.0, "P-COR")
NOT_IN_PLAN = [("DENS-M", "M050", 2.0, "P-COR")]
COMPARE = {"primary": [("M005-X2", "Y8-X2")],
           "secondary": [("M005-X2", "D005-X2"), ("M005-X2", "D020-X2"), ("M005-X2", "D002-X2")]}
REUSED_K_CELLS = ("Y8-X2", "D005-X2", "D002-X2")      # DENS / BAL K cells (this_run); D020-X2 = R1B v2 via DB.r1b2_map
K_LIST, REPS, INITS, ITER, STATES = DB.K_LIST, DB.REPS, DB.INITS, DB.ITER, DB.STATES
CAP = 400


def _job(block, ycond, lam, arm, kt, rep, k, t) -> dict:
    j = DB._job("K", block, ycond, lam, arm, kt, rep, k, t)
    j["fit_id"] = "DMK" + j["fit_id"][3:]
    j["exp"] = "DMK"
    return j


def manifest(cell=CELL) -> list[dict]:
    b, y, lam, a = cell
    return [_job(b, y, lam, a, kt, rep, k, t) for kt in K_LIST for rep in REPS for k in r3d.candidates(kt)
            for t in INITS]


def z_twin_map() -> dict:
    """new K fit_id with k = K_TRUE -> DENS / BAL Z fit_id of the same job (M005, P-COR)."""
    return {j["fit_id"]: f"DBZ-{j['cell']}-{j['arm']}-KT{j['k_true']}-r{j['rep']}-t{j['t']}"
            for j in manifest() if j["k"] == j["k_true"]}


def data_keys() -> list[tuple]:
    return sorted({(j["k_true"], j["rep"], j["ycond"], j["xset"], j["lam"]) for j in manifest()})


def new_data_seeds() -> set[int]:
    return set()                  # data shared with DENS / BAL (plan S): no new data seed
