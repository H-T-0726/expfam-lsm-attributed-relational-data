"""KSEL-C: pre-registered confirmation of the MUX-EXT KSEL observation (no-mu model over-selects K when the true
attribute intercepts are non-zero).  Design frozen before any fit of this experiment.

Data   : MUX generator (`mu_x_design.generate`, series PB = Poisson-X / Bernoulli-Y and BB = Bernoulli-X /
         Bernoulli-Y, non-zero true mu, Y density 0.2 calibration, n = 150, d = 15), NEW seed base 20_261_213_000,
         K_TRUE 3 and 7, 10 datasets each.  The same dataset is fitted by both arms.
Fits   : true X family, arm A (mu fixed 0) / arm B (mu estimated), candidate K {2,3,4} (K_TRUE 3) / {5,7,9}
         (K_TRUE 7), inits t = 0, 1 (init / MC seeds derived from the data seed as in K-exp2), 40 MCEM iterations,
         L = 10, consistent numerics, fail_fast.  2 x 2 x 10 x 3 x 2 x 2 = 480 fits.
"""
from __future__ import annotations

import k_exp2_design as kd
import mu_x_design as mx

DESIGN_VERSION = "ksel-confirm-v1"
SEED_BASE = 20_261_213_000
SERIES = ("PB", "BB")
K_CAND = {3: (2, 3, 4), 7: (5, 7, 9)}
REPS = tuple(range(10))
ARMS = {"A": False, "B": True}                       # arm -> estimate_mu
INITS = (0, 1)
BUDGET = 40
N = mx.N
EXPECTED_FITS = 480
FIT_CAP = 488                                         # 480 + pilot <= 8
TIE_TOL = 1e-9

RULES = {
    "start_aggregation": "PRIMARY: for each (dataset, arm, criterion, K) the criterion value is the MEAN over the "
                         "2 inits (as K-exp2 / MISSPEC-K). SENSITIVITY: min over inits; each init alone.",
    "selection": "K_hat = argmin over the 3 candidates of the aggregated criterion; ties within 1e-9 -> smaller K",
    "criteria": "C_Q = -2 Q_strict + p_K ln n (Q-based, ICL type; NOT Schwarz BIC); C_Lap = laplace_k_criterion_v2 "
                "(starts Z_last, Z_mean; d_K = Kd - K(K-1)/2; not an exact marginal likelihood). Lower is better. "
                "The d intercept parameters are K-independent and cannot change K_hat (both versions recorded).",
    "failures": "no retry, no replacement. A (dataset, arm, criterion) is INCOMPLETE if any of its 6 fits failed or "
                "(C_Lap) any C_Lap status != OK; INCOMPLETE counts as not correct and not over, and is reported. "
                "If more than 10% of fits fail the confirmatory test is reported as not interpretable.",
    "estimand_k": "the generating K (K_TRUE) of the dataset",
    "outcome": "over = K_hat > K_TRUE, under = K_hat < K_TRUE, correct = K_hat == K_TRUE",
    "confirmatory": "for each criterion (C_Q, C_Lap): H1 'over-selection is more frequent with arm A than with arm B "
                    "on the same datasets'; exact one-sided McNemar on the 40 datasets (b = A over & B not over, "
                    "c = B over & A not over; p = P(Binom(b+c, 1/2) >= b)); Holm over the 2 criteria at alpha 0.05",
    "secondary": "correct / under / over counts with Clopper-Pearson 95% per arm, criterion, series, K_TRUE; "
                 "paired change of K_hat (A vs B); criterion curves per K; mu_hat RMSE; Z RMSE at K = K_TRUE "
                 "(centred Procrustes, inits averaged, dataset unit, A vs B with t and bootstrap intervals); init "
                 "variation (selection under each init alone, criterion gap between inits); Q trajectory",
    "mechanism_probe": "PRE-SPECIFIED descriptive probe of 'the no-mu model represents the attribute means with a "
                       "latent offset': per fit, zbar = node mean of the MC-mean Z; offset_share = |zbar|^2 / "
                       "mean_i |z_i|^2 (about 1/n under the N(0, I) prior); mu_eff = F_hat zbar (+ mu_hat for B), the "
                       "intercept implied by the fitted model; corr and RMSE of mu_eff vs true mu; compared A vs B at "
                       "K_TRUE and at the selected K. Supporting evidence only, not a proof of the mechanism",
    "comparison_with_exploratory": "the 8 MUX-EXT KSEL datasets (1 init) are reported side by side; they are not "
                                   "pooled into the confirmatory test",
}


def data_seed(series: str, kt: int, rep: int) -> int:
    return mx.data_seed(series, kt, rep, SEED_BASE)


def generate(series: str, kt: int, rep: int) -> dict:
    return mx.generate(series, kt, rep, mx.calibration(kt), base=SEED_BASE)


def dataset_id(series: str, kt: int, rep: int) -> str:
    return f"KC-{series}-KT{kt}-r{rep}"


def manifest() -> list[dict]:
    out = []
    for s in SERIES:
        for kt, cands in K_CAND.items():
            for r in REPS:
                ds = data_seed(s, kt, r)
                for k in cands:
                    for arm, est in ARMS.items():
                        for t in INITS:
                            out.append({"fit_id": f"KCM-{s}-KT{kt}-r{r}-K{k}-{arm}-t{t}", "exp": "KSEL",
                                        "kind": "main", "dataset_id": dataset_id(s, kt, r), "series": s,
                                        "k_true": kt, "rep": r, "k": k, "arm": arm,
                                        "role": "true family, mu " + ("estimated" if est else "fixed 0"),
                                        "family_y": "bernoulli", "fit_family_x": mx.SERIES[s][0],
                                        "estimate_mu": est, "fix_x": False, "t": t, "num_iter": BUDGET,
                                        "data_seed": ds, "init_seed": kd.init_seed(ds, t),
                                        "mc_seed": kd.mc_seed(ds, t), "mask_seed": ""})
    assert len(out) == EXPECTED_FITS and len({j["fit_id"] for j in out}) == EXPECTED_FITS
    return out


def all_data_seeds() -> set[int]:
    return {data_seed(s, kt, r) for s in SERIES for kt in K_CAND for r in REPS}
