"""MUX-EXT: four small follow-up experiments for the attribute-intercept trial (lineage E prototype).

Nothing in this module fits a model.  All four experiments use the trial intercept model
(model_dual_expfam_intercept.py via em_runner_intercept.run_em_intercept), consistent numerics,
failure_policy fail_fast, L = 10, Y always fitted with its TRUE family.

ABL   attribute-block ablation on the existing MUX-HET data (hd.generate, same datasets, seeds, masks)
      M5  X_P only            (Poisson x5)                        + mu
      M6  X_B + X_G           (Bernoulli x5, Gaussian x5)         + mu      (Poisson removed)
      M7  X_P + X_G           (Poisson x5, Gaussian x5)           + mu      (Bernoulli removed)
      M8  X_P + X_B           (Bernoulli x5, Poisson x5)          + mu      (Gaussian removed)
      each block keeps its correct family; columns are taken from the HET X in their original order;
      the per-column class is used even for the single-family M5 (same code path as M1).
      main: 10 datasets x 4 models x 2 inits = 80; held-out M5 (init 0, the HET mask) = 10.
      Comparators M1..M4 are the frozen MUX-HET fits (not re-run).

YD    non-Bernoulli Y.  X = the MUX-HET block design (B x5, P x5, G x5, same mu grid, F rule, sigma_G = 1);
      Y Gaussian (K-exp2 series C rule: w = 1, w0 = 0, sigma_y = 1) or Poisson (K-exp2 series B rule:
      w = 0.12, w0 = (K/2) log(1 - w^2), E[Y] = 1; mean and variance finite).
      eta^Y_ij = w0 + w z_i.z_j, i < j, Y symmetric, zero diagonal.  sigma_y^2 is estimated by the existing
      masked M-step MLE (train pairs only); its initial value is the train-pair SD (existing em_runner rule).
      Every fit is trained on the same 80 % of pairs (fd.test_mask(data_seed)); Z-RMSE and the held-out
      predictive log score come from the same fit.
      Y1 per-column correct X + mu;  Y2 all-Gaussian X + mu;  Y3 Y only (F = 0 fixed, fix_x).
      2 Y families x K_TRUE {3, 7} x 3 datasets x 3 models x 2 inits = 72.

KSEL  K-selection pilot.  MUX generator (mx.generate, series PB / BB, mu grid of MUX) with new seeds,
      K_TRUE 3 -> candidates (2, 3, 4), K_TRUE 7 -> (5, 7, 9); arm A (true family, mu = 0) and arm B (true
      family, mu estimated); 1 init.  2 series x 2 K_TRUE x 2 datasets x 3 K x 2 arms = 48.
      Criteria: C_Q = -2 Q_strict + p ln n (not Schwarz BIC; p = Kd - K(K-1)/2, plus d for mu, which does not
      depend on K) and C_Lap v2 (laplace_k_criterion_v2 DEFAULTS, starts Z_last / Z_mean, d_K = Kd - K(K-1)/2).

ITER  iteration sensitivity on existing MUX data.  Pre-specified rule (not chosen from results): rep 0 of
      P1 (MUX) and rep 0 of P2 (MUX-R2), init t = 0, arms B and D, series PB / BB, K_TRUE 3 / 7 -> 16 fits,
      80 iterations, every other setting and seed identical to the original job.  The state after
      iteration 40 is captured inside the same run and compared with the frozen 40-iteration record.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import mu_x_design as mx  # noqa: E402
import mu_x_design_r2 as mx2  # noqa: E402
import mu_x_hetero_design as hd  # noqa: E402
from data_generator_canonical import (  # noqa: E402
    DEFAULT_POISSON_LAMBDA_MAX,
    build_full_rank_loadings,
    canonical_poisson_rate,
    canonical_sigmoid,
)

DESIGN_VERSION = "mux-ext-design-v1"
N, L_MC, BUDGET, INITS = 150, 10, 40, (0, 1)

# ------------------------------------------------------------------------------------------------ ABL
ABL_MODELS = {
    "M5": {"blocks": ("poisson",), "role": "Poisson block only + mu"},
    "M6": {"blocks": ("bernoulli", "gaussian"), "role": "without Poisson + mu"},
    "M7": {"blocks": ("poisson", "gaussian"), "role": "without Bernoulli + mu"},
    "M8": {"blocks": ("bernoulli", "poisson"), "role": "without Gaussian + mu"},
}
ABL_HELDOUT_MODELS = ("M5",)


def abl_columns(model: str) -> list[int]:
    cols = []
    for fam in ("bernoulli", "poisson", "gaussian"):                    # original column order
        if fam in ABL_MODELS[model]["blocks"]:
            sl = hd.BLOCKS[fam]
            cols += list(range(sl.start, sl.stop))
    return cols


def abl_families(model: str) -> list[str]:
    return [hd.FAMILIES[c] for c in abl_columns(model)]


def _abl_job(kind, kt, rep, model, t):
    ds = hd.data_seed(kt, rep)
    return {"fit_id": f"{'MAH' if kind == 'heldout' else 'MAM'}-KT{kt}-r{rep}-{model}-t{t}", "exp": "ABL", "kind": kind,
            "dataset_id": f"MH-KT{kt}-r{rep}", "series": "HX", "k_true": kt, "rep": rep, "k": kt, "arm": model,
            "role": ABL_MODELS[model]["role"], "columns": ";".join(map(str, abl_columns(model))),
            "family_y": "bernoulli", "estimate_mu": True, "fix_x": False, "t": t, "num_iter": BUDGET,
            "data_seed": ds, "init_seed": kd.init_seed(ds, t), "mc_seed": kd.mc_seed(ds, t),
            "mask_seed": fd.mask_seed(ds)}


def abl_manifest() -> list[dict]:
    main = [_abl_job("main", kt, r, m, t) for kt in hd.K_TRUES for r in hd.REPS for m in ABL_MODELS for t in INITS]
    held = [_abl_job("heldout", kt, r, m, 0) for kt in hd.K_TRUES for r in hd.REPS for m in ABL_HELDOUT_MODELS]
    return main + held


# ------------------------------------------------------------------------------------------------ YD
YD_FAMILIES = ("gaussian", "poisson")
YD_K_TRUES, YD_REPS = (3, 7), (0, 1, 2)
YD_SEED_BASE = 20_261_211_000
YD_SERIES_RULE = {"gaussian": "C", "poisson": "B"}                     # K-exp2 series whose Y rule is reused
YD_SIGMA_Y = kd.SIGMA_Y_SD                                             # 1.0
YD_MODELS = {
    "Y1": {"family_x_list": hd.FAMILIES, "estimate_mu": True, "fix_x": False, "role": "per-column correct X + mu"},
    "Y2": {"family_x_list": None, "estimate_mu": True, "fix_x": False, "role": "all-Gaussian X + mu"},
    "Y3": {"family_x_list": hd.FAMILIES, "estimate_mu": False, "fix_x": True, "role": "Y only (F = 0)"},
}


def yd_w(fy: str, k: int) -> float:
    return kd.w_of(YD_SERIES_RULE[fy], "a", k)


def yd_w0(fy: str, k: int) -> float:
    return kd.GAUSS_Y_W0 if fy == "gaussian" else kd.poisson_y_w0(yd_w(fy, k), k)


def yd_data_seed(fy: str, kt: int, rep: int) -> int:
    return YD_SEED_BASE + 100 * YD_FAMILIES.index(fy) + 10 * kt + rep


def yd_generate(fy: str, kt: int, rep: int) -> dict:
    """RNG order: Z, F, X_B, X_P, X_G noise, Y (same X rule as MUX-HET)."""
    seed = yd_data_seed(fy, kt, rep)
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((N, kt))
    F = build_full_rank_loadings(rng, d=hd.D, k=kt, f_scale=kd.f_scale_of(hd.REGIME, kt))
    mu = hd.true_mu()
    eta = mu[None, :] + Z @ F.T
    X = np.empty((N, hd.D))
    b, p, g = hd.BLOCKS["bernoulli"], hd.BLOCKS["poisson"], hd.BLOCKS["gaussian"]
    X[:, b] = rng.binomial(1, canonical_sigmoid(eta[:, b])).astype(np.float64)
    X[:, p] = rng.poisson(canonical_poisson_rate(eta[:, p], lambda_max=DEFAULT_POISSON_LAMBDA_MAX)).astype(float)
    X[:, g] = eta[:, g] + hd.SIGMA_G * rng.standard_normal((N, 5))
    w, w0 = yd_w(fy, kt), yd_w0(fy, kt)
    upper = np.triu(np.ones((N, N), dtype=bool), k=1)
    eta_y = (w0 + w * (Z @ Z.T))[upper]
    Y = np.zeros((N, N))
    if fy == "gaussian":
        Y[upper] = eta_y + YD_SIGMA_Y * rng.standard_normal(eta_y.size)
    else:
        Y[upper] = rng.poisson(canonical_poisson_rate(eta_y, lambda_max=DEFAULT_POISSON_LAMBDA_MAX)).astype(float)
    Y = Y + Y.T
    return {"Z": Z, "F": F, "mu": mu, "X": X, "Y": Y, "seed": seed, "eta_x": eta, "w": w, "w0": w0,
            "eta_y_max": float(eta_y.max()), "eta_y_min": float(eta_y.min())}


def yd_check(fy: str, X: np.ndarray, Y: np.ndarray) -> list[str]:
    bad = [b for b in hd.check_data(X, np.zeros_like(Y)) if not b.startswith("Y")]
    if not np.all(np.isfinite(Y)) or not np.array_equal(Y, Y.T) or np.any(np.diag(Y) != 0):
        bad.append("Y not finite / symmetric / zero diagonal")
    yu = Y[np.triu_indices(N, 1)]
    if fy == "poisson" and (np.any(yu < 0) or np.any(yu != np.round(yu))):
        bad.append("Poisson Y not a non-negative integer")
    if fy == "gaussian" and len(np.unique(yu)) < 0.99 * yu.size:
        bad.append("Gaussian Y not continuous")
    return bad


def _yd_job(fy, kt, rep, model, t):
    ds = yd_data_seed(fy, kt, rep)
    m = YD_MODELS[model]
    return {"fit_id": f"MYM-{fy[0].upper()}-KT{kt}-r{rep}-{model}-t{t}", "exp": "YD", "kind": "heldout",
            "dataset_id": f"MY-{fy[0].upper()}-KT{kt}-r{rep}", "series": f"HX-{fy}Y", "k_true": kt, "rep": rep,
            "k": kt, "arm": model, "role": m["role"], "columns": ";".join(map(str, range(hd.D))),
            "family_y": fy, "estimate_mu": m["estimate_mu"], "fix_x": m["fix_x"], "t": t, "num_iter": BUDGET,
            "data_seed": ds, "init_seed": kd.init_seed(ds, t), "mc_seed": kd.mc_seed(ds, t), "mask_seed": fd.mask_seed(ds)}


def yd_manifest() -> list[dict]:
    return [_yd_job(fy, kt, r, m, t) for fy in YD_FAMILIES for kt in YD_K_TRUES for r in YD_REPS
            for m in YD_MODELS for t in INITS]


# ------------------------------------------------------------------------------------------------ KSEL
KS_SERIES = ("PB", "BB")
KS_K_CAND = {3: (2, 3, 4), 7: (5, 7, 9)}
KS_REPS = (0, 1)
KS_ARMS = {"A": False, "B": True}                                        # arm -> estimate_mu
KS_SEED_BASE = 20_261_212_000
KS_INIT = 0


def ks_data_seed(series: str, kt: int, rep: int) -> int:
    return mx.data_seed(series, kt, rep, KS_SEED_BASE)


def ks_generate(series: str, kt: int, rep: int) -> dict:
    return mx.generate(series, kt, rep, mx.calibration(kt), base=KS_SEED_BASE)


def ks_manifest() -> list[dict]:
    out = []
    for s in KS_SERIES:
        for kt, cands in KS_K_CAND.items():
            for r in KS_REPS:
                ds = ks_data_seed(s, kt, r)
                for k in cands:
                    for arm, est in KS_ARMS.items():
                        out.append({"fit_id": f"MKM-{s}-KT{kt}-r{r}-K{k}-{arm}", "exp": "KSEL", "kind": "main",
                                    "dataset_id": f"MK-{s}-KT{kt}-r{r}", "series": s, "k_true": kt, "rep": r, "k": k,
                                    "arm": arm, "role": "true family, mu " + ("estimated" if est else "fixed 0"),
                                    "family_y": "bernoulli", "fit_family_x": mx.SERIES[s][0], "estimate_mu": est,
                                    "fix_x": False, "t": KS_INIT, "num_iter": BUDGET, "data_seed": ds,
                                    "init_seed": kd.init_seed(ds, KS_INIT), "mc_seed": kd.mc_seed(ds, KS_INIT),
                                    "mask_seed": ""})
    return out


# ------------------------------------------------------------------------------------------------ ITER
IT_BUDGET, IT_CAPTURE = 80, 40
IT_SOURCES = {"P1": mx, "P2": mx2}
IT_RULE = "rep 0 of each phase, init t = 0, arms B and D, series PB/BB, K_TRUE 3/7 (fixed before any ITER fit)"


def it_manifest() -> list[dict]:
    out = []
    for ph, mod in IT_SOURCES.items():
        orig = {j["fit_id"]: j for j in mod.build_main_manifest()}
        for j in orig.values():
            if int(j["rep"]) == 0 and int(j["t"]) == 0 and j["arm"] in ("B", "D"):
                out.append(dict(j, fit_id="MIT-" + j["fit_id"], exp="ITER", source_phase=ph,
                                source_fit_id=j["fit_id"], num_iter=IT_BUDGET, family_y="bernoulli", fix_x=False))
    return sorted(out, key=lambda j: j["fit_id"])


def it_generate(job: dict) -> dict:
    mod = IT_SOURCES[job["source_phase"]]
    return mod.generate(job["series"], int(job["k_true"]), int(job["rep"]), mod.calibration(int(job["k_true"])))


EXPECTED = {"ABL": 90, "YD": 72, "KSEL": 48, "ITER": 16}
MANIFESTS = {"ABL": abl_manifest, "YD": yd_manifest, "KSEL": ks_manifest, "ITER": it_manifest}
assert {e: len(f()) for e, f in MANIFESTS.items()} == EXPECTED
assert sum(EXPECTED.values()) == 226


def all_new_data_seeds() -> set[int]:
    return ({yd_data_seed(fy, kt, r) for fy in YD_FAMILIES for kt in YD_K_TRUES for r in YD_REPS}
            | {ks_data_seed(s, kt, r) for s in KS_SERIES for kt in KS_K_CAND for r in KS_REPS})


# -------------------------------------------------------------------------------------- held-out scores
def heldout_gaussian_logscore(Y, test, Z_samples, w0, w, sigma_y) -> float:
    """Mean over test pairs (i<j) of log( (1/L) sum_l N(y_ij | w0 + w z_i^l.z_j^l, sigma_y^2) )."""
    iu = np.where(np.triu(test, 1))
    L = Z_samples.shape[2]
    lp = np.empty((len(iu[0]), L))
    for s in range(L):
        Zl = Z_samples[:, :, s]
        eta = w0 + w * np.sum(Zl[iu[0]] * Zl[iu[1]], axis=1)
        lp[:, s] = -0.5 * (Y[iu] - eta) ** 2 / sigma_y ** 2 - 0.5 * math.log(2 * math.pi * sigma_y ** 2)
    m = lp.max(axis=1, keepdims=True)
    return float(np.mean(m[:, 0] + np.log(np.mean(np.exp(lp - m), axis=1))))


def heldout_poisson_logscore(Y, test, Z_samples, w0, w) -> float:
    """Mean over test pairs of log( (1/L) sum_l Poisson(y_ij | exp(w0 + w z_i^l.z_j^l)) ), log y! included."""
    from scipy.special import gammaln
    iu = np.where(np.triu(test, 1))
    y = Y[iu]
    L = Z_samples.shape[2]
    lp = np.empty((len(y), L))
    for s in range(L):
        Zl = Z_samples[:, :, s]
        eta = w0 + w * np.sum(Zl[iu[0]] * Zl[iu[1]], axis=1)
        lp[:, s] = y * eta - np.exp(eta) - gammaln(y + 1)
    m = lp.max(axis=1, keepdims=True)
    return float(np.mean(m[:, 0] + np.log(np.mean(np.exp(lp - m), axis=1))))


def constant_logscore_y(fy: str, Y, test) -> float:
    """Reference without Z: train-pair mean (and SD for Gaussian)."""
    from scipy.special import gammaln
    tr = np.triu(fd.train_mask_from_test(test), 1)
    y = Y[np.triu(test, 1)]
    if fy == "gaussian":
        m, s = float(Y[tr].mean()), float(Y[tr].std())
        return float(np.mean(-0.5 * (y - m) ** 2 / s ** 2 - 0.5 * math.log(2 * math.pi * s ** 2)))
    lam = float(Y[tr].mean())
    return float(np.mean(y * math.log(lam) - lam - gammaln(y + 1)))
