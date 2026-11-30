"""AF9: does candidate-wise refitting + held-out X validation fix the
Q-score family selection problem (Poisson vs COM-Poisson nu=2)?

RQ1  Is the Hard-Q misselection explained by Monte-Carlo error?  For a fixed
     fitted state (theta-hat and the last Z of the fit), R independent E-step
     chains (L = 5 each, independent RNG streams, same start) are generated;
     each replicate is scored exactly as the selector scores (Q per candidate,
     loading maximised by trust-exact).  Replicate-level selections give the
     MC variability at the selector's L; the pooled R*L samples give the
     large-L decision with a delete-one-replicate jackknife SE.
RQ2  Methods (same data, same masks, same model seed):
       A oracle          true families
       B support_only    first admissible candidate (Poisson on count columns)
       C hard_q          AF2 hybrid selector (Q on the incumbent posterior),
                         every X term restricted to observed entries
       D refit_val       per count column j: fit {others = B, j = Poisson} and
                         {others = B, j = CMP2} on each of 3 validation folds,
                         choose the family with the larger summed held-out
                         log predictive of column j's validation entries;
                         then refit the chosen assignment.
RQ3  Final models of A-D trained on the same observed X (non-test entries)
     and the same Y train mask: test-X log predictive, RMSE(Z) of the joint
     mode, held-out Y log score / AUC / AP.

Lineage: E-consistent per-column + PR #129 generic model + AF9 X mask
(experimental prototype; not adoptable for the manuscript).

Usage (repository root, OMP_NUM_THREADS=2)
    python expfam/src/experimental/run_af9_refit_validation.py --write-protocol
    python expfam/src/experimental/run_af9_refit_validation.py --seed-check
    python expfam/src/experimental/run_af9_refit_validation.py --run pilot --shard i/n
    python expfam/src/experimental/run_af9_refit_validation.py --collect pilot
    python expfam/src/experimental/run_af9_refit_validation.py --run main --shard i/n
    python expfam/src/experimental/run_af9_refit_validation.py --collect main
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
for p in (HERE, HERE.parent, ROOT / "tools" / "research_audit"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import af9_xmask as ax                                                    # noqa: E402
import run_af2_poisson_cmp as af2                                         # noqa: E402
import run_misspecification_m1 as m1                                      # noqa: E402
from family_selection_multisupport import (ROUTE_TRUST_EXACT,            # noqa: E402
                                           score_candidate)

EXPERIMENT = "AF9"
N, K, D = af2.N, af2.K, af2.D
TRUE_MODELS = list(af2.TRUE_MODELS)
TAU = list(af2.TAU)
W0, W = af2.W0, af2.W
COUNT_COLS = tuple(range(3, 9))
CANDS = ("poisson", "cmp_nu2p0")
OTHER = {"poisson": "cmp_nu2p0", "cmp_nu2p0": "poisson"}
L, ITERS, NEWTON_ALPHA = af2.L, af2.REFIT_ITERS, af2.NEWTON_ALPHA
EXPLORATION_ITERS = af2.EXPLORATION_ITERS
ROUTE = ROUTE_TRUST_EXACT
REGIMES = tuple(m1.REGIMES)                       # dense (1.0), sparse (0.1)
X_TEST_PER_COL, N_FOLDS = 15, 3
PRED_DRAWS = 500
MODE_GRAD_TOL, MODE_MAX_ITER = 1e-6, 200
RQ1_REPLICATES = 20
METHODS = ("oracle", "support_only", "hard_q", "refit_val")

MAIN_R = tuple(range(40))
PILOT_R = (100, 101, 102)
SEED_BASES = {"data": 3120001, "model": 3121000, "search": 3122000, "ysplit": 3123000,
              "thin": 3124000, "xsplit": 3125000, "rq1": 3126000, "pred": 3127000}
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED = 10000, 20261201

OUT_ROOT = ROOT / "expfam" / "results" / "auto_family_z_recovery" / "af9_refit_validation_20261201"
STATE_ROOT = Path(r"D:\tento\kennkyu_artifacts") / "af9_refit_validation_20261201"
STOP_RULES = {
    "S1_leak": "a test entry or the fit's own validation entry is observed by a fit (assertion) -> stop",
    "S2_hash": "X/Y/Z or mask hash differs between the methods of a cell -> stop",
    "S3_pilot_failure": "pilot: > 10 % of EM runs FAILED, or > 10 % of predictive evaluations FAILED -> do not run main",
    "S4_nonfinite": "a non-finite predictive or score recorded as OK -> stop",
    "S5_budget": "pilot-projected main wall time > 6 h at 6 workers -> do not run main; "
                 "main wall time > 10 h -> stop, record INCOMPLETE",
    "S6_main_failure": "main: cumulative FAILED EM runs > 20 % of planned -> stop, record INCOMPLETE",
    "S7_seed": "any AF9 seed value equal to a seed value in AF1-AF8 artefacts -> stop",
}


def seeds(r: int) -> dict[str, int]:
    b = SEED_BASES
    return {"data_seed": b["data"] + r, "model_seed": b["model"] + r,
            "search_seed": b["search"] + r, "ysplit_seed": b["ysplit"] + r,
            "thin_seed_dense": b["thin"] + 2 * r, "thin_seed_sparse": b["thin"] + 2 * r + 1,
            "xsplit_seed": b["xsplit"] + r}


def label(r: int) -> str:
    return f"pilot{r - 99:02d}" if r >= 100 else f"rep{r + 1:02d}"


def protocol() -> dict[str, Any]:
    return {
        "experiment": EXPERIMENT,
        "date": "2026-12-01",
        "status": "frozen before any AF9 data were generated (pilot and main)",
        "lineage": "E-consistent per-column + PR #129 generic model + AF9 element-wise X mask "
                   "(experimental prototype; not adoptable for the manuscript); adopted equations, no extra 1/2",
        "base_commit": "f71c04d (AF8-v3 head; AF1-AF8 artefacts unchanged)",
        "research_questions": {
            "RQ1": "Is the Hard-Q misselection explained by Monte-Carlo error of the Z samples at the "
                   "selector's L, separately from loading-optimisation error?",
            "RQ2": "Does candidate-wise refitting with held-out-X validation (D) select the true family "
                   "more often than Hard-Q (C)?",
            "RQ3": "Do the final models chosen by D improve test-X prediction, Z recovery and held-out Y?"},
        "not_repeated": "AF3 true-Z / noisy-Z / Oracle-Z / Support-only-Z rescoring is not repeated",
        "data": {"generator": "data_generator_multisupport.generate_multisupport_data (PR #129, as AF2/AF6)",
                 "n": N, "K_true": K, "K_fit": K, "d": D, "true_models": TRUE_MODELS, "tau": TAU,
                 "family_y": "bernoulli", "w0": W0, "w": W,
                 "main_datasets": len(MAIN_R), "pilot_datasets": len(PILOT_R),
                 "datasets_are_new": "seed values disjoint from AF1-AF8 (seed_disjointness.json)"},
        "seeds": {"bases": SEED_BASES, "rule": {
            "data/model/search/ysplit/xsplit": "base + r", "thin": "base + 2 r + regime index",
            "rq1": "default_rng([3126000, r, regime index, state index, replicate])",
            "pred": "default_rng([3127000, r, regime index, split index]) -> (n, S, K) normals; "
                    "split index 0-2 = validation folds, 3 = test; shared by every model scored on the "
                    "same split (common random numbers)"},
                  "main_r": list(MAIN_R), "pilot_r": list(PILOT_R),
                  "pilot_and_main_disjoint": True},
        "y_masks": {"rule": "AF2/AF6: m1.make_pair_split(n, 0.10, ysplit_seed); "
                            "m1.thin_pool_mask(pool, rate, thin_seed); dense rate 1.0, sparse 0.1",
                    "test_pairs": "never in any train mask; used only for held-out Y"},
        "x_split": {"rule": "per column, a random 15 of 75 rows are TEST (never observed by any fit); "
                            "for count columns the other 60 rows are cut into 3 validation folds of 20",
                    "fit_masks": {"final (A, B, C, D-final)": "all non-test entries",
                                  "D fold f": "non-test entries except count-column entries of fold f "
                                              "(Gaussian non-test entries stay observed)"},
                    "seed": "xsplit_seed (shared by both regimes of a dataset)",
                    "missing_x": "masked entries are absent from the likelihood (not zero-filled); "
                                 "unit tests pin full-mask bit identity, held-out canaries, FD derivatives"},
        "em": {"L": L, "iterations": ITERS, "exploration_iterations": EXPLORATION_ITERS,
               "newton_alpha": NEWTON_ALPHA, "route": ROUTE, "fail_fast": True,
               "model_seed": "one per dataset, shared by every fit of the dataset (A, B, C refit, "
                             "D folds, D final)", "search_seed": "Hard-Q exploration"},
        "methods": {
            "oracle": "true families (comparison only)",
            "support_only": "first admissible candidate (Poisson on count columns)",
            "hard_q": "AF2 hybrid: exploration with Q updates (START_FIRST), then fixed refit; "
                      "Q uses observed entries only",
            "refit_val": "D: per count column, Poisson vs CMP2 with every other column at support_only; "
                         "3-fold validation; summed Laplace-marginal log predictive of the column's "
                         "validation entries; ties -> Poisson; then refit on all non-test entries",
            "truth_usage": "true families only in oracle and in evaluation"},
        "predictive": {"definition": "log (1/S) sum_s p_c(x_il | f_l^T z_i^(s)), z_i^(s) ~ N(z_hat_i, "
                                     "[H^-1]_ii) at the masked joint mode, theta-hat plugged in",
                       "S": PRED_DRAWS, "mode": {"grad_tol": MODE_GRAD_TOL, "max_iter": MODE_MAX_ITER,
                                                 "start": "last Z sample of the fit"},
                       "valid_if": "Hessian positive definite at the returned point (NOT_STATIONARY "
                                   "with PD Hessian is kept and flagged)",
                       "sensitivity": ["plug-in log p at the mode", "D_allcols: summed validation "
                                       "log predictive over all count columns' fold entries"]},
        "rq1": {"states": ["support_only final", "hard_q refit", "oracle final"],
                "replicates": RQ1_REPLICATES, "L_per_replicate": L,
                "chain": "MCEM E-step (calc_eta_newton, max_iter 10, alpha 0.5) from the fit's last Z with "
                         "theta-hat; then scale_Z, as before the selector's scoring",
                "score": "Q_j(m) on observed rows, trust-exact from the zero loading",
                "pooled": "all R*L samples; delete-one-replicate jackknife SE of the pooled margin",
                "margin": "Delta = 2 (Q_true - Q_other) (positive = correct)",
                "loading_error": "max gradient inf-norm recorded (separates optimiser error from MC error)",
                "definitions": {"e5": "share of replicates selecting the wrong family",
                                "systematic_error": "pooled selection wrong and |Delta_pooled| > 2 jackknife SE",
                                "mc_unstable": "0 < e5 < 1"}},
        "statistical_unit": "dataset (40 per regime); columns, folds, replicates, MC draws are never "
                            "counted as independent samples",
        "primary": {
            "P1": "sparse regime: per dataset, (# correct count columns of D) - (# of C), out of 6; "
                  "mean with 95 % percentile bootstrap CI; supported if mean > 0 and lower bound > 0",
            "P2": "sparse regime: per dataset, test-X summed log predictive over count columns, D - C; "
                  "mean with 95 % CI; supported if mean > 0 and lower bound > 0",
            "multiplicity": "two primary questions reported separately, no adjustment; neither is "
                            "promoted if its own criterion fails"},
        "always_reported": ["accuracy by true family (Poisson / CMP2) per method and regime",
                            "corrections (C wrong, D right) and side effects (C right, D wrong) by family",
                            "dense regime with the same statistics (secondary)"],
        "secondary": ["RMSE(Z) of the joint mode (Procrustes), D-C, D-B, C-B, D-A, C-A",
                      "held-out Y mean log score, AUC, AP (point Z = joint mode)",
                      "test-X all-column log predictive", "candidate-selection and fit failure rates",
                      "runtime", "D sensitivities (plug-in, allcols)", "RQ1 tables"],
        "interval": {"type": "percentile bootstrap over datasets", "resamples": BOOTSTRAP_RESAMPLES,
                     "seed": BOOTSTRAP_SEED, "level": 0.95},
        "failure_rules": {
            "fit": "FAILED fits are kept, never retried, re-seeded or replaced",
            "D_column": "if any of the 6 fold fits/predictives a column needs FAILED, D's selection for the "
                        "column is FAILED: counted as NOT correct in P1 (sensitivity: excluded); the D-final "
                        "fit then uses support_only (Poisson) for that column",
            "C": "Hard-Q exploration failure -> every count column FAILED (not correct); C final missing",
            "contrasts": "RQ3 contrasts only where both members are OK; exclusions counted",
            "interrupted": "a cell interrupted by the process (not by a model failure) is re-run on resume "
                           "and logged in attempts.jsonl"},
        "stop_rules": STOP_RULES,
        "pilot": "3 new datasets (r = 100-102) x 2 regimes; judged on technical criteria only "
                 "(S1-S5); pilot results are never pooled with the main run",
        "budget": {"em_runs_per_cell": "A 1 + B 1 + C 2 + D 3 x 7 + D final 1 (reused if its assignment "
                                       "equals A, B or C)", "planned_cells_main": len(MAIN_R) * 2,
                   "workers": 6, "omp_threads": 2},
        "artifacts": {"results": "expfam/results/auto_family_z_recovery/af9_refit_validation_20261201",
                      "states_outside_repo": "D:/tento/kennkyu_artifacts/af9_refit_validation_20261201"},
        "comparability_note": "AF2/AF3/AF6 observed every X entry; AF9 hides 20 % of X entries (test), "
                              "so AF9 numbers are not numerically comparable to them",
    }


def protocol_sha256() -> str:
    return hashlib.sha256(json.dumps(protocol(), sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def sha16(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    os.replace(tmp, path)


def git_info() -> dict[str, Any]:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"git_head": run("rev-parse", "HEAD"), "git_branch": run("branch", "--show-current"),
            "tracked_dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def env_info() -> dict[str, Any]:
    import scipy
    import sklearn
    req = ROOT / "requirements.txt"
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "platform": platform.platform(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
            "requirements_sha256": sha256_file(req) if req.exists() else ""}


def generate(r: int):
    from data_generator_multisupport import generate_multisupport_data
    reg, _ = af2.registry_and_priority()
    return generate_multisupport_data(n=N, k=K, seed=seeds(r)["data_seed"],
                                      column_specs=[reg[m] for m in TRUE_MODELS], tau=TAU, w0=W0, w=W)


def build_masks(r: int) -> dict[str, np.ndarray]:
    s = seeds(r)
    pool, test = m1.make_pair_split(N, m1.TEST_RATIO, seed=s["ysplit_seed"])
    out = {"y_test": test, "y_pool": pool}
    for regime in REGIMES:
        out[f"y_{regime}"] = m1.thin_pool_mask(pool, m1.REGIMES[regime], seed=s[f"thin_seed_{regime}"])
    xt, fold = ax.make_x_split(N, D, s["xsplit_seed"], test_per_col=X_TEST_PER_COL,
                               count_cols=COUNT_COLS, n_folds=N_FOLDS)
    out["x_test"], out["x_fold"] = xt, fold
    return out


def pred_eps(r: int, regime: str, split: int) -> dict[int, np.ndarray]:
    rng = np.random.default_rng([SEED_BASES["pred"], r, REGIMES.index(regime), split])
    e = rng.standard_normal((N, PRED_DRAWS, K))
    return {i: e[i] for i in range(N)}


def ymetrics(Z, Ztrue, Y, ytest, w0, w) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    from utils_expfam import calc_rmse, procrustes_rotation
    R, kmin = procrustes_rotation(Z, Ztrue)
    rows, cols = np.where(np.triu(ytest, 1))
    eta = w0 + w * np.sum(Z[rows] * Z[cols], axis=1)
    y = Y[rows, cols]
    prob = 1.0 / (1.0 + np.exp(-eta))
    iu = np.triu_indices(Z.shape[0], 1)
    defined = 0 < y.sum() < len(y)
    return {"rmse_Z": float(calc_rmse(Ztrue[:, :kmin], Z[:, :kmin] @ R)),
            "gram_corr": float(np.corrcoef((Z @ Z.T)[iu], (Ztrue @ Ztrue.T)[iu])[0, 1]),
            "y_test_mean_log_score": float(np.mean(y * eta - np.logaddexp(0.0, eta))),
            "y_test_auc": float(roc_auc_score(y, prob)) if defined else float("nan"),
            "y_test_ap": float(average_precision_score(y, prob)) if defined else float("nan"),
            "y_test_n": int(len(y)), "y_test_pos": int(y.sum())}


# --------------------------------------------------------------------------
# one cell
# --------------------------------------------------------------------------

class Cell:
    def __init__(self, stage: str, r: int, regime: str):
        self.stage, self.r, self.regime = stage, r, regime
        self.key = f"{label(r)}_{regime}"
        self.s = seeds(r)
        self.reg, self.prio = af2.registry_and_priority()
        self.ds = generate(r)
        self.masks = build_masks(r)
        self.ytrain = self.masks[f"y_{regime}"]
        self.state_dir = STATE_ROOT / stage / self.key
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.base = {"stage": stage, "cell": self.key, "replicate": label(r), "r": r, "regime": regime,
                     "data_seed": self.s["data_seed"], "model_seed": self.s["model_seed"]}
        self.fits: list[dict] = []
        self.failures: list[dict] = []
        self.models: dict[str, dict] = {}
        self.entries: list[dict] = []

    # ---- integrity -------------------------------------------------------
    def x_nan(self, xmask):
        X = self.ds.X.astype(float).copy()
        X[~xmask] = np.nan            # any read of a held-out entry would propagate NaN
        return X

    def check_mask(self, xmask, fold: int | None):
        if np.any(xmask & self.masks["x_test"]):
            raise AssertionError("S1_leak: a test X entry is observed by a fit")
        if fold is not None and np.any(xmask & (self.masks["x_fold"] == fold)):
            raise AssertionError("S1_leak: a validation entry is observed by its fold fit")
        if np.any(np.triu(self.ytrain & self.masks["y_test"], 1)):
            raise AssertionError("S1_leak: a test Y pair is in the train mask")

    # ---- fits --------------------------------------------------------------
    def fit(self, key, role, assign, xmask, fold=None, hard_q=False):
        self.check_mask(xmask, fold)
        row = dict(self.base, fit_key=f"{self.key}_{key}", role=role, fold="" if fold is None else fold,
                   assignment="|".join(assign) if assign else "", x_mask_sha=sha16(xmask),
                   n_x_observed=int(xmask.sum()), y_train_sha=sha16(self.ytrain),
                   x_sha=sha16(self.ds.X), y_sha=sha16(self.ds.Y), z_true_sha=sha16(self.ds.Z))
        t0 = time.perf_counter()
        res = None
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            try:
                Xn = self.x_nan(xmask)
                if hard_q:
                    hq = ax.run_hard_q_xmasked(
                        Xn, self.ds.Y, x_mask=xmask, k=K, registry=self.reg, priority=self.prio,
                        start="START_FIRST", L=L, exploration_num_iter=EXPLORATION_ITERS,
                        refit_num_iter=ITERS, search_seed=self.s["search_seed"],
                        refit_seed=self.s["model_seed"], newton_alpha=NEWTON_ALPHA, route=ROUTE,
                        train_mask=self.ytrain)
                    res = hq["refit"]
                    res["hard_q"] = hq
                    assign = list(hq["selected_models"])
                    row["assignment"] = "|".join(assign)
                    row["exploration_estep_backtracks"] = hq["exploration_estep_backtracks"]
                else:
                    res = ax.run_em_xmasked(Xn, self.ds.Y, column_specs=[self.reg[c] for c in assign],
                                            x_mask=xmask, k=K, L=L, num_iter=ITERS,
                                            seed=self.s["model_seed"], newton_alpha=NEWTON_ALPHA,
                                            train_mask=self.ytrain)
                if not np.all(np.isfinite(res["Z_samples"])):
                    raise FloatingPointError("non-finite Z samples")
                refit_mask = np.asarray(res["model"].train_mask, bool)
                if not np.array_equal(refit_mask, self.ytrain):
                    raise AssertionError("S2_hash: fit train mask differs from the cell's train mask")
                mode = ax.find_mode(res["model"], Xn, self.ds.Y, res["Z_samples"][:, :, -1],
                                    grad_tol=MODE_GRAD_TOL, max_iter=MODE_MAX_ITER)
                res["mode"] = mode
                res["Xn"] = Xn
                row.update(status="OK", error="", Q_strict=res["Q_strict"], w0_hat=res["w0"],
                           w_hat=res["w"], em_runtime_s=res["runtime_s"],
                           estep_backtracks=res["estep_backtracks"], mode_status=mode["status"],
                           mode_grad_inf=mode["grad_inf"], mode_min_eig_H=mode["min_eig_H"],
                           mode_iterations=mode["iterations"])
                path = self.state_dir / f"{key}.npz"
                np.savez_compressed(path, Zsamples=res["Z_samples"], F=res["F"], sigma=res["sigma"],
                                    scalars=np.array([res["w0"], res["w"], res["var_z"]]),
                                    Zmode=mode["Z_hat"], x_mask=xmask)
                row["state_file"] = str(path.relative_to(STATE_ROOT)).replace("\\", "/")
                row["state_sha256"] = sha256_file(path)
            except AssertionError:
                raise
            except Exception as exc:                     # recorded, never retried
                row.update(status="FAILED", error=f"{type(exc).__name__}: {exc}"[:400])
                self.failures.append(dict(self.base, fit_key=row["fit_key"], stage_of_failure="fit",
                                          role=role, error=row["error"],
                                          traceback_tail=traceback.format_exc()[-600:]))
                res = None
            row["n_warnings"] = len(wl)
            row["warning_messages"] = " || ".join(sorted({f"{x.category.__name__}: {str(x.message)[:120]}"
                                                          for x in wl}))[:600]
        row["wall_s"] = round(time.perf_counter() - t0, 2)
        self.fits.append(row)
        if res is not None:
            res["assign"] = assign
        return res

    def predict(self, res, entries, split, fit_key, role, purpose):
        """Per-entry predictive; returns {(i,j): row} or None on failure."""
        try:
            out = ax.heldout_predictive(res["model"], self.ds.X, res["mode"], entries,
                                        pred_eps(self.r, self.regime, split))
        except Exception as exc:
            self.failures.append(dict(self.base, fit_key=fit_key, stage_of_failure=f"predictive:{purpose}",
                                      role=role, error=f"{type(exc).__name__}: {exc}"[:400],
                                      traceback_tail=traceback.format_exc()[-600:]))
            return None
        for e in out:
            if not (math.isfinite(e["lpd"]) and math.isfinite(e["plugin_logp"])):
                raise AssertionError("S4_nonfinite: non-finite predictive recorded as OK")
            self.entries.append(dict(cell=self.key, fit_key=fit_key, purpose=purpose, split=split,
                                     true_model=TRUE_MODELS[e["j"]], **e))
        return {(e["i"], e["j"]): e for e in out}

    # ---- the cell ----------------------------------------------------------
    def run(self) -> dict[str, Any]:
        t_cell = time.perf_counter()
        xt, fold = self.masks["x_test"], self.masks["x_fold"]
        x_final = ~xt
        Xn_final = self.x_nan(x_final)
        gates = ax.gate_columns_masked(Xn_final, x_final, self.reg, self.prio)
        support_only = [g.admissible[0] for g in gates]
        if support_only != ["gaussian"] * 3 + ["poisson"] * 6:
            raise AssertionError(f"unexpected support_only assignment {support_only}")
        if [g.decided_by for g in gates] != ["gate"] * 3 + ["score"] * 6:
            raise AssertionError("unexpected gate decisions")
        rows_sel, rows_cv, rows_test, rows_final = [], [], [], []

        # ---- final fits A, B, C
        finals: dict[str, Any] = {}
        finals["oracle"] = self.fit("A_oracle", "final", TRUE_MODELS, x_final)
        finals["support_only"] = self.fit("B_support_only", "final", support_only, x_final)
        finals["hard_q"] = self.fit("C_hard_q", "final", None, x_final, hard_q=True)

        # ---- C selection rows
        hq = finals["hard_q"]["hard_q"] if finals["hard_q"] is not None else None
        last = {}
        if hq is not None:
            it = max(t["iteration"] for t in hq["selection_trace"])
            last = {t["column"]: t for t in hq["selection_trace"] if t["iteration"] == it}
        for j in COUNT_COLS:
            t = last.get(j)
            if t is None:
                rows_sel.append(dict(self.base, column=j, true_model=TRUE_MODELS[j], method="hard_q",
                                     status="FAILED", selected="", correct=False))
                continue
            sc = json.loads(t["candidate_scores_json"])
            tm = TRUE_MODELS[j]
            rows_sel.append(dict(self.base, column=j, true_model=tm, method="hard_q", status="OK",
                                 selected=t["selected_candidate"], correct=t["selected_candidate"] == tm,
                                 score_poisson=sc["poisson"], score_cmp_nu2p0=sc["cmp_nu2p0"],
                                 signed_margin=2.0 * (sc[tm] - sc[OTHER[tm]]),
                                 n_changes=sum(1 for u in hq["selection_trace"]
                                               if u["column"] == j and u.get("changed")),
                                 all_converged=t["all_candidates_converged"],
                                 max_grad_inf=t["max_candidate_grad_inf"], n_obs=t["n_obs"]))
        for j in COUNT_COLS:
            for meth, assign in (("oracle", TRUE_MODELS), ("support_only", support_only)):
                rows_sel.append(dict(self.base, column=j, true_model=TRUE_MODELS[j], method=meth,
                                     status="OK", selected=assign[j], correct=assign[j] == TRUE_MODELS[j]))

        # ---- D: validation folds
        cv: dict[tuple, Any] = {}          # (fold, j, cand) -> summed lpd etc
        allcols: dict[tuple, float] = {}   # (fold, j_or_base) -> summed lpd over all count cols
        for f in range(N_FOLDS):
            xm = x_final & ~(fold == f)
            ents = [(i, j) for j in COUNT_COLS for i in np.where(fold[:, j] == f)[0]]
            base_res = self.fit(f"D_f{f}_base", "D_fold", support_only, xm, fold=f)
            base_pred = (self.predict(base_res, ents, f, f"{self.key}_D_f{f}_base", "D_fold", "validation")
                         if base_res is not None else None)
            for j in COUNT_COLS:
                alt = list(support_only)
                alt[j] = "cmp_nu2p0"
                alt_res = self.fit(f"D_f{f}_c{j}", "D_fold", alt, xm, fold=f)
                alt_pred = (self.predict(alt_res, ents, f, f"{self.key}_D_f{f}_c{j}", "D_fold", "validation")
                            if alt_res is not None else None)
                for cand, pred in (("poisson", base_pred), ("cmp_nu2p0", alt_pred)):
                    own = [(i, jj) for (i, jj) in ents if jj == j]
                    if pred is None:
                        cv[(f, j, cand)] = None
                        rows_cv.append(dict(self.base, column=j, true_model=TRUE_MODELS[j], fold=f,
                                            candidate=cand, status="FAILED"))
                        continue
                    lpd = sum(pred[e]["lpd"] for e in own)
                    plug = sum(pred[e]["plugin_logp"] for e in own)
                    mcv = sum(pred[e]["lpd_mc_var"] for e in own)
                    allc = sum(v["lpd"] for v in pred.values())
                    cv[(f, j, cand)] = (lpd, plug, mcv, allc)
                    rows_cv.append(dict(self.base, column=j, true_model=TRUE_MODELS[j], fold=f,
                                        candidate=cand, status="OK", n_entries=len(own), sum_lpd=lpd,
                                        sum_plugin=plug, sum_lpd_mc_var=mcv, allcols_sum_lpd=allc,
                                        fit_key=f"{self.key}_D_f{f}_" + ("base" if cand == "poisson" else f"c{j}")))
        d_assign = list(support_only)
        for j in COUNT_COLS:
            tm = TRUE_MODELS[j]
            vals = [cv[(f, j, c)] for f in range(N_FOLDS) for c in CANDS]
            if any(v is None for v in vals):
                rows_sel.append(dict(self.base, column=j, true_model=tm, method="refit_val",
                                     status="FAILED", selected="", correct=False))
                continue
            S = {c: [sum(cv[(f, j, c)][q] for f in range(N_FOLDS)) for q in range(4)] for c in CANDS}
            sel = "cmp_nu2p0" if S["cmp_nu2p0"][0] > S["poisson"][0] else "poisson"
            sel_plug = "cmp_nu2p0" if S["cmp_nu2p0"][1] > S["poisson"][1] else "poisson"
            sel_all = "cmp_nu2p0" if S["cmp_nu2p0"][3] > S["poisson"][3] else "poisson"
            d_assign[j] = sel
            rows_sel.append(dict(self.base, column=j, true_model=tm, method="refit_val", status="OK",
                                 selected=sel, correct=sel == tm,
                                 score_poisson=S["poisson"][0], score_cmp_nu2p0=S["cmp_nu2p0"][0],
                                 signed_margin=2.0 * (S[tm][0] - S[OTHER[tm]][0]),
                                 margin_mc_se=2.0 * math.sqrt(S["poisson"][2] + S["cmp_nu2p0"][2]),
                                 selected_plugin=sel_plug, correct_plugin=sel_plug == tm,
                                 selected_allcols=sel_all, correct_allcols=sel_all == tm,
                                 n_obs=sum(cv[(f, j, "poisson")] is not None for f in range(N_FOLDS))))
        # ---- D final (reuse a final fit with the identical assignment, same seed and masks)
        reuse = None
        for meth in ("oracle", "support_only", "hard_q"):
            if finals[meth] is not None and finals[meth]["assign"] == d_assign:
                reuse = meth
                break
        if reuse is not None:
            finals["refit_val"] = finals[reuse]
            self.fits.append(dict(self.base, fit_key=f"{self.key}_D_final", role="final",
                                  assignment="|".join(d_assign), status="REUSED", reused_from=reuse))
        else:
            finals["refit_val"] = self.fit("D_final", "final", d_assign, x_final)

        # ---- RQ3 evaluation of final models
        test_ents = [(i, j) for j in range(D) for i in np.where(xt[:, j])[0]]
        for meth in METHODS:
            res = finals[meth]
            fk = f"{self.key}_{meth}"
            if res is None:
                rows_final.append(dict(self.base, method=meth, status="FAILED"))
                continue
            pred = self.predict(res, test_ents, 3, fk, "final", "test")
            row = dict(self.base, method=meth, status="OK" if pred is not None else "PRED_FAILED",
                       assignment="|".join(res["assign"]),
                       n_correct_count=sum(a == t for a, t in zip(res["assign"][3:], TRUE_MODELS[3:])),
                       mode_status=res["mode"]["status"], reused_from=reuse if meth == "refit_val" else "")
            Zm = res["mode"]["Z_hat"]
            row.update(ymetrics(Zm, self.ds.Z, self.ds.Y, self.masks["y_test"], res["w0"], res["w"]))
            for nm, Zp in (("last", res["Z_samples"][:, :, -1]), ("mean5", res["Z_samples"].mean(axis=2))):
                row[f"rmse_Z_{nm}"] = ymetrics(Zp, self.ds.Z, self.ds.Y, self.masks["y_test"],
                                               res["w0"], res["w"])["rmse_Z"]
            if pred is not None:
                for grp, cols in (("count", COUNT_COLS), ("all", tuple(range(D))),
                                  ("poisson_cols", (3, 4, 5)), ("cmp_cols", (6, 7, 8))):
                    vals = [v for (i, j), v in pred.items() if j in cols]
                    row[f"testx_{grp}_sum_lpd"] = sum(v["lpd"] for v in vals)
                    row[f"testx_{grp}_sum_plugin"] = sum(v["plugin_logp"] for v in vals)
                    row[f"testx_{grp}_mc_var"] = sum(v["lpd_mc_var"] for v in vals)
                for j in range(D):
                    vals = [v for (i, jj), v in pred.items() if jj == j]
                    rows_test.append(dict(self.base, method=meth, column=j, true_model=TRUE_MODELS[j],
                                          fitted_model=res["assign"][j], n_entries=len(vals),
                                          sum_lpd=sum(v["lpd"] for v in vals),
                                          sum_plugin=sum(v["plugin_logp"] for v in vals),
                                          sum_lpd_mc_var=sum(v["lpd_mc_var"] for v in vals)))
            rows_final.append(row)

        # ---- RQ1
        rq1_reps, rq1_cols = self.rq1({"support_only": finals["support_only"],
                                       "hard_q": finals["hard_q"], "oracle": finals["oracle"]}, x_final)

        # ---- entry-level predictive, outside the repository
        ent_path = self.state_dir / "predictive_entries.csv.gz"
        buf = io.StringIO()
        if self.entries:
            wr = csv.DictWriter(buf, fieldnames=list(self.entries[0].keys()))
            wr.writeheader()
            wr.writerows(self.entries)
        with gzip.open(ent_path, "wt", encoding="utf-8", newline="") as g:
            g.write(buf.getvalue())
        return {"cell": self.key, "base": self.base, "fits": self.fits, "failures": self.failures,
                "selection": rows_sel, "cv_scores": rows_cv, "test_by_column": rows_test,
                "final": rows_final, "rq1_replicates": rq1_reps, "rq1_columns": rq1_cols,
                "entries_file": str(ent_path.relative_to(STATE_ROOT)).replace("\\", "/"),
                "entries_sha256": sha256_file(ent_path), "n_entries": len(self.entries),
                "cell_wall_s": round(time.perf_counter() - t_cell, 1)}

    # ---- RQ1 ---------------------------------------------------------------
    def rq1(self, states, xmask):
        reps, cols = [], []
        Xn = self.x_nan(xmask)
        for si, (sname, res) in enumerate(states.items()):
            if res is None:
                for j in COUNT_COLS:
                    cols.append(dict(self.base, state=sname, column=j, true_model=TRUE_MODELS[j],
                                     status="STATE_FAILED"))
                continue
            model = res["model"]
            F, sigma, w0, w = res["F"], res["sigma"], res["w0"], res["w"]
            Zstart = res["Z_samples"][:, :, -1].copy()
            rep_samples = []
            try:
                for rep in range(RQ1_REPLICATES):
                    rng = np.random.default_rng([SEED_BASES["rq1"], self.r, REGIMES.index(self.regime),
                                                 si, rep])
                    Z = Zstart.copy()
                    Zs = np.zeros((N, K, L))
                    for l in range(L):
                        model.params.update(dict(Z=Z.copy(), F=F, sigma=sigma, w0=w0, w=w))
                        Z = model.calc_eta_newton(Xn, self.ds.Y, rng=rng, max_iter=10, alpha=NEWTON_ALPHA)
                        Zs[:, :, l] = Z
                    if not np.all(np.isfinite(Zs)):
                        raise FloatingPointError("non-finite RQ1 chain")
                    rep_samples.append(model.scale_Z(Zs))
            except Exception as exc:
                self.failures.append(dict(self.base, fit_key=f"{self.key}_rq1_{sname}",
                                          stage_of_failure="rq1_chain", role="rq1",
                                          error=f"{type(exc).__name__}: {exc}"[:400],
                                          traceback_tail=traceback.format_exc()[-600:]))
                for j in COUNT_COLS:
                    cols.append(dict(self.base, state=sname, column=j, true_model=TRUE_MODELS[j],
                                     status="CHAIN_FAILED"))
                continue
            pooled = np.concatenate(rep_samples, axis=2)
            for j in COUNT_COLS:
                tm = TRUE_MODELS[j]
                obs = xmask[:, j]
                x = self.ds.X[obs, j].astype(float)

                def score(Zs):
                    recs = {c: score_candidate(x, Zs[obs], self.reg[c], np.zeros(K), j, route=ROUTE)
                            for c in CANDS}
                    if any(rc.status != "OK" for rc in recs.values()):
                        raise FloatingPointError("; ".join(f"{c}: {rc.failure_reason}"
                                                           for c, rc in recs.items() if rc.status != "OK"))
                    return recs
                try:
                    deltas, sels, ginf = [], [], 0.0
                    for rep, Zs in enumerate(rep_samples):
                        rc = score(Zs)
                        dlt = 2.0 * (rc[tm].score - rc[OTHER[tm]].score)
                        sel = max(CANDS, key=lambda c: (rc[c].score, -CANDS.index(c)))
                        ginf = max(ginf, *(rc[c].gradient_inf for c in CANDS))
                        deltas.append(dlt)
                        sels.append(sel)
                        reps.append(dict(self.base, state=sname, incumbent=res["assign"][j], column=j,
                                         true_model=tm, rq1_replicate=rep, Q_poisson=rc["poisson"].score,
                                         Q_cmp_nu2p0=rc["cmp_nu2p0"].score, signed_margin=dlt,
                                         selected=sel, correct=sel == tm,
                                         grad_inf_poisson=rc["poisson"].gradient_inf,
                                         grad_inf_cmp_nu2p0=rc["cmp_nu2p0"].gradient_inf))
                    rcp = score(pooled)
                    dp = 2.0 * (rcp[tm].score - rcp[OTHER[tm]].score)
                    selp = max(CANDS, key=lambda c: (rcp[c].score, -CANDS.index(c)))
                    jk = []
                    for rep in range(RQ1_REPLICATES):
                        keep = np.concatenate([rep_samples[q] for q in range(RQ1_REPLICATES) if q != rep],
                                              axis=2)
                        rcj = score(keep)
                        jk.append(2.0 * (rcj[tm].score - rcj[OTHER[tm]].score))
                        ginf = max(ginf, *(rcj[c].gradient_inf for c in CANDS))
                    jk = np.array(jk)
                    R = RQ1_REPLICATES
                    jk_se = float(math.sqrt((R - 1) / R * np.sum((jk - jk.mean()) ** 2)))
                    ginf = max(ginf, *(rcp[c].gradient_inf for c in CANDS))
                    d = np.array(deltas)
                    wrong = np.array([s != tm for s in sels])
                    maj = max(set(sels), key=sels.count)
                    cols.append(dict(self.base, state=sname, incumbent=res["assign"][j], column=j,
                                     true_model=tm, status="OK", mean_margin_L5=float(d.mean()),
                                     sd_margin_L5=float(d.std(ddof=1)), min_margin_L5=float(d.min()),
                                     max_margin_L5=float(d.max()), e5=float(wrong.mean()),
                                     flip_rate=float(np.mean([s != maj for s in sels])),
                                     mc_unstable=bool(0 < wrong.mean() < 1),
                                     pooled_margin=dp, pooled_jk_se=jk_se, pooled_selected=selp,
                                     pooled_correct=selp == tm,
                                     systematic_error=bool(selp != tm and abs(dp) > 2 * jk_se),
                                     max_grad_inf=ginf, replicates=R, L_per_replicate=L))
                except Exception as exc:
                    self.failures.append(dict(self.base, fit_key=f"{self.key}_rq1_{sname}_c{j}",
                                              stage_of_failure="rq1_score", role="rq1",
                                              error=f"{type(exc).__name__}: {exc}"[:400],
                                              traceback_tail=traceback.format_exc()[-600:]))
                    cols.append(dict(self.base, state=sname, column=j, true_model=tm, status="SCORE_FAILED"))
        return reps, cols


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def stage_dir(stage: str) -> Path:
    return OUT_ROOT / stage


def cells_of(stage: str) -> list[tuple[int, str]]:
    rs = PILOT_R if stage == "pilot" else MAIN_R
    return [(r, regime) for r in rs for regime in REGIMES]


def run_stage(stage: str, shard: str) -> int:
    i, n = (int(x) for x in shard.split("/"))
    proto_path = OUT_ROOT / "protocol.json"
    if not proto_path.exists() or json.loads(proto_path.read_text(encoding="utf-8"))["sha256"] != protocol_sha256():
        raise SystemExit("protocol.json missing or differs from protocol() -> stop")
    sd = stage_dir(stage)
    (sd / "cells").mkdir(parents=True, exist_ok=True)
    gi = git_info()
    info = dict(stage=stage, shard=shard, started_utc=datetime.now(timezone.utc).isoformat(),
                protocol_sha256=protocol_sha256(), **gi, **env_info(), cells=[])
    todo = cells_of(stage)[i::n]
    for (r, regime) in todo:
        key = f"{label(r)}_{regime}"
        out = sd / "cells" / f"{key}.json"
        if out.exists():
            continue
        with open(sd / f"attempts_{i}.jsonl", "a", encoding="utf-8") as fa:
            fa.write(json.dumps({"cell": key, "start_utc": datetime.now(timezone.utc).isoformat(),
                                 "git_head": gi["git_head"]}) + "\n")
        try:
            res = Cell(stage, r, regime).run()
        except AssertionError as exc:
            (sd / f"STOP_{key}.txt").write_text(f"{exc}\n{traceback.format_exc()}", encoding="utf-8")
            raise SystemExit(f"STOP rule fired in {key}: {exc}")
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, default=_json_default), encoding="utf-8")
        os.replace(tmp, out)
        info["cells"].append({"cell": key, "wall_s": res["cell_wall_s"]})
        print(f"[{stage} {shard}] {key} done in {res['cell_wall_s']} s, failures={len(res['failures'])}",
              flush=True)
    info["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (sd / f"runinfo_shard{i}of{n}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return 0


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def collect(stage: str) -> int:
    sd = stage_dir(stage)
    files = sorted((sd / "cells").glob("*.json"))
    expected = [f"{label(r)}_{g}" for r, g in cells_of(stage)]
    got = {f.stem for f in files}
    tables = {k: [] for k in ("fits", "failures", "selection", "cv_scores", "test_by_column", "final",
                              "rq1_replicates", "rq1_columns")}
    cells = []
    for f in files:
        res = json.loads(f.read_text(encoding="utf-8"))
        for k in tables:
            tables[k].extend(res[k])
        cells.append({"cell": res["cell"], "cell_wall_s": res["cell_wall_s"], "entries_file": res["entries_file"],
                      "entries_sha256": res["entries_sha256"], "n_entries": res["n_entries"],
                      "result_json_sha256": sha256_file(f)})
    names = {"fits": "fit_results.csv", "failures": "failure_registry.csv", "selection": "family_selection.csv",
             "cv_scores": "candidate_scores_validation.csv", "test_by_column": "heldout_x_by_column.csv",
             "final": "final_models.csv", "rq1_replicates": "rq1_mc_replicates.csv",
             "rq1_columns": "rq1_column_summary.csv"}
    for k, nm in names.items():
        rows = tables[k]
        if not rows and k == "failures":
            rows = [{"stage": stage, "note": "no failures recorded"}]
        write_csv(sd / nm, rows)
    write_csv(sd / "cells.csv", cells)
    missing = sorted(set(expected) - got)
    n_em = sum(1 for r in tables["fits"] if r.get("status") in ("OK", "FAILED"))
    n_fail = sum(1 for r in tables["fits"] if r.get("status") == "FAILED")
    summary = {"stage": stage, "expected_cells": len(expected), "completed_cells": len(got & set(expected)),
               "missing_cells": missing, "em_runs": n_em, "em_failed": n_fail,
               "em_reused": sum(1 for r in tables["fits"] if r.get("status") == "REUSED"),
               "predictive_failures": sum(1 for r in tables["failures"]
                                          if str(r.get("stage_of_failure", "")).startswith("predictive")),
               "rq1_failures": sum(1 for r in tables["failures"]
                                   if str(r.get("stage_of_failure", "")).startswith("rq1")),
               "mode_status_counts": {s: sum(1 for r in tables["fits"] if r.get("mode_status") == s)
                                      for s in sorted({r.get("mode_status") for r in tables["fits"]
                                                       if r.get("mode_status")})},
               "cell_wall_s_total": sum(c["cell_wall_s"] for c in cells),
               "cell_wall_s_max": max((c["cell_wall_s"] for c in cells), default=0),
               "complete": not missing}
    (sd / "collect_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


# --------------------------------------------------------------------------
# seed disjointness
# --------------------------------------------------------------------------

def seed_check() -> dict[str, Any]:
    prior: set[int] = set()
    sources = []
    roots = [ROOT / "expfam" / "results" / "auto_family_z_recovery"]
    for root in roots:
        for p in root.rglob("*"):
            if p.is_dir() or "af9_" in str(p) or p.suffix not in (".json", ".csv", ".md"):
                continue
            if p.stat().st_size > 30_000_000:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            nums = {int(x) for x in re.findall(r"(?<![\d.])(\d{6,8})(?![\d.])", txt)}
            prior |= nums
            sources.append(str(p.relative_to(ROOT)))
    for p in HERE.glob("run_af*.py"):
        if "af9" in p.name:
            continue
        txt = p.read_text(encoding="utf-8")
        prior |= {int(x) for x in re.findall(r"(?<![\d.])(\d{6,8})(?![\d.])", txt)}
        sources.append(str(p.relative_to(ROOT)))
    for p in [HERE / "run_auto_family_z_recovery.py", HERE / "run_misspecification_m1.py",
              HERE / "analyze_af7_cmp_bias.py"]:
        txt = p.read_text(encoding="utf-8")
        prior |= {int(x) for x in re.findall(r"(?<![\d.])(\d{6,8})(?![\d.])", txt)}
    new: dict[str, int] = {}
    for r in PILOT_R + MAIN_R:
        for k, v in seeds(r).items():
            new[f"{label(r)}:{k}"] = v
    for k in ("rq1", "pred"):
        new[f"entropy_base:{k}"] = SEED_BASES[k]
    vals = list(new.values())
    overlaps = {k: v for k, v in new.items() if v in prior}
    internal_dup = len(vals) != len(set(vals))
    return {"n_new_seed_values": len(vals), "n_prior_integers_scanned": len(prior),
            "n_sources": len(sources), "overlaps": overlaps, "internal_duplicates": internal_dup,
            "pass": not overlaps and not internal_dup}


def write_protocol() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    proto = protocol()
    (OUT_ROOT / "protocol.json").write_text(json.dumps({"sha256": protocol_sha256(), "protocol": proto},
                                                       indent=2, ensure_ascii=False), encoding="utf-8")
    rows = []
    for stage in ("pilot", "main"):
        for r, regime in cells_of(stage):
            rows.append(dict(stage=stage, cell=f"{label(r)}_{regime}", replicate=label(r), r=r,
                             regime=regime, **seeds(r),
                             planned_em_runs="1 A + 1 B + 2 C + 21 D-fold + 1 D-final (or reused)",
                             rq1_states=3, rq1_replicates=RQ1_REPLICATES))
    write_csv(OUT_ROOT / "manifest.csv", rows)
    srows = []
    for r in PILOT_R + MAIN_R:
        srows.append(dict(replicate=label(r), r=r, stage="pilot" if r in PILOT_R else "main", **seeds(r),
                          rq1_entropy=f"[{SEED_BASES['rq1']}, {r}, regime, state, replicate]",
                          pred_entropy=f"[{SEED_BASES['pred']}, {r}, regime, split]"))
    write_csv(OUT_ROOT / "seed_manifest.csv", srows)
    print("protocol sha256", protocol_sha256())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-protocol", action="store_true")
    ap.add_argument("--seed-check", action="store_true")
    ap.add_argument("--run", choices=["pilot", "main"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--collect", choices=["pilot", "main"])
    a = ap.parse_args(argv)
    if a.write_protocol:
        write_protocol()
    if a.seed_check:
        res = seed_check()
        (OUT_ROOT / "seed_disjointness.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items()}, indent=2))
        if not res["pass"]:
            raise SystemExit("S7_seed: seed overlap -> stop")
    if a.run:
        if not (OUT_ROOT / "seed_disjointness.json").exists() or \
                not json.loads((OUT_ROOT / "seed_disjointness.json").read_text())["pass"]:
            raise SystemExit("seed check missing or failed -> stop")
        if a.run == "main" and not (OUT_ROOT / "pilot" / "PILOT_GATE_PASS.json").exists():
            raise SystemExit("main requires pilot/PILOT_GATE_PASS.json (written by the analysis --pilot-gate)")
        return run_stage(a.run, a.shard)
    if a.collect:
        return collect(a.collect)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
