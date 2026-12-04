"""P0-2 MISSPEC-K: frozen design rules (pure functions; no inference, no data here).

Reference design: PR #180 r2 (commit 712b2fa), reports/research_planning_20261130/
priority_experiment_protocols.md section 2.

Question: on K-exp2 regime-a data, where the correctly specified C_Q selected K_TRUE
in 10/10 datasets of every cell, does fitting a MISSPECIFIED observation model change
the selected K relative to the correct fit on the same data?

Arms (fit-time observation model; data are the frozen K-exp2 datasets):

  W1  series A data (Poisson X / Bernoulli Y)  -> fit Gaussian X / Bernoulli Y, X raw
  W2  series A data                           -> fit Gaussian X / Bernoulli Y, X column-centred
  W3  series C data (Bernoulli X / Gaussian Y) -> fit Poisson X / Gaussian Y
  W4  series O data (Gaussian X / Bernoulli Y) -> fit Gaussian X / Poisson Y

What an arm changes is the fitted observation model together with everything that
necessarily comes with it (dispersion parameters, family-specific informed init,
E-step numerical path).  It is never "only the family label".  W2 additionally
transforms the data (column centring); it is interpreted ONLY against W1, as the
effect of centring within the misspecified Gaussian fit.  Centring is equivalent to
a per-column intercept fixed at the sample mean, but this design does not license a
causal claim about "the intercept alone" (centring also changes the scale of the
data that reach the E-step and the informed init).

Estimand: Delta K = K_hat(arm) - K_hat(correct fit, same dataset).  Under
misspecification there is no "correct K"; agreement with K_TRUE is reported only as a
description, never as success.

C_Q = -2 Q_strict + p ln n is the Q-based complete-data / ICL-type criterion, NOT
Schwarz BIC.  Lineage E scalar (DualExpFamLSMConsistent): prototype, not manuscript
evidence.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import k_exp2_design as kd  # noqa: E402  (frozen K-exp2 rules: seeds, ids, generator)

DESIGN_VERSION = "misspec-k-design-v1"
REFERENCE_PLAN = "PR #180 r2 (712b2fa) priority_experiment_protocols.md section 2"

REGIME = "a"
K_TRUES = (3, 7)
REPS = tuple(range(kd.N_REPLICATES))          # 10
K_CANDIDATES = kd.K_CANDIDATES                # 1..10
INITS = tuple(range(kd.N_INITS))              # 0, 1
N, D = kd.N, kd.D
L_MC, NUM_ITER = kd.L_MC, kd.NUM_ITER

PREPROCESS = ("none", "center_columns")

ARMS = {
    "W1": {"data_series": "A", "fit_family_x": "gaussian", "fit_family_y": "bernoulli",
           "preprocess": "none",
           "changes": "X observation model Poisson->Gaussian (no intercept); +d variances; init/E-step path"},
    "W2": {"data_series": "A", "fit_family_x": "gaussian", "fit_family_y": "bernoulli",
           "preprocess": "center_columns",
           "changes": "W1 + column centring of X (read only against W1)"},
    "W3": {"data_series": "C", "fit_family_x": "poisson", "fit_family_y": "gaussian",
           "preprocess": "none",
           "changes": "X observation model Bernoulli->Poisson (support-compatible); init/E-step path"},
    "W4": {"data_series": "O", "fit_family_x": "gaussian", "fit_family_y": "poisson",
           "preprocess": "none",
           "changes": "Y observation model Bernoulli->Poisson (support-compatible); init/E-step path"},
}
CORRECT_SERIES = ("A", "C", "O")              # the correct arms needed by W1-W4
CORRECT_ARM = "COR"

EXPECTED_WRONG_FITS = len(ARMS) * len(K_TRUES) * len(REPS) * len(K_CANDIDATES) * len(INITS)       # 1600
EXPECTED_CORRECT_RERUN_FITS = (len(CORRECT_SERIES) * len(K_TRUES) * len(REPS)
                               * len(K_CANDIDATES) * len(INITS))                                     # 1200
EXPECTED_DATASETS = len(CORRECT_SERIES) * len(K_TRUES) * len(REPS)                                   # 60
assert EXPECTED_WRONG_FITS == 1600 and EXPECTED_CORRECT_RERUN_FITS == 1200 and EXPECTED_DATASETS == 60


def correct_families(series: str) -> tuple[str, str]:
    return kd.SERIES[series]


def dataset_id(series: str, k_true: int, rep: int) -> str:
    """Same id as K-exp2 (regime a) so the correct arm can be joined."""
    return kd.dataset_id(series, REGIME, k_true, rep)


def fit_id(arm: str, series: str, k_true: int, rep: int, k: int, t: int) -> str:
    return f"MK-{arm}-{kd.fit_id(series, REGIME, k_true, rep, k, t)}"


def kexp2_fit_id(series: str, k_true: int, rep: int, k: int, t: int) -> str:
    """fit_id of the existing correct-arm fit in K-exp2 main/per_fit.csv."""
    return kd.fit_id(series, REGIME, k_true, rep, k, t)


def _job(arm, series, kt, rep, k, t, fx, fy, pre):
    ds = kd.data_seed(series, kt, rep)
    return dict(fit_id=fit_id(arm, series, kt, rep, k, t), arm=arm,
                dataset_id=dataset_id(series, kt, rep), series=series, regime=REGIME,
                k_true=kt, rep=rep, k=k, t=t, fit_family_x=fx, fit_family_y=fy,
                true_family_x=kd.SERIES[series][0], true_family_y=kd.SERIES[series][1],
                preprocess=pre, data_seed=ds, init_seed=kd.init_seed(ds, t),
                mc_seed=kd.mc_seed(ds, t), kexp2_fit_id=kexp2_fit_id(series, kt, rep, k, t))


def build_wrong_manifest() -> list[dict]:
    rows = []
    for arm, a in ARMS.items():
        for kt in K_TRUES:
            for rep in REPS:
                for k in K_CANDIDATES:
                    for t in INITS:
                        rows.append(_job(arm, a["data_series"], kt, rep, k, t,
                                         a["fit_family_x"], a["fit_family_y"], a["preprocess"]))
    return rows


def build_correct_rerun_manifest() -> list[dict]:
    """Only used if a human approves RERUN (H-P2).  Never started automatically."""
    rows = []
    for s in CORRECT_SERIES:
        fx, fy = correct_families(s)
        for kt in K_TRUES:
            for rep in REPS:
                for k in K_CANDIDATES:
                    for t in INITS:
                        rows.append(_job(CORRECT_ARM, s, kt, rep, k, t, fx, fy, "none"))
    return rows


def s4_refit_jobs() -> list[dict]:
    """The 6 pre-specified reproduction fits of S4 (r2 section 2.8): 3 series x K_TRUE{3,7},
    rep 0, K = K_TRUE, init t = 0, correct family.  Not part of the main run."""
    jobs = []
    for s in CORRECT_SERIES:
        fx, fy = correct_families(s)
        for kt in K_TRUES:
            j = _job("S4", s, kt, 0, kt, 0, fx, fy, "none")
            j["fit_id"] = f"S4-{kexp2_fit_id(s, kt, 0, kt, 0)}"
            jobs.append(j)
    return jobs


def datasets() -> list[tuple[str, int, int]]:
    return [(s, kt, rep) for s in CORRECT_SERIES for kt in K_TRUES for rep in REPS]


def preprocess(X: np.ndarray, how: str) -> tuple[np.ndarray, dict]:
    """Fit-time transformation of X.  'center_columns' subtracts each column's mean over
    all n nodes (no held-out rows exist in this design).  Returns (X_used, record)."""
    if how == "none":
        return X, {"preprocess": "none"}
    if how == "center_columns":
        mu = X.mean(axis=0, keepdims=True)
        return X - mu, {"preprocess": "center_columns", "column_mean_hash": kd.array_hash(mu)}
    raise ValueError(f"unknown preprocess {how!r}")


def manifest_sha256(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def expected_num_params(k: int, fit_family_x: str, fit_family_y: str, d: int = D) -> int:
    """p_K of eval_utils.calc_bic_exp for a scalar-family fit (w0, w not counted)."""
    return k * d - k * (k - 1) // 2 + (d if fit_family_x == "gaussian" else 0) + (1 if fit_family_y == "gaussian" else 0)


# ----------------------------------------------------------------------------- fit records

FIT_FIELDS = [
    "fit_id", "arm", "dataset_id", "series", "regime", "k_true", "rep", "k", "t",
    "fit_family_x", "fit_family_y", "true_family_x", "true_family_y", "preprocess",
    "data_seed", "init_seed", "mc_seed", "kexp2_fit_id",
    "status", "failure_reason", "Q_strict", "C_Q", "num_params", "C_Q_recomputed_absdiff",
    "w0_hat", "w_hat", "sigma_y_hat", "retry_count", "replacement_count", "seed_rescue_count",
    "nan_count", "q_after_last", "q_after_prev", "q_rel_change_last", "mstep_q_decreases",
    "x_hash", "y_hash", "x_used_hash", "column_mean_hash", "runtime_s", "worker_pid",
    "state_file", "state_sha256",
]
STATUS_OK = "OK"
STATUS_FAILED = "FAILED"                       # the fit ran (or was attempted) and is not usable
STOP_STATUSES = ("STOP_GENERATOR", "STOP_DATA_HASH")   # the run must stop; human decision required
ALL_STATUSES = (STATUS_OK, STATUS_FAILED) + STOP_STATUSES
MANIFEST_FIELDS_IN_RECORD = ("arm", "dataset_id", "series", "regime", "k_true", "rep", "k", "t",
                             "fit_family_x", "fit_family_y", "true_family_x", "true_family_y",
                             "preprocess", "data_seed", "init_seed", "mc_seed", "kexp2_fit_id")
C_Q_RECOMPUTE_RTOL = 1e-9                      # integrity: -2 Q + p ln n must reproduce C_Q


class RecordError(ValueError):
    """per_fit.csv is not a faithful record of the manifest (STOP; never auto-repaired)."""


def check_fit_records(text: str, manifest_by_id: dict) -> list[dict]:
    """Parse and validate per_fit.csv text written by the runner.

    STOP (RecordError) on: missing trailing newline (interrupted append), wrong header,
    truncated or over-long rows, duplicated or unknown fit_id, a manifest field that differs
    from the manifest, an unknown status, an OK row whose Q_strict / C_Q is not finite."""
    import csv
    import io
    import math
    if text and not text.endswith("\n"):
        raise RecordError("per_fit.csv does not end with a newline (interrupted write?)")
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != FIT_FIELDS:
        raise RecordError(f"per_fit.csv header differs from FIT_FIELDS: {reader.fieldnames}")
    rows, seen = [], set()
    for i, r in enumerate(reader, start=2):
        if None in r or any(v is None for v in r.values()):
            raise RecordError(f"line {i}: wrong number of fields")
        fid = r["fit_id"]
        if fid in seen:
            raise RecordError(f"line {i}: duplicated fit_id {fid}")
        seen.add(fid)
        m = manifest_by_id.get(fid)
        if m is None:
            raise RecordError(f"line {i}: fit_id not in manifest {fid}")
        bad = [f for f in MANIFEST_FIELDS_IN_RECORD if str(m[f]) != r[f]]
        if bad:
            raise RecordError(f"line {i}: {fid} differs from manifest in {bad}")
        if r["status"] not in ALL_STATUSES:
            raise RecordError(f"line {i}: unknown status {r['status']!r}")
        if r["status"] == STATUS_OK:
            try:
                ok = math.isfinite(float(r["C_Q"])) and math.isfinite(float(r["Q_strict"]))
            except ValueError:
                ok = False
            if not ok:
                raise RecordError(f"line {i}: OK row with non-finite Q_strict / C_Q ({fid})")
        rows.append(r)
    return rows
