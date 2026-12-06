"""MUX-R2: replication of the frozen MUX design (mu_x_design, mux-design-v1) on NEW data seeds.

Everything (n, d, regime, mu grid, arms, inits, budget, L, held-out rule, metrics) is the MUX design
unchanged; only the data seed base and the id prefixes differ:

    data seed   SEED_BASE (20_261_208_000) + 100 * series_idx + 10 * k_true + rep
    fit ids     MRM-... (main) / MRH-... (held-out);  dataset ids  MR-{series}-KT{kt}-r{rep}

The seed base was fixed before any MUX (Phase 1) result was analysed.  It is disjoint from MUX main
(20_261_206_000), V3 verification (20_261_207_000), the heterogeneous experiment (20_261_209_000),
FAIR-X, K-exp2 and MISSPEC-K (K-exp2 seeds): see test_mux_extensions.py.

Nothing in this module fits a model.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fair_x_design as fd  # noqa: E402
import mu_x_design as _mx  # noqa: E402
from mu_x_design import (  # noqa: E402,F401  (re-exported unchanged)
    ARMS, BUDGET, D, EXPECTED_HELDOUT_FITS, EXPECTED_MAIN_FITS, HELDOUT_ARMS, HELDOUT_INIT, INITS, K_TRUES,
    L_MC, MU_GRID, N, REGIME, REPS, SERIES, TEST_FRACTION, VERIFY_SEED_BASE, W_TRUE, DesignStop, calibration,
    check_data, fit_family_x, init_seed, mc_seed, mu_rmse, preprocess, true_mu,
)

DESIGN_VERSION = "mux-r2-design-v1 (= mux-design-v1 with new data seeds)"
SEED_BASE = 20_261_208_000


def data_seed(series: str, k_true: int, rep: int, base: int = SEED_BASE) -> int:
    return _mx.data_seed(series, k_true, rep, base)


def generate(series: str, k_true: int, rep: int, w0: float, base: int = SEED_BASE) -> dict:
    return _mx.generate(series, k_true, rep, w0, base)


def _job(kind, series, kt, rep, arm, t):
    ds = data_seed(series, kt, rep)
    a = ARMS[arm]
    return {"fit_id": f"{'MRH' if kind == 'heldout' else 'MRM'}-{series}-KT{kt}-r{rep}-{arm}-t{t}",
            "kind": kind, "dataset_id": f"MR-{series}-KT{kt}-r{rep}", "series": series,
            "k_true": kt, "rep": rep, "k": kt, "arm": arm, "role": a["role"],
            "fit_family_x": fit_family_x(series, arm), "fit_family_y": "bernoulli",
            "estimate_mu": a["estimate_mu"], "preprocess": a["preprocess"], "t": t,
            "num_iter": BUDGET, "data_seed": ds, "init_seed": init_seed(ds, t), "mc_seed": mc_seed(ds, t),
            "mask_seed": fd.mask_seed(ds)}


def build_main_manifest() -> list[dict]:
    return [_job("main", s, kt, r, a, t) for s in SERIES for kt in K_TRUES for r in REPS
            for a in ARMS for t in INITS]


def build_heldout_manifest() -> list[dict]:
    return [_job("heldout", s, kt, r, a, HELDOUT_INIT) for s in SERIES for kt in K_TRUES for r in REPS
            for a in HELDOUT_ARMS]
