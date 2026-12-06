"""MCEM with the attribute intercept mu_x (trial; lineage E, objective-consistent numerics only).

``run_em_intercept`` runs the UNCHANGED loop of ``em_runner.run_em_experimental`` (same E-step, scale_Z,
M-step order, Q diagnostics, seeds and failure policy).  Only the model is swapped: ``em_runner.build_model``
is replaced for the duration of the call by a factory that returns the intercept classes of
``model_dual_expfam_intercept``.  em_runner itself is not edited.

Extra outputs: ``mu`` (final intercept), ``mu_init``, ``estimate_mu``, ``num_params_with_mu`` and
``bic_with_mu`` (the d intercepts added to the K-dependent count; C_Q is not Schwarz BIC, KI-010).
"""
from __future__ import annotations

import contextlib
import math
import sys
import threading
from pathlib import Path

import numpy as np

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import em_runner  # noqa: E402
from model_dual_expfam_intercept import (  # noqa: E402
    DualExpFamLSMInterceptConsistent,
    DualExpFamLSMPerColumnInterceptConsistent,
    intercept_parameter_count,
    link_of_column_means,
)

_LOCK = threading.Lock()


@contextlib.contextmanager
def _patched_build_model(estimate_mu: bool, mu_init):
    original = em_runner.build_model

    def build(n, d, k, L, family_x, family_y, nb_r=None, sigma_y=1.0, train_mask=None,
              family_x_list=None, numerics_mode="legacy"):
        if numerics_mode != "consistent" or family_y == "nb":
            raise NotImplementedError("the intercept trial supports numerics_mode='consistent' only")
        if family_x_list is not None:
            return DualExpFamLSMPerColumnInterceptConsistent(
                n=n, d=d, k=k, L=L, family_x_list=family_x_list, family_y=family_y, sigma_y=sigma_y,
                train_mask=train_mask, estimate_mu=estimate_mu, mu_init=mu_init)
        return DualExpFamLSMInterceptConsistent(
            n=n, d=d, k=k, L=L, family_x=family_x, family_y=family_y, sigma_y=sigma_y,
            train_mask=train_mask, estimate_mu=estimate_mu, mu_init=mu_init)

    with _LOCK:
        em_runner.build_model = build
        try:
            yield
        finally:
            em_runner.build_model = original


def run_em_intercept(X, Y, family_x, family_y, k, *, estimate_mu: bool, family_x_list=None,
                     **kwargs) -> dict:
    """``run_em_experimental`` with the intercept model.  kwargs are passed through unchanged.

    estimate_mu=False: mu fixed at 0 (the existing model through mu-aware hooks).
    estimate_mu=True : mu initialised by ``link_of_column_means`` (X only) and estimated in the M-step.
    """
    if kwargs.get("numerics_mode") != "consistent":
        raise ValueError("run_em_intercept requires numerics_mode='consistent'")
    d = X.shape[1]
    fams = list(family_x_list) if family_x_list is not None else [family_x] * d
    mu_init = link_of_column_means(X, fams) if estimate_mu else np.zeros(d)
    with _patched_build_model(estimate_mu, mu_init):
        res = em_runner.run_em_experimental(X, Y, family_x, family_y, k, family_x_list=family_x_list,
                                            **kwargs)
    model = res["model"]
    res["mu"] = np.asarray(model.params["mu"], float).copy()
    res["mu_init"] = mu_init
    res["estimate_mu"] = bool(estimate_mu)
    extra = intercept_parameter_count(d, estimate_mu)
    res["num_params_with_mu"] = int(res["num_params"]) + extra
    n = X.shape[0]
    res["bic_with_mu"] = (float(res["bic"]) + extra * math.log(n)) if np.isfinite(res["bic"]) else float("nan")
    return res
