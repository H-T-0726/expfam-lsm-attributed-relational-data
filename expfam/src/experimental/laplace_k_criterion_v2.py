"""Laplace evaluator v2 (DRAFT, not adopted; lineage E prototype).

Same evaluated quantity as v1 (`laplace_k_criterion`):
    ell_Lap = Phi(Zhat) + (nK/2) ln 2pi - 1/2 ln|H(Zhat)|,   C_Lap = -2 ell_Lap + d_K ln N
with Phi, grad Phi and H = -Hess Phi taken FROM v1 UNCHANGED (imported, not copied), the same
symmetrisation and slogdet, no ridge. Only the search for Zhat and the acceptance rule differ:

- exact-Hessian trust-region maximisation (trust_region_mode.maximize, More-Sorensen);
- OK requires: lambda_min(H) > 0 (eigh), max|grad| <= cap, an empirical certificate
  |C_Lap(Z + H^-1 g) - C_Lap(Z)| <= cert_tol, and EITHER Newton decrement
  delta^2 <= eps_decrement ("decrement") OR a PD point where no further decrease of delta^2
  is representable and delta^2 <= eps_floor ("precision_floor", recorded separately);
- several fixed starts; PRIMARY = the OK point with the largest Phi (researcher decision D-1),
  NOT the largest local Laplace value; both are recorded, and their disagreement is flagged;
- diagnostic flags never change a status.

v1 is not modified and remains the official evaluator.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import laplace_k_criterion as lk                         # noqa: E402  (v1, unchanged)
import trust_region_mode as trm                          # noqa: E402

EVALUATOR_VERSION = "laplace-k-criterion-v2-draft"

OK = "OK"
NOT_CONVERGED = "NOT_CONVERGED"
STATIONARY_NOT_PD = "STATIONARY_NOT_PD"
CERTIFICATE_FAIL = "CERTIFICATE_FAIL"
NONFINITE = "NONFINITE"
ERROR = "ERROR"

DEFAULTS = dict(eps_decrement=1e-16, eps_floor=1e-10, grad_inf_cap=1e-5, cert_tol=1e-6, max_iter=1000,
                time_limit_s=600.0, delta0_per_coord=None, weak_curvature=0.1, nonquadratic_tol=0.25,
                mode_rms_tol=1e-4, mode_phi_tol=1e-6, v1_grad_tol=1e-8)


def _parts(model, X, Y, Z):
    phi = lk.complete_log_density(model, X, Y, Z)
    H = lk.negative_hessian(model, X, Y, Z)
    H = 0.5 * (H + H.T)                    # same floating-point symmetrisation as v1
    sign, logdet = np.linalg.slogdet(H)
    return phi, H, float(sign), float(logdet)


def _c_lap(phi, logdet, n, k, d_K, N):
    ell = phi + 0.5 * n * k * math.log(2.0 * math.pi) - 0.5 * logdet
    return ell, -2.0 * ell + float(d_K) * math.log(N)


def evaluate_start(model, X, Y, Z0: np.ndarray, *, d_K: int, N: float,
                   cfg: dict | None = None) -> dict[str, Any]:
    """One start. Never retried. Returns a flat record (Z_hat under key 'Z_hat')."""
    c = dict(DEFAULTS, **(cfg or {}))
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    lk._check_supported(model, X, Y)
    Z0 = np.asarray(Z0, float)
    n, k = Z0.shape
    t0 = time.perf_counter()
    rec: dict[str, Any] = {"status": ERROR, "C_Lap": float("nan"), "ell_Lap": float("nan"),
                           "phi": float("nan"), "logdet_H": float("nan"),
                           "Z_hat": None, "error": ""}

    def f(z):
        return lk.complete_log_density(model, X, Y, z.reshape(n, k))

    def g(z):
        return lk.gradient(model, X, Y, z.reshape(n, k)).ravel()

    def h(z):
        return lk.negative_hessian(model, X, Y, z.reshape(n, k))

    st = trm.TRSettings(eps_decrement=c["eps_decrement"], eps_floor=c["eps_floor"],
                        grad_inf_cap=c["grad_inf_cap"],
                        max_iter=c["max_iter"], time_limit_s=c["time_limit_s"],
                        delta0_per_coord=c["delta0_per_coord"])
    try:
        res = trm.maximize(f, g, h, Z0, st)
    except (FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
        rec.update(error=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter() - t0)
        return rec
    Z = res.x.reshape(n, k)
    rec.update(tr_status=res.status,
               convergence_type=("decrement" if res.status == trm.STATUS_CONVERGED else
                                 "precision_floor" if res.status == trm.STATUS_PRECISION_FLOOR
                                 else ""),
               iterations=res.iterations, grad_inf=res.grad_inf,
               decrement_sq=res.decrement_sq, n_indefinite_iterates=res.n_indefinite_iterates,
               n_hard_case=res.n_hard_case, n_precision_accepts=res.n_precision_accepts,
               n_rejected=res.n_rejected, precision_limited=res.precision_limited,
               z_shift_rms=float(np.sqrt(np.mean((Z - Z0) ** 2))), Z_hat=Z,
               flag_saddle_encountered=res.n_indefinite_iterates > 0)
    if res.status == trm.STATUS_NONFINITE:
        rec.update(status=NONFINITE, seconds=time.perf_counter() - t0)
        return rec
    if res.status in (trm.STATUS_MAX_ITER, trm.STATUS_TIME):
        rec.update(status=NOT_CONVERGED, seconds=time.perf_counter() - t0)
        return rec
    if res.status == trm.STATUS_STATIONARY_NOT_PD:
        rec.update(status=STATIONARY_NOT_PD, seconds=time.perf_counter() - t0)
        return rec
    try:
        phi, H, sign, logdet = _parts(model, X, Y, Z)
        ev, evec = np.linalg.eigh(H)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        rec.update(status=ERROR, error=f"{type(exc).__name__}: {exc}",
                   seconds=time.perf_counter() - t0)
        return rec
    lam_min, lam_max = float(ev[0]), float(ev[-1])
    rec.update(phi=phi, logdet_H=logdet, lambda_min=lam_min, lambda_max=lam_max,
               cond=(lam_max / lam_min if lam_min > 0 else float("inf")),
               v1_grad_criterion_met=bool(res.grad_inf <= c["v1_grad_tol"]))
    if not (lam_min > 0.0 and sign > 0):
        rec.update(status=STATIONARY_NOT_PD, seconds=time.perf_counter() - t0)
        return rec
    ell, clap = _c_lap(phi, logdet, n, k, d_K, N)
    # certificate: one pure Newton step
    gz = lk.gradient(model, X, Y, Z).ravel()
    Zp = Z + np.linalg.solve(H, gz).reshape(n, k)
    cert_dphi = cert_dlogdet = float("nan")
    try:
        phi_p, _, sign_p, logdet_p = _parts(model, X, Y, Zp)
        _, clap_p = _c_lap(phi_p, logdet_p, n, k, d_K, N)
        cert = abs(clap_p - clap) if sign_p > 0 else float("inf")
        cert_dphi, cert_dlogdet = phi_p - phi, logdet_p - logdet      # logging only
    except FloatingPointError:
        cert = float("inf")
    rec.update(cert_dphi=cert_dphi, cert_dlogdet=cert_dlogdet,
               cert_step_rms=float(np.sqrt(np.mean((Zp - Z) ** 2))))
    # local-quadratic diagnostic along the flattest direction, s = 1 posterior SD
    v = evec[:, 0].reshape(n, k)
    s = 1.0 / math.sqrt(lam_min)
    qs = []
    for sgn in (1.0, -1.0):
        try:
            qs.append(phi - lk.complete_log_density(model, X, Y, Z + sgn * s * v))
        except FloatingPointError:
            qs.append(float("nan"))
    nonquad = any((not math.isfinite(q)) or abs(q - 0.5) > c["nonquadratic_tol"] for q in qs)
    rec.update(ell_Lap=ell, C_Lap=clap, certificate_abs_dC=cert, q_plus=qs[0], q_minus=qs[1],
               flag_weak_curvature=lam_min < c["weak_curvature"],
               flag_nonquadratic=nonquad, d_K=int(d_K), N=float(N),
               status=OK if cert <= c["cert_tol"] else CERTIFICATE_FAIL,
               seconds=time.perf_counter() - t0)
    return rec


def evaluate(model, X, Y, starts: dict[str, np.ndarray], *, d_K: int, N: float,
             cfg: dict | None = None, primary_order: tuple[str, ...] | None = None
             ) -> dict[str, Any]:
    """All starts; primary = OK point with the largest Phi (ties -> first in start order)."""
    c = dict(DEFAULTS, **(cfg or {}))
    order = list(primary_order or starts.keys())
    per = {name: evaluate_start(model, X, Y, starts[name], d_K=d_K, N=N, cfg=c)
           for name in order}
    return combine(per, order, d_K=d_K, N=N, cfg=c)


def combine(per: dict[str, dict], order: list[str], *, d_K: int, N: float,
            cfg: dict | None = None) -> dict[str, Any]:
    """Model-free combination of per-start records (unit-testable)."""
    c = dict(DEFAULTS, **(cfg or {}))
    ok = [(name, per[name]) for name in order if per[name]["status"] == OK]
    out: dict[str, Any] = {"per_start": per, "n_ok_starts": len(ok)}
    if not ok:
        out.update(status="NO_OK_START", primary_start=None, C_Lap=float("nan"))
        return out
    # distinct modes among OK points
    modes: list[dict[str, Any]] = []
    for name, r in ok:
        for m in modes:
            if (float(np.sqrt(np.mean((r["Z_hat"] - m["Z"]) ** 2))) <= c["mode_rms_tol"]
                    and abs(r["phi"] - m["phi"]) <= c["mode_phi_tol"]):
                m["starts"].append(name)
                break
        else:
            modes.append({"Z": r["Z_hat"], "phi": r["phi"], "ell": r["ell_Lap"],
                          "starts": [name]})
    best_phi = max(range(len(ok)), key=lambda i: (ok[i][1]["phi"], -i))
    best_ell_mode = max(range(len(modes)), key=lambda i: (modes[i]["ell"], -i))
    pname, prec = ok[best_phi]
    pmode = next(i for i, m in enumerate(modes) if pname in m["starts"])
    ells = np.array([m["ell"] for m in modes])
    lse = float(ells.max() + np.log(np.sum(np.exp(ells - ells.max()))))
    out.update(status=OK, primary_start=pname, C_Lap=prec["C_Lap"], ell_Lap=prec["ell_Lap"],
               phi=prec["phi"], n_modes=len(modes),
               flag_multimodal=len(modes) > 1,
               flag_rank_disagree=(best_ell_mode != pmode),
               ell_Lap_max_over_modes=float(ells.max()),
               ell_Lap_logsumexp_modes=lse,
               C_Lap_logsumexp_diag=-2.0 * lse + float(d_K) * math.log(N),
               flag_weak_curvature=prec["flag_weak_curvature"],
               flag_nonquadratic=prec["flag_nonquadratic"],
               flag_saddle_encountered=any(per[n]["flag_saddle_encountered"] for n in order
                                           if per[n].get("Z_hat") is not None))
    return out
