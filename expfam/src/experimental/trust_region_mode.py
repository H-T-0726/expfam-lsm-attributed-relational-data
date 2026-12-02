"""Exact-Hessian trust-region maximiser (More-Sorensen subproblem) for Laplace evaluator v2.

Generic: works on any twice-differentiable objective given as callables
    f(x) -> float, grad(x) -> (m,), neg_hess(x) -> (m, m)   with neg_hess = -Hessian(f).
No model code is imported here, so the optimiser can be unit-tested on synthetic functions.

Mathematical scope (see reports/laplace_v2_design_20261202/02_v2_design.md):
- With an exact Hessian and an exact subproblem solution, every limit point of the iterates
  satisfies the SECOND-ORDER NECESSARY conditions grad f = 0 and -Hessian >= 0 (positive
  SEMI-definite), provided f is C^2 with Lipschitz Hessian on a compact level set
  (More & Sorensen 1983; Conn, Gould & Toint 2000, Thm 6.6.8). It does NOT guarantee a
  global maximum, nor a strict local maximum (the Hessian may be singular at a limit point).
- The stopping rule (Newton decrement) is a LOCAL criterion: if f is C^3 near a
  non-degenerate local maximum x*, then f(x*) - f(x) = 0.5*delta^2 + O(||H^-1 g||^3).
  It is an estimate, not a bound, for a non-concave f; the evaluator therefore also records an
  empirical one-Newton-step certificate.

Determinism: no randomness; ties in the hard case are resolved by a fixed sign convention.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

EPS = float(np.finfo(float).eps)

STATUS_CONVERGED = "CONVERGED"            # PD, decrement and gradient tests passed
STATUS_PRECISION_FLOOR = "PRECISION_FLOOR"  # PD, delta^2 <= eps_floor, no further decrease
                                            # representable in floating point
STATUS_MAX_ITER = "NOT_CONVERGED_MAX_ITER"
STATUS_TIME = "NOT_CONVERGED_TIME"
STATUS_STATIONARY_NOT_PD = "STATIONARY_NOT_PD"   # model cannot improve, H not PD
STATUS_NONFINITE = "NONFINITE"


@dataclass
class TRSettings:
    eps_decrement: float = 1e-16      # delta^2 = g' H^-1 g (normal convergence)
    eps_floor: float = 1e-10          # PRECISION_FLOOR allowed only below this
    grad_inf_cap: float = 1e-5        # safety cap on max|g| at convergence
    max_iter: int = 1000
    time_limit_s: float = 600.0
    delta0: float = 1.0
    delta0_per_coord: float | None = None   # if set: Delta0 = delta0_per_coord * sqrt(m)
    delta_max_factor: float = 10.0    # Delta_max = factor * sqrt(m)
    eta_accept: float = 0.1
    shrink_below: float = 0.25
    expand_above: float = 0.75
    precision_factor: float = 100.0   # predicted gain < factor * eps * |f| -> precision regime
    degenerate_rel: float = 1e-12     # |lambda| below rel*max|lambda| treated as zero


@dataclass
class TRResult:
    status: str
    x: np.ndarray = field(repr=False)
    f: float
    grad_inf: float
    decrement_sq: float
    iterations: int
    seconds: float
    n_indefinite_iterates: int
    n_hard_case: int
    n_precision_accepts: int
    n_rejected: int
    final_delta: float
    precision_limited: bool
    history: list = field(default_factory=list, repr=False)


def _sign_fixed(v: np.ndarray) -> np.ndarray:
    """Deterministic sign: largest-|.| component positive."""
    i = int(np.argmax(np.abs(v)))
    return v if v[i] >= 0 else -v


def solve_subproblem(G: np.ndarray, B: np.ndarray, delta: float,
                     degenerate_rel: float = 1e-12):
    """min_s G's + 0.5 s'Bs  s.t. ||s|| <= delta   (minimisation form; B symmetric).

    Returns (s, lam, info) with (B + lam I) s = -G, lam >= 0, B + lam I PSD,
    lam * (delta - ||s||) = 0 (up to the secular-equation tolerance).
    """
    lam_eig, Q = np.linalg.eigh(B)
    c = Q.T @ G
    lmin = float(lam_eig[0])
    scale = max(1.0, float(np.max(np.abs(lam_eig))))
    info = {"lambda_min": lmin, "hard_case": False, "interior": False}
    if lmin > degenerate_rel * scale:
        s0 = -(c / lam_eig)
        if float(np.linalg.norm(s0)) <= delta:
            info["interior"] = True
            return Q @ s0, 0.0, info

    def norm_s(lam):
        return float(np.linalg.norm(c / (lam_eig + lam)))

    lo = max(0.0, -lmin)
    # components along the bottom eigenspace
    bottom = np.abs(lam_eig - lmin) <= degenerate_rel * scale
    c_bottom = float(np.linalg.norm(c[bottom]))
    if c_bottom <= 1e-14 * max(1.0, float(np.linalg.norm(c))):
        # potential hard case: evaluate ||s(lo)|| without the bottom block
        denom = lam_eig + lo
        s_part = np.zeros_like(c)
        nb = ~bottom
        s_part[nb] = -c[nb] / denom[nb]
        if float(np.linalg.norm(s_part)) <= delta:
            info["hard_case"] = True
            tau = math.sqrt(max(delta ** 2 - float(s_part @ s_part), 0.0))
            q = _sign_fixed(Q[:, np.argmax(bottom)])
            return Q @ s_part + tau * q, lo, info
    # secular equation phi(lam) = 1/||s(lam)|| - 1/delta = 0, root in (lo, inf);
    # phi is increasing there. Safeguarded Newton with a maintained bracket (a, b].
    a = lo
    b = lo + max(1.0, abs(lo))
    while norm_s(b) > delta:
        b = lo + 2.0 * (b - lo)
    lam = b
    for _ in range(300):
        sv = c / (lam_eig + lam)
        ns = float(np.linalg.norm(sv))
        phi = 1.0 / ns - 1.0 / delta
        if abs(phi) <= 1e-13 / delta or (b - a) <= 1e-15 * max(1.0, b):
            break
        if phi > 0:
            b = lam
        else:
            a = lam
        dphi = float(np.sum(c ** 2 / (lam_eig + lam) ** 3)) / ns ** 3
        new = lam - phi / dphi
        lam = new if a < new < b else 0.5 * (a + b)
    s = -(c / (lam_eig + lam))
    return Q @ s, float(lam), info


def maximize(f, grad, neg_hess, x0, settings: TRSettings | None = None,
             keep_history: bool = False) -> TRResult:
    st = settings or TRSettings()
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float, copy=True).ravel()
    m = x.size
    delta_max = st.delta_max_factor * math.sqrt(m)
    delta = min(st.delta0 if st.delta0_per_coord is None
                else st.delta0_per_coord * math.sqrt(m), delta_max)
    try:
        fx = float(f(x))
    except FloatingPointError:
        fx = float("nan")
    hist = []
    n_indef = n_hard = n_prec = n_rej = 0
    precision_limited = False
    g = np.zeros(m)
    dec = float("nan")

    def out(status, it):
        gi = float(np.max(np.abs(g))) if np.all(np.isfinite(g)) else float("nan")
        return TRResult(status, x, fx, gi, dec, it, time.perf_counter() - t0, n_indef,
                        n_hard, n_prec, n_rej, delta, precision_limited, hist)

    if not math.isfinite(fx):
        return out(STATUS_NONFINITE, 0)
    for it in range(st.max_iter + 1):
        g = np.asarray(grad(x), dtype=float).ravel()
        B = np.asarray(neg_hess(x), dtype=float)
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(B))):
            return out(STATUS_NONFINITE, it)
        B = 0.5 * (B + B.T)
        pd = True
        try:
            L = np.linalg.cholesky(B)
            w = np.linalg.solve(L, g)
            dec = float(w @ w)
        except np.linalg.LinAlgError:
            pd = False
            dec = float("nan")
            n_indef += 1
        g_inf = float(np.max(np.abs(g)))
        if pd and dec <= st.eps_decrement and g_inf <= st.grad_inf_cap:
            return out(STATUS_CONVERGED, it)
        if it == st.max_iter:
            return out(STATUS_MAX_ITER, it)
        if time.perf_counter() - t0 > st.time_limit_s:
            return out(STATUS_TIME, it)
        # subproblem in minimisation form for -f: gradient -g, Hessian B
        if pd:
            newton = np.linalg.solve(B, g)
            if float(np.linalg.norm(newton)) <= delta:
                s, hard = newton, False
            else:
                s, _, info = solve_subproblem(-g, B, delta, st.degenerate_rel)
                hard = info["hard_case"]
        else:
            s, _, info = solve_subproblem(-g, B, delta, st.degenerate_rel)
            hard = info["hard_case"]
        n_hard += int(hard)
        pred = float(g @ s - 0.5 * s @ (B @ s))        # predicted increase of f
        ns = float(np.linalg.norm(s))
        if not (pred > 0.0) or ns == 0.0:
            # model cannot improve: g ~ 0 and no usable negative curvature
            if not pd:
                return out(STATUS_STATIONARY_NOT_PD, it)
            return out(STATUS_PRECISION_FLOOR if dec <= st.eps_floor else STATUS_MAX_ITER, it)
        xt = x + s
        try:
            ft = float(f(xt))
        except FloatingPointError:
            ft = -math.inf
        precision = pred < st.precision_factor * EPS * max(1.0, abs(fx))
        accept = False
        if precision and pd and math.isfinite(ft):
            # rho is rounding noise here; accept a PD Newton-type step iff it does not
            # significantly decrease f and the decrement does not increase.
            precision_limited = True
            gt = np.asarray(grad(xt), dtype=float).ravel()
            Bt = np.asarray(neg_hess(xt), dtype=float)
            Bt = 0.5 * (Bt + Bt.T)
            try:
                Lt = np.linalg.cholesky(Bt)
                wt = np.linalg.solve(Lt, gt)
                dec_t = float(wt @ wt)
                accept = (dec_t <= dec) and (ft >= fx - st.precision_factor * EPS
                                             * max(1.0, abs(fx)))
            except np.linalg.LinAlgError:
                accept = False
            rho = float("nan")
            if accept:
                n_prec += 1
        else:
            rho = (ft - fx) / pred if math.isfinite(ft) else -math.inf
            accept = rho >= st.eta_accept
        if keep_history:
            hist.append(dict(it=it, f=fx, g_inf=g_inf, pd=pd, decrement_sq=dec, delta=delta,
                             step=ns, pred=pred, rho=rho, accepted=accept, hard=hard,
                             precision=precision))
        if accept:
            x, fx = xt, ft
        else:
            n_rej += 1
        # radius update
        if (not accept) or (not precision and rho < st.shrink_below):
            delta = st.shrink_below * ns
        elif not precision and rho > st.expand_above and ns >= 0.99 * delta:
            delta = min(2.0 * delta, delta_max)
        if delta < 1e-14 * max(1.0, float(np.linalg.norm(x))):
            if not pd:
                return out(STATUS_STATIONARY_NOT_PD, it + 1)
            return out(STATUS_PRECISION_FLOOR if dec <= st.eps_floor else STATUS_MAX_ITER,
                       it + 1)
    return out(STATUS_MAX_ITER, st.max_iter)

