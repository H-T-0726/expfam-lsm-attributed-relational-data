"""Unit tests for Laplace evaluator v2 (trust_region_mode + laplace_k_criterion_v2).

Data used:
- SYNTHETIC: every test except test_regression_smoke_states generates its own data/functions
  with fixed seeds inside the test (no research data).
- EXISTING TECHNICAL SMOKE STATES (test_regression_smoke_states only): the 20 K-exp2 smoke
  fits (seeds disjoint from the main run, created for technical checks; gitignored NPZ).
  The test is skipped when the NPZ directory is not available. It is a v1 regression check,
  not a research evaluation; no selection is computed.
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src", "tools/research_audit"):
    sys.path.insert(0, str(ROOT / _p))

import laplace_k_criterion as lk          # noqa: E402  (v1, unchanged)
import laplace_k_criterion_v2 as v2       # noqa: E402
import trust_region_mode as trm           # noqa: E402

V1_SHA256 = {   # recorded 2026-12-02 from the unchanged working tree (parent 4c81c05/d4a03e7)
    "expfam/src/experimental/laplace_k_criterion.py":
        "d96009f97704262dfd390236eb4a026b5546156016a04229471161654d07fcf9",
    "expfam/src/experimental/eval_utils.py":
        "29cf72cbbb4366db6e693b8f340fbb20295b08b75f7e1a3eb3f2f8bb0b209821",
    "expfam/src/experimental/model_dual_expfam_consistent.py":
        "c058bf87bae1f7890b9729e5106ad05df3ce04ef6e2ae3a3992a8106f97ba22c",
}
SMOKE_DIR = Path(os.environ.get(
    "KEXP2_SMOKE_DIR",
    str(ROOT.parent / "kennkyu-kexp2/expfam/results/k_selection/"
        "k_exp2_generalization_20261125/smoke")))


# --------------------------------------------------------------------- helpers
def v1_replica(f, g, nh, x0, max_iter=200, tol=1e-8):
    """Generic copy of v1 find_joint_mode logic (damped Newton, gradient fallback,
    monotone backtracking on f). Used only to contrast behaviour on synthetic functions."""
    x = np.array(x0, float)
    val = f(x)
    for _ in range(max_iter):
        gr = g(x)
        if np.max(np.abs(gr)) <= tol:
            return x, "converged"
        H = nh(x)
        try:
            step = np.linalg.solve(H, gr)
            if step @ gr <= 0:
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            step = gr.copy()
        a = 1.0
        while a > 1e-12:
            t = x + a * step
            tv = f(t)
            if tv >= val:
                x, val = t, tv
                break
            a *= 0.5
        else:
            return x, "no_ascent"
    return x, "max_iter"


def make_model(fx, fy, n=12, d=4, k=2, seed=0, w=0.6, w0=-0.5, fscale=0.8,
               family_x_list=None, sigma_var=0.1):
    from em_runner import build_model
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, k))
    F = fscale * rng.standard_normal((d, k))
    eta_x = Z @ F.T
    fams = family_x_list or [fx] * d
    X = np.empty((n, d))
    for j, fam in enumerate(fams):
        if fam == "gaussian":
            X[:, j] = eta_x[:, j] + math.sqrt(sigma_var) * rng.standard_normal(n)
        elif fam == "bernoulli":
            X[:, j] = rng.random(n) < 1 / (1 + np.exp(-eta_x[:, j]))
        else:
            X[:, j] = rng.poisson(np.exp(eta_x[:, j]))
    eta_y = w0 + w * Z @ Z.T
    U = rng.random((n, n))
    if fy == "bernoulli":
        Yu = (U < 1 / (1 + np.exp(-eta_y))).astype(float)
    else:
        Yu = rng.poisson(np.exp(eta_y)).astype(float)
    Y = np.triu(Yu, 1)
    Y = Y + Y.T
    m = build_model(n, d, k, 2, fx if family_x_list is None else "gaussian", fy,
                    family_x_list=family_x_list, numerics_mode="consistent")
    m.initialize_params(true_params=None, seed=0)
    sig = np.eye(d)
    for j, fam in enumerate(fams):
        if fam == "gaussian":
            sig[j, j] = sigma_var
    m.params.update({"F": F.copy(), "sigma": sig, "w0": float(w0), "w": float(w),
                     "var_z": 1.0, "Z": Z.copy()})
    return m, X, Y, Z


def v1_certificate(model, X, Y, Z, d_K, N):
    """|C_Lap(Z + H^-1 g) - C_Lap(Z)| at a v1 mode (one pure Newton step)."""
    phi, H, _, ld = v2._parts(model, X, Y, Z)
    _, c0 = v2._c_lap(phi, ld, Z.shape[0], Z.shape[1], d_K, N)
    Zp = Z + np.linalg.solve(H, lk.gradient(model, X, Y, Z).ravel()).reshape(Z.shape)
    phi_p, _, _, ld_p = v2._parts(model, X, Y, Zp)
    _, c1 = v2._c_lap(phi_p, ld_p, Z.shape[0], Z.shape[1], d_K, N)
    return abs(c1 - c0)


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


# --------------------------------------------------------------------- optimiser
def test_subproblem_kkt_random():
    rng = np.random.default_rng(1)
    for trial in range(300):
        m = int(rng.integers(2, 25))
        A = rng.standard_normal((m, m))
        B = 0.5 * (A + A.T)
        if trial % 5 == 0:                       # force hard-case structure
            lam, Q = np.linalg.eigh(B)
            G = Q[:, 1:] @ rng.standard_normal(m - 1)
        else:
            G = rng.standard_normal(m)
        d = float(rng.uniform(0.01, 5))
        s, lam_, info = trm.solve_subproblem(G, B, d)
        res = np.linalg.norm((B + lam_ * np.eye(m)) @ s + G)
        assert lam_ >= 0
        assert np.linalg.norm(s) <= d * (1 + 1e-8)
        assert np.linalg.eigvalsh(B + lam_ * np.eye(m))[0] >= -1e-8 * max(1, lam_)
        assert res <= 1e-6 * max(1.0, np.linalg.norm(G))
        if lam_ > 0:
            assert abs(np.linalg.norm(s) - d) <= 1e-7 * d


def test_concave_quadratic_illconditioned():
    rng = np.random.default_rng(2)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 20)))
    A = Q @ np.diag(np.logspace(0, 6, 20)) @ Q.T
    mu = rng.standard_normal(20)
    r = trm.maximize(lambda x: -0.5 * (x - mu) @ A @ (x - mu), lambda x: -A @ (x - mu),
                     lambda x: A, np.zeros(20))
    assert r.status == trm.STATUS_CONVERGED
    assert np.max(np.abs(r.x - mu)) < 1e-6


SADDLE = (lambda x: -x[0] ** 2 + x[1] ** 2 - x[1] ** 4,
          lambda x: np.array([-2 * x[0], 2 * x[1] - 4 * x[1] ** 3]),
          lambda x: -np.array([[-2.0, 0.0], [0.0, 2 - 12 * x[1] ** 2]]))


def test_exact_stationary_saddle_escape():
    f, g, h = SADDLE
    # v1 rule: gradient 0 at the origin -> 'converged' at a point with an indefinite H
    x1, st1 = v1_replica(f, g, h, [0.0, 0.0])
    assert st1 == "converged" and np.linalg.eigvalsh(h(x1))[0] < 0
    r = trm.maximize(f, g, h, [0.0, 0.0])
    assert r.status == trm.STATUS_CONVERGED
    assert r.n_hard_case >= 1 and r.n_indefinite_iterates >= 1
    assert abs(abs(r.x[1]) - 1 / math.sqrt(2)) < 1e-8 and abs(r.x[0]) < 1e-8
    assert np.linalg.eigvalsh(h(r.x))[0] > 0


def _wells(m=30, cond=1e4):
    """sum of double wells in the first 3 coords + ill-conditioned concave quadratic."""
    scales = np.logspace(0, math.log10(cond), m)

    def f(x):
        return float(np.sum(x[:3] ** 2 - x[:3] ** 4) - 0.5 * np.sum(scales[3:] * x[3:] ** 2))

    def g(x):
        out = -scales * x
        out[:3] = 2 * x[:3] - 4 * x[:3] ** 3
        return out

    def h(x):
        diag = scales.copy()
        diag[:3] = -(2 - 12 * x[:3] ** 2)
        return np.diag(diag)
    return f, g, h


def test_negative_curvature_nonstationary_start():
    f, g, h = _wells()
    x0 = np.full(30, 1e-3)
    r = trm.maximize(f, g, h, x0)
    assert r.status == trm.STATUS_CONVERGED and r.n_indefinite_iterates >= 1
    assert np.allclose(np.abs(r.x[:3]), 1 / math.sqrt(2), atol=1e-8)
    assert np.linalg.eigvalsh(h(r.x))[0] > 0
    # contrast (recorded, not required): the v1-style search from the same start
    _, st1 = v1_replica(f, g, h, x0)
    assert st1 in ("converged", "max_iter", "no_ascent")


def test_precision_floor_is_distinguished():
    """f has rounding-like noise of 1e-11 on top of a -1e4 offset; exact g and H are the
    smooth part. v2 must stop by the decrement test and report precision_limited."""
    A = np.diag(np.linspace(1, 20, 50))
    mu = np.linspace(-1, 1, 50)

    def f(x):
        return float(-1e4 - 0.5 * (x - mu) @ A @ (x - mu) + 1e-11 * math.sin(1e7 * x.sum()))
    x0 = mu + np.linalg.solve(A, np.full(50, 2e-7))
    # eps_decrement = 1e-10 (first draft) already accepts x0 (delta^2 ~ 3e-13): recorded fact
    r0 = trm.maximize(f, lambda x: -A @ (x - mu), lambda x: A, x0,
                      trm.TRSettings(eps_decrement=1e-10))
    assert r0.status == trm.STATUS_CONVERGED and r0.iterations == 0
    assert r0.grad_inf > 1e-8                     # v1 rule would call this NOT_STATIONARY
    # with a tighter threshold the step lies below the f-precision floor: must be accepted
    # through the precision path (decrement decrease), not through rho on noisy f
    r = trm.maximize(f, lambda x: -A @ (x - mu), lambda x: A, x0,
                     trm.TRSettings(eps_decrement=1e-20))
    assert r.status in (trm.STATUS_CONVERGED, trm.STATUS_PRECISION_FLOOR)
    assert r.precision_limited and r.n_precision_accepts >= 1
    assert np.max(np.abs(r.x - mu)) < 1e-9
    # a normal (non-floor) convergence on the noise-free function is NOT precision limited
    r2 = trm.maximize(lambda x: -0.5 * (x - mu) @ A @ (x - mu), lambda x: -A @ (x - mu),
                      lambda x: A, np.zeros(50))
    assert r2.status == trm.STATUS_CONVERGED and not r2.precision_limited


def test_precision_floor_status():
    """Gradient with a noise floor ~1e-7 (as rounding in a long sum would give): delta^2
    cannot reach 1e-16 -> PRECISION_FLOOR (distinct from CONVERGED), position still ~exact."""
    A = np.diag(np.linspace(1, 20, 50))
    mu = np.linspace(-1, 1, 50)

    def f(x):
        return float(-1e4 - 0.5 * (x - mu) @ A @ (x - mu))

    def g(x):
        return -A @ (x - mu) + 1e-7 * np.sin(1e9 * x)
    r = trm.maximize(f, g, lambda x: A, mu + 0.3)
    assert r.status == trm.STATUS_PRECISION_FLOOR
    assert r.decrement_sq <= 1e-10 and np.max(np.abs(r.x - mu)) < 1e-6
    r2 = trm.maximize(f, g, lambda x: A, mu + 0.3, trm.TRSettings(eps_floor=1e-20))
    assert r2.status == trm.STATUS_MAX_ITER       # floor not accepted -> not converged


def test_positive_definite_small_gradient_residual():
    """PD Hessian, gradient 3e-7 left: v1 rule (1e-8) fails, decrement rule passes after a
    Newton step; the classification uses the decrement, not max|g|."""
    A = np.diag(np.linspace(0.2, 25, 40))
    mu = np.zeros(40)
    x0 = mu + np.linalg.solve(A, np.full(40, 3e-7))
    assert np.max(np.abs(A @ (x0 - mu))) > 1e-8
    r = trm.maximize(lambda x: -0.5 * (x - mu) @ A @ (x - mu), lambda x: -A @ (x - mu),
                     lambda x: A, x0)
    assert r.status == trm.STATUS_CONVERGED and r.decrement_sq <= 1e-10


def test_near_singular_pd():
    A = np.diag([1e-8, 1.0, 5.0])
    r = trm.maximize(lambda x: -0.5 * x @ A @ x, lambda x: -A @ x, lambda x: A,
                     np.array([1e-3, 1.0, 1.0]))
    assert r.status == trm.STATUS_CONVERGED


def test_two_symmetric_modes():
    f = lambda x: -(x[0] ** 2 - 1) ** 2 - x[1] ** 2                          # noqa: E731
    g = lambda x: np.array([-4 * x[0] * (x[0] ** 2 - 1), -2 * x[1]])           # noqa: E731
    h = lambda x: -np.array([[-(12 * x[0] ** 2 - 4), 0], [0, -2.0]])          # noqa: E731
    ra = trm.maximize(f, g, h, [0.5, 0.1])
    rb = trm.maximize(f, g, h, [-0.5, 0.1])
    assert ra.status == rb.status == trm.STATUS_CONVERGED
    assert abs(ra.x[0] - 1) < 1e-8 and abs(rb.x[0] + 1) < 1e-8


def test_combine_phi_vs_laplace_ranking_and_lse():
    """Mode A: higher Phi, sharper (larger logdet) -> lower local Laplace value.
    D-1: primary = largest Phi (A); flag_rank_disagree must be set; lse is diagnostic."""
    n, k, dK, N = 1, 1, 0, 150.0

    def rec(phi, logdet, Z):
        ell = phi + 0.5 * n * k * math.log(2 * math.pi) - 0.5 * logdet
        return {"status": v2.OK, "phi": phi, "logdet_H": logdet, "ell_Lap": ell,
                "C_Lap": -2 * ell, "Z_hat": np.array([[Z]]), "flag_weak_curvature": False,
                "flag_nonquadratic": False, "flag_saddle_encountered": False}
    per = {"Z_last": rec(0.0, math.log(0.5), 2.0), "Z_mean": rec(0.1, math.log(50.0), -2.0)}
    out = v2.combine(per, ["Z_last", "Z_mean"], d_K=dK, N=N)
    assert out["primary_start"] == "Z_mean"                 # larger Phi
    assert out["flag_multimodal"] and out["flag_rank_disagree"] and out["n_modes"] == 2
    ells = [per["Z_last"]["ell_Lap"], per["Z_mean"]["ell_Lap"]]
    assert abs(out["ell_Lap_logsumexp_modes"] - math.log(sum(math.exp(e) for e in ells))) < 1e-12
    # same point from both starts -> one mode, primary = first in order
    per2 = {"Z_last": rec(0.0, 0.0, 1.0), "Z_mean": rec(0.0, 0.0, 1.0 + 1e-9)}
    out2 = v2.combine(per2, ["Z_last", "Z_mean"], d_K=dK, N=N)
    assert out2["n_modes"] == 1 and out2["primary_start"] == "Z_last"
    assert not out2["flag_rank_disagree"]
    # no OK start
    per3 = {"Z_last": {"status": v2.NOT_CONVERGED}, "Z_mean": {"status": v2.ERROR}}
    assert v2.combine(per3, ["Z_last", "Z_mean"], d_K=dK, N=N)["status"] == "NO_OK_START"


def test_nonfinite_and_invalid_hessian():
    A = np.eye(3)
    r = trm.maximize(lambda x: float("nan"), lambda x: -x, lambda x: A, np.ones(3))
    assert r.status == trm.STATUS_NONFINITE
    r = trm.maximize(lambda x: -0.5 * x @ x, lambda x: np.full(3, np.inf), lambda x: A,
                     np.ones(3))
    assert r.status == trm.STATUS_NONFINITE
    r = trm.maximize(lambda x: -0.5 * x @ x, lambda x: -x, lambda x: np.full((3, 3), np.nan),
                     np.ones(3))
    assert r.status == trm.STATUS_NONFINITE
    # trial points that overflow are rejected, not accepted
    def f(x):
        if np.any(np.abs(x) > 5):
            raise FloatingPointError("overflow")
        return float(-0.5 * x @ x)
    r = trm.maximize(f, lambda x: -x, lambda x: A, np.full(3, 4.0))
    assert r.status == trm.STATUS_CONVERGED


def test_determinism_generic():
    f, g, h = _wells()
    a = trm.maximize(f, g, h, np.full(30, 1e-3))
    b = trm.maximize(f, g, h, np.full(30, 1e-3))
    assert np.array_equal(a.x, b.x) and a.iterations == b.iterations


# --------------------------------------------------------------------- model level
def test_v2_uses_v1_functions_unchanged():
    for p, h in V1_SHA256.items():
        assert sha(p) == h, p
    assert v2.lk is lk
    m, X, Y, Z = make_model("poisson", "bernoulli", seed=3)
    phi, H, _, _ = v2._parts(m, X, Y, Z)
    assert phi == lk.complete_log_density(m, X, Y, Z)
    Hv1 = lk.negative_hessian(m, X, Y, Z)
    assert np.array_equal(H, 0.5 * (Hv1 + Hv1.T))
    assert lk.loading_parameter_count(3, 15) == 3 * 15 - 3


@pytest.mark.parametrize("fx,fy,fl", [("gaussian", "bernoulli", None),
                                      ("poisson", "bernoulli", None),
                                      ("bernoulli", "poisson", None),
                                      ("gaussian", "bernoulli",
                                       ["gaussian", "bernoulli", "poisson", "poisson"])])
def test_finite_difference_gradient_hessian(fx, fy, fl):
    m, X, Y, Z = make_model(fx, fy, n=7, d=4, k=2, seed=4, family_x_list=fl)
    Z = Z + 0.1
    g = lk.gradient(m, X, Y, Z).ravel()
    H = lk.negative_hessian(m, X, Y, Z)
    h = 1e-6
    gfd = np.zeros_like(g)
    Hfd = np.zeros_like(H)
    for i in range(g.size):
        e = np.zeros(g.size)
        e[i] = h
        E = e.reshape(Z.shape)
        gfd[i] = (lk.complete_log_density(m, X, Y, Z + E)
                  - lk.complete_log_density(m, X, Y, Z - E)) / (2 * h)
        Hfd[:, i] = -(lk.gradient(m, X, Y, Z + E).ravel()
                      - lk.gradient(m, X, Y, Z - E).ravel()) / (2 * h)
    assert np.max(np.abs(gfd - g)) <= 1e-6 * max(1, np.max(np.abs(g)))
    assert np.max(np.abs(Hfd - H)) <= 1e-6 * max(1, np.max(np.abs(H)))


def test_exact_integral_w0_gaussian_x():
    """w = 0: Phi is quadratic in Z, so Laplace is exact:
    ln p(X,Y) = sum_i ln N(x_i; 0, F F' + Sigma) + sum_{i<j} [y w0 - ln(1+e^w0)]."""
    n, d, k = 25, 5, 2
    m, X, Y, Z = make_model("gaussian", "bernoulli", n=n, d=d, k=k, seed=5, w=0.0, w0=-0.7)
    F = m.params["F"]
    S = F @ F.T + m.params["sigma"]
    sign, ld = np.linalg.slogdet(S)
    Si = np.linalg.inv(S)
    lx = float(np.sum(-0.5 * np.einsum("ij,jk,ik->i", X, Si, X))
               - n * 0.5 * (d * math.log(2 * math.pi) + ld))
    iu = np.triu_indices(n, 1)
    w0 = m.params["w0"]
    ly = float(np.sum(Y[iu] * w0 - np.log1p(math.exp(w0))))
    exact = lx + ly
    rec = v2.evaluate_start(m, X, Y, np.zeros((n, k)), d_K=0, N=1.0)
    assert rec["status"] == v2.OK
    # the implemented Gaussian-X likelihood may omit the -1/2 ln 2pi per cell: report both
    diff = rec["ell_Lap"] - exact
    const = 0.5 * n * d * math.log(2 * math.pi)
    assert min(abs(diff), abs(diff - const)) <= 1e-8 * abs(exact), (diff, const)
    assert not rec["flag_nonquadratic"] and abs(rec["q_plus"] - 0.5) < 1e-6


def test_v1_equivalence_on_wellbehaved_synthetic():
    for seed, (fx, fy) in enumerate([("gaussian", "bernoulli"), ("poisson", "bernoulli"),
                                     ("gaussian", "poisson")]):
        m, X, Y, Z = make_model(fx, fy, n=30, d=6, k=2, seed=10 + seed, w=0.5, w0=-1.0)
        Z0 = Z + 0.05
        r1 = lk.laplace_log_observed(m, X, Y, Z0)
        assert r1.ok
        c1 = lk.calc_C_Lap(r1, d_K=lk.loading_parameter_count(2, 6), N=30.0)["C_Lap"]
        r2 = v2.evaluate_start(m, X, Y, Z0, d_K=lk.loading_parameter_count(2, 6), N=30.0)
        assert r2["status"] == v2.OK
        assert float(np.sqrt(np.mean((r2["Z_hat"] - r1.Z_hat) ** 2))) <= 1e-6
        assert abs(r2["C_Lap"] - c1) <= 1e-6


def test_determinism_model():
    m, X, Y, Z = make_model("poisson", "bernoulli", n=20, d=5, k=3, seed=7)
    a = v2.evaluate_start(m, X, Y, Z, d_K=1, N=20.0)
    b = v2.evaluate_start(m, X, Y, Z, d_K=1, N=20.0)
    assert a["C_Lap"] == b["C_Lap"] and np.array_equal(a["Z_hat"], b["Z_hat"])


def test_evaluate_two_starts_records_both():
    m, X, Y, Z = make_model("poisson", "bernoulli", n=20, d=5, k=2, seed=8)
    out = v2.evaluate(m, X, Y, {"Z_last": Z, "Z_mean": Z + 0.3}, d_K=9, N=20.0)
    assert set(out["per_start"]) == {"Z_last", "Z_mean"}
    assert out["status"] == v2.OK and out["primary_start"] in ("Z_last", "Z_mean")
    best = max(r["phi"] for r in out["per_start"].values() if r["status"] == v2.OK)
    assert out["phi"] == best


@pytest.mark.skipif(not (SMOKE_DIR / "smoke_states").is_dir(),
                    reason="K-exp2 smoke NPZ not available")
def test_regression_smoke_states():
    """v1 vs v2 (Z_last start) on the 20 technical smoke states; same mode => |dC| <= 1e-6."""
    import csv
    import run_k_exp2_clap_comparison as rc
    rows = list(csv.DictReader(open(SMOKE_DIR / "per_fit.csv", encoding="utf-8")))
    assert len(rows) == 20
    rows = [r for r in rows if r["series"] != "C"]      # Gaussian-Y excluded (D-6)
    same, other, g1 = [], [], []
    for r in rows:
        k = int(r["k"])
        ds = rc.regenerate(r["series"], r["regime"], int(r["k_true"]), int(r["rep"]),
                           int(r["data_seed"]), rc.bern_table())
        assert rc.kd.array_hash(ds.X) == r["x_hash"]
        st = rc.load_state(SMOKE_DIR / "smoke_states" / r["state_file"], k)
        model = rc.restore_model(r["series"], k, st, st["Z_last"])
        r1 = lk.laplace_log_observed(model, ds.X, ds.Y, st["Z_last"])
        d_K = lk.loading_parameter_count(k, rc.kd.D)
        r2 = v2.evaluate_start(model, ds.X, ds.Y, st["Z_last"], d_K=d_K, N=rc.kd.N)
        assert r1.ok and r2["status"] == v2.OK, (r["fit_id"], r1.status, r2["status"])
        c1 = lk.calc_C_Lap(r1, d_K=d_K, N=rc.kd.N)["C_Lap"]
        rms = float(np.sqrt(np.mean((r2["Z_hat"] - r1.Z_hat) ** 2)))
        if rms <= 1e-6:                                       # gate G1: same mode
            same.append(r["fit_id"])
            # G1: the difference must be within max(1e-6, 2 * v1's own one-Newton-step
            # certificate); v1 stops at max|g| <= 1e-8, whose value error grows as 1/lambda_min
            cert1 = v1_certificate(model, ds.X, ds.Y, r1.Z_hat, d_K, rc.kd.N)
            tol = max(1e-6, 2.0 * cert1)
            g1.append((r["fit_id"], r2["C_Lap"] - c1, cert1, r1.min_eigenvalue_H))
            assert abs(r2["C_Lap"] - c1) <= tol, (r["fit_id"], r2["C_Lap"] - c1, cert1)
        else:                                                 # G2: different mode, record
            other.append((r["fit_id"], rms, r2["phi"] - r1.phi_at_mode, r2["C_Lap"] - c1))
    print("same mode:", len(same), "different mode:", other)
    print("G1 (fit, dC, v1 certificate, v1 lambda_min):", g1)
    assert len(same) + len(other) == len(rows) >= 15


@pytest.mark.skipif(not (SMOKE_DIR / "smoke_states").is_dir(),
                    reason="K-exp2 smoke NPZ not available")
def test_pilot_evaluate_pair_on_smoke_states():
    """Exercises the pilot runner's per-state path (v1 recomputation, certificate, v2, G1)
    on 3 technical smoke states; official values are recomputed v1 values here."""
    import csv
    import run_k_exp2_clap_comparison as rc
    import run_laplace_v2_pilot as pilot
    rows = [r for r in csv.DictReader(open(SMOKE_DIR / "per_fit.csv", encoding="utf-8"))
            if r["series"] != "C"][:3]
    for r in rows:
        k = int(r["k"])
        ds = rc.regenerate(r["series"], r["regime"], int(r["k_true"]), int(r["rep"]),
                           int(r["data_seed"]), rc.bern_table())
        st = rc.load_state(SMOKE_DIR / "smoke_states" / r["state_file"], k)
        model = rc.restore_model(r["series"], k, st, st["Z_last"])
        r1 = lk.laplace_log_observed(model, ds.X, ds.Y, st["Z_last"])
        c1 = lk.calc_C_Lap(r1, d_K=lk.loading_parameter_count(k, rc.kd.D), N=rc.kd.N)["C_Lap"]
        rec = pilot.evaluate_pair(model, np.asarray(ds.X, float), np.asarray(ds.Y, float),
                                  st["Z_last"], st["Z_mean"], k, r1.status, c1)
        assert rec["v1_repro_bitwise"] and rec["G1_pass"] and rec["v2_status"] == v2.OK
        assert rec["Z_mean_status"] in (v2.OK, v2.NOT_CONVERGED, v2.CERTIFICATE_FAIL)
