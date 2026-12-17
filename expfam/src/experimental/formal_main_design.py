"""FORMAL-MAIN (2026-12-07): main experiments of the formal mu_x model (formal_model.py), five independent protocols.

All fits use the frozen formal estimator (formal_model.fit_formal: lineage-E intercept estimator, Adam M-step,
consistent numerics, fail_fast, L = 10, 2 inits).  Restricted-model (mu = 0) fits are labelled as such.
Arms:  F1 = true family(ies) + mu (formal) | FG = all-Gaussian X + mu (formal comparator) |
       F0 = true family, mu fixed 0 (restricted model, diagnostic) | YO = Y only (F = 0 fixed, restricted)

A1  X families and the intercept.  n=150, d=15, Y Bernoulli (density 0.2 calibration), K = K_TRUE in {3,7},
    10 datasets per cell, 40 iterations.
      PB / BB, mu = 0   : FAIR-X data (= K-exp2 regime a series A for PB; FAIR-X seeds for BB). Arms F1, FG.
                          F0 = the frozen FAIR-X 'COR' records (reused after a bit-identity pilot), not refitted.
      PB / BB, mu != 0  : the SAME Z, F, Y; X redrawn from mu + Z F^T (MUX grids) with a new X seed. Arms F1, FG.
      O (Gaussian X), mu = 0 and != 0 : K-exp2 regime a series O data; mu != 0 redraws X (sigma_X^2 = 0.1) with
                          mu = linspace(-1, 3, 15).  Arms F1, F0 (FG = F1 for Gaussian X: not fitted).
    2*2*10*2*2*2 + 2*10*2*2*2 = 320 + 160 = 480 fits.
C2  Formal MISSPEC-K: K-exp2 regime a, K_TRUE 3/7 x 10, series A (P-X / B-Y) and C (B-X / G-Y), true mu = 0.
    Arms A-COR (Poisson+mu), A-W1 (Gaussian+mu), C-COR (Bernoulli+mu), C-W3 (Poisson+mu).  K 1..10, 2 inits,
    10 iterations (as MISSPEC-K / K-exp2), C_Q primary, C_Lap v2 secondary.  4*20*10*2 = 1600 fits.
    C_Lap v2 does not support Gaussian Y (UnsupportedLaplacePath, found in the pilot before freezing): series C
    (Gaussian Y) is evaluated with C_Q only.
    No-mu arms = frozen K-exp2 main (correct) and MISSPEC-K W1 / W3 (wrong) records (read only).
C1  Bridge to G: G cells A-b-9 (P-X / B-Y) and B-b-9 (G-X / P-Y), regime b, K_TRUE 9, reps 0..9 (mu = 0, G data)
    + A-b-9 with mu != 0 (same Z, F, Y; X redrawn, MUX Poisson grid).  Arm F1 only.  Candidates K 5..10, 2 inits,
    10 iterations (as G).  30*6*2 = 360 fits.  Comparator: frozen G records restricted to K 5..10.
B1  Heterogeneous attributes: d = 30 (B 0-9, P 10-19, G 20-29), mu != 0 (MUX-HET grids over 10 columns), F row
    scale as MUX-HET (f_scale_a * sqrt(2)), sigma_G = 1, Y Bernoulli, K_TRUE 3/7 x 10 new datasets.  Column sets
    fixed by index before any data: S_B10, S_P10, S_G10, S_M10 (B4 P3 G3), S_M20 (B7 P7 G6), S_ALL30 (correct
    per-column + mu); FG_M10, FG_ALL30 (all-Gaussian + mu); YO.  40 iterations.  9*20*2 = 360 fits.
A2  Y families: X single family in {G, B, P} (15 columns, mu != 0: G linspace(-1,3), sigma_G 1; B / P MUX grids),
    Y in {P: w 0.12, E[lambda] = 1 ;  Gm: Gaussian w 0.12, w0 0, sigma_Y 1 (same Y information index w^2 E[A'']/phi
    = 0.0144 as P) ;  Gs: Gaussian w 1.0, sigma_Y 1 (strong reference)}, K_TRUE 3/7, 10 datasets (Gs: 5).  Arms F1,
    FG (X != G), YO.  All fits on the 80% training pairs (20% test mask) -> held-out Y log score with the correct
    likelihood (compared within a Y condition only).  40 iterations.  (60*... ) = 320 + 320 + 160 = 800 fits.
"""
from __future__ import annotations

import csv
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import mu_x_design as mx  # noqa: E402
from data_generator_canonical import (  # noqa: E402
    DEFAULT_POISSON_LAMBDA_MAX,
    build_full_rank_loadings,
    canonical_poisson_rate,
    canonical_sigmoid,
)

DESIGN_VERSION = "formal-main-v1"
ROOT = _HERE.parents[2]
N, D = 150, 15
L_MC = 10
NEW_BASE = 50_261_207_000            # disjoint from every earlier data seed (test_formal_main.py)
INITS = (0, 1)
CAPS = {"A1": 480, "C2": 1600, "C1": 400, "B1": 360, "A2": 880}
PLANNED = {"A1": 480, "C2": 1600, "C1": 360, "B1": 360, "A2": 800}
PILOT_CAP = 32
ABSOLUTE_CAP = 4200
TIE_TOL = 1e-9
GAUSS_MU_GRID = (-1.0, 3.0)
SIGMA_X_VAR_O = kd.SIGMA_X_VAR       # 0.1, K-exp2 series O
SIGMA_G = 1.0

G_DIR = ROOT / "expfam" / "results" / "k_selection" / "k_confirmation_G_main_20261202"
KEXP2_DIR = ROOT / "expfam" / "results" / "k_selection" / "k_exp2_generalization_20261125" / "main"
MISSPEC_DIR = ROOT / "expfam" / "results" / "k_selection" / "misspec_k_20261203" / "wrong_arms"
FAIRX_DIR = ROOT / "expfam" / "results" / "fair_x_comparison_20261204"


def grid(family: str, d: int) -> np.ndarray:
    lo, hi = GAUSS_MU_GRID if family == "gaussian" else mx.MU_GRID[family]
    return np.linspace(lo, hi, d)


def _draw_x(rng, eta: np.ndarray, fams: list[str], gauss_sd: float) -> np.ndarray:
    X = np.empty_like(eta)
    for fam in ("bernoulli", "poisson", "gaussian"):
        idx = [c for c, f in enumerate(fams) if f == fam]
        if not idx:
            continue
        e = eta[:, idx]
        if fam == "bernoulli":
            X[:, idx] = rng.binomial(1, canonical_sigmoid(e)).astype(float)
        elif fam == "poisson":
            X[:, idx] = rng.poisson(canonical_poisson_rate(e, lambda_max=DEFAULT_POISSON_LAMBDA_MAX)).astype(float)
        else:
            X[:, idx] = e + gauss_sd * rng.standard_normal(e.shape)
    return X


def _as(ds) -> dict:
    return ds.as_dict() if hasattr(ds, "as_dict") else dict(ds)


# ------------------------------------------------------------------------------------------- seeds
def x_seed(exp: str, series: str, kt: int, rep: int) -> int:
    si = {"PB": 0, "BB": 1, "O": 2, "A": 3}[series]
    off = {"A1": 500_000, "C1": 600_000}[exp]
    return NEW_BASE + off + 10_000 * si + 1_000 * kt + rep


def b1_seed(kt: int, rep: int) -> int:
    return NEW_BASE + 400_000 + 1_000 * kt + rep


A2_Y = {"P": dict(family_y="poisson", w=0.12, sigma_y=None), "Gm": dict(family_y="gaussian", w=0.12, sigma_y=1.0),
        "Gs": dict(family_y="gaussian", w=1.0, sigma_y=1.0)}
A2_X = ("gaussian", "bernoulli", "poisson")
A2_REPS = {"P": 10, "Gm": 10, "Gs": 5}


def a2_seed(ycond: str, xfam: str, kt: int, rep: int) -> int:
    return NEW_BASE + 100_000 * (1 + list(A2_Y).index(ycond)) + 10_000 * A2_X.index(xfam) + 1_000 * kt + rep


# ------------------------------------------------------------------------------------------- data
@lru_cache(maxsize=1)
def bern_table() -> dict:
    return kd.bernoulli_w0_table()


@lru_cache(maxsize=1)
def g_rows() -> dict:
    out = {}
    with open(G_DIR / "run" / "per_fit.csv", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["dataset_id"], r)
    return out


def a1_data(series: str, kt: int, rep: int, mu_on: bool) -> dict:
    if series in ("PB", "BB"):
        base = _as(fd.generate(series, kt, rep, float(fd.calibration(kt)["w0"])))
        fx, ds = fd.SERIES[series][0], fd.data_seed(series, kt, rep)
        sd = 0.0
    else:
        spec = kd.dataset_spec("O", "a", kt, rep, bern_table())
        base = _as(kd.generate(spec))
        fx, ds, sd = "gaussian", spec.seed, math.sqrt(SIGMA_X_VAR_O)
    out = {"Z": base["Z"], "F": base["F"], "Y": base["Y"], "family_x": fx, "data_seed": ds}
    if not mu_on:
        out.update(X=base["X"], mu=np.zeros(D), x_seed="")
        return out
    xs = x_seed("A1", series, kt, rep)
    mu = grid(fx, D)
    out.update(X=_draw_x(np.random.default_rng(xs), mu[None, :] + base["Z"] @ base["F"].T, [fx] * D, sd),
               mu=mu, x_seed=xs)
    return out


def c2_data(series: str, kt: int, rep: int) -> dict:
    spec = kd.dataset_spec(series, "a", kt, rep, bern_table())
    b = _as(kd.generate(spec))
    return {"Z": b["Z"], "F": b["F"], "X": b["X"], "Y": b["Y"], "mu": np.zeros(D), "data_seed": spec.seed,
            "family_x": kd.SERIES[series][0], "family_y": kd.SERIES[series][1], "x_seed": ""}


def c1_data(cell: str, rep: int, mu_on: bool) -> dict:
    series = cell.split("-")[0]
    r = g_rows()[f"G-{series}-b-KT9-r{rep}"]
    spec = kd.DatasetSpec(series, "b", 9, rep, float(r["true_w"]), float(r["true_w0"]), float(r["true_f_scale"]),
                          int(r["data_seed"]))
    b = _as(kd.generate(spec))
    fx, fy = kd.SERIES[series]
    out = {"Z": b["Z"], "F": b["F"], "Y": b["Y"], "family_x": fx, "family_y": fy, "data_seed": spec.seed,
           "g_x_hash": r["x_hash"], "g_y_hash": r["y_hash"]}
    if not mu_on:
        out.update(X=b["X"], mu=np.zeros(D), x_seed="")
        return out
    xs = x_seed("C1", series, 9, rep)
    mu = grid(fx, D)
    out.update(X=_draw_x(np.random.default_rng(xs), mu[None, :] + b["Z"] @ b["F"].T, [fx] * D, 0.0), mu=mu,
               x_seed=xs)
    return out


B1_FAMS = ["bernoulli"] * 10 + ["poisson"] * 10 + ["gaussian"] * 10
B1_SETS = {"S_B10": list(range(0, 10)), "S_P10": list(range(10, 20)), "S_G10": list(range(20, 30)),
           "S_M10": [0, 1, 2, 3, 10, 11, 12, 20, 21, 22],
           "S_M20": list(range(0, 7)) + list(range(10, 17)) + list(range(20, 26)),
           "S_ALL30": list(range(30))}
B1_ARMS = {**{k: (v, "correct") for k, v in B1_SETS.items()},
           "FG_M10": (B1_SETS["S_M10"], "gaussian"), "FG_ALL30": (B1_SETS["S_ALL30"], "gaussian"),
           "YO": (B1_SETS["S_ALL30"], "yonly")}


def b1_data(kt: int, rep: int) -> dict:
    ds = b1_seed(kt, rep)
    rng = np.random.default_rng(ds)
    Z = rng.standard_normal((N, kt))
    F = build_full_rank_loadings(rng, d=30, k=kt, f_scale=kd.f_scale_of("a", kt) * math.sqrt(2.0))
    mu = np.concatenate([grid("bernoulli", 10), grid("poisson", 10), grid("gaussian", 10)])
    X = _draw_x(rng, mu[None, :] + Z @ F.T, B1_FAMS, SIGMA_G)
    w0 = float(fd.calibration(kt)["w0"])
    up = np.triu(np.ones((N, N), dtype=bool), 1)
    Y = np.zeros((N, N))
    Y[up] = rng.binomial(1, canonical_sigmoid((w0 + 1.0 * (Z @ Z.T))[up])).astype(float)
    return {"Z": Z, "F": F, "X": X, "Y": Y + Y.T, "mu": mu, "data_seed": ds, "x_seed": "", "w0": w0}


def a2_w0(ycond: str, kt: int) -> float:
    c = A2_Y[ycond]
    return kd.poisson_y_w0(c["w"], kt) if c["family_y"] == "poisson" else 0.0


def a2_data(ycond: str, xfam: str, kt: int, rep: int) -> dict:
    ds = a2_seed(ycond, xfam, kt, rep)
    c = A2_Y[ycond]
    rng = np.random.default_rng(ds)
    Z = rng.standard_normal((N, kt))
    F = build_full_rank_loadings(rng, d=D, k=kt, f_scale=kd.f_scale_of("a", kt))
    mu = grid(xfam, D)
    X = _draw_x(rng, mu[None, :] + Z @ F.T, [xfam] * D, SIGMA_G)
    w0 = a2_w0(ycond, kt)
    up = np.triu(np.ones((N, N), dtype=bool), 1)
    eta = (w0 + c["w"] * (Z @ Z.T))[up]
    Y = np.zeros((N, N))
    if c["family_y"] == "poisson":
        Y[up] = rng.poisson(canonical_poisson_rate(eta, lambda_max=DEFAULT_POISSON_LAMBDA_MAX)).astype(float)
    else:
        Y[up] = eta + c["sigma_y"] * rng.standard_normal(eta.shape)
    return {"Z": Z, "F": F, "X": X, "Y": Y + Y.T, "mu": mu, "data_seed": ds, "x_seed": "", "w0": w0,
            "family_x": xfam, "family_y": c["family_y"]}


# ------------------------------------------------------------------------------------------- manifests
def _seeds(ds: int, t: int) -> dict:
    return {"init_seed": kd.init_seed(ds, t), "mc_seed": kd.mc_seed(ds, t)}


def _job(exp, fit_id, dataset_id, ds, t, **kw) -> dict:
    return {"fit_id": fit_id, "exp": exp, "dataset_id": dataset_id, "data_seed": ds, "t": t, **_seeds(ds, t), **kw}


def manifest(exp: str) -> list[dict]:
    out = []
    if exp == "A1":
        for s in ("PB", "BB", "O"):
            for kt in (3, 7):
                for rep in range(10):
                    ds = fd.data_seed(s, kt, rep) if s != "O" else kd.data_seed("O", kt, rep)
                    fx = fd.SERIES[s][0] if s != "O" else "gaussian"
                    arms = ("F1", "FG") if s != "O" else ("F1", "F0")
                    for mu_on in (False, True):
                        did = f"A1-{s}-KT{kt}-r{rep}-{'MU' if mu_on else 'M0'}"
                        for arm in arms:
                            for t in INITS:
                                out.append(_job("A1", f"{did}-{arm}-t{t}", did, ds, t, series=s, k_true=kt, rep=rep,
                                                k=kt, arm=arm, mu_on=mu_on, num_iter=40, family_y="bernoulli",
                                                fit_family_x="gaussian" if arm == "FG" else fx,
                                                estimate_mu=arm != "F0", columns="", fix_x=False, masked=False,
                                                clap=False))
    elif exp == "C2":
        arms = {"A-COR": ("A", "poisson"), "A-W1": ("A", "gaussian"), "C-COR": ("C", "bernoulli"),
                "C-W3": ("C", "poisson")}
        for arm, (s, fx) in arms.items():
            for kt in (3, 7):
                for rep in range(10):
                    ds = kd.data_seed(s, kt, rep)
                    did = f"C2-{s}-a-KT{kt}-r{rep}"
                    for k in range(1, 11):
                        for t in INITS:
                            out.append(_job("C2", f"{did}-{arm}-k{k:02d}-t{t}", did, ds, t, series=s, k_true=kt,
                                            rep=rep, k=k, arm=arm, mu_on=False, num_iter=10,
                                            family_y=kd.SERIES[s][1], fit_family_x=fx, estimate_mu=True, columns="",
                                            fix_x=False, masked=False,
                                            clap=kd.SERIES[s][1] != "gaussian"))
    elif exp == "C1":
        for cell, mu_on in (("A-b-9", False), ("B-b-9", False), ("A-b-9", True)):
            s = cell[0]
            for rep in range(10):
                ds = int(g_rows()[f"G-{s}-b-KT9-r{rep}"]["data_seed"])
                did = f"C1-{cell}-r{rep}-{'MU' if mu_on else 'M0'}"
                for k in range(5, 11):
                    for t in INITS:
                        out.append(_job("C1", f"{did}-F1-k{k:02d}-t{t}", did, ds, t, series=s, cell=cell,
                                        k_true=9, rep=rep, k=k, arm="F1", mu_on=mu_on, num_iter=10,
                                        family_y=kd.SERIES[s][1], fit_family_x=kd.SERIES[s][0], estimate_mu=True,
                                        columns="", fix_x=False, masked=False, clap=True))
    elif exp == "B1":
        for kt in (3, 7):
            for rep in range(10):
                ds = b1_seed(kt, rep)
                did = f"B1-KT{kt}-r{rep}"
                for arm, (cols, how) in B1_ARMS.items():
                    for t in INITS:
                        out.append(_job("B1", f"{did}-{arm}-t{t}", did, ds, t, series="B1", k_true=kt, rep=rep,
                                        k=kt, arm=arm, mu_on=True, num_iter=40, family_y="bernoulli",
                                        fit_family_x="per-column" if how != "gaussian" else "gaussian",
                                        estimate_mu=how != "yonly", columns=";".join(map(str, cols)),
                                        fix_x=how == "yonly", masked=False, clap=False))
    elif exp == "A2":
        for yc in A2_Y:
            for xf in A2_X:
                for kt in (3, 7):
                    for rep in range(A2_REPS[yc]):
                        ds = a2_seed(yc, xf, kt, rep)
                        did = f"A2-{yc}-X{xf[0].upper()}-KT{kt}-r{rep}"
                        arms = ("F1", "FG", "YO") if xf != "gaussian" else ("F1", "YO")
                        for arm in arms:
                            for t in INITS:
                                out.append(_job("A2", f"{did}-{arm}-t{t}", did, ds, t, series=f"{yc}-{xf}",
                                                ycond=yc, k_true=kt, rep=rep, k=kt, arm=arm, mu_on=True,
                                                num_iter=40, family_y=A2_Y[yc]["family_y"],
                                                fit_family_x="gaussian" if arm == "FG" else xf,
                                                estimate_mu=arm != "YO", columns="", fix_x=arm == "YO",
                                                masked=True, clap=False))
    assert len(out) == PLANNED[exp] <= CAPS[exp], (exp, len(out))
    assert len({j["fit_id"] for j in out}) == len(out)
    return out


def data_for(job: dict) -> dict:
    e = job["exp"]
    if e == "A1":
        return a1_data(job["series"], int(job["k_true"]), int(job["rep"]), str(job["mu_on"]) == "True")
    if e == "C2":
        return c2_data(job["series"], int(job["k_true"]), int(job["rep"]))
    if e == "C1":
        return c1_data(job["cell"], int(job["rep"]), str(job["mu_on"]) == "True")
    if e == "B1":
        return b1_data(int(job["k_true"]), int(job["rep"]))
    s = job["series"].split("-")
    return a2_data(s[0], s[1], int(job["k_true"]), int(job["rep"]))


def new_data_seeds() -> set[int]:
    """Seeds that create NEW random data in this design (data seeds of A2 / B1, X seeds of A1 / C1)."""
    s = {a2_seed(y, x, kt, r) for y in A2_Y for x in A2_X for kt in (3, 7) for r in range(A2_REPS[y])}
    s |= {b1_seed(kt, r) for kt in (3, 7) for r in range(10)}
    s |= {x_seed("A1", se, kt, r) for se in ("PB", "BB", "O") for kt in (3, 7) for r in range(10)}
    s |= {x_seed("C1", "A", 9, r) for r in range(10)}
    return s
