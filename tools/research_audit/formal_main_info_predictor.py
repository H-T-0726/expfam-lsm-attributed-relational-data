"""Post-hoc DESCRIPTIVE analysis for FORMAL-MAIN B1 / A2: posterior-precision predictor of the Z RMSE.

No MCEM and no fitting.  For each frozen dataset the per-node Fisher/posterior precision at the TRUE parameters
    J_i = I + sum_{c in arm} A_c''(mu_c + f_c^T z_i) / phi_c f_c f_c^T + w^2 sum_{j != i} A_Y''(eta_ij) / phi_Y z_j z_j^T
is formed and the predicted RMSE is sqrt(mean_i tr(J_i^{-1}) / K).  It is a Cramer-Rao / Laplace-type
approximation evaluated at the truth: a description of how much information each arm carries, NOT a causal
decomposition and NOT a pre-registered analysis (written after the results were inspected, 2026-12-07 review).
Also writes the total X information sum_c mean_i A_c'' ||f_c||^2 / phi_c of the columns each arm actually uses,
and the true mu of those columns (B1).

Outputs (write-once, new folder): expfam/results/formal_main_20261207/posthoc_info_predictor_20261207/
    b1_predictor.csv   per dataset x arm (correctly specified arms + YO), with the observed rmse_c_mean
    a2_predictor.csv   per dataset x arm (F1 = correct X family, YO), with the observed rmse_c_mean
    b1_columns.csv     true mu and information of every B1 column (K_TRUE, rep, column, family)
    runinfo.json
"""
from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
import formal_main_design as fm  # noqa: E402

RES = ROOT / "expfam" / "results" / "formal_main_20261207"
OUT = RES / "posthoc_info_predictor_20261207"


def a2fun(fam: str, eta: np.ndarray) -> np.ndarray:
    if fam == "bernoulli":
        p = 1.0 / (1.0 + np.exp(-eta))
        return p * (1.0 - p)
    if fam == "poisson":
        return np.exp(eta)
    return np.ones_like(eta)


def x_info(d: dict, fams: list[str], c: int) -> float:
    phi = fm.SIGMA_G ** 2 if fams[c] == "gaussian" else 1.0
    return float(np.mean(a2fun(fams[c], d["mu"][c] + d["Z"] @ d["F"][c])) * (d["F"][c] @ d["F"][c]) / phi)


def predicted_sd(d: dict, fams: list[str], cols: list[int], w: float, family_y: str, phi_y: float) -> float:
    Z, F, mu = d["Z"], d["F"], d["mu"]
    n, k = Z.shape
    J = np.repeat(np.eye(k)[None], n, 0)
    for c in cols:
        phi = fm.SIGMA_G ** 2 if fams[c] == "gaussian" else 1.0
        a = a2fun(fams[c], mu[c] + Z @ F[c]) / phi
        J += a[:, None, None] * np.outer(F[c], F[c])[None]
    eta = d["w0"] + w * Z @ Z.T
    A = a2fun(family_y, eta) / phi_y
    np.fill_diagonal(A, 0.0)
    J += w ** 2 * np.einsum("ij,ja,jb->iab", A, Z, Z)
    tr = np.array([np.trace(np.linalg.inv(J[i])) for i in range(n)])
    return float(np.sqrt(tr.mean() / k))


def observed(path: Path) -> dict:
    out: dict = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("status", "OK") != "OK" or r["rmse_c_mean"] == "":
                continue
            out.setdefault((r["dataset_id"], r["arm"]), []).append(float(r["rmse_c_mean"]))
    return {key: float(np.mean(v)) for key, v in out.items()}


def write_new(path: Path, rows: list[dict]) -> None:
    with open(path, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=False, exist_ok=False)
    t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    ob = observed(RES / "b1" / "run" / "per_fit.csv")
    b1, cols_rows = [], []
    for kt in (3, 7):
        for rep in range(10):
            d = fm.b1_data(kt, rep)
            ds = f"B1-KT{kt}-r{rep}"
            for c in range(len(fm.B1_FAMS)):
                cols_rows.append(dict(k_true=kt, rep=rep, column=c, family=fm.B1_FAMS[c],
                                      mu_true=float(d["mu"][c]), info=x_info(d, fm.B1_FAMS, c)))
            for arm, (cols, how) in fm.B1_ARMS.items():
                if how != "correct" and arm != "YO":
                    continue
                cs = [] if arm == "YO" else list(cols)
                b1.append(dict(k_true=kt, rep=rep, dataset_id=ds, arm=arm,
                               x_info_total=sum(x_info(d, fm.B1_FAMS, c) for c in cs),
                               mu_true_mean=float(np.mean(d["mu"][cs])) if cs else float("nan"),
                               pred_sd=predicted_sd(d, fm.B1_FAMS, cs, 1.0, "bernoulli", 1.0),
                               obs_rmse=ob.get((ds, arm), float("nan"))))
    if any(np.isnan(r["obs_rmse"]) for r in b1):
        raise SystemExit("B1 dataset_id / arm did not match per_fit.csv")

    oa = observed(RES / "a2" / "run" / "per_fit.csv")
    a2 = []
    for yc, cfg in fm.A2_Y.items():
        phi_y = (cfg["sigma_y"] ** 2) if cfg["family_y"] == "gaussian" else 1.0
        for xf in fm.A2_X:
            for kt in (3, 7):
                for rep in range(fm.A2_REPS[yc]):
                    d = fm.a2_data(yc, xf, kt, rep)
                    ds = f"A2-{yc}-X{xf[0].upper()}-KT{kt}-r{rep}"
                    fams = [xf] * d["F"].shape[0]
                    for arm, cs in (("F1", list(range(d["F"].shape[0]))), ("YO", [])):
                        a2.append(dict(ycond=yc, x_family=xf, k_true=kt, rep=rep, dataset_id=ds, arm=arm,
                                       pred_sd=predicted_sd(d, fams, cs, cfg["w"], cfg["family_y"], phi_y),
                                       obs_rmse=oa.get((ds, arm), float("nan"))))
    if any(np.isnan(r["obs_rmse"]) for r in a2):
        raise SystemExit("A2 dataset_id / arm did not match per_fit.csv")

    write_new(OUT / "b1_predictor.csv", b1)
    write_new(OUT / "a2_predictor.csv", a2)
    write_new(OUT / "b1_columns.csv", cols_rows)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    info = dict(kind="post-hoc descriptive analysis (no MCEM, true parameters, frozen data)",
                script="tools/research_audit/formal_main_info_predictor.py", started=t0,
                finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), git_head=git("rev-parse", "HEAD"),
                git_dirty=git("status", "--porcelain", "--", "tools", "expfam/src") != "",
                python=platform.python_version(), numpy=np.__version__,
                inputs=["b1/run/per_fit.csv", "a2/run/per_fit.csv", "formal_main_design.b1_data / a2_data"])
    (OUT / "runinfo.json").write_text(json.dumps(info, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
