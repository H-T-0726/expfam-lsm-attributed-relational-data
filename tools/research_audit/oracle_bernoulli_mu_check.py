"""Post-hoc check (no MCEM): is the Bernoulli mu_hat error of MUX arm B reproduced by a logistic regression that
uses the TRUE Z?  For every BB dataset of MUX (P1) and MUX-R2 (P2) and every column c, fit by BFGS

    x_ic ~ Bernoulli(sigmoid(a_c + b_c^T z_i)),   z_i = true latent position (oracle)

and compare a_c - mu_c with the MCEM estimate mu_hat_c - mu_c (inits averaged).  Exploratory, post-hoc.

usage: python oracle_bernoulli_mu_check.py RESULTS_DIR OUT_DIR      (OUT_DIR is created, write-once)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
import mu_x_design as mx  # noqa: E402
import mu_x_design_r2 as mx2  # noqa: E402


def logistic_mle(x: np.ndarray, Zt: np.ndarray) -> np.ndarray:
    def nll(b):
        e = Zt @ b
        return float(np.sum(np.logaddexp(0.0, e) - x * e))

    def grad(b):
        e = Zt @ b
        return Zt.T @ (1.0 / (1.0 + np.exp(-e)) - x)
    return minimize(nll, np.zeros(Zt.shape[1]), jac=grad, method="BFGS").x


def parse_mu(s: str) -> np.ndarray:
    return np.array(json.loads(s) if s.startswith("[") else [float(v) for v in s.split(";")], float)


def main(res: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    rows, mc, orc = [], [], []
    for phase, sub, mod in (("P1", "mux", mx), ("P2", "mux_r2", mx2)):
        fits: dict = {}
        with open(res / sub / "run" / "per_fit.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["series"] == "BB" and r["arm"] == "B" and r["status"] == "OK":
                    fits.setdefault((int(r["k_true"]), int(r["rep"]), r["dataset_id"]), []).append(parse_mu(r["mu_hat"]))
        for (kt, rep, did), mus in sorted(fits.items()):
            d = mod.generate("BB", kt, rep, mod.calibration(kt))
            Zt = np.hstack([np.ones((d["X"].shape[0], 1)), d["Z"]])
            mu_hat = np.mean(mus, axis=0)
            for c in range(d["X"].shape[1]):
                a = logistic_mle(d["X"][:, c], Zt)[0]
                rows.append(dict(phase=phase, dataset_id=did, k_true=kt, column=c, mu_true=d["mu"][c],
                                 n_ones=int(d["X"][:, c].sum()), mcem_err=mu_hat[c] - d["mu"][c],
                                 oracle_err=a - d["mu"][c], n_inits=len(mus)))
                mc.append(mu_hat[c] - d["mu"][c])
                orc.append(a - d["mu"][c])
    with open(out / "oracle_bernoulli_mu.csv", "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mc, orc = np.array(mc), np.array(orc)
    by_mu = {}
    for m in sorted({r["mu_true"] for r in rows}):
        sel = [r for r in rows if r["mu_true"] == m]
        by_mu[f"{m:.3f}"] = dict(n=len(sel), mean_n_ones=float(np.mean([r["n_ones"] for r in sel])),
                                 mean_mcem_err=float(np.mean([r["mcem_err"] for r in sel])),
                                 mean_oracle_err=float(np.mean([r["oracle_err"] for r in sel])))
    summ = dict(n_cells=len(rows), corr_mcem_oracle=float(np.corrcoef(mc, orc)[0, 1]),
                rmse_mcem=float(np.sqrt(np.mean(mc ** 2))), rmse_oracle=float(np.sqrt(np.mean(orc ** 2))),
                by_true_mu=by_mu,
                note="post-hoc, exploratory; the oracle uses the true Z, so it isolates finite-sample logistic "
                     "MLE error from the MCEM / Z-uncertainty part only approximately")
    with open(out / "summary.json", "x") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps({k: v for k, v in summ.items() if k != "by_true_mu"}, indent=1))
    for m, v in by_mu.items():
        print(m, v)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
