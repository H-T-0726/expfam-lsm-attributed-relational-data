"""EXPLORATORY (not pre-specified; written after C2 results were seen).

Question: under the no-mu restricted model with a wrong X family, K is selected as
K_TRUE + 1 in every dataset (frozen MISSPEC-K). Does the extra latent dimension carry a
constant node offset that stands in for the missing column intercept?

Statistic per fit (state at k = K_TRUE + 1): s = m^T C^{-1} m, where m and C are the
mean vector and covariance over nodes of the posterior-mean Z. s is ~0 for a centred
cloud and large when some direction has a non-zero common offset. Also records the
fitted mu_hat (formal fits) summarised over columns.

Inputs: frozen NPZ states (off-repo backups, sha256 recorded in their per_fit.csv) and
FORMAL-MAIN C2 states. No new fits. Output (write-once):
formal_main_20261207/c2/exploratory/offset_dim.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "expfam" / "results" / "formal_main_20261207" / "c2" / "exploratory"
BK = Path("C:/Users/tento/research_backups/npz_misspec_k_20261203")
C2S = ROOT / "expfam" / "results" / "formal_main_20261207" / "c2" / "run" / "states"

SETS = {
    ("no_mu_frozen", "A", "wrong_W1"): BK / "misspec_k_wrong_arms/states/MK-W1-A-a-KT{kt}-r{r}-k{k:02d}-t{t}.npz",
    ("no_mu_frozen", "C", "wrong_W3"): BK / "misspec_k_wrong_arms/states/MK-W3-C-a-KT{kt}-r{r}-k{k:02d}-t{t}.npz",
    ("no_mu_frozen", "A", "correct"): BK / "kexp2_main/states/A-a-KT{kt}-r{r}-k{k:02d}-t{t}.npz",
    ("formal", "A", "wrong_W1"): C2S / "C2-A-a-KT{kt}-r{r}-A-W1-k{k:02d}-t{t}.npz",
    ("formal", "C", "wrong_W3"): C2S / "C2-C-a-KT{kt}-r{r}-C-W3-k{k:02d}-t{t}.npz",
    ("formal", "A", "correct"): C2S / "C2-A-a-KT{kt}-r{r}-A-COR-k{k:02d}-t{t}.npz",
    ("formal", "C", "correct"): C2S / "C2-C-a-KT{kt}-r{r}-C-COR-k{k:02d}-t{t}.npz",
}


def stat(p: Path):
    f = np.load(p)
    Z = f["Z_mean"] if "Z_mean" in f.files else f["Z_samples"].mean(-1)
    m = Z.mean(0)
    s = float(m @ np.linalg.solve(np.cov(Z.T), m))
    mu = f["mu"] if "mu" in f.files else None
    return s, (float(np.mean(mu)) if mu is not None else float("nan"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "offset_dim.csv"
    rows = []
    for (model, series, arm), pat in SETS.items():
        for kt in (3, 7):
            for r in range(10):
                for t in (0, 1):
                    p = Path(str(pat).format(kt=kt, r=r, k=kt + 1, t=t))
                    if not p.exists():
                        continue
                    s, mu = stat(p)
                    rows.append({"model": model, "series": series, "arm": arm, "k_true": kt, "rep": r, "t": t,
                                 "k": kt + 1, "offset_stat": s, "mu_hat_colmean": mu, "state": p.name})
    with open(path, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows))
    import pandas as pd
    df = pd.DataFrame(rows)
    print(df.groupby(["model", "series", "arm", "k_true"]).agg(n=("offset_stat", "size"),
                                                               median=("offset_stat", "median"),
                                                               max=("offset_stat", "max"),
                                                               mu_hat=("mu_hat_colmean", "median")))


if __name__ == "__main__":
    main()
