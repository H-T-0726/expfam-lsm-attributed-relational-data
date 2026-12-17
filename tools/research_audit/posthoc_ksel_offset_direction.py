"""KSEL-C post-hoc (NOT pre-registered, descriptive): is the latent offset carried by one near-constant direction?

Rotation-invariant per fit, from the MC-mean Z of the saved NPZ:
  u            = zbar / |zbar|                       (direction of the node mean)
  snr_offset   = mean_i(z_i.u) / sd_i(z_i.u)          (large => z along u is close to a constant shift)
  var_share_u  = var_i(z_i.u) / sum of the variances  (how much of the node-to-node structure lives along u)
  eta_from_u   = rms over columns of F_hat u * mean_i(z_i.u)  (part of the implied intercept carried by u)
Writes OUT/posthoc_offset_direction/{per_fit.csv, summary.csv} (write-once).
usage: python posthoc_ksel_offset_direction.py OUT
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(out: Path):
    rows = list(csv.DictReader(open(out / "run" / "per_fit.csv", newline="")))
    res = []
    for r in rows:
        s = np.load(out / "run" / "states" / r["state_file"])
        Z = s["Z_samples"].mean(2)
        zb = Z.mean(0)
        u = zb / np.linalg.norm(zb)
        p = Z @ u
        res.append({"fit_id": r["fit_id"], "series": r["series"], "k_true": r["k_true"], "k": r["k"],
                    "arm": r["arm"], "t": r["t"], "snr_offset": p.mean() / p.std(),
                    "var_share_u": p.var() / Z.var(0).sum(),
                    "eta_from_u_rms": float(np.sqrt(np.mean((np.asarray(s["F"]) @ u * p.mean()) ** 2)))})
    o = out / "posthoc_offset_direction"
    o.mkdir(exist_ok=False)
    with open(o / "per_fit.csv", "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    g = defaultdict(list)
    for x in res:
        kt, k = int(x["k_true"]), int(x["k"])
        pos = "K_TRUE" if k == kt else ("K_max" if k == max((4, 9)[kt == 7], k) else "K_min")
        g[(x["arm"], x["series"], pos)].append(x)
    with open(o / "summary.csv", "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "series", "candidate", "n_fits", "snr_offset_median", "var_share_u_median",
                    "eta_from_u_rms_median"])
        for key in sorted(g):
            v = g[key]
            w.writerow([*key, len(v)] + [float(np.median([x[c] for x in v]))
                                          for c in ("snr_offset", "var_share_u", "eta_from_u_rms")])
    print(open(o / "summary.csv").read())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
