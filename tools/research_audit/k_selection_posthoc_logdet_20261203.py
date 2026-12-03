"""POST-HOC, descriptive only (planned after the G and H results were seen; no test, not confirmatory).

For K = 8 -> 9 it splits, per dataset, the recorded quantities of the committed per_fit.csv files of G and H
(no fit, no criterion evaluation):

  dlogdet  = ln|H(K=9)| - ln|H(K=8)|            (v2_logdet at the primary mode, 2-init mean)
  mean_ln_lambda_new = dlogdet / n               (average log posterior precision added per node by the 9th direction,
                                                  Gaussian approximation; = ln(2 pi e) - 2 dH_Lap / n)
  two_dH_Lap = n (1 + ln 2 pi) - dlogdet         (increase of 2 x Laplace posterior entropy, the extra penalty in C_Q)
  dC_Q, dC_v2 = C(9) - C(8)                      (2-init means)
  dC_Q_minus_dC_v2                               (compare with two_dH_Lap: C_Q - C_Lap = 2 H_Lap + residual)

Usage: python tools/research_audit/k_selection_posthoc_logdet_20261203.py --out <csv>
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

KS = Path("expfam/results/k_selection")
SRC = [("G", KS / "k_confirmation_G_main_20261202/run/per_fit.csv", "cell", 150),
       ("H", KS / "k_nd_sensitivity_H_main_20261203/run/per_fit.csv", "cond", None)]
LN2PIE = 1 + math.log(2 * math.pi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    rows = []
    for study, path, gk, n_fixed in SRC:
        acc = defaultdict(lambda: defaultdict(list))
        meta = {}
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r["k_true"]) != 9 or int(r["k"]) not in (8, 9):
                    continue
                if r.get("status") != "OK" or r.get("v2_status") != "OK":
                    continue
                n = n_fixed or int(r["n"])
                meta[r["dataset_id"]] = (r[gk], n)
                acc[r["dataset_id"]][int(r["k"])].append(
                    (float(r["v2_logdet"]), float(r["C_Q"]), float(r["v2_C_Lap"])))
        for did, kd in sorted(acc.items()):
            if len(kd[8]) != 2 or len(kd[9]) != 2:
                continue
            grp, n = meta[did]
            m = {k: [sum(x[i] for x in kd[k]) / 2 for i in range(3)] for k in (8, 9)}
            dlog = m[9][0] - m[8][0]
            rows.append(dict(study=study, group=grp, dataset_id=did, n=n, dlogdet=dlog,
                             mean_ln_lambda_new=dlog / n, two_dH_Lap=n * LN2PIE - dlog,
                             dC_Q=m[9][1] - m[8][1], dC_v2=m[9][2] - m[8][2],
                             dC_Q_minus_dC_v2=(m[9][1] - m[8][1]) - (m[9][2] - m[8][2])))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summ = []
    for grp in dict.fromkeys(r["group"] for r in rows):
        g = [r for r in rows if r["group"] == grp]
        summ.append(dict(group=grp, n=g[0]["n"], datasets=len(g),
                         median_mean_ln_lambda_new=st.median(r["mean_ln_lambda_new"] for r in g),
                         median_lambda_geo=math.exp(st.median(r["mean_ln_lambda_new"] for r in g)),
                         ln_2pie=LN2PIE + 0.0,
                         median_two_dH_Lap=st.median(r["two_dH_Lap"] for r in g),
                         median_dC_Q_minus_dC_v2=st.median(r["dC_Q_minus_dC_v2"] for r in g),
                         median_dC_Q=st.median(r["dC_Q"] for r in g), median_dC_v2=st.median(r["dC_v2"] for r in g)))
    so = out.with_name(out.stem + "_summary.csv")
    with open(so, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summ)
    for s in summ:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})


if __name__ == "__main__":
    main()
