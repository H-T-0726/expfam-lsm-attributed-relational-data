"""POST-HOC (exploratory, written after the frozen C2R agreement check reported 'not all identical').

The frozen analysis plan checks that the iteration-10 state of every C2R fit is bit-identical to the frozen record
(FORMAL-MAIN C2, K-exp2 main, MISSPEC-K).  This script records only the size of the differences; it changes no
frozen output.  Writes analysis/posthoc_c2r_agreement_magnitude.csv (write-once).

Usage: python posthoc_c2r_agreement_magnitude.py [C2R|DIAG]   (default C2R).  For DIAG the frozen-plan analysis
script did not run the agreement check (it is coded for C2R only); this post-hoc run supplies it and writes
analysis/posthoc_diag_agreement_magnitude.csv.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import analyze_formal_robust as a
import formal_robust_design as rd

COLS = (("Q_strict_10", "Q_strict"), ("C_Q_10", "C_Q"), ("w0_10", "w0_hat"), ("w_10", "w_hat"),
        ("C_Lap_10", "C_Lap"))


def main(exp: str = "C2R") -> None:
    df = pd.read_csv(a.OUT / exp.lower() / "run" / "per_fit.csv")
    man = {j["fit_id"]: j for j in rd.manifest(exp)}
    rows = []
    for r in df[df.status == "OK"].itertuples():
        j = man[r.fit_id]
        ref = a._frozen_10(j)
        for ours, theirs in COLS:
            if ref is None or ref.get(theirs) in (None, ""):
                continue
            x, y = float(getattr(r, ours)), float(ref[theirs])
            rows.append({"fit_id": r.fit_id, "frozen_fit_id": ref["fit_id"], "series": j["series"], "arm": j["arm"], "quantity": theirs,
                         "abs_diff": abs(x - y), "rel_diff": abs(x - y) / max(abs(y), 1e-300)})
    d = pd.DataFrame(rows)
    s = (d.groupby(["series", "arm", "quantity"])
         .agg(n=("abs_diff", "size"), n_not_identical=("abs_diff", lambda v: int((v > 0).sum())),
              max_abs_diff=("abs_diff", "max"), max_rel_diff=("rel_diff", "max"))
         .reset_index())
    out = a.AN / f"posthoc_{exp.lower()}_agreement_magnitude.csv"
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    s.to_csv(out, index=False)
    print(s.to_string())
    print("overall max rel diff", float(d.rel_diff.max()), "max abs diff", float(d.abs_diff.max()),
          "not identical", int((d.abs_diff > 0).sum()), "/", len(d), "finite", bool(np.isfinite(d.abs_diff).all()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "C2R")
