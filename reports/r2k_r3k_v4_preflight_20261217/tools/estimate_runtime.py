"""Runtime re-estimate for the 1,600-fit v4 run (technical planning only; DERIVED from measured runtimes).
T(cell, K) = median R1B v2 runtime at K (n 150, d 15, 8 workers, 2,940 OK fits) x r_cell, summed over the frozen
manifest counts; wall = CPU-seconds / 8 + one longest fit (tail).  r_cell ranges (low, high) and their sources are
written to runtime_estimate.json.  usage (repository root): python .../tools/estimate_runtime.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REP = ROOT / "reports/r2k_r3k_v4_preflight_20261217"
sys.path.insert(0, str(ROOT / "tools/research_audit"))
import run_formal_r2k_r3k_v4 as v4  # noqa: E402

r1b = pd.read_csv(ROOT / "expfam/results/formal_r1r3_20261207/r1b_v2/run/per_fit.csv")
med = r1b.groupby("k").runtime_s.median()
p1 = pd.read_csv(REP / "p1_results/run_p1/per_fit.csv").runtime_s.median()
p0 = pd.read_csv(ROOT / "expfam/results/formal_r2k_r3k_20261211/pilot_v4/pilot.csv").runtime_s.median()
old = pd.read_csv(ROOT / "expfam/results/formal_r2k_r3k_20261211/pilot/smoke.csv").set_index("fit_id").runtime_s
old_n300_k12 = old["PILOT-timing-R2K-n300-KT9-r100-k12-t0"]
old_n75_k12 = old["PILOT-timing-R2K-n075-KT9-r100-k12-t0"]
old_n300_k3 = old["PILOT-timing-R2K-n300-KT3-r100-k03-t0"]
contention = p1 / old_n300_k12        # same condition: 8 identical heavy fits vs the Dec-11 mixed pilot
R = {
    "R2K_n300_d15": (old_n300_k3 * contention / med[3], p1 / med[12],
                     "low: Dec-11 n300 K3 timing x contention factor / R1B K3; high: P1 n300 K12 / R1B K12"),
    "R2K_n75_d15": (old_n75_k12 / med[12], old_n75_k12 * contention / med[12],
                    "low: Dec-11 n75 K12 timing / R1B K12 (protocol's 0.31); high: same x contention factor"),
    "R3KA_n150_d60": (p0 * contention / med[12], 2.0,
                      "low: P0 d60 K12 (2 concurrent) x contention factor / R1B K12; high: protocol's upper 2.0"),
}
R["R3KB_n150_d60"] = R["R3KA_n150_d60"]
jobs = pd.DataFrame(v4.jobs())
jobs["cell"] = jobs.exp + jobs["mode"] + "_n" + jobs.n.astype(str) + "_d" + jobs.d.astype(str)
out = {"r1b_v2_median_runtime_s_by_k": med.round(1).to_dict(), "p1_median_s": float(p1), "p0_median_s": float(p0),
       "dec11_n300_k12_s": float(old_n300_k12), "contention_factor_p1_over_dec11": round(float(contention), 3),
       "cells": {}}
tot = [0.0, 0.0]
for cell, g in jobs.groupby("cell"):
    lo, hi, src = R[cell]
    base = float(sum(med[int(k)] for k in g.k))
    c = (base * lo, base * hi)
    tot[0] += c[0]
    tot[1] += c[1]
    out["cells"][cell] = {"n_fits": int(len(g)), "r_low": round(float(lo), 3), "r_high": round(float(hi), 3),
                          "source": src, "cpu_h_low": round(c[0] / 3600, 1), "cpu_h_high": round(c[1] / 3600, 1)}
tail_h = float(p1) / 3600
out["total_cpu_h"] = [round(tot[0] / 3600, 1), round(tot[1] / 3600, 1)]
out["wall_h_8_workers"] = [round(tot[0] / 3600 / 8 + tail_h, 1), round(tot[1] / 3600 / 8 + tail_h, 1)]
out["protocol_estimate"] = {"cpu_h": [222, 292], "wall_h_8_workers": [28, 37]}
out["first_40_fits_n300_k11_12_wall_h"] = round(float(
    sum(med[int(k)] for k in jobs[(jobs.n == 300) & (jobs.k >= 11)].k)) * R["R2K_n300_d15"][1] / 3600 / 8, 1)
(REP / "p1_results/runtime_estimate.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
