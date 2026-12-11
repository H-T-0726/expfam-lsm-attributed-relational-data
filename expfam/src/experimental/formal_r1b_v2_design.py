"""R1B protocol v2 (revision of the frozen R1B v1; formal_r1r3_design.py and the v1 protocol are NOT modified).

Change (the only one): 40 MCEM iterations per fit instead of 20, with state copies after iterations 10 and 20.
Primary state = iteration 40.  Data, seeds, cells, candidate grid, arms, estimator, criteria: identical to v1.
Reason (pre-execution audit 2026-12-08, reports/formal_r1r3_design_20261207/04_pre_execution_audit.md):
existing 80-iteration records (FORMAL-ROBUST C2-R) show that the criterion values of over-specified K keep falling
between iterations 10 and 40, more so for the Gaussian-X arm, so a 20-iteration truncation favours small K; and
there is no record at all for K >= 9.  40 iterations also makes R1B directly comparable with R1A (40 iterations).
With 40 iterations the K = K_TRUE fits of R1B are the same jobs as R1A fits (r1a_twin_map): they are still fitted
here (snapshots and C_Lap are needed) and serve as a reproducibility check.
"""
from __future__ import annotations

import formal_r1r3_design as r3d

DESIGN_VERSION = "formal-r1b-v2"
SUPERSEDES = "R1B v1 (formal-r1r3-v1, 20 iterations); v1 is kept unchanged and is not to be executed"
ITER = 40
SNAPSHOTS = (10, 20)
STATES = (10, 20, 40)
PRIMARY = 40
CAP = 3000
ID_PREFIX = "R1B2-"


def manifest() -> list[dict]:
    return [dict(j, fit_id=ID_PREFIX + j["fit_id"][len("R1B-"):], num_iter=ITER, protocol_version="v2")
            for j in r3d.manifest("R1B")]


def r1a_twin_map() -> dict:
    """v2 fit_id -> R1A fit_id for the K = K_TRUE fits (same data, seeds, family specification, 40 iterations)."""
    r1a = {j["fit_id"] for j in r3d.manifest("R1A")}
    out = {}
    for j in manifest():
        if j["k"] == j["k_true"]:
            twin = f"R1A-{j['regime']}-KT{j['k_true']}-r{j['rep']}-{j['arm']}-t{j['t']}"
            if twin in r1a:
                out[j["fit_id"]] = twin
    return out
