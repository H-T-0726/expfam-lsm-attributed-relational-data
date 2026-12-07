"""R1B iteration pilot (P80): is 40 iterations enough for K selection at high K, or are 80 needed?

Specified in reports/formal_r1r3_design_20261207/04_pre_execution_audit.md section 2.4 BEFORE any pilot fit; this
module implements that specification without change.  PILOT seeds only (rep 100, 101): the research datasets
(rep 0..9) are not touched, so the pilot cannot leak into R1B.  formal_r1r3_design.py is not modified.

  data      R1 generator, regime I, X set P (Poisson, d = 15), K_TRUE in {5, 9}, rep in {100, 101}
  arms      P-COR (correct family + mu), P-FG (Gaussian-X + mu)
  K         max(1, K_TRUE - 3) .. K_TRUE + 3 (7 candidates), 2 inits
  fit       80 iterations, state copies after 10, 20, 40; C_Q and C_Lap v2 at 10, 20, 40, 80
  fits      2 x 2 x 2 x 7 x 2 = 112

DECISION RULE (fixed before the pilot): a cell = (K_TRUE, rep, arm), 8 cells.  For each cell and criterion the
selected K is the argmin over the 7 candidates of the 2-init mean (ties within 1e-9 -> smaller K; C_Lap only if all
14 fits of the cell are OK at that state, otherwise 'not evaluable', reported).  If the selected K at iteration 40
equals the selected K at iteration 80 in every evaluable (cell, criterion): R1B v2 (40 iterations) is adopted as the
candidate protocol.  If any differs: a revised protocol v3 with 80 iterations is prepared.  A cell with a failed
fit is not evaluable for either criterion; if fewer than 6 of the 8 cells are evaluable for C_Q the pilot is
inconclusive and no protocol is recommended.
Everything else (gaps, margins, Q trajectories, parameter drift, runtime by K) is descriptive and cannot change the
decision.  Pilot results are not research results and are not reported as evidence about K selection.
"""
from __future__ import annotations

import formal_r1r3_design as r3d
import k_exp2_design as kd

DESIGN_VERSION = "formal-r1b-pilot-p80-v1"
K_TRUE = (5, 9)
REPS = (100, 101)
ARMS = (("P-COR", "correct"), ("P-FG", "gaussian"))
ITER = 80
SNAPSHOTS = (10, 20, 40)
STATES = (10, 20, 40, 80)
CAP = 112
MIN_EVALUABLE_CQ = 6


def manifest() -> list[dict]:
    rows = []
    for k in K_TRUE:
        for rep in REPS:
            ds = r3d.dataset_seed(k, rep)
            for arm, how in ARMS:
                for kk in r3d.candidates(k):
                    for t in r3d.INITS:
                        rows.append({"exp": "R1B", "fit_id": f"P80-I-KT{k}-r{rep}-{arm}-k{kk:02d}-t{t}", "study": "R1",
                                     "regime": "I", "k_true": k, "rep": rep, "k": kk, "d": r3d.D_R1, "xset": "P",
                                     "how": how, "arm": arm, "t": t, "num_iter": ITER, "clap": True,
                                     "data_seed": ds, "init_seed": kd.init_seed(ds, t), "mc_seed": kd.mc_seed(ds, t)})
    return rows
