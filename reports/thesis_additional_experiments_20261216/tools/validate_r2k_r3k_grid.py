"""Non-experimental configuration check of the R2-K / R3-K grid (no fit, no data generation beyond reading frozen files).

Reads the FROZEN protocol v3 manifest + protocol.json of worktree kennkyu-r2k3k (read only) and the reused R1B v2 base
manifest rows, and writes:
  grid_conditions.csv     one row per (exp, mode, n, d, K_gen, K_fit): fits, K_fit <= d, p_K, p_F, applicability
  grid_summary.json       counts per plan (A: v3 as frozen, B: drop d = 5), seed checks, time / disk estimate
usage: python validate_r2k_r3k_grid.py <r2k3k worktree> <out dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

R2K = Path(sys.argv[1])
OUT = Path(sys.argv[2])
P = R2K / "expfam/results/formal_r2k_r3k_20261211/protocol_v3"


def sha_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def p_k(k: int, d: int) -> int:          # penalty count used by calc_bic_exp / loading_parameter_count
    return k * d - k * (k - 1) // 2


def p_true(k: int, d: int) -> int:       # dimension of {F F^T : F d x k} (rank-min(k,d) PSD d x d), i.e. the
    r = min(k, d)                        # free parameters of F modulo rotation when k > d
    return r * d - r * (r - 1) // 2


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    proto = json.loads((P / "protocol.json").read_text())
    m = pd.read_csv(P / "manifest.csv")
    m["mode"] = m["mode"].fillna("-")
    m["k_fit_le_d"] = m.k <= m.d
    m["k_gen_le_d"] = m.k_true <= m.d
    g = (m.groupby(["exp", "mode", "n", "d", "k_true", "k"]).agg(fits=("fit_id", "size"), reps=("rep", "nunique"),
                                                               inits=("t", "nunique")).reset_index())
    g["k_fit_le_d"] = g.k <= g.d
    g["p_K_used"] = [p_k(k, d) for k, d in zip(g.k, g.d)]
    g["p_true_rank_min"] = [p_true(k, d) for k, d in zip(g.k, g.d)]
    g["p_K_valid"] = g.p_K_used == g.p_true_rank_min
    g["applicable"] = g.k_fit_le_d & (g.k_true <= g.d)
    # a (K_gen, cell) is selectable only if EVERY candidate K_fit is applicable
    cell = g.groupby(["exp", "mode", "n", "d", "k_true"]).agg(all_candidates_ok=("applicable", "all"),
                                                             fits=("fits", "sum")).reset_index()
    g = g.merge(cell[["exp", "mode", "n", "d", "k_true", "all_candidates_ok"]])
    g.to_csv(OUT / "grid_conditions.csv", index=False)

    planB = m[m.d != 5]
    seeds = m[["data_seed"]].assign(key=m.exp + m["mode"] + m.n.astype(str) + m.d.astype(str) + m.k_true.astype(str)
                                    + m.rep.astype(str))
    rep = {
        "protocol_sha256_raw": hashlib.sha256((P / "protocol.json").read_bytes()).hexdigest(),
        "manifest_file_sha256_lf": sha_lf(P / "manifest.csv"), "support_file_sha256_lf_in_protocol": proto["support_files_sha256_lf"]["manifest.csv"], "manifest_job_sha_in_protocol (rm.manifest_sha of the job dicts, other convention)": proto["manifest_sha256"],
        "protocol_version": proto["protocol_version"], "approval_present": (P / "APPROVAL.txt").exists(),
        "run_dir_present": (P.parent / "run").exists(),
        "fits_total": len(m), "unique_fit_ids": int(m.fit_id.nunique()),
        "fits_by_cell": m.groupby(["exp", "mode", "n", "d"]).size().rename("fits").reset_index().to_dict("records"),
        "fits_k_fit_gt_d": int((~m.k_fit_le_d).sum()),
        "fits_k_fit_gt_d_by_k_gen": m[~m.k_fit_le_d].groupby("k_true").size().to_dict(),
        "fits_k_gen_gt_d": int((~m.k_gen_le_d).sum()),
        "cells_with_any_k_fit_gt_d": cell[~cell.all_candidates_ok][["exp", "mode", "n", "d", "k_true", "fits"]]
        .to_dict("records"),
        "planA_fits": len(m), "planB_fits": len(planB), "planB_k_fit_gt_d": int((planB.k > planB.d).sum()),
        "planB_min_d_minus_max_k": int((planB.d - planB.k).min()),
        "planB_cells": planB.groupby(["exp", "mode", "n", "d"]).size().rename("fits").reset_index().to_dict("records"),
        "seed_checks": {
            "fit_id_unique": bool(m.fit_id.is_unique),
            "init_mc_seed_pairs_unique_per_fit_key": bool(not m.duplicated(["init_seed", "mc_seed", "k", "exp", "mode",
                                                                             "n", "d"]).any()),
            "data_seed_one_per_dataset": bool(seeds.groupby("key").data_seed.nunique().max() == 1),
            "datasets": int(seeds.key.nunique()),
            "data_seed_shared_across_datasets": int(seeds.drop_duplicates().groupby("data_seed").key.nunique().gt(1)
                                                    .sum()),
        },
        "candidate_rule": proto.get("candidate_rule"), "n_list": proto.get("n_list"), "d_list": proto.get("d_list"),
        "k_true": proto.get("k_true"), "modes": proto.get("modes"), "kappa": proto.get("kappa"),
        "density": proto.get("density"), "num_iter": proto.get("num_iter"), "reps": proto.get("reps"),
        "inits": proto.get("inits"), "workers": proto.get("workers"),
    }
    with open(OUT / "grid_summary.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: rep[k] for k in ("fits_total", "fits_k_fit_gt_d", "fits_k_fit_gt_d_by_k_gen", "fits_k_gen_gt_d",
                                          "planB_fits", "planB_k_fit_gt_d", "planB_min_d_minus_max_k", "seed_checks",
                                          "approval_present", "run_dir_present")}, default=str))


if __name__ == "__main__":
    main()
