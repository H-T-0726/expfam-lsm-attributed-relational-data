"""AF9: write the deliverable-named views requested in the AF9 instruction.

Pure re-shaping of CSVs already written by run_af9_refit_validation.py --collect main (no new numbers):
  main/z_recovery.csv          <- final_models.csv (Z-recovery columns)
  main/heldout_prediction.csv  <- final_models.csv (test-X and held-out-Y columns)
  main/candidate_scores.csv    <- family_selection.csv (hard_q Q scores) + candidate_scores_validation.csv
                                  (D validation log predictive, summed over the 3 folds)
  main/runinfo.json            <- runinfo_shard{i}of6.json merged, with sha256 of every main CSV
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SD = ROOT / "expfam" / "results" / "auto_family_z_recovery" / "af9_refit_validation_20261201" / "main"
KEY = ["stage", "cell", "replicate", "r", "regime", "data_seed", "model_seed"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    fm = pd.read_csv(SD / "final_models.csv")
    base = KEY + ["method", "status", "assignment", "n_correct_count", "mode_status", "reused_from"]
    fm[base + ["rmse_Z", "rmse_Z_last", "rmse_Z_mean5", "gram_corr"]].to_csv(SD / "z_recovery.csv", index=False)
    hp = [c for c in fm.columns if c.startswith("testx_") or c.startswith("y_test_")]
    fm[base + hp].to_csv(SD / "heldout_prediction.csv", index=False)

    fs = pd.read_csv(SD / "family_selection.csv")
    rows = []
    for m in ("hard_q", "refit_val"):
        sub = fs[fs.method == m]
        for cand, col in (("poisson", "score_poisson"), ("cmp_nu2p0", "score_cmp_nu2p0")):
            t = sub[KEY + ["column", "true_model", "method", "status"]].copy()
            t["candidate"] = cand
            t["score"] = sub[col].to_numpy()
            t["score_type"] = ("Q_j(m) on observed rows at the final exploration state (Hard-Q)" if m == "hard_q"
                               else "validation log predictive summed over 3 folds (D)")
            t["selected"] = sub["selected"].to_numpy()
            rows.append(t)
    pd.concat(rows, ignore_index=True).to_csv(SD / "candidate_scores.csv", index=False)

    shards = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SD.glob("runinfo_shard*of6.json"))]
    heads = sorted({s["git_head"] for s in shards})
    info = {
        "experiment": "AF9 main",
        "protocol_sha256": sorted({s["protocol_sha256"] for s in shards}),
        "git_head": heads,
        "git_branch": sorted({s["git_branch"] for s in shards}),
        "tracked_dirty_any": any(s["tracked_dirty"] for s in shards),
        "started_utc_min": min(s["started_utc"] for s in shards),
        "finished_utc_max": max(s["finished_utc"] for s in shards),
        "python": sorted({s["python"] for s in shards}),
        "numpy": sorted({s["numpy"] for s in shards}),
        "scipy": sorted({s["scipy"] for s in shards}),
        "platform": sorted({s["platform"] for s in shards}),
        "omp_num_threads": sorted({str(s["omp_num_threads"]) for s in shards}),
        "requirements_sha256": sorted({s["requirements_sha256"] for s in shards}),
        "shards": [{"shard": s["shard"], "n_cells": len(s["cells"])} for s in shards],
        "collect_summary": json.loads((SD / "collect_summary.json").read_text(encoding="utf-8")),
        "csv_sha256": {p.name: sha(p) for p in sorted(SD.glob("*.csv"))},
        "state_root_outside_repo": "D:/tento/kennkyu_artifacts/af9_refit_validation_20261201",
    }
    (SD / "runinfo.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote z_recovery.csv, heldout_prediction.csv, candidate_scores.csv, runinfo.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
