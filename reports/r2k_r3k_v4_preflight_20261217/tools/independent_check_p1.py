"""Independent consistency check of the P1 technical pilot outputs (NOT a research result).
Checks, without reusing the session code: (1) the 8 rows exist once each and match the P1 job list (fit_id, seeds);
(2) no P1 data seed is a research data seed; (3) each state NPZ exists, its SHA-256 equals the row's state_sha256,
it is finite and has the expected shapes (Z_samples n x K x L, F d x K, 40 q values); (4) the data hashes recomputed
here from the design's data function equal the row's x_hash / y_hash; (5) every C_Lap_status_* is recorded.
usage (repository root): python reports/r2k_r3k_v4_preflight_20261217/tools/independent_check_p1.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REP = ROOT / "reports/r2k_r3k_v4_preflight_20261217"
sys.path.insert(0, str(ROOT / "tools/research_audit"))
sys.path.insert(0, str(REP / "tools"))
import p1_stress  # noqa: E402
import run_formal_r2k_r3k_v4 as v4  # noqa: E402

D = v4.D


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    run = p1_stress.OUT
    rows = pd.read_csv(run / "per_fit.csv")
    jobs = {j["fit_id"]: j for j in p1_stress.p1_jobs()}
    research = {int(j["data_seed"]) for j in v4.jobs()} | D.new_data_seeds()
    out = {"rows": len(rows), "unique_fit_ids": int(rows.fit_id.nunique()),
           "fit_ids_match_jobs": sorted(rows.fit_id) == sorted(jobs),
           "seed_overlap_with_research": sorted({int(s) for s in rows.data_seed} & research), "per_fit": []}
    for _, r in rows.iterrows():
        j = jobs[r.fit_id]
        rec = {"fit_id": r.fit_id, "status": r.status,
               "seeds_match": all(int(r[c]) == int(j[c]) for c in ("data_seed", "init_seed", "mc_seed"))}
        d = D.job_data(j)
        rec["x_hash_match"] = D.kd.array_hash(d["X"]) == r.x_hash
        rec["y_hash_match"] = D.kd.array_hash(d["Y"]) == r.y_hash
        sp = run / "states" / str(r.state_file)
        rec["state_exists"] = sp.exists()
        if sp.exists():
            rec["state_sha_match"] = sha(sp) == r.state_sha256
            z = np.load(sp)
            n, k, dd = int(j["n"]), int(j["k"]), int(j["d"])
            rec["shapes_ok"] = (z["Z_samples"].shape[:2] == (n, k) and z["F"].shape == (dd, k)
                                and len(z["q_after"]) == int(j["num_iter"]))
            rec["all_finite"] = bool(all(np.isfinite(z[a]).all() for a in z.files))
            rec["q_after_monotone_nondecreasing"] = bool(np.all(np.diff(z["q_after"]) >= 0))
        rec["c_lap_status"] = {c: str(r[c]) for c in rows.columns if c.startswith("C_Lap_status")}
        rec["c_lap_values_finite"] = {c: bool(np.isfinite(float(r[c]))) for c in rows.columns
                                      if c.startswith("C_Lap_") and not c.startswith("C_Lap_status")}
        out["per_fit"].append(rec)
    keys = ("seeds_match", "x_hash_match", "y_hash_match", "state_exists", "state_sha_match", "shapes_ok", "all_finite")
    out["all_checks_pass"] = bool(out["fit_ids_match_jobs"] and not out["seed_overlap_with_research"]
                                  and out["rows"] == 8 == out["unique_fit_ids"]
                                  and all(all(p.get(k) for k in keys) for p in out["per_fit"]))
    (REP / "p1_results" / "independent_check_p1.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "per_fit"}, default=str))
    for p in out["per_fit"]:
        print(p["fit_id"], {k: p.get(k) for k in keys + ("q_after_monotone_nondecreasing",)}, p["c_lap_status"])


if __name__ == "__main__":
    main()
