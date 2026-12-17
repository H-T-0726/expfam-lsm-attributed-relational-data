"""PROPOSED / DRAFT - FORMAL R2-K / R3-K protocol v4 (plan B: drop every d = 5 cell).  NOT FROZEN, NOT APPROVED.

Intended location if the researcher adopts it: tools/research_audit/ of branch experiment/formal-r2k-r3k-20261211 (next to
run_formal_r2k_r3k_v3.py).  Until then it is run from this reports folder with the r2k3k tools directory on sys.path
(argument --tools <dir>), and only the read-only modes `check` and `show` are available; `freeze` / `execute` refuse.

The ONLY change from protocol v3 (sha256 9141b253...):
    the manifest is the v3 manifest restricted to d != 5 (1,600 of 2,400 fits; every row byte-identical to v3: same
    fit_id, data / init / MC seeds, conditions).  Reason (mathematical, decided before any result): for d = 5 the
    candidate set max(1, K-3)..K+3 contains K_fit > d (520 fits; all K_gen 7, 9 cells and K_fit = 6 of K_gen 3), where
    p_K = K d - K (K-1)/2 is not the dimension of {F modulo O(K)} (that is d(d+1)/2 for K >= d; p_K is even negative,
    -6, at K = 12), F is rotation-unidentified in O(K - d), and the C_Q / C_Lap penalties are outside their derivation.
Unchanged: estimator (run_formal_r2k_r3k.fit_job), C_Q, C_Lap v2, 40 iterations, states 10/20/40, candidates, seeds,
data, selection rule, session (formal_run_session_v3), stop conditions, analysis functions (the analysis drops the
pairs that involve d = 5 and restricts integrity / twins to the v4 manifest; see analyze_formal_r2k_r3k_v4_DRAFT.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

DROP_D = 5
PROTOCOL_VERSION = "r2k-r3k-v4-DRAFT"


def load(tools: Path):
    sys.path.insert(0, str(tools))
    import run_formal_r2k_r3k as rk  # noqa: E402
    import run_formal_r2k_r3k_v3 as v3  # noqa: E402
    return rk, v3


def v4_manifest(rk) -> list[dict]:
    return [j for j in rk.D.manifest() if int(j["d"]) != DROP_D]


def check(rk, v3) -> dict:
    full = rk.D.manifest()
    sub = v4_manifest(rk)
    v3p = json.loads((v3.PDIR / "protocol.json").read_text())
    ids = [j["fit_id"] for j in sub]
    out = {
        "v3_protocol_sha256": rk.rm.sha256_file(v3.PDIR / "protocol.json"),
        "v3_frozen_problems": rk.verify_frozen(v3p, v3.PDIR),
        "v3_approval_exists": (v3.PDIR / "APPROVAL.txt").exists(),
        "run_dir_exists": (rk.OUT / "run").exists(),
        "v3_manifest_regenerated_equals_frozen": rk.rm.manifest_sha(full) == v3p["manifest_sha256"],
        "v4_fits": len(sub), "v4_unique_ids": len(set(ids)),
        "v4_rows_identical_to_v3": all(j in full for j in sub),
        "v4_k_fit_gt_d": sum(int(j["k"]) > int(j["d"]) for j in sub),
        "v4_k_gen_gt_d": sum(int(j["k_true"]) > int(j["d"]) for j in sub),
        "v4_cells": sorted({(j["exp"], j.get("mode") or "-", int(j["n"]), int(j["d"])) for j in sub}),
        "v4_manifest_sha": rk.rm.manifest_sha(sub),
        "dropped_fits": len(full) - len(sub),
    }
    out["ok"] = bool(not out["v3_frozen_problems"] and not out["v3_approval_exists"] and not out["run_dir_exists"]
                     and out["v3_manifest_regenerated_equals_frozen"] and out["v4_fits"] == 1600
                     and out["v4_unique_ids"] == 1600 and out["v4_rows_identical_to_v3"]
                     and out["v4_k_fit_gt_d"] == 0)
    return out


def write_draft(rk, out_dir: Path) -> dict:
    """Write the PROPOSED manifest (+ its hash) into this reports folder only (never into the r2k3k worktree)."""
    sub = v4_manifest(rk)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "manifest_v4_PROPOSED.csv"
    if not p.exists():
        rk.rm.write_csv_new(p, sub, list(dict.fromkeys(k for j in sub for k in j)))
    return {"path": str(p), "sha256_lf": hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "manifest_sha (rm.manifest_sha)": rk.rm.manifest_sha(sub), "rows": len(sub)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "show", "write-draft", "freeze", "execute"])
    ap.add_argument("--tools", required=True, help="tools/research_audit of the r2k3k worktree (read only)")
    a = ap.parse_args()
    if a.mode in ("freeze", "execute"):
        raise SystemExit("DRAFT: v4 is not frozen and not approved.  Freezing needs the researcher's decision to adopt "
                         "plan B, this file committed next to run_formal_r2k_r3k_v3.py, a clean git state and a "
                         "frozen protocol_v4/; execution needs protocol_v4/APPROVAL.txt written by the researcher.")
    rk, v3 = load(Path(a.tools))
    if a.mode == "check":
        print(json.dumps(check(rk, v3), indent=1, default=str))
    elif a.mode == "write-draft":
        print(json.dumps(write_draft(rk, Path(__file__).resolve().parent), indent=1))
    else:
        print(__doc__)
