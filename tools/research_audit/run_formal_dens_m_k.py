"""Runner of FORMAL DENS-M K selection (M005: density 0.05, I_Y 8, lambda_x 2).  Design: formal_dens_m_k_design.py.

modes   check              reuse / data identity checks, counts; no fit, writes nothing
        freeze             protocol/{protocol.json, manifest.csv, preflight.json, z_twin_map.csv}; refuses unless
                           every check passes (the protocol directory is created only after the checks)
        execute [--resume] REFUSES unless protocol/APPROVAL.txt names the protocol SHA-256 and contains
                           'APPROVED-BY-RESEARCHER' (written by the researcher, not by an agent)
Fits: run_formal_dens_bal.fit_job (unchanged; the DENS / BAL K path: states 10 / 20 / 40, C_Q and C_Lap v2) with the
data of DENS / BAL condition M005 (X set P, lambda 2).  Session: formal_run_session_v3 (R2-K / R3-K v3 resume fix).
Neither the DENS / BAL code nor its results are modified; they are read and hash-checked.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import formal_run_session_v3 as sv3  # noqa: E402
import run_formal_dens_bal as dbal  # noqa: E402

rk, rr3, rm, r3d, kd, fmod = dbal.rk, dbal.rr3, dbal.rm, dbal.r3d, dbal.kd, dbal.fmod
DB = dbal.DB
import formal_dens_m_k_design as DM  # noqa: E402

ROOT = dbal.ROOT
OUT = ROOT / "expfam" / "results" / "formal_dens_m_k_20261214"
PDIR = OUT / "protocol"
PROTOCOL_VERSION = "dens-m-k-v1"
N_WORKERS = dbal.N_WORKERS
APPROVAL_LINE = dbal.APPROVAL_LINE
OWN_CODE = sorted(set(dbal.OWN_CODE) | {"expfam/src/experimental/formal_dens_m_k_design.py",
                                        "tools/research_audit/run_formal_dens_m_k.py",
                                        "tools/research_audit/formal_run_session_v3.py"})
ANALYSIS_CODE = ["tools/research_audit/analyze_formal_r1r3.py", "tools/research_audit/analyze_formal_r2k_r3k.py",
                 "tools/research_audit/analyze_cq_underselection.py", "tools/research_audit/analyze_formal_dens_m_k.py"]
SUPPORT_FILES = ("manifest.csv", "preflight.json", "z_twin_map.csv")
FIELDS = dbal.FIELDS
DBAL_ROOT = ROOT.parent / "kennkyu-dbal"          # where DENS / BAL was executed (checked if present)
REUSED_PRIMARY = {  # path -> (result commit, reported LF SHA-256, original run root)
    "expfam/results/formal_dens_bal_20261212/run/per_fit.csv":
        ("8cbdbd6", "632e7636628fa9e9d700fac6f80c2dc8be55a2b3164a36a77f21babc69eacb02", DBAL_ROOT),
    "expfam/results/formal_dens_bal_20261212/protocol/protocol.json": ("4cae519", None, DBAL_ROOT),
    "expfam/results/formal_dens_bal_20261212/protocol/preflight.json": ("4cae519", None, DBAL_ROOT),
    "expfam/results/formal_dens_bal_20261212/protocol/information_pre_fit.csv": ("4cae519", None, DBAL_ROOT),
    "expfam/results/formal_r1r3_20261207/r1b_v2/run/per_fit.csv":
        ("caf5d55", "a510c3f799f691575f4e77867cb16ff95fa67b3d4d31cfe434e749c4f53dd9a6", rk.ORIGINAL_RUN_ROOT),
}
NOT_IN_PLAN = {
    "cell": "M050-X2 P-COR K selection (density 0.5, I_Y 8, lambda_x 2), K_TRUE 3 / 7 / 9",
    "fits": 400, "cpu_hours_estimate": 42.3, "wall_hours_estimate_8_workers": 5.3, "npz_gb_estimate": 0.16,
    "estimate_basis": "median runtime per candidate of the DENS / BAL Y8-X2 K fits x (M050 / Y8 P-COR Z-fit runtime ratio)",
    "what_it_adds": "a third density at the same mean I_Y (0.05 / 0.2 / 0.5): whether the M005 vs Y8 difference is a "
                    "monotone density effect or specific to sparse graphs.  DENS / BAL Z: M050 and Y8 gave nearly the "
                    "same RMSE (P-COR K_TRUE 9: 0.350 vs 0.353) and Y8-X2 C_Lap was 10 / 10 / 10",
    "status": "NOT authorised (researcher, 2026-12-14: show necessity and cost; do not extend the scale)"}
ANALYSIS_PLAN = {
    "unit": "dataset (K_TRUE, rep); 2 inits averaged per candidate; selection = argmin over max(1, K_TRUE - 3) .. "
            "K_TRUE + 3 of the 2-init mean (ties within 1e-9 -> smaller K); C_Lap only if every candidate x init is OK "
            "(else 'incomplete', counted by reason, never imputed); states 10, 20, 40 (primary 40)",
    "tables": "analyze_formal_r2k_r3k.selection / tally / truncation (frozen v2 code) on M005-X2 together with the "
              "reused K cells Y8-X2, D005-X2, D002-X2 (DENS / BAL per_fit.csv) and D020-X2 (R1B v2): planned / "
              "selectable / incomplete with reasons, correct / under / over, success rate over planned datasets, "
              "Wilson 95% CI, at 10 / 20 / 40",
    "comparisons": "paired by dataset (same Z, Y uniforms, X), analyze_formal_r2k_r3k._compare in the selectable and "
                   "the planned scope with compared / excluded counts and exact McNemar (descriptive): PRIMARY M005-X2 "
                   "vs Y8-X2 (I_Y 8: density 0.05 vs 0.2) per K_TRUE x criterion x state; secondary M005-X2 vs D005-X2, "
                   "vs D020-X2, vs D002-X2; C_Lap vs C_Q within M005-X2",
    "decomposition": "the saved-value decomposition of analyze_cq_underselection (Q_strict gain, penalty, ell_Lap gain, "
                     "G = C_Q - C_Lap) for the K_TRUE vs K_TRUE - 1 pair in M005-X2 next to Y8-X2 (descriptive)",
    "z_twins": "the 60 new fits with k = K_TRUE vs the DENS / BAL M005 P-COR Z fits of the same job: number of "
               "differing values of rmse_c_mean, Q_strict, C_Q, w0_hat, w_hat, mu_hat, f_rownorm_hat, x_hash, y_hash "
               "(identity expected; a difference is reported, not corrected)",
    "reading_rules": ["10 datasets per K_TRUE: descriptive; no significance or equivalence claim",
                      "M005 and Y8 differ in density AND in (w, w0) at the same mean I_Y: a difference is 'at equal mean "
                      "I_Y', not a pure causal effect of density",
                      "an under-selection decrease that comes with more incomplete datasets is not an improvement",
                      "selection at 40 fixed iterations; no convergence claim (KI-024); C_Q is not Schwarz BIC (KI-010)",
                      "data shared with DENS / BAL and R1 (plan S): not an independent replication"]}


# ------------------------------------------------------------------------------------------------ fits
def fit_job(job: dict, state_dir: str | None, expected: dict | None, num_iter: int | None = None,
            snapshots: tuple = DB.SNAPSHOTS) -> dict:
    row = dbal.fit_job(job, state_dir, expected, num_iter, snapshots)
    row["protocol_version"] = PROTOCOL_VERSION
    return row


# ------------------------------------------------------------------------------------------------ checks
def preflight() -> dict:
    out = {}
    for kt, rep, ycond, xset, lam in DM.data_keys():
        g = DB.data(kt, rep, ycond, xset, lam)
        X, Y = g["X"], g["Y"]
        disc = [c for c, f in enumerate(g["fams"]) if f != "gaussian"]
        key = DB.pkey({"k_true": kt, "rep": rep, "ycond": ycond, "xset": xset, "lam": lam})
        out[key] = {"x_hash": kd.array_hash(X), "y_hash": kd.array_hash(Y), "data_seed": r3d.dataset_seed(kt, rep),
                    "x_max": float(X.max()), "const_cols": int(np.sum(X.std(axis=0) == 0)),
                    "y_mean": float(Y[np.triu_indices(Y.shape[0], 1)].mean()), "isolated": int((Y.sum(1) == 0).sum()),
                    "y_symmetric": bool(np.allclose(Y, Y.T)),
                    "finite": bool(np.all(np.isfinite(X)) and np.all(np.isfinite(Y))),
                    "count_ok": bool(np.all(X[:, disc] >= 0) and np.all(X[:, disc] == np.round(X[:, disc])))}
    return out


def primary_checks() -> dict:
    out = {}
    for path, (commit, reported, orig_root) in REUSED_PRIMARY.items():
        disk = (ROOT / path).read_bytes()
        blob = rk._git_blob(commit, path)
        rec = {"sha256_raw": hashlib.sha256(disk).hexdigest(), "sha256_lf": rk.sha_lf(ROOT / path),
               "result_commit": commit, "blob_sha256": hashlib.sha256(blob).hexdigest(),
               "blob_sha256_lf": hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest()}
        rec["raw_equals_blob"] = rec["sha256_raw"] == rec["blob_sha256"]     # -text files are stored byte for byte
        rec["lf_equals_blob"] = rec["sha256_lf"] == rec["blob_sha256_lf"]
        if reported:
            rec["reported_sha256"] = reported
            rec["lf_equals_reported"] = rec["sha256_lf"] == reported
        if path.endswith(".csv"):
            rec["content_vs_blob"] = rk.csv_identity(disk, blob)
        orig = Path(orig_root) / path
        rec["original_run_copy"] = str(orig) if orig.exists() else None
        if orig.exists():
            ob = orig.read_bytes()
            rec["original_sha256_lf"] = hashlib.sha256(ob.replace(b"\r\n", b"\n")).hexdigest()
            rec["original_lf_equal"] = rec["original_sha256_lf"] == rec["sha256_lf"]
        out[path] = rec
    return out


def _primary_ok(pc: dict) -> bool:
    return all(r["lf_equals_blob"] and r.get("lf_equals_reported", True)
               and r.get("content_vs_blob", {"identical": True})["identical"] and r.get("original_lf_equal", True)
               for r in pc.values())


def reuse_checks(pre: dict | None = None) -> dict:
    import pandas as pd
    pre = pre if pre is not None else preflight()
    dpre = json.loads((dbal.PDIR / "preflight.json").read_text())
    dproto = json.loads((dbal.PDIR / "protocol.json").read_text())
    new = pd.read_csv(dbal.OUT / "run" / "per_fit.csv")
    have = set(new.fit_id)
    man = DM.manifest()
    reused_k = new[(new.kind == "K") & new.cell.isin(DM.REUSED_K_CELLS)]
    r1b = pd.read_csv(dbal.R1 / "r1b_v2" / "run" / "per_fit.csv")
    base = r1b[r1b.fit_id.isin(set(DB.r1b2_map().values()))]
    return {
        "dens_bal_protocol_verifies": rk.verify_frozen(dproto, dbal.PDIR),
        "data_hash_mismatch_vs_dens_bal": sorted(k for k, v in pre.items()
                                               if (v["x_hash"], v["y_hash"]) != (dpre[k]["x_hash"], dpre[k]["y_hash"])),
        "data_keys": len(pre), "preflight_problems": sorted(k for k, v in pre.items() if not v["finite"]
                                                            or v["const_cols"] or not v["y_symmetric"]
                                                            or not v["count_ok"]),
        "z_twins": len(DM.z_twin_map()), "z_twins_missing": sorted(set(DM.z_twin_map().values()) - have),
        "id_overlap_with_dens_bal": sorted({j["fit_id"] for j in man} & have),
        "reused_k_fits": len(reused_k), "reused_k_not_ok": int((reused_k.status != "OK").sum()),
        "reused_k_expected": 3 * 400, "r1b_v2_base_fits": len(base), "r1b_v2_base_not_ok": int((base.status != "OK").sum()),
        "new_seeds": sorted(DM.new_data_seeds()),
        "seeds_within_r1": all(j["data_seed"] == r3d.dataset_seed(j["k_true"], j["rep"]) for j in man)}


def _reuse_ok(rc: dict) -> bool:
    return (not rc["dens_bal_protocol_verifies"] and not rc["data_hash_mismatch_vs_dens_bal"]
            and not rc["preflight_problems"] and rc["z_twins"] == 60 and not rc["z_twins_missing"]
            and not rc["id_overlap_with_dens_bal"] and rc["reused_k_fits"] == rc["reused_k_expected"]
            and not rc["reused_k_not_ok"] and rc["r1b_v2_base_fits"] == 400 and not rc["r1b_v2_base_not_ok"]
            and not rc["new_seeds"] and rc["seeds_within_r1"])


def cmd_check() -> dict:
    man = DM.manifest()
    rc = reuse_checks()
    return {"new_fits": len(man), "unique": len({j["fit_id"] for j in man}), "cap": DM.CAP, "reuse_ok": _reuse_ok(rc),
            "primary_ok": _primary_ok(primary_checks()), "y_cal": {k: DB.y_cal(k, "M005") for k in DM.K_LIST}, **rc}


def cmd_freeze() -> None:
    if PDIR.exists():
        raise rm.Stop(f"{PDIR} exists (write-once)")
    man = DM.manifest()
    if len(man) != DM.CAP or len({j["fit_id"] for j in man}) != len(man):
        raise rm.Stop("manifest count")
    pre = preflight()
    rc = reuse_checks(pre)
    if not _reuse_ok(rc):
        raise rm.Stop(f"reuse checks failed: {rc}")
    pc = primary_checks()
    if not _primary_ok(pc):
        raise rm.Stop(f"reused primary files differ: {pc}")
    PDIR.mkdir(parents=True, exist_ok=False)
    rm.write_csv_new(PDIR / "manifest.csv", man, list(dict.fromkeys(k for j in man for k in j)))
    with open(PDIR / "preflight.json", "x") as f:
        json.dump(pre, f, indent=2)
    rm.write_csv_new(PDIR / "z_twin_map.csv", [{"new_fit_id": a, "dens_bal_z_fit_id": b}
                                               for a, b in DM.z_twin_map().items()], ["new_fit_id", "dens_bal_z_fit_id"])
    proto = {
        "experiment": "FORMAL DENS-M K selection (M005: density 0.05, I_Y 8, lambda_x 2)",
        "design_version": DM.DESIGN_VERSION, "protocol_version": PROTOCOL_VERSION,
        "model": fmod.FORMAL_MODEL_VERSION, "estimator": fmod.ESTIMATOR,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
        "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
        "code_sha256_lf": {p: rk.sha_lf(ROOT / p) for p in OWN_CODE},
        "analysis_code_sha256_lf": {p: rk.sha_lf(ROOT / p) for p in ANALYSIS_CODE},
        "support_files_sha256_lf": {f: rk.sha_lf(PDIR / f) for f in SUPPORT_FILES},
        "reused_primary": pc,
        "hash_convention": "text files: SHA-256 after CRLF -> LF (core.autocrlf = true); protocol/** is -text in "
                           ".gitattributes so protocol.json (named in APPROVAL.txt) is byte-stable; NPZ: raw bytes",
        "design_doc": "formal_dens_m_k_design.py docstring; reports/formal_density_balance_design_20261212/05_dens_m_k_design.md",
        "researcher_request_2026_12_14": {"n": DB.N, "d": DB.D, "k_true": list(DM.K_LIST), "density": 0.05,
                                          "lambda_x": 2.0, "iy": 8.0, "x": "Poisson, P-COR (correct family + mu)",
                                          "y": "Bernoulli", "datasets": len(DM.REPS), "inits": len(DM.INITS),
                                          "num_iter": DM.ITER, "criteria": ["C_Q", "C_Lap v2"],
                                          "candidates": "max(1, K_TRUE - 3) .. K_TRUE + 3",
                                          "data": "shared with DENS / BAL (and R1); paired comparisons"},
        "cell": DM.CELL, "y_calibration": {str(k): DB.y_cal(k, "M005") for k in DM.K_LIST},
        "states": list(DM.STATES), "snapshots": list(DB.SNAPSHOTS), "primary_state": DB.PRIMARY,
        "expected_new_fits": len(man), "cap": DM.CAP, "manifest_sha256": rm.manifest_sha(man),
        "reuse_of_existing_z_fits": "not possible for selection (no states 10 / 20, no C_Lap); the 60 k = K_TRUE fits "
                                    "are run and compared with the DENS / BAL Z fits as a reproducibility check",
        "reuse_checks": {k: v for k, v in rc.items() if not isinstance(v, list) or not v},
        "comparisons": DM.COMPARE, "reused_k_cells": list(DM.REUSED_K_CELLS) + ["D020-X2 (R1B v2)"],
        "analysis_plan": ANALYSIS_PLAN, "not_in_plan": NOT_IN_PLAN, "session": sv3.SESSION_VERSION,
        "workers": N_WORKERS, "stop_conditions": rk.STOP_CONDITIONS + "  Session v3: on --resume, empty run/tmp "
                                                 "directories are removed and listed in the runinfo.",
        "pilot": "none on research data.  Technical check (test_formal_dens_m_k.py): 2-iteration K-path fit on pilot "
                 "data (rep 100) of the M005 cell, C_Lap evaluated; the same estimator and K path ran 2,000 / 2,000 K "
                 "fits OK in DENS / BAL (C_Lap OK at 40 in all), and the DENS / BAL pilot covered M005 Z fits",
        "time_estimate": {"cpu_hours": 39.2, "wall_hours_8_workers": 4.9, "npz_gb": 0.16,
                          "basis": "DENS / BAL Y8-X2 K-fit median runtime per candidate x (M005 / Y8 Z-fit runtime ratio)"},
        "limits": ["10 datasets per K_TRUE: descriptive only", "candidate grid centred on the true K",
                   "40 fixed iterations, no convergence claim (KI-024)", "C_Q is not Schwarz BIC (KI-010)",
                   "M005 vs Y8 changes density and (w, w0) together at equal mean I_Y: not a pure density effect",
                   "one density at I_Y 8 below 0.2 (0.05); 0.5 not in plan",
                   "data shared with DENS / BAL and R1: not an independent replication"]}
    with open(PDIR / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol sha256", rm.sha256_file(PDIR / "protocol.json"), "new fits", len(man))


def cmd_execute(resume: bool) -> None:
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = rk.verify_frozen(proto, PDIR)
    if bad:
        raise rm.Stop(f"differs from the frozen protocol: {bad}")
    jobs = DM.manifest()
    if rm.manifest_sha(jobs) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    sha = rm.sha256_file(PDIR / "protocol.json")
    appr = PDIR / "APPROVAL.txt"
    text = appr.read_text(encoding="utf-8-sig") if appr.exists() else ""
    if sha not in text or APPROVAL_LINE not in text:
        raise rm.Stop("not approved: protocol/APPROVAL.txt must name the protocol SHA-256 and contain "
                      f"'{APPROVAL_LINE}' (written by the researcher)")
    pre = json.loads((PDIR / "preflight.json").read_text())
    sv3.run_session(jobs, OUT / "run", fit_job, lambda j: pre[DB.pkey(j)], resume=resume, fields=FIELDS, cap=DM.CAP,
                    runinfo={"protocol_sha256": sha, "protocol_version": PROTOCOL_VERSION,
                             "git_head": rm._git("rev-parse", "HEAD"),
                             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                             "python": sys.version, "numpy": np.__version__, "workers": N_WORKERS})


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check":
        print(json.dumps(cmd_check(), indent=1, default=str))
    elif mode == "freeze":
        cmd_freeze()
    elif mode == "execute":
        cmd_execute("--resume" in sys.argv)
    else:
        raise SystemExit(__doc__)
