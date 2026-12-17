"""FORMAL R2-K / R3-K protocol v4 (2026-12-16, plan B adopted by the researcher on 2026-12-16).

The ONLY change from protocol v3 (sha256 9141b253..., frozen 2026-12-14, never approved, never executed; kept
unchanged): the manifest is the v3 manifest WITHOUT every d = 5 cell (1,600 of 2,400 fits; every remaining row is the v3
row byte for byte: fit_id, conditions, data / init / MC seeds).
Reason (mathematical, fixed before any R2-K / R3-K result exists; no result of these cells has been produced): at
d = 5 the candidate set max(1, K-3)..K+3 contains K_fit > d (520 fits; K_TRUE 7 and 9 themselves exceed d).  There the
penalty count p_K = K d - K(K-1)/2 is not the dimension of {F modulo O(K)} (that is d(d+1)/2 for K >= d; p_K = -6 at
K = 12), F is unidentified up to the continuous group O(K - rank F) and, for K - rank F >= 2, the complete-data log
density at fixed theta is invariant under those rotations of Z, so the joint Hessian of C_Lap can be singular at the
mode.  The C_Q / C_Lap penalties are outside their derivation; the cells cannot measure a d effect on K selection.
Unchanged: datasets and generator, information calibration, estimator (run_formal_r2k_r3k.fit_job -> run_formal_r1r3.
fit_one -> formal_model.fit_formal), 2 inits, L = 10, 40 iterations, states 10 / 20 / 40, C_Q and C_Lap v2, candidates,
selection rule, seeds, session (formal_run_session_v3), stop conditions, reused R1B v2 baseline.  The support files
reuse_map.csv, preflight.json and information_pre_fit.csv are copied from protocol_v3 unchanged (their d = 5 rows are
not used); k_applicability.csv is new.  Analysis: analyze_formal_r2k_r3k_v4.py = the frozen v3 analysis functions with
the d = 5 pairs removed, the planned set = this manifest, plus a post-fit rank / numerical diagnostic of F-hat.

modes   check              all freeze checks; writes nothing
        freeze             protocol_v4/{protocol.json + 5 support files}; refuses unless every check passes and the
                           own code is committed (git_dirty empty)
        pilot              technical pilot (pilot data rep 100, never research data): 2 timing fits d 60, K_TRUE 9,
                           K 12, modes A / B, 40 iterations -> pilot_v4/.  REFUSES without the approval (same file)
        execute [--resume] REFUSES unless protocol_v4/APPROVAL.txt names the protocol_v4 SHA-256 and contains
                           'APPROVED-BY-RESEARCHER' (written by the researcher, not by an agent)
        analyze            verifies protocol_v4, then runs analyze_formal_r2k_r3k_v4.main
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import formal_run_session_v3 as sv3  # noqa: E402
import run_formal_r2k_r3k as rk  # noqa: E402
import run_formal_r2k_r3k_v3 as v3  # noqa: E402

rm, D, np, r3d = rk.rm, rk.D, rk.np, rk.r3d
PDIR_V3 = v3.PDIR
PDIR = rk.OUT / "protocol_v4"
PILOT_DIR = rk.OUT / "pilot_v4"
PROTOCOL_VERSION = "r2k-r3k-v4"
DROP_D = 5
COPIED_SUPPORT = ("reuse_map.csv", "preflight.json", "information_pre_fit.csv")
SUPPORT_FILES = ("manifest.csv",) + COPIED_SUPPORT + ("k_applicability.csv",)
OWN_CODE = sorted(set(v3.OWN_CODE) | {"tools/research_audit/run_formal_r2k_r3k_v4.py"})
ANALYSIS_CODE = sorted(set(v3.ANALYSIS_CODE) | {"tools/research_audit/analyze_formal_r2k_r3k_v4.py"})
PILOT_CASES = [("R3K", "A", 150, 60, 9, 12), ("R3K", "B", 150, 60, 9, 12)]
DESIGN_DOC = "reports/formal_r2k_r3k_design_20261211/01_design.md section 13 (protocol v4)"
REVISION = {
    "from": "protocol_v3/protocol.json sha256 9141b253ba122b669b07a134551b5bf48f25728b681a58e40938585e623c0328 "
            "(frozen 2026-12-14, never approved, never executed; kept unchanged as history)",
    "decision": "plan B adopted by the researcher on 2026-12-16 (thesis additional-experiment decision)",
    "change": "manifest restricted to d != 5 (1,600 of 2,400 fits; rows identical to v3); analysis pairs involving "
              "d = 5 removed; post-fit F-hat rank diagnostic added (diagnostic only, never changes a selection); "
              "k_applicability.csv added; technical pilot of d = 60 timing added (after approval)",
    "reason": "mathematical applicability K_fit <= d of p_K and of the Laplace criterion (see module docstring); the "
              "exclusion is fixed by the candidate rule and d alone, before any R2-K / R3-K result exists, and is NOT "
              "a choice based on results",
    "unchanged": "datasets and generator, information calibration, estimator, inits, L, iterations, states, C_Q, "
                 "C_Lap v2 (version laplace-k-criterion-v2-draft, success = status OK), candidates, selection rule, "
                 "seeds, reuse of R1B v2 (n 150, d 15), session v3, stop conditions, the d = 60 and n = 75 / 300 cells",
    "excluded": "R3K mode A and mode B at d = 5, K_TRUE 3 / 7 / 9 (800 fits, of which 520 have K_fit > d)",
}
INTERPRETATION = {
    "R2-K": "n changes together with: the number of observed relations (n(n-1)/2 pairs: x 0.25 at n 75, x 4.0 at n 300 "
            "vs n 150), the per-node relation Fisher information along a latent direction I_Y(n) = I_Y(150) (n-1)/149 "
            "(x 0.497 / x 2.007; w0, w fixed at their n = 150 calibration), the number of rows behind F and mu (n), "
            "and the log n factor of both penalties (ln 75 / ln 150 = 0.862, ln 300 / ln 150 = 1.138).  The per-node "
            "X information (KAPPA I_K) does not change.  Claimable: 'K-selection accuracy of the formal model at n = 75, "
            "150, 300 with the relation density and (w0, w) fixed' -- NOT an effect of n at fixed information.",
    "R3-K": "mode A (t = KAPPA K / 15): per-column X information fixed, total X information x 4 at d = 60; mode B "
            "(t = KAPPA K / d): total X information fixed, per-column information / 4.  In both modes p_K = K d - "
            "K(K-1)/2 and the penalty p_K ln n grow with d (K <= d), the evaluated quantities Q_strict / ell_Lap gain "
            "d X terms, and Z, Y are the same per dataset (paired).  A-d60 vs B-d60 isolates the total X information at "
            "equal d and equal p_K.  The R3 (K known) Z-recovery results of the same datasets (twins) can be set "
            "beside the K-selection outcomes; better Z recovery is NOT assumed to imply better K selection.",
}


# ------------------------------------------------------------------------------------------------ manifest / checks
def jobs() -> list[dict]:
    return [j for j in D.manifest() if int(j["d"]) != DROP_D]


def p_f(k: int, d: int) -> int:
    """dimension of {F (d x k) modulo O(k)} for generic rank r = min(k, d): d r - r (r-1) / 2."""
    r = min(k, d)
    return d * r - r * (r - 1) // 2


def applicability(js: list[dict]) -> list[dict]:
    cells = sorted({(j["exp"], j["mode"], int(j["n"]), int(j["d"]), int(j["k_true"])) for j in js})
    base = {kt: tuple(r3d.candidates(kt)) for kt in D.K_LIST}
    rows = []
    for exp, mode, n, d, kt in cells:
        ks = sorted({int(j["k"]) for j in js if (j["exp"], j["mode"], int(j["n"]), int(j["d"]), int(j["k_true"]))
                     == (exp, mode, n, d, kt)})
        for k in ks:
            pk = k * d - k * (k - 1) // 2
            rows.append({"exp": exp, "mode": mode, "n": n, "d": d, "k_true": kt, "k_fit": k,
                         "fits": sum(1 for j in js if (j["exp"], j["mode"], int(j["n"]), int(j["d"]),
                                                       int(j["k_true"]), int(j["k"])) == (exp, mode, n, d, kt, k)),
                         "k_gen_le_d": kt <= d, "k_fit_le_d": k <= d, "p_K": pk, "p_F_generic": p_f(k, d),
                         "penalty_in_range": pk == p_f(k, d) and pk > 0,
                         "k_gen_in_candidates": kt in ks, "candidates_equal_baseline": tuple(ks) == base[kt],
                         "applicable": bool(kt <= d and k <= d and pk == p_f(k, d) and pk > 0 and kt in ks
                                            and tuple(ks) == base[kt])})
    return rows


def _v3_manifest_rows() -> tuple[list[str], list[dict]]:
    text = (PDIR_V3 / "manifest.csv").read_bytes().decode("utf-8").replace("\r\n", "\n")
    rd = list(csv.DictReader(io.StringIO(text, newline="")))
    return list(rd[0].keys()), rd


def _manifest_bytes_from_v3() -> bytes:
    """The v3 manifest.csv lines whose d != 5, LF (header kept): the exact expected v4 manifest.csv."""
    lines = (PDIR_V3 / "manifest.csv").read_bytes().replace(b"\r\n", b"\n").split(b"\n")
    hdr = lines[0].decode().split(",")
    i = hdr.index("d")
    keep = [lines[0]] + [ln for ln in lines[1:] if ln and ln.decode().split(",")[i] != str(DROP_D)]
    return b"\n".join(keep) + b"\n"


def checks() -> tuple[dict, dict, dict]:
    v3p = json.loads((PDIR_V3 / "protocol.json").read_text())
    js = jobs()
    full = D.manifest()
    fields, v3rows = _v3_manifest_rows()
    v3_by_id = {r["fit_id"]: r for r in v3rows}
    ap = applicability(js)
    out = {"v3_sha256": rm.sha256_file(PDIR_V3 / "protocol.json"),
           "v3_frozen_problems": rk.verify_frozen(v3p, PDIR_V3),
           "approval_in_v2_or_v3": [p for p in (rk.PDIR, PDIR_V3) if (p / "APPROVAL.txt").exists()],
           "run_dir_exists": (rk.OUT / "run").exists(),
           "v3_manifest_regenerated_equals_frozen": rm.manifest_sha(full) == v3p["manifest_sha256"],
           "fits": len(js), "unique_fit_ids": len({j["fit_id"] for j in js}),
           "rows_identical_to_v3": all(j["fit_id"] in v3_by_id and all(str(j[k]) == v3_by_id[j["fit_id"]][k]
                                                                      for k in fields) for j in js),
           "dropped": len(full) - len(js), "dropped_d": sorted({int(j["d"]) for j in full} - {int(j["d"]) for j in js}),
           "fits_by_cell": {f"{e}-{m or '-'}-n{n}-d{d}": sum(1 for j in js if (j["exp"], j["mode"], int(j["n"]),
                                                                              int(j["d"])) == (e, m, n, d))
                            for e, m, n, d in sorted({(j["exp"], j["mode"], int(j["n"]), int(j["d"])) for j in js})},
           "applicability_rows": len(ap), "not_applicable": [r for r in ap if not r["applicable"]],
           "max_k_fit_minus_d": max(int(j["k"]) - int(j["d"]) for j in js),
           "pilot_uses_research_data": any(j["rep"] in D.REPS or j["data_seed"] in D.new_data_seeds()
                                           for j in pilot_jobs())}
    smap: dict = {}
    for j in js:   # one (init, MC) seed pair per (dataset, init) -- shared by the K candidates and the R3K cells
        smap.setdefault((j["data_seed"], j["t"]), set()).add((j["init_seed"], j["mc_seed"]))
    out["datasets"] = len({j["data_seed"] for j in js})
    out["init_mc_seed_pairs_unique"] = (all(len(v) == 1 for v in smap.values())
                                        and len({next(iter(v)) for v in smap.values()}) == len(smap))
    rc = rk.reuse_checks()
    out["reuse_ok"] = not (rc["baseline_hash_mismatch"] or rc["r3_twin_hash_mismatch"]
                           or rc["estimator_code_differs_from_r1b_v2"] or rc["reused_missing"] or rc["reused_not_ok"]
                           or rc["reused_num_iter"] != ["40"])
    pc = rk.primary_checks()
    out["primary_ok"] = rk._primary_ok(pc)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "manifest.csv"
        rm.write_csv_new(p, js, fields)
        out["manifest_bytes_equal_v3_subset"] = rk.sha_lf(p) == _sha_bytes(_manifest_bytes_from_v3())
    out["ok"] = bool(not out["v3_frozen_problems"] and not out["approval_in_v2_or_v3"] and not out["run_dir_exists"]
                     and out["v3_manifest_regenerated_equals_frozen"] and out["fits"] == 1600
                     and out["unique_fit_ids"] == 1600 and out["rows_identical_to_v3"] and not out["not_applicable"]
                     and out["max_k_fit_minus_d"] <= -3 and out["init_mc_seed_pairs_unique"] and out["reuse_ok"]
                     and out["primary_ok"] and out["manifest_bytes_equal_v3_subset"]
                     and not out["pilot_uses_research_data"])
    return out, v3p, pc


def _sha_bytes(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def pilot_jobs() -> list[dict]:
    return [rk._pilot_job(c, D.ITER, "v4timing") for c in PILOT_CASES]


# ------------------------------------------------------------------------------------------------ freeze
def cmd_freeze() -> None:
    if PDIR.exists():
        raise rm.Stop(f"{PDIR} exists (write-once)")
    dirty = rm._git("status", "--porcelain", "--", *OWN_CODE, *ANALYSIS_CODE)
    if dirty:
        raise rm.Stop(f"commit the code first: {dirty}")
    ck, v3p, pc = checks()
    if not ck["ok"]:
        raise rm.Stop(f"freeze checks failed: {json.dumps(ck, default=str)[:3000]}")
    js = jobs()
    fields, _ = _v3_manifest_rows()
    PDIR.mkdir(parents=True, exist_ok=False)
    rm.write_csv_new(PDIR / "manifest.csv", js, fields)
    for f in COPIED_SUPPORT:
        shutil.copyfile(PDIR_V3 / f, PDIR / f)
    ap = applicability(js)
    rm.write_csv_new(PDIR / "k_applicability.csv", ap, list(ap[0].keys()))
    import analyze_formal_r2k_r3k_v4 as av4
    proto = dict(v3p)
    proto.update({
        "protocol_version": PROTOCOL_VERSION, "revision": REVISION, "revision_v3": v3p["revision"],
        "supersedes": {"path": "protocol_v3/protocol.json", "sha256": ck["v3_sha256"],
                       "sha256_lf": rk.sha_lf(PDIR_V3 / "protocol.json"), "approved": False, "executed": False},
        "supersedes_v3": v3p["supersedes"],
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
        "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE, *ANALYSIS_CODE),
        "code_sha256_lf": {p: rk.sha_lf(rk.ROOT / p) for p in OWN_CODE},
        "analysis_code_sha256_lf": {p: rk.sha_lf(rk.ROOT / p) for p in ANALYSIS_CODE},
        "support_files_sha256_lf": {f: rk.sha_lf(PDIR / f) for f in SUPPORT_FILES},
        "support_files_copied_from_v3": {f: rk.sha_lf(PDIR / f) == rk.sha_lf(PDIR_V3 / f) for f in COPIED_SUPPORT},
        "manifest_is_v3_subset": {"rows": len(js), "dropped_rows": ck["dropped"], "dropped_d": ck["dropped_d"],
                                  "bytes_equal_v3_lines_with_d_not_5": ck["manifest_bytes_equal_v3_subset"]},
        "expected_new_fits": len(js), "cap": len(js), "manifest_sha256": rm.manifest_sha(js),
        "d_list": [15, 60], "d_list_v3": v3p["d_list"], "fits_by_cell": ck["fits_by_cell"],
        "applicability": {"rule": "every candidate: K_TRUE <= d, K_fit <= d, p_K = p_F(K, d) > 0, K_TRUE in the "
                                  "candidates, candidates = max(1, K_TRUE-3)..K_TRUE+3 in every condition",
                          "rows": len(ap), "all_applicable": not ck["not_applicable"],
                          "min_d_minus_k_fit": -ck["max_k_fit_minus_d"],
                          "caveat": "K <= d does not guarantee a full-column-rank F-hat or a positive definite C_Lap "
                                    "Hessian for every fit: C_Lap v2 reports status (OK requires lambda_min(H) > 0, "
                                    "gradient cap, certificate; no ridge, no jitter) and the analysis reports the "
                                    "singular values / numerical rank of F-hat per fit (diagnostic only)"},
        "evaluator": {"C_Q": "-2 Q_strict + p_K ln n (calc_bic_exp; Q-based, not Schwarz BIC, KI-010)",
                      "C_Lap": "laplace_k_criterion_v2 (EVALUATOR_VERSION laplace-k-criterion-v2-draft; the evaluator "
                               "used by every formal K-selection experiment; its formal adoption is the researcher's "
                               "open item R-03), d_K = p_K, N = n",
                      "success": "a fit is OK if finite, no retry / replacement / NaN, Q_strict computed, snapshots "
                                 "present (run_formal_r1r3.fit_one); C_Lap usable only if status OK for every candidate "
                                 "x init of the dataset; otherwise the dataset is 'incomplete' (counted, never "
                                 "imputed)"},
        "interpretation": INTERPRETATION, "analysis_plan": dict(v3p["analysis_plan"], **av4.PLAN_V4),
        "pilot": {"cases": PILOT_CASES, "rep": rk.PILOT_REP, "num_iter": D.ITER, "out": "pilot_v4/",
                  "purpose": "runtime and memory of d = 60 at 40 iterations (only 3-iteration smoke existed); "
                             "technical, never a result; needs the same approval; a failed pilot fit stops before "
                             "the main run for inspection; the main run is started by a separate command",
                  "earlier_pilot": "pilot/smoke.csv (v2 / v3 technical pilot, rep 100): every cell kept in v4 ran OK"},
        "approval_scope": "APPROVAL.txt in protocol_v4/ naming this protocol's SHA-256 + 'APPROVED-BY-RESEARCHER' "
                          "approves: the technical pilot (2 fits, pilot data) and the 1,600 main fits of this "
                          "manifest, resumes with --resume, and the single run of the frozen analysis",
        "time_estimate": {"cpu_h": [222, 292], "wall_h_8_workers": [28, 37],
                          "basis": "R1B v2 baseline per-candidate runtime medians (n 150, d 15: 39.7 CPU h per 400 "
                                   "fits) x pilot ratios (n 75 0.31, n 300 2.7-3.05, d 60 1.3-2.0 assumed)"},
        "reused_primary": pc, "session": sv3.SESSION_VERSION, "design_doc": DESIGN_DOC,
        "hash_convention": "text files: SHA-256 after CRLF -> LF; protocol_v4/** is -text in .gitattributes so "
                           "protocol.json (named in APPROVAL.txt) is byte-stable; NPZ: raw bytes"})
    with open(PDIR / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol_v4 sha256", rm.sha256_file(PDIR / "protocol.json"), "new fits", len(js),
          "manifest_sha256", proto["manifest_sha256"])


# ------------------------------------------------------------------------------------------------ approval / run
def _verify_and_approved() -> tuple[dict, str]:
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = rk.verify_frozen(proto, PDIR)
    if bad:
        raise rm.Stop(f"differs from protocol_v4: {bad}")
    if rm.manifest_sha(jobs()) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    sha = rm.sha256_file(PDIR / "protocol.json")
    appr = PDIR / "APPROVAL.txt"
    text = appr.read_text(encoding="utf-8-sig") if appr.exists() else ""
    if sha not in text or rk.APPROVAL_LINE not in text:
        raise rm.Stop("not approved: protocol_v4/APPROVAL.txt must name the protocol_v4 SHA-256 and contain "
                      f"'{rk.APPROVAL_LINE}' (written by the researcher)")
    return proto, sha


def fit_job(job: dict, state_dir, expected, num_iter=None, snapshots=D.SNAPSHOTS) -> dict:
    row = rk.fit_job(job, state_dir, expected, num_iter, snapshots)
    row["protocol_version"] = PROTOCOL_VERSION
    return row


def cmd_pilot() -> None:
    _, sha = _verify_and_approved()
    PILOT_DIR.mkdir(parents=True, exist_ok=False)
    pj = pilot_jobs()
    if any(j["rep"] in D.REPS for j in pj):
        raise rm.Stop("pilot job uses research data")
    rows = []
    with ProcessPoolExecutor(len(pj)) as ex:
        for fu in as_completed([ex.submit(fit_job, j, None, None, None, D.SNAPSHOTS) for j in pj]):
            r = fu.result()
            rows.append(r)
            print(r["fit_id"], r["status"], r["runtime_s"], r["peak_mem_mb"], r.get("C_Lap_status_40", ""), flush=True)
    rm.write_csv_new(PILOT_DIR / "pilot.csv", sorted(rows, key=lambda r: r["fit_id"]),
                     list(dict.fromkeys(rk.FIELDS + [k for r in rows for k in r])))
    with open(PILOT_DIR / "pilot_info.json", "x") as f:
        json.dump({"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"), "n_fits": len(rows),
                   "all_ok": all(r["status"] == "OK" for r in rows), "note": "technical pilot, not a result",
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)
    if not all(r["status"] == "OK" for r in rows):
        raise rm.Stop("a pilot fit failed: inspect pilot_v4/pilot.csv before the main run")


def cmd_execute(resume: bool) -> None:
    proto, sha = _verify_and_approved()
    js = jobs()
    pre = json.loads((PDIR / "preflight.json").read_text())
    sv3.run_session(js, rk.OUT / "run", fit_job, lambda j: pre[D.pkey(j)], resume=resume, cap=len(js),
                    runinfo={"protocol_sha256": sha, "protocol_version": PROTOCOL_VERSION,
                             "git_head": rm._git("rev-parse", "HEAD"),
                             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                             "python": sys.version, "numpy": np.__version__, "workers": rk.N_WORKERS})


def cmd_analyze() -> None:
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = rk.verify_frozen(proto, PDIR)
    if bad:
        raise SystemExit(f"refused: differs from protocol_v4 {bad}")
    import analyze_formal_r2k_r3k_v4 as av4
    av4.main()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check":
        print(json.dumps(checks()[0], indent=1, default=str))
    elif mode == "freeze":
        cmd_freeze()
    elif mode == "pilot":
        cmd_pilot()
    elif mode == "execute":
        cmd_execute("--resume" in sys.argv)
    elif mode == "analyze":
        cmd_analyze()
    else:
        raise SystemExit(__doc__)
