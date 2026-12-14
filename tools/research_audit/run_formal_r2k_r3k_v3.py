"""FORMAL R2-K / R3-K protocol v3 (2026-12-14).  The ONLY change from protocol v2 is the run session: the resume fix of
formal_run_session_v3.py (empty run/tmp directories left by a hard stop are removed on --resume; see that module).

Unchanged and taken from protocol v2: experiment conditions, datasets, manifest (2,400 fits, same manifest SHA), the
estimator (run_formal_r2k_r3k.fit_job -> run_formal_r1r3.fit_one -> fit_formal), C_Q and C_Lap v2, 40 iterations,
states 10 / 20 / 40, candidate range, selection rule, seeds, analysis plan and analysis code.  The support files
(manifest, reuse_map, preflight, information_pre_fit) are regenerated with the v2 code and must equal protocol_v2 byte
for byte (LF-normalised); they are then copied.  protocol_v2/ is kept unchanged and superseded (never approved, never
executed); run_formal_r2k_r3k.py is not modified.

modes   check              all freeze checks; writes nothing
        freeze             protocol_v3/{protocol.json + the 4 support files}; refuses unless every check passes
        execute [--resume] REFUSES unless protocol_v3/APPROVAL.txt names the protocol_v3 SHA-256 and contains
                           'APPROVED-BY-RESEARCHER' (written by the researcher, not by an agent)
        analyze            verifies protocol_v3, then runs the frozen analysis analyze_formal_r2k_r3k.main unchanged
                           (it also verifies protocol_v2, whose files it reads and which are identical)
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import formal_run_session_v3 as sv3  # noqa: E402
import run_formal_r2k_r3k as rk  # noqa: E402

rm, D, np = rk.rm, rk.D, rk.np
PDIR_V2 = rk.PDIR
PDIR = rk.OUT / "protocol_v3"
PROTOCOL_VERSION = "r2k-r3k-v3"
SUPPORT_FILES = rk.SUPPORT_FILES
OWN_CODE = sorted(set(rk.OWN_CODE) | {"tools/research_audit/run_formal_r2k_r3k_v3.py",
                                      "tools/research_audit/formal_run_session_v3.py"})
ANALYSIS_CODE = list(rk.ANALYSIS_CODE)
REVISION = {
    "from": "protocol_v2/protocol.json sha256 2c1e36d0... (frozen 2026-12-11, never approved, never executed; kept "
            "unchanged)",
    "reason": "resume defect found 2026-12-13 in the FORMAL DENS / BAL main run (same run_session): after an automatic "
              "Windows Update reboot the in-flight fits left EMPTY run/tmp/<fit_id>/ directories; --resume did not "
              "remove them (audit lists files only) and the resubmission raised FileExistsError",
    "change": "run session only: formal_run_session_v3.run_session removes empty run/tmp directories (no file at any "
              "depth) on --resume, lists them in the runinfo, then calls the unchanged run_formal_r2k_r3k.run_session",
    "unchanged": "conditions, datasets, manifest (2,400 fits, same manifest sha), estimator, C_Q and C_Lap v2, 40 "
                 "iterations, states, candidates, selection rule, seeds, analysis plan, analysis code, support files "
                 "(byte-identical to protocol_v2), stop conditions other than the resume step",
    "tests": "tools/research_audit/test_formal_run_session_v3.py (mock fits: the v2 session fails on empty tmp "
             "directories, v3 completes; files are still quarantined)",
}
STOP_CONDITIONS = (rk.STOP_CONDITIONS + "  v3: on --resume, empty run/tmp directories (no file inside) are removed and "
                   "listed in the session runinfo before the audit; files are still quarantined, never deleted.")


def _regenerate(d: Path) -> dict:
    """The four support files, written exactly as run_formal_r2k_r3k.cmd_freeze writes them."""
    man = D.manifest()
    rm.write_csv_new(d / "manifest.csv", man, list(dict.fromkeys(k for j in man for k in j)))
    rm.write_csv_new(d / "reuse_map.csv", [{"virtual_fit_id": a, "r1b_v2_fit_id": b}
                                           for a, b in D.reuse_map().items()], ["virtual_fit_id", "r1b_v2_fit_id"])
    with open(d / "preflight.json", "x") as f:
        json.dump(rk.preflight(man), f, indent=2)
    info = rk.information_rows()
    rm.write_csv_new(d / "information_pre_fit.csv", info, list(dict.fromkeys(k for r in info for k in r)))
    return {"manifest": man}


def checks() -> tuple[dict, dict, dict]:
    v2 = json.loads((PDIR_V2 / "protocol.json").read_text())
    out = {"v2_sha256": rm.sha256_file(PDIR_V2 / "protocol.json"),
           "v2_frozen_problems": rk.verify_frozen(v2, PDIR_V2),
           "v2_approval_exists": (PDIR_V2 / "APPROVAL.txt").exists(), "run_dir_exists": (rk.OUT / "run").exists()}
    with tempfile.TemporaryDirectory() as td:
        g = _regenerate(Path(td))
        out["manifest_sha_equal_v2"] = rm.manifest_sha(g["manifest"]) == v2["manifest_sha256"]
        out["n_fits"] = len(g["manifest"])
        out["support_identical_to_v2"] = {f: rk.sha_lf(Path(td) / f) == rk.sha_lf(PDIR_V2 / f)
                                          == v2["support_files_sha256_lf"][f] for f in SUPPORT_FILES}
    rc = rk.reuse_checks()
    out["reuse_ok"] = not (rc["baseline_hash_mismatch"] or rc["r3_twin_hash_mismatch"]
                           or rc["estimator_code_differs_from_r1b_v2"] or rc["reused_missing"] or rc["reused_not_ok"]
                           or rc["reused_num_iter"] != ["40"])
    pc = rk.primary_checks()
    out["primary_ok"] = rk._primary_ok(pc)
    out["ok"] = bool(not out["v2_frozen_problems"] and not out["v2_approval_exists"] and not out["run_dir_exists"]
                     and out["manifest_sha_equal_v2"] and out["n_fits"] == D.CAP
                     and all(out["support_identical_to_v2"].values()) and out["reuse_ok"] and out["primary_ok"])
    return out, v2, pc


def cmd_freeze() -> None:
    if PDIR.exists():
        raise rm.Stop(f"{PDIR} exists (write-once)")
    ck, v2, pc = checks()
    if not ck["ok"]:
        raise rm.Stop(f"freeze checks failed: {ck}")
    PDIR.mkdir(parents=True, exist_ok=False)
    for f in SUPPORT_FILES:
        shutil.copyfile(PDIR_V2 / f, PDIR / f)
    proto = dict(v2)
    proto.update({
        "protocol_version": PROTOCOL_VERSION, "revision": REVISION, "revision_v2": v2["revision"],
        "supersedes": {"path": "protocol_v2/protocol.json", "sha256": ck["v2_sha256"],
                       "sha256_lf": rk.sha_lf(PDIR_V2 / "protocol.json"), "approved": ck["v2_approval_exists"],
                       "executed": ck["run_dir_exists"]},
        "supersedes_v2": v2["supersedes"],
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
        "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
        "code_sha256_lf": {p: rk.sha_lf(rk.ROOT / p) for p in OWN_CODE},
        "analysis_code_sha256_lf": {p: rk.sha_lf(rk.ROOT / p) for p in ANALYSIS_CODE},
        "support_files_sha256_lf": {f: rk.sha_lf(PDIR / f) for f in SUPPORT_FILES},
        "support_files_identical_to_v2": ck["support_identical_to_v2"],
        "reused_primary": pc, "session": sv3.SESSION_VERSION, "stop_conditions": STOP_CONDITIONS,
        "hash_convention": "text files: SHA-256 after CRLF -> LF (core.autocrlf = true); protocol_v3/** is -text in "
                           ".gitattributes so protocol.json (named in APPROVAL.txt) is byte-stable; NPZ: raw bytes",
        "design_doc": v2["design_doc"] + "; section 12 (protocol v3)"})
    with open(PDIR / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol_v3 sha256", rm.sha256_file(PDIR / "protocol.json"), "new fits", proto["expected_new_fits"])


def cmd_execute(resume: bool) -> None:
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = rk.verify_frozen(proto, PDIR)
    if bad:
        raise rm.Stop(f"differs from protocol_v3: {bad}")
    jobs = D.manifest()
    if rm.manifest_sha(jobs) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    sha = rm.sha256_file(PDIR / "protocol.json")
    appr = PDIR / "APPROVAL.txt"
    text = appr.read_text(encoding="utf-8-sig") if appr.exists() else ""
    if sha not in text or rk.APPROVAL_LINE not in text:
        raise rm.Stop("not approved: protocol_v3/APPROVAL.txt must name the protocol_v3 SHA-256 and contain "
                      f"'{rk.APPROVAL_LINE}' (written by the researcher)")
    pre = json.loads((PDIR / "preflight.json").read_text())
    sv3.run_session(jobs, rk.OUT / "run", rk.fit_job, lambda j: pre[D.pkey(j)], resume=resume,
                    runinfo={"protocol_sha256": sha, "protocol_version": PROTOCOL_VERSION,
                             "git_head": rm._git("rev-parse", "HEAD"),
                             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                             "python": sys.version, "numpy": np.__version__, "workers": rk.N_WORKERS})


def cmd_analyze() -> None:
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = rk.verify_frozen(proto, PDIR)
    if bad:
        raise SystemExit(f"refused: differs from protocol_v3 {bad}")
    import analyze_formal_r2k_r3k as ak
    ak.main()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check":
        print(json.dumps(checks()[0], indent=1, default=str))
    elif mode == "freeze":
        cmd_freeze()
    elif mode == "execute":
        cmd_execute("--resume" in sys.argv)
    elif mode == "analyze":
        cmd_analyze()
    else:
        raise SystemExit(__doc__)
