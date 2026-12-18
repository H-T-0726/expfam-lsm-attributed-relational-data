"""FORMAL XY-MISSPEC runner (design: expfam/src/experimental/formal_xy_misspec_design.py; 80 new fits, cell D).

modes   check              all freeze checks (D = C with only the X family changed = B with only family_y changed;
                           data hashes vs the existing A/B/C rows; code identity; pilot data); writes nothing
        freeze             protocol/{protocol.json, manifest.csv, expected_hashes.json, correspondence.json};
                           refuses unless every check passes and the own code is committed
        pilot              technical pilot (needs APPROVAL.txt): 2 D fits on pilot data (rep 101, never research
                           data) + 4 reproduction fits of existing B and C fits (unchanged jobs; rmse_c_mean / Q_strict
                           / w_hat / data hashes must equal the frozen per_fit rows exactly) -> pilot/
        execute [--resume] REFUSES unless APPROVAL.txt names the protocol SHA-256 and pilot/pilot_info.json says all_ok
        analyze            verifies the protocol, then runs analyze_formal_xy_misspec.main
Outputs: expfam/results/formal_xy_misspec_20261218/{protocol,pilot,run,analysis}.  Conventions as the other formal
runners: a failed fit is a result (recorded, never retried, never dropped); outputs are write-once; session v3.
Fits: YM-P through run_formal_main.fit_one (unchanged; the job has fit_family_x = family_y = 'gaussian'), YM-B through
run_formal_r1r3.fit_one with its formal_model reference swapped, for that call only, for a proxy that replaces the
hard-coded 'bernoulli' by 'gaussian' (as in run_formal_y_misspec).  The proxy also keeps the fit result so that an
additional, richer state file (states_full/<fit_id>.npz: every array of the fit result, the generating truth, X, Y,
the training mask) is written; the estimation itself is not touched.
Workers: 6 (YM-B data generation peaks at ~550 MB per process, see the Y-MISSPEC MemoryError deviation of 2026-12-17).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import formal_run_session_v3 as sv3  # noqa: E402
import run_formal_main as rfm  # noqa: E402
import run_formal_r1r3 as rr3  # noqa: E402
import run_formal_y_misspec as ym  # noqa: E402
import run_mux_comparison as rm  # noqa: E402

ROOT = rm.ROOT
import fair_x_design as fd  # noqa: E402
import formal_model as fmod  # noqa: E402
import formal_xy_misspec_design as XY  # noqa: E402
import k_exp2_design as kd  # noqa: E402

OUT = ROOT / "expfam" / "results" / "formal_xy_misspec_20261218"
PDIR, RUN, PILOT_DIR = OUT / "protocol", OUT / "run", OUT / "pilot"
FULL_DIR = RUN / "states_full"
N_WORKERS = 6
APPROVAL_LINE = "APPROVED-BY-RESEARCHER"
C_PER_FIT = "expfam/results/formal_y_misspec_20261216/run/per_fit.csv"
C_PROTOCOL = "expfam/results/formal_y_misspec_20261216/protocol/protocol.json"
OWN_CODE = sorted(set(ym.OWN_CODE) | {"expfam/src/experimental/formal_xy_misspec_design.py",
                                      "tools/research_audit/run_formal_xy_misspec.py"})
ANALYSIS_CODE = ["tools/research_audit/analyze_formal_xy_misspec.py"]
SUPPORT_FILES = ("manifest.csv", "expected_hashes.json", "correspondence.json")
JOB_FIELDS = list(dict.fromkeys(ym.JOB_FIELDS + ["b_fit_id", "c_fit_id", "xy_cell"]))
FIELDS = list(dict.fromkeys(ym.FIELDS + ["xy_cell", "b_fit_id", "c_fit_id", "sigma_y_hat", "full_state_file",
                                         "full_state_sha256"]))
TIME_ESTIMATE = {"cpu_h": [5, 7], "wall_h_6_workers": [1.0, 1.5],
                 "basis": "Y-MISSPEC (cell C) runtimes x 80 at 40 iterations; the pilot measures it"}
ANALYSIS_PLAN = {
    "unit": "dataset (the 2 inits are averaged within a dataset first: inits are not independent samples)",
    "metric": "rmse_c_mean = centred orthogonal-Procrustes RMSE of the posterior-mean Z (mean of the L = 10 final "
              "samples) vs the generating Z at K = K_TRUE (the metric of A2 / R1A / Y-MISSPEC, same function)",
    "primary": "per series (YM-P: true Y Poisson, A2 80 % training mask; YM-B: true Y Bernoulli, all pairs) and K_TRUE "
               "(3, 7): paired D - A on the same 10 datasets",
    "secondary": "B - A, C - A, D - B, D - C and the interaction (D - B) - (C - A) = D - B - C + A; per cell mean, SD, "
                 "median; per contrast mean, median, descriptive t 95% CI (df = n_datasets - 1), dataset-level "
                 "bootstrap 95% CI (B = 10000, seed 20261218), counts of datasets with contrast > 0 / < 0 / = 0 "
                 "(exact float comparison); failed fits; valid datasets",
    "dataset_rule": "the primary analysis uses datasets with all 4 cells x 2 inits OK; any other dataset is listed in "
                    "excluded.csv with the reason; nothing is imputed or re-run",
    "not_compared": "raw log-likelihoods, Q_strict, C_Q and held-out log scores are NOT compared across cells "
                    "(different families / supports / dispersion)",
    "reading_rules": "a cell contrast includes family + link / conditional-mean structure + variance function; the "
                     "two series also differ in the Y mask (YM-P masked, YM-B all pairs) and Y density, so series "
                     "differences are not attributed to the Y family alone; the CI is descriptive (10 datasets, "
                     "a non-significant difference is not equivalence); no generalisation beyond n 150, d 15, "
                     "X Poisson + mu, these Y conditions, K known and 40 iterations; planned after A, B, C were known",
}
STOP_CONDITIONS = ["STOP_DATA_HASH on any fit", "more than 8 failed fits among the first 80 recorded rows",
                   "disk < 5 GB", "exception outside a fit", "pilot reproduction mismatch (execute refuses)"]


# ------------------------------------------------------------------------------------------------ fit
class _Capture:
    """Stands in for formal_model inside run_formal_main / run_formal_r1r3 during one fit; keeps the result."""
    replace_bernoulli: bool = False
    last: dict | None = None

    @staticmethod
    def fit_formal(X, Yobs, family_y, k, **kw):
        if _Capture.replace_bernoulli:
            if family_y != "bernoulli":
                raise RuntimeError(f"unexpected family_y {family_y!r} from run_formal_r1r3._fit")
            family_y = "gaussian"
        r = fmod.fit_formal(X, Yobs, family_y, k, **kw)
        _Capture.last = r
        return r


def _write_full(job: dict, r: dict, row: dict) -> None:
    d = XY.data_for(job)
    arrs = {}
    for key, v in r.items():
        if key == "model":
            continue
        a = np.asarray(v) if isinstance(v, (np.ndarray, float, int, np.floating, np.integer, bool)) else None
        if a is not None and a.dtype.kind in "fiub":
            arrs[f"fit_{key}"] = a
    hist = r.get("mstep_q_history") or []
    for key in ("q_before", "q_after", "q_diff", "decreased"):
        arrs[f"fit_mstep_{key}"] = np.array([h.get(key, np.nan) for h in hist], float)
    arrs["fit_Z_mean"] = np.asarray(r["Z_samples"], float).mean(axis=2)
    for key, v in d.items():
        a = np.asarray(v) if not isinstance(v, str) else None
        if a is not None and a.dtype.kind in "fiub":
            arrs[f"true_{key}"] = a
    if job["sub"] == "YM-P":
        test = fd.test_mask(int(job["data_seed"]))
        arrs["train_mask"] = fd.train_mask_from_test(test)
        arrs["test_mask"] = test
    meta = {"job": job, "fit_family_x": "gaussian", "fit_family_y": "gaussian", "x_hash": row.get("x_hash"),
            "y_hash": row.get("y_hash"), "note": "Z_samples = final-iteration MC samples (L = 10); fit_Z_mean = their "
            "mean (posterior-mean estimate used by rmse_c_mean); fit_Z_est = the estimator's own Z_est; sigma_y = "
            "standard deviation (square it for the dispersion); true_* = generating values re-created from data_seed"}
    arrs["meta_json"] = np.array(json.dumps(meta, default=str))
    FULL_DIR.mkdir(parents=True, exist_ok=True)
    dst = FULL_DIR / f"{job['fit_id']}.npz"
    tmp = FULL_DIR / f"{job['fit_id']}.npz.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrs)
    os.replace(tmp, dst)           # a resumed (deterministic) refit may replace an orphan of an interrupted session
    row.update(full_state_file=f"states_full/{dst.name}", full_state_sha256=rm.sha256_file(dst))


def fit_job(job: dict, state_dir, expected, num_iter=None, full: bool = True) -> dict:
    _Capture.last = None
    if job["sub"] == "YM-P":
        if job["family_y"] != "gaussian" or job["fit_family_x"] != "gaussian":
            raise RuntimeError("YM-P D job must have Gaussian X and Y")
        orig = rfm.fmod
        rfm.fmod, _Capture.replace_bernoulli = _Capture, False
        try:
            row = rfm.fit_one(dict(job), state_dir, expected, num_iter)
        finally:
            rfm.fmod = orig
        for c in ym.NOT_USED_COLUMNS:
            row[c] = ""
    else:
        if job["how"] != "gaussian" or job["family_y"] != "gaussian":
            raise RuntimeError("YM-B D job must have Gaussian X and Y")
        orig = rr3.fmod
        rr3.fmod, _Capture.replace_bernoulli = _Capture, True
        try:
            row = rr3.fit_one(dict(job), state_dir, expected, num_iter)
        finally:
            rr3.fmod, _Capture.replace_bernoulli = orig, False
        r = _Capture.last
        row["sigma_y_hat"] = repr(float(r["sigma_y_est"])) if r is not None and r.get("sigma_y_est") is not None else ""
    row.update({k: job.get(k, "") for k in ("sub", "ym_arm", "correct_fit_id", "true_family_y", "n", "xy_cell",
                                            "b_fit_id", "c_fit_id")}, family_y=job["family_y"])
    if full and row.get("status") == "OK" and _Capture.last is not None:
        try:
            _write_full(job, _Capture.last, row)
        except Exception as exc:   # the fit stays a result; the missing extra file is recorded
            row["full_state_file"] = f"NOT WRITTEN: {type(exc).__name__}: {exc}"[:300]
    _Capture.last = None
    return row


def reproduce_job(kind: str, job: dict) -> dict:
    """Unchanged existing B or C job (for the pilot reproduction check)."""
    if kind == "C":
        return ym.fit_job(dict(job), None, None)
    return (rfm if job["exp"] == "A2" else rr3).fit_one(dict(job), None, None)


# ------------------------------------------------------------------------------------------------ checks
def _rows(path) -> dict:
    with open(ROOT / path, newline="", encoding="utf-8") as f:
        return {r["fit_id"]: r for r in csv.DictReader(f)}


def checks(with_data: bool = True) -> dict:
    js = XY.manifest()
    c_rows = _rows(C_PER_FIT)
    a_rows = {s: ym.correct_rows(s) for s in ym.CORRECT}
    bj = XY.b_jobs()
    cj = {j["fit_id"]: j for j in ym.Y.manifest()}
    out = {"fits": len(js), "unique_fit_ids": len({j["fit_id"] for j in js}),
           "by_sub_k": {f"{s}-KT{k}": sum(1 for j in js if j["sub"] == s and j["k_true"] == k)
                        for s in XY.SUBEXP for k in XY.K_LIST},
           "datasets": len({(j["sub"], j["data_seed"]) for j in js}),
           "approval_exists": (PDIR / "APPROVAL.txt").exists(), "run_dir_exists": RUN.exists(),
           "pilot_dir_exists": PILOT_DIR.exists()}
    bad_c, bad_b, bad_rows = [], [], []
    for j in js:
        c, b = cj[j["c_fit_id"]], bj[j["b_fit_id"]]
        for k in set(c) - set(XY.OWN_FIELDS) - set(XY.X_FIELDS[j["sub"]]):
            if str(c[k]) != str(j[k]):
                bad_c.append((j["fit_id"], k))
        for k in set(b) - {"fit_id", "family_y"}:
            if str(b[k]) != str(j[k]):
                bad_b.append((j["fit_id"], k, b[k], j[k]))
        ar = a_rows[j["sub"]].get(j["correct_fit_id"])
        br = a_rows[j["sub"]].get(j["b_fit_id"])
        cr = c_rows.get(j["c_fit_id"])
        for lab, r in (("A", ar), ("B", br), ("C", cr)):
            if r is None or r["status"] != "OK" or str(r["num_iter"]) != str(XY.ITER):
                bad_rows.append((j["fit_id"], lab, None if r is None else r["status"]))
        if ar and br and cr and not (ar["x_hash"] == br["x_hash"] == cr["x_hash"]
                                     and ar["y_hash"] == br["y_hash"] == cr["y_hash"]):
            bad_rows.append((j["fit_id"], "hash A/B/C differ"))
        if br and br["fit_family_x"] != "gaussian":
            bad_rows.append((j["fit_id"], "B not gaussian X", br["fit_family_x"]))
    out.update(d_vs_c_mismatch=bad_c[:20], d_vs_b_mismatch=bad_b[:20], existing_row_problems=bad_rows[:20])
    out["reused_per_fit_sha256_lf"] = {"A_B_YM-P": ym.sha_lf(ROOT / ym.CORRECT["YM-P"]["per_fit"]),
                                       "A_B_YM-B": ym.sha_lf(ROOT / ym.CORRECT["YM-B"]["per_fit"]),
                                       "C": ym.sha_lf(ROOT / C_PER_FIT)}
    cproto = json.loads((ROOT / C_PROTOCOL).read_text())
    out["c_protocol_verify"] = ym.verify_frozen(cproto)
    out["code_vs_c_protocol"] = "every code / analysis / support hash of the C protocol verified (c_protocol_verify)"
    out["code_vs_ab_protocols"] = {s: ym.code_identity(ym.CORRECT[s]["protocol"]) for s in ym.CORRECT}
    out["code_ok"] = not out["c_protocol_verify"] and all(not c["differs"] for c in out["code_vs_ab_protocols"].values())
    out["init_independence"] = ym.init_independence()
    pj = XY.pilot_jobs()
    out["pilot_ids"] = [j["fit_id"] for j in pj]
    out["pilot_uses_research_data"] = any(j["rep"] in XY.REPS for j in pj)
    hashes, hash_bad = {}, []
    if with_data:
        for j in js:
            dd = XY.data_for(j)
            hx, hy = kd.array_hash(dd["X"]), kd.array_hash(dd["Y"])
            hashes[j["fit_id"]] = {"x_hash": hx, "y_hash": hy}
            cr = c_rows[j["c_fit_id"]]
            if (hx, hy) != (cr["x_hash"], cr["y_hash"]):
                hash_bad.append(j["fit_id"])
        seen = {(h["x_hash"], h["y_hash"]) for h in hashes.values()}
        for j in pj:
            dd = XY.data_for(j)
            if (kd.array_hash(dd["X"]), kd.array_hash(dd["Y"])) in seen or not np.all(np.isfinite(dd["Y"])):
                hash_bad.append(j["fit_id"])
    out["data_hash_mismatch"], out["data_checked"] = hash_bad, with_data
    out["ok"] = bool(out["fits"] == XY.CAP == out["unique_fit_ids"] and out["datasets"] == 40 and not bad_c
                     and not bad_b and not bad_rows and out["code_ok"] and out["init_independence"]["ok"]
                     and not out["pilot_uses_research_data"] and with_data and not hash_bad
                     and not out["approval_exists"] and not out["run_dir_exists"] and not out["pilot_dir_exists"])
    return out, hashes


# ------------------------------------------------------------------------------------------------ freeze
def verify_frozen(proto: dict) -> list[str]:
    bad = [f"code {p}" for p, h in proto["code_sha256_lf"].items() if ym.sha_lf(ROOT / p) != h]
    bad += [f"analysis code {p}" for p, h in proto["analysis_code_sha256_lf"].items() if ym.sha_lf(ROOT / p) != h]
    bad += [f"support {f}" for f, h in proto["support_files_sha256_lf"].items() if ym.sha_lf(PDIR / f) != h]
    cur = {"A_B_YM-P": ym.sha_lf(ROOT / ym.CORRECT["YM-P"]["per_fit"]),
           "A_B_YM-B": ym.sha_lf(ROOT / ym.CORRECT["YM-B"]["per_fit"]), "C": ym.sha_lf(ROOT / C_PER_FIT)}
    bad += [f"reused {k}" for k, h in proto["reused_per_fit_sha256_lf"].items() if cur[k] != h]
    if rm.manifest_sha(XY.manifest()) != proto["manifest_sha256"]:
        bad.append("manifest")
    return bad


def cmd_freeze() -> None:
    if PDIR.exists():
        raise rm.Stop(f"{PDIR} exists (write-once)")
    dirty = rm._git("status", "--porcelain", "--", *OWN_CODE, *ANALYSIS_CODE)
    if dirty:
        raise rm.Stop(f"commit the code first: {dirty}")
    ck, hashes = checks()
    if not ck["ok"]:
        raise rm.Stop(f"freeze checks failed: {json.dumps(ck, default=str)[:3000]}")
    js = XY.manifest()
    PDIR.mkdir(parents=True, exist_ok=False)
    rm.write_csv_new(PDIR / "manifest.csv", js, JOB_FIELDS)
    with open(PDIR / "expected_hashes.json", "x", newline="\n") as f:
        json.dump(hashes, f, indent=1, sort_keys=True)
    with open(PDIR / "correspondence.json", "x", newline="\n") as f:
        json.dump(ck, f, indent=1, sort_keys=True, default=str)
    import analyze_formal_xy_misspec as ax  # noqa: F401  (must import cleanly before freeze)
    proto = {
        "experiment": "FORMAL XY-MISSPEC (cell D)", "design_version": XY.DESIGN_VERSION,
        "protocol_version": "xy-misspec-v1",
        "decision": "the researcher approved on 2026-12-18 (session instruction section 6) the 80 new fits of cell D "
                    "(X Gaussian + Y Gaussian), with A, B, C taken from existing results",
        "question": "does the effect of the X family specification depend on the Y family specification and vice "
                    "versa; how does misspecifying both compare with misspecifying one?",
        "cells": {"A": "X Poisson + Y correct (A2 F1 / R1A P-COR)", "B": "X Gaussian + Y correct (A2 FG / R1A P-FG)",
                  "C": "X Poisson + Y Gaussian (Y-MISSPEC)", "D": "X Gaussian + Y Gaussian (new)"},
        "contrast_note": "family + link / conditional-mean structure + variance function together; not a pure family "
                         "effect",
        "planned_after_A_B_C_known": "yes: A, B, C results (incl. the #214 re-aggregation) were known; D is new; the "
                                     "metric, contrasts and analysis are fixed here before any D fit",
        "sub_experiments": XY.SUBEXP, "k_true": list(XY.K_LIST), "reps": list(XY.REPS), "inits": list(XY.INITS),
        "num_iter": XY.ITER, "L": 10, "n": 150, "d": 15, "k_fit": "K_TRUE (known)",
        "estimator": "formal_model.fit_formal (unchanged), family_x = family_y = 'gaussian', mu estimated",
        "pairing": {"rule": "D job = C job with only the X family changed = B job with only family_y changed",
                    "checks": {k: ck[k] for k in ("d_vs_c_mismatch", "d_vs_b_mismatch", "existing_row_problems",
                                                  "data_hash_mismatch", "code_ok", "c_protocol_verify")},
                    "code_vs_c_protocol": ck["code_vs_c_protocol"],
                    "code_vs_ab_protocols": ck["code_vs_ab_protocols"], "init_independence": ck["init_independence"]},
        "reused_per_fit_sha256_lf": ck["reused_per_fit_sha256_lf"],
        "expected_new_fits": len(js), "cap": len(js), "manifest_sha256": rm.manifest_sha(js),
        "manifest_file_sha256_lf": ym.sha_lf(PDIR / "manifest.csv"),
        "analysis_plan": ANALYSIS_PLAN, "stop_conditions": STOP_CONDITIONS,
        "pilot": {"d_pilot_fits": ck["pilot_ids"], "reproduction": "1 B + 1 C existing fit per series (K 7, rep 0, "
                  "t 0) with the current code; rmse_c_mean, Q_strict, w_hat, x_hash, y_hash must equal the frozen "
                  "rows; technical, never a result; execute refuses unless it passed"},
        "saved_state": "run/states/<fit_id>.npz (the standard state of the lineage) + run/states_full/<fit_id>.npz "
                       "(all arrays of the fit result, truth, X, Y, masks)",
        "approval_scope": "APPROVAL.txt naming this protocol's SHA-256 + 'APPROVED-BY-RESEARCHER' approves the "
                          "technical pilot (6 fits), the 80 main fits, resumes, and the single frozen analysis",
        "time_estimate": TIME_ESTIMATE, "workers": N_WORKERS, "session": sv3.SESSION_VERSION,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
        "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE, *ANALYSIS_CODE),
        "python": sys.version, "numpy": np.__version__,
        "code_sha256_lf": {p: ym.sha_lf(ROOT / p) for p in OWN_CODE},
        "analysis_code_sha256_lf": {p: ym.sha_lf(ROOT / p) for p in ANALYSIS_CODE},
        "support_files_sha256_lf": {f: ym.sha_lf(PDIR / f) for f in SUPPORT_FILES},
        "hash_convention": "text files: SHA-256 after CRLF -> LF; NPZ: raw bytes"}
    with open(PDIR / "protocol.json", "x", newline="\n") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol sha256", rm.sha256_file(PDIR / "protocol.json"), "new fits", len(js))


# ------------------------------------------------------------------------------------------------ pilot / run
def _repro_specs() -> list[tuple[str, dict, dict]]:
    """(kind, job, frozen row) for 1 B and 1 C fit per series (K 7, rep 0, t 0)."""
    d0 = {j["sub"]: j for j in XY.manifest() if j["k_true"] == 7 and j["rep"] == 0 and j["t"] == 0}
    bj = XY.b_jobs()
    cj = {j["fit_id"]: j for j in ym.Y.manifest()}
    c_rows = _rows(C_PER_FIT)
    out = []
    for sub, j in sorted(d0.items()):
        out.append(("B", bj[j["b_fit_id"]], ym.correct_rows(sub)[j["b_fit_id"]]))
        out.append(("C", cj[j["c_fit_id"]], c_rows[j["c_fit_id"]]))
    return out


def _approved() -> str:
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = verify_frozen(proto)
    if bad:
        raise rm.Stop(f"differs from the frozen protocol: {bad}")
    sha = rm.sha256_file(PDIR / "protocol.json")
    appr = PDIR / "APPROVAL.txt"
    text = appr.read_text(encoding="utf-8-sig") if appr.exists() else ""
    if sha not in text or APPROVAL_LINE not in text:
        raise rm.Stop("not approved: protocol/APPROVAL.txt must name the protocol SHA-256 and the approval line")
    return sha


def _pilot_worker(kind: str, job: dict) -> dict:
    return fit_job(job, None, None, full=False) if kind == "D" else reproduce_job(kind, job)


def cmd_pilot() -> None:
    sha = _approved()
    PILOT_DIR.mkdir(parents=True, exist_ok=False)
    specs = [("D", j, None) for j in XY.pilot_jobs()] + _repro_specs()
    rows, repro = [], []
    t0 = time.time()
    with ProcessPoolExecutor(len(specs)) as ex:
        futs = {ex.submit(_pilot_worker, k, j): (k, j, fr) for k, j, fr in specs}
        for fu in as_completed(futs):
            k, j, fr = futs[fu]
            r = fu.result()
            r["pilot_kind"] = k
            rows.append(r)
            print(k, r["fit_id"], r["status"], r["runtime_s"], flush=True)
            if fr is not None:
                eq = {c: str(r.get(c)) == str(fr.get(c)) for c in ("x_hash", "y_hash", "rmse_c_mean", "Q_strict",
                                                                    "w_hat")}
                repro.append({"kind": k, "fit_id": r["fit_id"], **eq, "all_equal": all(eq.values())})
    rm.write_csv_new(PILOT_DIR / "pilot.csv", sorted(rows, key=lambda r: r["fit_id"]), FIELDS + ["pilot_kind"])
    ok = all(r["status"] == "OK" for r in rows) and len(repro) == 4 and all(x["all_equal"] for x in repro)
    with open(PILOT_DIR / "pilot_info.json", "x") as f:
        json.dump({"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"), "n_fits": len(rows),
                   "reproduction": repro, "all_ok": ok, "wall_s": round(time.time() - t0, 1),
                   "runtime_s": {r["fit_id"]: r["runtime_s"] for r in rows}, "note": "technical pilot, not a result",
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)
    if not ok:
        raise rm.Stop("pilot failed: inspect pilot/ before the main run")


def cmd_execute(resume: bool) -> None:
    sha = _approved()
    info = PILOT_DIR / "pilot_info.json"
    if not info.exists() or not json.loads(info.read_text()).get("all_ok"):
        raise rm.Stop("the technical pilot has not passed")
    exp = json.loads((PDIR / "expected_hashes.json").read_text())
    js = XY.manifest()
    sv3.run_session(js, RUN, fit_job, lambda j: exp[j["fit_id"]], resume=resume, cap=len(js), fields=FIELDS,
                    n_workers=N_WORKERS,
                    runinfo={"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"),
                             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                             "python": sys.version, "numpy": np.__version__, "workers": N_WORKERS,
                             "command": " ".join(sys.argv)})


def cmd_analyze() -> None:
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = verify_frozen(proto)
    if bad:
        raise SystemExit(f"refused: differs from the frozen protocol {bad}")
    import analyze_formal_xy_misspec as ax
    ax.main()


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
