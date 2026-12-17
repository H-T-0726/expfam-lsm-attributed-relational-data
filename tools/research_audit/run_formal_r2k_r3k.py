"""Runner of FORMAL R2-K (n) / R3-K (d) K-selection experiments.  Design: formal_r2k_r3k_design.py.

modes   check                 reuse identity, seeds, information, fit counts; no fit, writes nothing
        freeze                protocol_v2/{protocol.json, manifest.csv, preflight.json, information_pre_fit.csv,
                              reuse_map.csv}; refuses unless the reused R1B v2 / R3 data hashes and the estimator code
                              hashes equal those frozen for R1B v2, the reused per_fit.csv files are content-identical
                              to their result commits, and the regenerated support files equal protocol (v1) byte for
                              byte.  protocol/ (v1, sha b12d4090...) is kept unchanged and superseded (never executed)
        smoke                 technical pilot on PILOT datasets (rep 100, never research data): 8 edge fits with 3
                              iterations (states 1, 2, 3, C_Lap at each) + 4 timing fits with 40 iterations; writes
                              pilot/smoke.csv with runtime and peak memory
        execute [--resume]    REFUSES unless protocol_v2/APPROVAL.txt names the protocol SHA-256 and contains
                              'APPROVED-BY-RESEARCHER' (written by the researcher, not by an agent)
Fits go through run_formal_r1r3.fit_one with the R1B v2 settings (snapshots 10, 20; C_Lap at 10 / 20 / 40); the data
function is the R2-K / R3-K one (set inside each worker; formal_r1r3_design.py itself is not modified).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_r1b_v2 as rb2  # noqa: E402
import run_formal_r1r3 as rr3  # noqa: E402

rm, r3d, kd, fmod, rd = rr3.rm, rr3.r3d, rr3.kd, rr3.fmod, rr3.rd
import formal_r2k_r3k_design as D  # noqa: E402

ROOT = rr3.ROOT
OUT = ROOT / "expfam" / "results" / "formal_r2k_r3k_20261211"
PDIR_V1 = OUT / "protocol"        # v1 (sha b12d4090...): frozen, superseded, never executed; kept unchanged
PDIR = OUT / "protocol_v2"
PROTOCOL_VERSION = "r2k-r3k-v2"
SUPPORT_FILES = ("manifest.csv", "reuse_map.csv", "preflight.json", "information_pre_fit.csv")
REVISION = {
    "from": "protocol/protocol.json sha256 b12d4090c40aa7e9e44c3783e9bf182629810820ec3b1d594f16d6aab595d932 "
            "(frozen 2026-12-11, never approved, never executed; kept unchanged)",
    "unchanged": "experiment conditions, datasets, manifest (2,400 fits, same manifest sha), 40 iterations, candidate "
                 "range, estimator (fit_one / fit_formal), criteria C_Q and C_Lap v2 and their computation, selection "
                 "rule, seeds, pilot",
    "HIGH-01": "runner: bounded submission (at most `workers` fits in flight); on a stop condition no new fit is "
               "submitted, fits already running are completed and recorded, fits never submitted are counted as not "
               "started (stop_*.json); NPZ written to run/tmp/<fit_id>/ by the worker and moved into run/states/ by "
               "the main process before its CSV row is written and fsynced; resume audits per_fit.csv (header, "
               "partial last row, duplicates, unknown ids, STOP_DATA_HASH rows, NPZ existence and SHA-256) and "
               "quarantines orphan NPZ / tmp leftovers to run/quarantine_<time>/ (moved, not deleted; the fit is "
               "re-run); the '> 10% failed among the first 80' rule counts the first 80 rows of per_fit.csv "
               "cumulatively across sessions",
    "HIGH-02": "analysis: planned / selectable / incomplete (by reason) counts, selectable rate, correct rate among "
               "selectable and success rate over all planned datasets (incomplete = not a success), each with its "
               "denominator and Wilson 95% CI; comparisons report compared and excluded datasets and are given both "
               "among selectable datasets and over all planned datasets; a decrease of under-selection that comes with "
               "more incomplete datasets is not called an improvement (reading rule 1)",
    "MEDIUM-01": "the R1B v2 / R3 per_fit.csv SHA-256 in protocol v1 (4d5e0cb0..., 71362a55...) were of CRLF working "
                 "copies (core.autocrlf = true); the LF-normalised SHA-256 equal the reported a510c3f7... / "
                 "37d69108..., and the content is identical (rows, columns, fit_id, every cell) to the git blobs of the "
                 "result commits and to the original run directory.  All text hashes are now recorded and checked "
                 "LF-normalised (raw also recorded); execute and the analysis verify code, analysis code, support files "
                 "and the reused primary files against this protocol before running",
}
REUSED_PRIMARY = {  # path -> (result commit, LF sha256 reported in the result reports / registry)
    "expfam/results/formal_r1r3_20261207/r1b_v2/run/per_fit.csv":
        ("caf5d55", "a510c3f799f691575f4e77867cb16ff95fa67b3d4d31cfe434e749c4f53dd9a6"),
    "expfam/results/formal_r1r3_20261207/r3/run/per_fit.csv":
        ("f20dd38", "37d69108f4ac2b6d6eb5701320e94736e536cd6da1030c564cdcc642944078d1"),
    "expfam/results/formal_r1r3_20261207/r1b_v2/protocol/preflight.json": ("caf5d55", None),
    "expfam/results/formal_r1r3_20261207/r3/protocol/preflight.json": ("f20dd38", None),
}
ORIGINAL_RUN_ROOT = ROOT.parent / "kennkyu-r1r3"   # where R1B v2 / R3 were executed (checked at freeze if present)
R1B2 = rb2.OUT
R3 = rr3.OUT / "r3"
N_WORKERS = rr3.N_WORKERS
APPROVAL_LINE = rr3.APPROVAL_LINE
OWN_CODE = sorted(set(rb2.OWN_CODE) | {"expfam/src/experimental/formal_r2k_r3k_design.py",
                                       "tools/research_audit/run_formal_r2k_r3k.py"})
ANALYSIS_CODE = ["tools/research_audit/analyze_formal_r1r3.py", "tools/research_audit/analyze_formal_r2k_r3k.py"]
FIELDS = list(dict.fromkeys(["fit_id", "exp", "mode", "n", "d"] + rb2.FIELDS + ["peak_mem_mb"]))
PILOT_REP = 100
SMOKE_ITER = 3
SMOKE_CASES = [  # (exp, mode, n, d, K_TRUE, k)
    ("R2K", "", 300, 15, 9, 12), ("R2K", "", 300, 15, 3, 1), ("R2K", "", 75, 15, 9, 12), ("R2K", "", 75, 15, 3, 1),
    ("R3K", "B", 150, 5, 9, 12), ("R3K", "A", 150, 60, 9, 12), ("R3K", "B", 150, 60, 3, 1), ("R3K", "A", 150, 5, 9, 6)]
TIMING_CASES = [("R2K", "", 300, 15, 9, 12), ("R2K", "", 300, 15, 3, 3), ("R2K", "", 75, 15, 9, 12),
                ("R3K", "B", 150, 5, 9, 12)]

ANALYSIS_PLAN = {
    "unit": "dataset (exp, condition, K_TRUE, rep).  The 2 inits are averaged within a dataset (criterion mean over "
            "inits per candidate), never treated as independent samples.  Failed fits are results (never retried); a "
            "dataset with a failed or incomplete candidate gets outcome 'incomplete' for that criterion (counted).",
    "selection": "per dataset x criterion (C_Q, C_Lap v2) x state (10, 20, 40; PRIMARY 40): K_hat = argmin over the "
                 "candidates max(1, K_TRUE-3)..K_TRUE+3 of the 2-init mean (ties within 1e-9 -> smaller K); C_Lap "
                 "only if every candidate fit has C_Lap_status OK.  Same rule as R1B v2 (analyze_formal_r1r3.select).",
    "denominators": "per cell (condition x K_TRUE x criterion x state), each count with its denominator: planned "
                    "datasets (10), selectable datasets (all candidate fits OK and, for C_Lap, every C_Lap_status OK), "
                    "incomplete datasets split by reason (fit_failed: a candidate fit not OK; clap_not_ok: fits OK "
                    "but a C_Lap_status not OK, e.g. NO_OK_START), selectable rate = selectable / planned, correct rate "
                    "among selectable = correct / selectable, success rate over planned = correct / planned (an "
                    "incomplete dataset is not a success), under and over rates among selectable and over planned; "
                    "every rate with its Wilson 95% CI.  C_Lap's computation and conditions are unchanged; NO_OK_START "
                    "is accepted as a limit of the current criterion and never imputed.",
    "outcomes": "per cell (condition x K_TRUE x criterion x state): correct / under / over counts, correct rate with "
                "Wilson 95% CI (see denominators), under rate, over rate, mean and max |K_hat - K_TRUE|, edge hits (K_hat at the lower "
                "candidate end when that end is > 1, or at the upper end; the lower end 1 for K_TRUE 3 is the natural "
                "boundary and is reported but not called an edge hit), criterion gaps gap-1 = C(K_TRUE-1) - C(K_TRUE) "
                "and gap+1 = C(K_TRUE+1) - C(K_TRUE) and margin = min_{k != K_TRUE} C(k) - C(K_TRUE), raw and divided "
                "by n (the criteria scale with n), init agreement (K_hat of init 0 == init 1) and agreement of each "
                "init with the 2-init mean selection, C_Q vs C_Lap agreement, runtime (median per condition and k).",
    "pairing": "R2-K across n: independent datasets (different seeds) -> unpaired comparisons (difference of "
               "proportions with Newcombe hybrid-score 95% CI, two-sided Fisher exact p, descriptive).  R3-K across d "
               "and between modes A / B at the same d: same Z and Y per dataset -> paired (discordant counts, exact "
               "McNemar p, descriptive).  C_Q vs C_Lap within a cell: paired (exact McNemar, descriptive).  The "
               "baseline (n 150, d 15) is the same 400 R1B v2 fits for R2-K and both R3-K modes.  Every comparison "
               "is given twice: (i) among selectable datasets (paired: datasets selectable on both sides; unpaired: "
               "selectable datasets of each side) and (ii) over all planned datasets with incomplete = not correct "
               "(paired: all 10 pairs).  Each row states the planned, compared and excluded (incomplete) counts per "
               "side.",
    "primary_questions": "Q1 (R2-K): does the under-selection at K_TRUE = 9 (R1B v2 at n = 150, iteration 40: C_Q "
                         "3/10 under, C_Lap 0/10 under) decrease at n = 300 and increase at n = 75?  Q2 (R2-K): the correct / "
                         "under / over profile over n for K_TRUE 3, 7, 9 and both criteria.  Q3 (R3-K): the same "
                         "profile over d in mode A (column information fixed: total X information grows with d) and "
                         "mode B (total X information fixed), and the paired A - B difference at d 5 and 60.  Q4: the "
                         "relation of the outcomes to the pre-fit information (per-direction X eigenvalues, per-node Y "
                         "information, their sum per direction).",
    "inference": "No confirmatory hypothesis test.  With 10 datasets per cell and a high baseline correct rate no "
                 "test of an n or d effect has useful power (example: 7/10 -> 10/10 gives Fisher p = 0.21).  All "
                 "p-values are descriptive and unadjusted and are labelled as such; conclusions are stated as counts "
                 "with Wilson / Newcombe intervals.",
    "reading_rules": "(1) For C_Q: 'under-selection at K_TRUE 9 decreases with n' is reported as OBSERVED only if "
                     "the under count at n = 300 is lower than at n = 150 at iteration 40, and is called 'consistent "
                     "with the information explanation' only if additionally n = 75 >= n = 150 >= n = 300 in under "
                     "counts.  A lower under count is called an improvement of selection only if the success count over "
                     "all planned datasets is higher and the incomplete count is not higher; if the incomplete count "
                     "rose, the decrease is reported as 'not interpretable as improvement (incomplete increased)'.  The "
                     "same guard applies to every under / correct statement across n, d and modes.  For C_Lap (0 under at n = 150) only 'under-selection appears at n = 75' and 'none at "
                     "n = 300' are evaluated.  Otherwise the observed pattern is reported as it is (no effect / "
                     "opposite / non-monotone are valid results).  (2) Every selection statement is 'at 40 fixed iterations' (no "
                     "convergence claim, KI-024); a statement whose direction differs between the iteration-20 and "
                     "iteration-40 states is marked truncation-dependent and not used as a conclusion.  (3) d = 5 with "
                     "K_TRUE 7 / 9 (d < K_TRUE, rank F = 5) is tabulated separately and not pooled into d trends.  "
                     "(4) Edge hits at the candidate ends are reported as 'the true optimum may lie outside the grid'; "
                     "the grid is centred on the true K (a design limit, not available on real data).  (5) C_Q is a "
                     "Q-based complete-data criterion, not Schwarz BIC (KI-010).",
    "information": "pre-fit (true parameters, before any fit), per dataset: population J_X eigenvalues, sample J_X "
                   "eigenvalues (mean over nodes of sum_c A''(eta_ic) f_c f_c^T), rank F, population per-direction Y "
                   "information I_Y(n), sample per-node Y information matrix eigenvalues (mean over nodes of w^2 sum_j "
                   "A''(eta_ij) z_j z_j^T), eigenvalues of their sum, predicted RMSE.  Relation to outcomes: per cell "
                   "tables and dataset-level Spearman correlation of min-direction total information with gap-1 / n "
                   "(descriptive).",
    "reproducibility": "R3 twins (160 K = K_TRUE fits, same jobs as R3): max |difference| of rmse_c_mean and C_Q at "
                       "iteration 40, reported (identity expected; a difference is reported, not corrected).",
}
STOP_CONDITIONS = ("data hash mismatch with the frozen preflight (a STOP_DATA_HASH row also blocks --resume); code, "
                   "analysis code, support file or reused primary file differing from protocol_v2 (LF-normalised "
                   "SHA-256); cap reached; disk < 5 GB; > 8 failed fits among the first 80 rows of per_fit.csv, counted "
                   "cumulatively over sessions and evaluated once, when the 80th row is recorded (stopped for "
                   "inspection; a later --resume is the researcher's decision and does not re-trigger it); an exception "
                   "outside a fit (worker crash); approval missing.  On a stop no new fit is submitted, running fits "
                   "are completed and recorded, the rest are 'not started' (stop_*.json).  A stopped run is resumed "
                   "only with --resume: recorded fits are never re-run or dropped; a fit without a CSV row is run "
                   "(again) and its orphan NPZ / tmp files are quarantined, not deleted.")


# ------------------------------------------------------------------------------------------------ hashes
def sha_lf(p) -> str:
    """SHA-256 of a text file with CRLF normalised to LF (core.autocrlf = true checks text out as CRLF)."""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha_variants(p) -> set[str]:
    """SHA-256 of the file as is, LF-normalised and CRLF-normalised: the R1B v2 protocol recorded raw hashes of a
    checkout in which some text files were CRLF and some LF, so equality is tested up to line endings."""
    lf = Path(p).read_bytes().replace(b"\r\n", b"\n")
    return {hashlib.sha256(Path(p).read_bytes()).hexdigest(), hashlib.sha256(lf).hexdigest(),
            hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}


def _git_blob(commit: str, path: str) -> bytes:
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout


def csv_identity(a: bytes, b: bytes) -> dict:
    """Content comparison of two CSV files: header, row count, fit_id order, every cell (string) and every numeric
    cell (float, NaN == NaN).  Line endings are irrelevant to the parse."""
    ra = list(csv.reader(io.StringIO(a.decode("utf-8"), newline="")))
    rb = list(csv.reader(io.StringIO(b.decode("utf-8"), newline="")))
    out = {"header_equal": ra[:1] == rb[:1], "rows_a": len(ra) - 1, "rows_b": len(rb) - 1,
           "columns": len(ra[0]) if ra else 0}
    if not out["header_equal"] or len(ra) != len(rb):
        return dict(out, identical=False)
    i_id = ra[0].index("fit_id") if "fit_id" in ra[0] else None
    out["fit_id_equal"] = i_id is None or [r[i_id] for r in ra[1:]] == [r[i_id] for r in rb[1:]]
    cells = diff = num = 0
    for x, y in zip(ra[1:], rb[1:]):
        if len(x) != len(y):
            diff += 1
            continue
        for u, v in zip(x, y):
            cells += 1
            diff += u != v
            try:
                fu, fv = float(u), float(v)
            except ValueError:
                continue
            num += 1
            diff += not (fu == fv or (np.isnan(fu) and np.isnan(fv)))
    out.update(cells=cells, numeric_cells=num, differing=diff, identical=bool(out["fit_id_equal"] and diff == 0))
    return out


def primary_checks() -> dict:
    """Reused primary files: raw and LF SHA-256, LF SHA vs the reported value, content vs the result-commit blob and
    (if present) the original run directory."""
    out = {}
    for path, (commit, reported) in REUSED_PRIMARY.items():
        disk = (ROOT / path).read_bytes()
        blob = _git_blob(commit, path)
        rec = {"sha256_raw": hashlib.sha256(disk).hexdigest(), "sha256_lf": sha_lf(ROOT / path),
               "crlf_in_working_copy": b"\r\n" in disk, "result_commit": commit,
               "blob_sha256": hashlib.sha256(blob).hexdigest()}
        rec["lf_equals_blob"] = rec["sha256_lf"] == rec["blob_sha256"]
        if reported:
            rec["reported_sha256"] = reported
            rec["lf_equals_reported"] = rec["sha256_lf"] == reported
        if path.endswith(".csv"):
            rec["content_vs_blob"] = csv_identity(disk, blob)
        orig = ORIGINAL_RUN_ROOT / path
        rec["original_run_copy"] = str(orig) if orig.exists() else None
        if orig.exists():
            ob = orig.read_bytes()
            rec["original_sha256_raw"] = hashlib.sha256(ob).hexdigest()
            if path.endswith(".csv"):
                rec["content_vs_original"] = csv_identity(disk, ob)
        out[path] = rec
    return out


def _primary_ok(pc: dict) -> bool:
    return all(r["lf_equals_blob"] and r.get("lf_equals_reported", True)
               and r.get("content_vs_blob", {"identical": True})["identical"]
               and r.get("content_vs_original", {"identical": True})["identical"] for r in pc.values())


def verify_frozen(proto: dict, pdir: Path = None) -> list[str]:
    """Everything frozen in protocol_v2 that execute and the analysis rely on, LF-normalised.  Returns problems."""
    pdir = pdir or PDIR
    bad = [f"code {p}" for p, h in proto["code_sha256_lf"].items() if sha_lf(ROOT / p) != h]
    bad += [f"analysis code {p}" for p, h in proto["analysis_code_sha256_lf"].items() if sha_lf(ROOT / p) != h]
    bad += [f"support file {f}" for f, h in proto["support_files_sha256_lf"].items() if sha_lf(pdir / f) != h]
    bad += [f"reused primary {p}" for p, r in proto["reused_primary"].items() if sha_lf(ROOT / p) != r["sha256_lf"]]
    return bad


# ------------------------------------------------------------------------------------------------ fits
def _peak_mb() -> float:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 1e6, 1)
    except Exception:  # pragma: no cover
        return float("nan")


def fit_job(job: dict, state_dir: str | None, expected: dict | None, num_iter: int | None = None,
            snapshots: tuple = D.SNAPSHOTS) -> dict:
    r3d.R1B_SNAPSHOTS = tuple(snapshots)   # per worker process; formal_r1r3_design.py is unchanged
    r3d.job_data = D.job_data              # per worker process: n-aware data function (identical at n = 150)
    row = rr3.fit_one(dict(job, exp="R1B"), state_dir, expected, num_iter)
    row.update(exp=job["exp"], mode=job["mode"], n=job["n"], d=job["d"], protocol_version=PROTOCOL_VERSION,
               peak_mem_mb=_peak_mb())
    return row


# ------------------------------------------------------------------------------------------------ information
def information_rows() -> list[dict]:
    rows = []
    for exp, mode, n, d in D.conditions():
        for kt in D.K_LIST:
            for rep in D.REPS:
                j = D._job(exp, mode, n, d, kt, rep, kt, 0)
                g = D.job_data(j)
                Z, F, mu, w0, w = g["Z"], g["F"], g["mu"], g["w0"], g["w"]
                pj = np.linalg.eigvalsh(r3d.population_jx(g["spec"], g["U"]))
                sj = np.linalg.eigvalsh(rd.sample_jx(g["fams"], mu, F, Z))
                A = rd.a2("bernoulli", w0 + w * Z @ Z.T)
                np.fill_diagonal(A, 0.0)
                JY = w * w * np.einsum("ij,ja,jb->ab", A, Z, Z) / n          # mean over nodes
                yj = np.linalg.eigvalsh(JY)
                tot = np.linalg.eigvalsh(JY + rd.sample_jx(g["fams"], mu, F, Z))
                iy = r3d.y_info(kt, w0, w, n)
                pr = rd.predicted_rmse(Z, g["fams"], mu, F, w0, w)
                X = g["X"]
                rows.append({"exp": exp, "mode": mode, "n": n, "d": d, "k_true": kt, "rep": rep,
                             "data_seed": j["data_seed"], "col_target": D.col_target(j),
                             "rank_deficient": D.rank_deficient(d, kt), "rank_F": int(np.linalg.matrix_rank(F)),
                             "pop_jx_eig": json.dumps([round(float(v), 6) for v in pj]),
                             "pop_jx_eig_min": float(pj.min()), "pop_jx_eig_max": float(pj.max()),
                             "pop_jx_trace": float(pj.sum()),
                             "sample_jx_eig": json.dumps([round(float(v), 6) for v in sj]),
                             "sample_jx_eig_min": float(sj.min()), "sample_jx_eig_max": float(sj.max()),
                             "pop_iy_per_direction": iy,
                             "sample_jy_eig_min": float(yj.min()), "sample_jy_eig_max": float(yj.max()),
                             "sample_total_eig_min": float(tot.min()), "sample_total_eig_max": float(tot.max()),
                             "pop_total_dir_min": float(pj.min() + iy), "pop_total_dir_max": float(pj.max() + iy),
                             "x_over_y_trace": float(pj.sum() / (iy * kt)), "pred_rmse": pr["pred_rmse"],
                             "x_max": float(X.max()), "x_mean": float(X.mean()),
                             "x_zero_frac": float((X == 0).mean()),
                             "y_density": float(g["Y"][np.triu_indices(n, 1)].mean()), "w0": w0, "w": w})
    return rows


def preflight(jobs: list[dict]) -> dict:
    out = {}
    for j in jobs:
        key = D.pkey(j)
        if key in out:
            continue
        g = D.job_data(j)
        X, Y = g["X"], g["Y"]
        out[key] = {"x_hash": kd.array_hash(X), "y_hash": kd.array_hash(Y), "data_seed": int(j["data_seed"]),
                    "n": int(j["n"]), "d": int(j["d"]), "x_max": float(X.max()),
                    "const_cols": int(np.sum(X.std(axis=0) == 0)),
                    "y_mean": float(Y[np.triu_indices(Y.shape[0], 1)].mean()),
                    "y_symmetric": bool(np.allclose(Y, Y.T)),
                    "finite": bool(np.all(np.isfinite(X)) and np.all(np.isfinite(Y))),
                    "count_ok": bool(np.all(X >= 0) and np.all(X == np.round(X)))}
    return out


def reuse_checks() -> dict:
    """Reused baseline = R1B v2 fits; R3 twins = R3 fits.  Data hashes and estimator code must be identical."""
    out = {}
    pre_b = json.loads((R1B2 / "protocol" / "preflight.json").read_text())
    bad = []
    for j in D.baseline_jobs():
        if j["t"] or j["k"] != j["k_true"]:
            continue
        g = D.job_data(j)
        ref = pre_b[rr3.pkey(dict(j, study="R1", mode=""))]
        if (kd.array_hash(g["X"]), kd.array_hash(g["Y"])) != (ref["x_hash"], ref["y_hash"]):
            bad.append(j["fit_id"])
    out["baseline_datasets_checked"] = len({(j["k_true"], j["rep"]) for j in D.baseline_jobs()})
    out["baseline_hash_mismatch"] = bad
    pre_r3 = json.loads((R3 / "protocol" / "preflight.json").read_text())
    bad3, n3 = [], 0
    for fid in D.r3_twin_map():
        j = next(x for x in D.manifest() if x["fit_id"] == fid)
        g = D.job_data(j)
        ref = pre_r3[rr3.pkey(dict(j, study="R3" + j["mode"]))]
        n3 += 1
        if (kd.array_hash(g["X"]), kd.array_hash(g["Y"])) != (ref["x_hash"], ref["y_hash"]):
            bad3.append(fid)
    out["r3_twins_checked"], out["r3_twin_hash_mismatch"] = n3, bad3
    pb = json.loads((R1B2 / "protocol" / "protocol.json").read_text())
    shared = sorted(set(pb["code_sha256"]) & set(OWN_CODE))
    out["estimator_code_differs_from_r1b_v2"] = [p for p in shared if pb["code_sha256"][p] not in sha_variants(ROOT / p)]
    df = list(csv.DictReader(open(R1B2 / "run" / "per_fit.csv", newline="")))
    by = {r["fit_id"]: r for r in df}
    need = set(D.reuse_map().values())
    out["reused_r1b_v2_fits"] = len(need)
    out["reused_missing"] = sorted(need - set(by))
    out["reused_not_ok"] = sorted(i for i in need if i in by and by[i]["status"] != "OK")
    out["reused_num_iter"] = sorted({by[i]["num_iter"] for i in need if i in by})
    out["r1b_v2_per_fit_sha256_lf"] = sha_lf(R1B2 / "run" / "per_fit.csv")
    out["r1b_v2_protocol_sha256"] = rm.sha256_file(R1B2 / "protocol" / "protocol.json")
    out["r3_per_fit_sha256_lf"] = sha_lf(R3 / "run" / "per_fit.csv")
    out["r3_protocol_sha256"] = rm.sha256_file(R3 / "protocol" / "protocol.json")
    return out


def cmd_check() -> dict:
    man = D.manifest()
    rc = reuse_checks()
    seeds = D.new_data_seeds()
    import formal_main_design as fm
    old = {kd.data_seed(se, kt, r) for se in kd.SERIES for kt in range(1, 11) for r in range(20)}
    return {"new_fits": len(man), "cap": D.CAP, "unique_ids": len({j["fit_id"] for j in man}),
            "baseline_virtual_fits": len(D.reuse_map()), "r3_twins": len(D.r3_twin_map()),
            "seed_overlap": {"r1r3": len(seeds & r3d.new_data_seeds()), "robust": len(seeds & rd.new_data_seeds()),
                             "main": len(seeds & fm.new_data_seeds()), "k_exp2": len(seeds & old)},
            "y_calibration": {k: r3d.y_calibration("I", k) for k in D.K_LIST}, **rc}


def cmd_freeze() -> None:
    if PDIR.exists():
        raise rm.Stop(f"{PDIR} exists (write-once)")
    pdir = PDIR
    man = D.manifest()
    if len(man) > D.CAP:
        raise rm.Stop("cap")
    rc = reuse_checks()
    if (rc["baseline_hash_mismatch"] or rc["r3_twin_hash_mismatch"] or rc["estimator_code_differs_from_r1b_v2"]
            or rc["reused_missing"] or rc["reused_not_ok"] or rc["reused_num_iter"] != ["40"]):
        raise rm.Stop(f"reuse check failed: {rc}")
    pc = primary_checks()
    if not _primary_ok(pc):
        raise rm.Stop(f"reused primary files differ: {pc}")
    pre = preflight(man)
    bad = [k for k, v in pre.items() if not v["finite"] or v["const_cols"] or not v["y_symmetric"]
           or not v["count_ok"]]
    if bad:
        raise rm.Stop(f"preflight problems: {bad[:5]}")
    info = information_rows()
    PDIR.mkdir(parents=True, exist_ok=False)
    rm.write_csv_new(pdir / "manifest.csv", man, list(dict.fromkeys(k for j in man for k in j)))
    rm.write_csv_new(pdir / "reuse_map.csv", [{"virtual_fit_id": a, "r1b_v2_fit_id": b}
                                              for a, b in D.reuse_map().items()], ["virtual_fit_id", "r1b_v2_fit_id"])
    with open(pdir / "preflight.json", "x") as f:
        json.dump(pre, f, indent=2)
    rm.write_csv_new(pdir / "information_pre_fit.csv", info, list(dict.fromkeys(k for r in info for k in r)))
    same_as_v1 = {f: sha_lf(pdir / f) == sha_lf(PDIR_V1 / f) for f in SUPPORT_FILES}
    if not all(same_as_v1.values()):
        raise rm.Stop(f"regenerated support files differ from protocol v1: {same_as_v1}")
    proto = {"experiment": "FORMAL R2-K / R3-K (K selection vs n and d)", "design_version": D.DESIGN_VERSION,
             "protocol_version": PROTOCOL_VERSION, "revision": REVISION,
             "supersedes": {"path": "protocol/protocol.json", "sha256": rm.sha256_file(PDIR_V1 / "protocol.json"),
                            "sha256_lf": sha_lf(PDIR_V1 / "protocol.json"),
                            "executed": (OUT / "run").exists()},
             "model": fmod.FORMAL_MODEL_VERSION, "estimator": fmod.ESTIMATOR,
             "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
             "code_sha256_lf": {p: sha_lf(ROOT / p) for p in OWN_CODE},
             "analysis_code_sha256_lf": {p: sha_lf(ROOT / p) for p in ANALYSIS_CODE},
             "support_files_sha256_lf": {f: sha_lf(pdir / f) for f in SUPPORT_FILES},
             "support_files_identical_to_v1": same_as_v1,
             "reused_primary": pc,
             "hash_convention": "text files: SHA-256 after CRLF -> LF (core.autocrlf = true); protocol_v2/** is "
                                "-text in .gitattributes so protocol.json (named in APPROVAL.txt) is byte-stable; NPZ: "
                                "raw bytes",
             "design_doc": "formal_r2k_r3k_design.py docstring; reports/formal_r2k_r3k_design_20261211/",
             "n_list": D.N_LIST, "d_list": D.D_LIST, "modes": D.MODES, "k_true": D.K_LIST, "reps": D.REPS,
             "inits": D.INITS, "x": "all Poisson, fitted with the correct family + mu (P-COR)", "y": "Bernoulli",
             "density": r3d.DENSITY, "kappa": r3d.KAPPA, "num_iter": D.ITER, "snapshots": list(D.SNAPSHOTS),
             "primary_state": D.PRIMARY, "criteria": ["C_Q", "C_Lap v2"],
             "candidate_rule": "max(1, K_TRUE - 3) .. K_TRUE + 3 (same as R1B v2; centred on the true K)",
             "y_calibration": {str(k): r3d.y_calibration("I", k) for k in D.K_LIST},
             "fixed_and_varied": {"R2-K": "fixed: (w0_K, w_K), X set, t = KAPPA K / 15, frame rule; varied: n (Y "
                                          "information per node x (n-1)/149, global-parameter sample size, log n "
                                          "penalty); new datasets at n 75 / 300 (unpaired with n 150)",
                                  "R3-K": "fixed: n, Z, Y per dataset; varied: d and t (mode A t = KAPPA K / 15, "
                                          "mode B t = KAPPA K / d); paired across d and modes"},
             "expected_new_fits": len(man), "cap": D.CAP, "manifest_sha256": rm.manifest_sha(man),
             "reuse": {"baseline_virtual_fits": len(D.reuse_map()), "r1b_v2_fits_read": len(set(D.reuse_map().values())),
                       "map_file": "reuse_map.csv", **{k: v for k, v in rc.items() if not isinstance(v, list)}},
             "r3_twins": len(D.r3_twin_map()),
             "analysis_plan": ANALYSIS_PLAN, "tie_tol": r3d.TIE_TOL, "workers": N_WORKERS,
             "failure_handling": "failed fits recorded with reason, never retried or dropped; STOP_DATA_HASH or an "
                                 "exception outside a fit stops the run (bounded submission; see stop_conditions)",
             "stop_conditions": STOP_CONDITIONS,
             "limits": ["candidate grid centred on the true K (not available on real data); edge hits reported",
                        "40 fixed iterations, no convergence claim (KI-024)",
                        "10 datasets per cell: descriptive inference only",
                        "n comparison between independent datasets; d comparison paired",
                        "C_Q is not Schwarz BIC (KI-010)",
                        "technical pilot (pilot data rep 100, not a result): C_Lap v2 returned NO_OK_START at every "
                        "state for mode B, d 5, K_TRUE 9, K 12 (Poisson counts up to ~80); C_Lap selections of such "
                        "datasets are 'incomplete' by the frozen rule (counted, not imputed); C_Q is unaffected",
                        "technical pilot runtime (40 iterations, K 12): n 75 172 s, n 300 1694 s, mode B d 5 K_TRUE 9 "
                        "953 s (R1B v2 n 150 median 536 s); peak memory per worker <= 0.74 GB"]}
    with open(pdir / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol_v2 sha256", rm.sha256_file(pdir / "protocol.json"), "new fits", len(man))


# ------------------------------------------------------------------------------------------------ smoke
def _pilot_job(case, num_iter, tag):
    exp, mode, n, d, kt, k = case
    j = D._job(exp, mode, n, d, kt, PILOT_REP, k, 0)
    j["fit_id"] = f"PILOT-{tag}-" + j["fit_id"]
    j["num_iter"] = num_iter
    return j


def cmd_smoke() -> None:
    pdir = OUT / "pilot"
    pdir.mkdir(parents=True, exist_ok=False)
    jobs = [(_pilot_job(c, SMOKE_ITER, "smoke"), (1, 2)) for c in SMOKE_CASES]
    jobs += [(_pilot_job(c, D.ITER, "timing"), D.SNAPSHOTS) for c in TIMING_CASES]
    if len(jobs) > D.PILOT_CAP:
        raise rm.Stop("pilot cap")
    for j, _ in jobs:
        if j["data_seed"] in D.new_data_seeds() or j["rep"] in D.REPS:
            raise rm.Stop("pilot job uses research data")
    rows = []
    with ProcessPoolExecutor(N_WORKERS) as ex:
        futs = [ex.submit(fit_job, j, None, None, None, s) for j, s in jobs]
        for fu in as_completed(futs):
            r = fu.result()
            rows.append(r)
            print(r["fit_id"], r["status"], r["runtime_s"], r["peak_mem_mb"], str(r.get("failure_reason", ""))[:200],
                  flush=True)
    fields = list(dict.fromkeys(FIELDS + [f"{k}_{s}" for s in (1, 2, 3) for k in (
        "Q_strict", "C_Q", "C_Q_with_mu", "C_Lap", "C_Lap_status", "w0", "w", "mu_mean", "rmse_c_mean",
        "q_decreases_upto")]))
    rm.write_csv_new(pdir / "smoke.csv", sorted(rows, key=lambda r: r["fit_id"]), fields)
    with open(pdir / "smoke_info.json", "x") as f:
        json.dump({"git_head": rm._git("rev-parse", "HEAD"), "n_fits": len(rows), "pilot_rep": PILOT_REP,
                   "note": "technical pilot: not a result.  8 edge fits (3 iterations, states 1 / 2 / 3 with C_Lap) "
                           "check that every extreme cell runs; 4 timing fits (40 iterations, states 10 / 20 / 40) "
                           "measure runtime and peak memory for the budget.  Up to 12 fits ran concurrently on 8 "
                           "workers.", "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)


# ------------------------------------------------------------------------------------------------ execute
FIRST_N, FIRST_MAX_FAIL = 80, 8


def _read_rows(csv_path: Path, fields: list[str]) -> list[dict]:
    raw = csv_path.read_bytes() if csv_path.exists() else b""
    if not raw:
        return []
    if not raw.endswith(b"\n"):
        raise rm.Stop(f"{csv_path} ends with a partial row: inspect by hand (never repaired automatically)")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))
    hdr = raw.split(b"\n", 1)[0].decode("utf-8").rstrip("\r").split(",")
    if hdr != list(fields):
        raise rm.Stop(f"{csv_path}: header differs from the runner fields")
    return rows


def audit_run(rdir: Path, plan_ids: set, fields: list[str]) -> dict:
    """Resume audit.  Stops on: partial last row, duplicate / unknown fit_id, STOP_DATA_HASH row, an OK row whose NPZ
    is missing or has another SHA-256, a non-OK row with an NPZ.  Returns rows and the orphan files to quarantine."""
    rows = _read_rows(rdir / "per_fit.csv", fields)
    ids = [r["fit_id"] for r in rows]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise rm.Stop(f"duplicate fit_id rows: {dup[:5]}")
    unknown = sorted(set(ids) - plan_ids)
    if unknown:
        raise rm.Stop(f"rows not in the manifest: {unknown[:5]}")
    stops = [r["fit_id"] for r in rows if r["status"] == "STOP_DATA_HASH"]
    if stops:
        raise rm.Stop(f"STOP_DATA_HASH recorded ({stops[:3]}): resume refused; inspect the data")
    sd = rdir / "states"
    bad = []
    for r in rows:
        f = r.get("state_file") or ""
        if r["status"] == "OK":
            if not f or not (sd / f).exists() or rm.sha256_file(sd / f) != r["state_sha256"]:
                bad.append(r["fit_id"])
        elif f:
            bad.append(r["fit_id"])
    if bad:
        raise rm.Stop(f"rows whose NPZ is missing or differs: {bad[:5]}")
    referenced = {r["state_file"] for r in rows if r.get("state_file")}
    orphans = sorted(p for p in sd.glob("*") if p.name not in referenced) if sd.exists() else []
    tmp = sorted(p for p in (rdir / "tmp").rglob("*") if p.is_file()) if (rdir / "tmp").exists() else []
    return {"rows": rows, "orphans": orphans, "tmp_leftovers": tmp}


def _quarantine(rdir: Path, files: list[Path], stamp: str) -> list[str]:
    if not files:
        return []
    q = rdir / f"quarantine_{stamp}"
    q.mkdir(exist_ok=False)
    moved = []
    for p in files:
        rel = p.relative_to(rdir)
        dst = q / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(p, dst)
        moved.append(str(rel))
    for d in sorted((rdir / "tmp").glob("*"), reverse=True) if (rdir / "tmp").exists() else []:
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    return moved


def run_session(jobs: list[dict], rdir: Path, worker, expected_of, *, resume: bool, n_workers: int = N_WORKERS,
                fields: list[str] = FIELDS, cap: int = D.CAP, executor=ProcessPoolExecutor,
                runinfo: dict | None = None, disk_min: float = 5e9) -> dict:
    """Run the fits not yet recorded.  Bounded submission; per fit: worker writes NPZ to tmp/<fit_id>/, the main
    process moves it into states/, then appends + fsyncs the CSV row (commit order NPZ -> row)."""
    stamp = time.strftime("%Y%m%dT%H%M%S") + f"_{time.time_ns() % 10**9:09d}"   # unique per session
    plan_ids = {j["fit_id"] for j in jobs}
    csv_path = rdir / "per_fit.csv"
    if csv_path.exists() and not resume:
        raise rm.Stop(f"{csv_path} exists; use --resume")
    rdir.mkdir(parents=True, exist_ok=True)
    au = audit_run(rdir, plan_ids, fields)
    done = {r["fit_id"] for r in au["rows"]}
    quarantined = _quarantine(rdir, au["orphans"] + au["tmp_leftovers"], stamp)
    todo = sorted([j for j in jobs if j["fit_id"] not in done],
                  key=lambda j: (-int(j["n"]) * int(j["k"]), j["fit_id"]))
    if len(done) + len(todo) > cap:
        raise rm.Stop("cap")
    n_rec = len(au["rows"])
    first_fail = sum(r["status"] != "OK" for r in au["rows"][:FIRST_N])
    info = dict(runinfo or {}, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), already_recorded=n_rec,
                failed_among_recorded=sum(r["status"] != "OK" for r in au["rows"]),
                failed_among_first_80_rows=first_fail, quarantined=quarantined, to_run=len(todo))
    name = "runinfo.json" if not (rdir / "runinfo.json").exists() else f"runinfo_resume_{stamp}.json"
    with open(rdir / name, "x") as f:
        json.dump(info, f, indent=2)
    print(f"{n_rec} recorded, {len(todo)} to run, quarantined {len(quarantined)}", flush=True)
    sd, tmp = rdir / "states", rdir / "tmp"
    sd.mkdir(exist_ok=True)
    tmp.mkdir(exist_ok=True)
    new_file = not csv_path.exists()
    pending = iter(todo)
    running: dict = {}
    stop_reason, after_stop, n_session, n_fail_session = None, [], 0, 0

    def submit_more(ex):
        while stop_reason is None and len(running) < n_workers:
            j = next(pending, None)
            if j is None:
                return
            jt = tmp / j["fit_id"]
            jt.mkdir(exist_ok=False)
            running[ex.submit(worker, j, str(jt), expected_of(j))] = j

    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        if new_file:
            w.writeheader()
            f.flush()
        ex = executor(n_workers)
        try:
            submit_more(ex)
            while running:
                fin, _ = wait(list(running), return_when=FIRST_COMPLETED)
                for fu in fin:
                    j = running.pop(fu)
                    try:
                        row = fu.result()
                    except Exception as exc:   # outside a fit: not a result; the fit stays unrecorded
                        stop_reason = stop_reason or f"exception outside a fit ({j['fit_id']}): {exc!r}"[:300]
                        continue
                    jt = tmp / j["fit_id"]
                    if row.get("state_file"):
                        src, dst = jt / row["state_file"], sd / row["state_file"]
                        if dst.exists() or rm.sha256_file(src) != row["state_sha256"]:
                            raise rm.Stop(f"NPZ commit failed for {j['fit_id']}")
                        os.replace(src, dst)
                    if not any(jt.iterdir()):
                        jt.rmdir()
                    w.writerow(row)
                    f.flush()
                    os.fsync(f.fileno())
                    n_rec += 1
                    n_session += 1
                    failed = row["status"] != "OK"
                    n_fail_session += failed
                    if n_rec <= FIRST_N:
                        first_fail += failed
                    if stop_reason is not None:
                        after_stop.append(j["fit_id"])
                    print(f"[{n_rec}] {row['fit_id']} {row['status']} {row.get('runtime_s')}s "
                          f"{str(row.get('failure_reason', ''))[:80]}", flush=True)
                    if row["status"] == "STOP_DATA_HASH":
                        stop_reason = stop_reason or f"STOP_DATA_HASH {row['fit_id']}"
                    if n_rec == FIRST_N and first_fail > FIRST_MAX_FAIL:
                        stop_reason = stop_reason or f"{first_fail}/{FIRST_N} failed fits: stopped for inspection"
                    if shutil.disk_usage(str(rdir)).free < disk_min:
                        stop_reason = stop_reason or "disk < 5 GB"
                submit_more(ex)
        except BaseException as exc:   # KeyboardInterrupt or a commit failure: no new submission, write the record
            ex.shutdown(wait=False, cancel_futures=True)
            stop_reason = stop_reason or f"interrupted: {exc!r}"[:300]
            running_ids = [j["fit_id"] for j in running.values()]
            _write_stop(rdir, stamp, stop_reason, n_rec, after_stop, running_ids, pending)
            raise
        ex.shutdown(wait=True)
    summary = {"recorded_total": n_rec, "recorded_this_session": n_session, "failed_this_session": n_fail_session,
               "failed_among_first_80_rows": first_fail}
    if stop_reason is not None:
        _write_stop(rdir, stamp, stop_reason, n_rec, after_stop, [], pending)
        raise rm.Stop(stop_reason)
    rows = _read_rows(csv_path, fields)
    summary.update(failed_fits_total=sum(r["status"] != "OK" for r in rows), rows=len(rows),
                   missing=sorted(plan_ids - {r["fit_id"] for r in rows}))
    with open(rdir / "finished.json", "x") as f:
        json.dump(dict(summary, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z")), f, indent=2)
    return summary


def _write_stop(rdir, stamp, reason, n_rec, after_stop, running_ids, pending) -> None:
    rest = [j["fit_id"] for j in pending]
    with open(rdir / f"stop_{stamp}.json", "x") as f:
        json.dump({"reason": reason, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "recorded_total": n_rec,
                   "completed_and_recorded_after_stop": after_stop,
                   "running_unrecorded_at_interrupt": running_ids, "not_started": len(rest),
                   "not_started_ids": rest}, f, indent=1)


def cmd_execute(resume: bool) -> None:
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = verify_frozen(proto)
    if bad:
        raise rm.Stop(f"differs from protocol_v2: {bad}")
    jobs = D.manifest()
    if rm.manifest_sha(jobs) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    sha = rm.sha256_file(PDIR / "protocol.json")
    appr = PDIR / "APPROVAL.txt"
    text = appr.read_text(encoding="utf-8-sig") if appr.exists() else ""
    if sha not in text or APPROVAL_LINE not in text:
        raise rm.Stop("not approved: protocol_v2/APPROVAL.txt must name the protocol_v2 SHA-256 and contain "
                      f"'{APPROVAL_LINE}' (written by the researcher)")
    pre = json.loads((PDIR / "preflight.json").read_text())
    run_session(jobs, OUT / "run", fit_job, lambda j: pre[D.pkey(j)], resume=resume,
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
    elif mode == "smoke":
        cmd_smoke()
    elif mode == "execute":
        cmd_execute("--resume" in sys.argv)
    else:
        raise SystemExit(__doc__)
