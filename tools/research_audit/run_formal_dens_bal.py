"""Runner of FORMAL DENS / BAL (Y density; X-Y information balance).  Design: formal_dens_bal_design.py.

modes   check                 reuse identity, calibration, fit counts; no fit, writes nothing
        smoke                 technical pilot on PILOT datasets (rep 100, never research data), 40 iterations;
                              writes pilot/smoke.csv (+ pilot_info.json)
        smoke-extreme         supplementary pilot: X8 cells on the pilot rep (100..199) with the largest Poisson
                              count, + peak memory of the heaviest fit; writes pilot_extreme/
        freeze                protocol/{protocol.json, manifest.csv, preflight.json, information_pre_fit.csv,
                              reuse_map.csv}; refuses unless the reused R1A / R1B v2 data hashes, estimator code and
                              primary files are identical (up to line endings) to the frozen R1A / R1B v2 records
        execute [--resume]    REFUSES unless protocol/APPROVAL.txt names the protocol SHA-256 and contains
                              'APPROVED-BY-RESEARCHER' (written by the researcher, not by an agent)
Fits go through run_formal_r1r3.fit_one unchanged: K fits on the R1B v2 path (states 10 / 20 / 40, C_Q, C_Lap v2),
Z fits on the R1A path (40 iterations, no snapshot, no C_Lap).  The data function is formal_dens_bal_design.job_data
(set inside each worker).  Run control, resume audit, quarantine and LF-normalised hashing are those of
run_formal_r2k_r3k (protocol v2: run_session, verify_frozen, sha_lf, csv_identity), imported, not copied.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.special import expit  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_r1b_v2 as rb2  # noqa: E402
import run_formal_r1r3 as rr3  # noqa: E402
import run_formal_r2k_r3k as rk  # noqa: E402

rm, r3d, kd, fmod, rd = rr3.rm, rr3.r3d, rr3.kd, rr3.fmod, rr3.rd
import formal_dens_bal_design as DB  # noqa: E402

ROOT = rr3.ROOT
OUT = ROOT / "expfam" / "results" / "formal_dens_bal_20261212"
PDIR = OUT / "protocol"
R1 = ROOT / "expfam" / "results" / "formal_r1r3_20261207"
PROTOCOL_VERSION = "dens-bal-v1"
N_WORKERS = rr3.N_WORKERS
APPROVAL_LINE = rr3.APPROVAL_LINE
CAP = 4340
OWN_CODE = sorted(set(rk.OWN_CODE) | {"expfam/src/experimental/formal_dens_bal_design.py",
                                      "tools/research_audit/run_formal_dens_bal.py",
                                      "expfam/src/experimental/formal_r2k_r3k_design.py",
                                      "tools/research_audit/run_formal_r2k_r3k.py"})
ANALYSIS_CODE = ["tools/research_audit/analyze_formal_r1r3.py", "tools/research_audit/analyze_formal_r2k_r3k.py",
                 "tools/research_audit/analyze_formal_dens_bal.py"]
SUPPORT_FILES = ("manifest.csv", "reuse_map.csv", "preflight.json", "information_pre_fit.csv")
META = ["fit_id", "exp", "kind", "block", "cell", "ycond", "lam", "density_target", "w0_true", "w_true"]
FIELDS = list(dict.fromkeys(META + rb2.FIELDS + ["peak_mem_mb"]))
REUSED_PRIMARY = {  # path -> (result commit, reported LF SHA-256)
    "expfam/results/formal_r1r3_20261207/r1a/run/per_fit.csv":
        ("eceb138", "05da95026047b93bec33aba31373d0aeccf1a5dd98ce1398b48d5d479a6d3fbe"),
    "expfam/results/formal_r1r3_20261207/r1b_v2/run/per_fit.csv":
        ("caf5d55", "a510c3f799f691575f4e77867cb16ff95fa67b3d4d31cfe434e749c4f53dd9a6"),
    "expfam/results/formal_r1r3_20261207/r1a/protocol/preflight.json": ("eceb138", None),
    "expfam/results/formal_r1r3_20261207/r1b_v2/protocol/preflight.json": ("caf5d55", None),
}
ORIGINAL_RUN_ROOT = rk.ORIGINAL_RUN_ROOT
PILOT_CASES = [  # (kind, ycond, lam, arm, K_TRUE, k): the extreme cells named by the researcher (2026-12-12)
    ("K", "D002", 2.0, "P-COR", 9, 12), ("K", "D002", 2.0, "P-COR", 9, 9), ("Z", "D002", 2.0, "YO", 9, 9),
    ("Z", "D002", 2.0, "M-COR", 9, 9), ("Z", "D002", 2.0, "YO", 3, 3),
    ("K", "D050", 2.0, "P-COR", 9, 12), ("Z", "D050", 2.0, "YO", 9, 9),
    ("Z", "M005", 2.0, "P-COR", 9, 9), ("Z", "M005", 2.0, "YO", 9, 9),
    ("K", "Y2", 8.0, "P-COR", 7, 10), ("K", "Y2", 8.0, "P-COR", 9, 12), ("K", "Y2", 8.0, "P-COR", 9, 9),
    ("Z", "Y2", 8.0, "P-FG", 9, 9), ("Z", "Y2", 2.0, "YO", 9, 9)]

ANALYSIS_PLAN = {
    "unit": "dataset (K_TRUE, rep); the 2 inits are averaged within a dataset and never treated as independent "
            "samples.  Failed fits are results (never retried); a dataset with a failed fit is excluded from the "
            "affected Z contrast only (count reported); for K selection it is 'incomplete' (counted).",
    "data_sharing": "Plan S (researcher decision 2026-12-12): the R1 datasets (Z, Y uniforms, X uniforms, data / init "
                    "/ MC seeds) are shared on purpose.  Every comparison across Y conditions, X levels and arms is "
                    "PAIRED (same z_i).  This is NOT a replication independent of R1A / R1B v2: the baseline cell IS "
                    "R1A / R1B v2, and agreement with them is identity, not reproduction.",
    "z_primary": "rmse_c_mean (Procrustes-aligned, centred, posterior-mean Z over all n = 150 nodes) per Z cell "
                 "(Y condition x lambda_x x arm x K_TRUE).  Contrasts on the same datasets: P-FG - P-COR, "
                 "M-FG - M-COR, YO - P-COR, YO - M-COR, M-COR - P-COR within a cell; for every arm each cell minus "
                 "the baseline (D020, lambda 2); interaction: (contrast in cell) - (contrast in the baseline).  Mean "
                 "of dataset differences, t 95% CI, dataset bootstrap 95% CI (B 10000, seed 20261208), n_pos / n_neg.",
    "z_secondary": "RMSE over isolated nodes (degree 0 in the observed Y) and over non-isolated nodes, from the same "
                   "Procrustes alignment as the primary (the per-node squared errors partition the primary).  An "
                   "isolated node has no observed positive edge but is NOT without relational information: its "
                   "n - 1 observed non-edges enter the likelihood (A''_Y > 0), so the subgroup RMSE is descriptive "
                   "and never called 'no Y information'.  Also: RMSE on the largest connected component.  Init "
                   "dependence: |rmse(t0) - rmse(t1)| per dataset.",
    "prediction": "predicted RMSE from the conditional per-node Fisher information at the TRUE parameters with the "
                  "other z_j known (formal_robust_design.predicted_rmse; information_pre_fit.csv) is an approximate "
                  "reference, NOT a strict lower bound of the RMSE; reported: observed - predicted and observed / "
                  "predicted per cell, and (descriptive) the same formula at the estimates (theta-hat, Z-hat from "
                  "the NPZ) for the COR arms and YO.  Agreement is not evidence of a mechanism.",
    "dens_m": "DENS-M holds the population mean per-direction Y information at 8 while (w, w0) both change; a "
              "difference across M005 / Y8 / M050 is reported as 'at equal mean I_Y', never as a pure causal effect "
              "of density.  DENS (w fixed) changes density and I_Y together.",
    "k_selection": "exactly the R2-K / R3-K protocol v2 rules (analyze_formal_r2k_r3k.selection / tally / _compare): "
                   "C_Q and C_Lap v2 at states 10 / 20 / 40 (primary 40), 2-init mean, ties within 1e-9 -> smaller "
                   "K, C_Lap only if every candidate status is OK; planned / selectable / incomplete (by reason) "
                   "with denominators and Wilson 95% CI; success over all planned (incomplete = not a success); "
                   "edge hits; gaps raw and / n; init agreement; changes between 10, 20 and 40.  Cells vs the "
                   "baseline (D020, lambda 2; R1B v2) and (8, Y2) vs (2, Y8): PAIRED (exact McNemar, descriptive), "
                   "each among selectable pairs (excluded counts stated) and over all planned pairs.  A lower under "
                   "count with more incomplete datasets is not an improvement.  YO is not K-selected (criteria count "
                   "unestimated X loadings).  DENS-M has no K cells (see limits).",
    "inference": "No confirmatory test.  10 datasets per cell; many cells: all p-values / intervals descriptive and "
                 "unadjusted.  No difference detected is never stated as equivalence (the CI width is stated).",
    "reading_rules": "(1) 'at 40 fixed iterations', no convergence claim (KI-024); a direction that differs between "
                     "iterations 20 and 40 is truncation-dependent (K selection) and not a conclusion.  (2) C_Q is "
                     "not Schwarz BIC (KI-010).  (3) synthetic only: no claim about real data (Cora etc.).  (4) X "
                     "information 8 at K_TRUE 7 / 9 has Poisson counts up to ~250-360: C_Lap incomplete there is a "
                     "limit of the criterion, counted, never imputed.",
}
STOP_CONDITIONS = rk.STOP_CONDITIONS


# ------------------------------------------------------------------------------------------------ fits
def fit_job(job: dict, state_dir: str | None, expected: dict | None, num_iter: int | None = None,
            snapshots: tuple = DB.SNAPSHOTS) -> dict:
    r3d.R1B_SNAPSHOTS = tuple(snapshots)   # per worker process; formal_r1r3_design.py is unchanged
    r3d.job_data = DB.job_data              # per worker process: DENS / BAL data (identical to R1 at the baseline)
    row = rr3.fit_one(dict(job, exp="R1B" if job["kind"] == "K" else "R1A"), state_dir, expected, num_iter)
    cal = DB.y_cal(int(job["k_true"]), job["ycond"])
    row.update({k: job[k] for k in META if k in job}, w0_true=cal["w0"], w_true=cal["w"],
               protocol_version=PROTOCOL_VERSION, peak_mem_mb=rk._peak_mb())
    return row


# ------------------------------------------------------------------------------------------------ information
def _graph(Y: np.ndarray) -> dict:
    n = Y.shape[0]
    deg = Y.sum(1)
    nc, lab = connected_components(Y, directed=False)
    return {"density_obs": float(Y[np.triu_indices(n, 1)].mean()), "mean_degree": float(deg.mean()),
            "degree_cv": float(deg.std() / deg.mean()), "isolated": int((deg == 0).sum()),
            "degree_le1": int((deg <= 1).sum()), "components": int(nc),
            "giant_frac": float(np.bincount(lab).max() / n)}


def information_rows() -> list[dict]:
    rows = []
    for kt, rep, ycond, xset, lam in DB.data_keys():
        g = DB.data(kt, rep, ycond, xset, lam)
        Z, w0, w = g["Z"], g["w0"], g["w"]
        P = expit(w0 + w * Z @ Z.T)
        A = P * (1 - P)
        np.fill_diagonal(A, 0.0)
        JYi = w * w * np.einsum("ij,ja,jb->iab", A, Z, Z)
        nev = np.linalg.eigvalsh(JYi)[:, 0]
        jy = np.linalg.eigvalsh(JYi.mean(0))
        jx = np.linalg.eigvalsh(rd.sample_jx(g["fams"], g["mu"], g["F"], Z))
        tot = np.linalg.eigvalsh(JYi.mean(0) + rd.sample_jx(g["fams"], g["mu"], g["F"], Z))
        cal = DB.y_cal(kt, ycond)
        pr = rd.predicted_rmse(Z, g["fams"], g["mu"], g["F"], w0, w)
        py = rd.predicted_rmse(Z, [], [], np.zeros((0, kt)), w0, w, use_x=False)
        X = g["X"]
        pc = [c for c, f in enumerate(g["fams"]) if f == "poisson"]
        rows.append({"k_true": kt, "rep": rep, "ycond": ycond, "xset": xset, "lam": lam,
                     "data_seed": r3d.dataset_seed(kt, rep), "w0": w0, "w": w, "density_pop": cal["density"],
                     "iy_per_direction_pop": cal["iy"], "lambda_x_pop": lam, "x_over_y_pop": lam / cal["iy"],
                     **_graph(g["Y"]), "jy_nodemean_eig": json.dumps([round(float(v), 6) for v in jy]),
                     "jy_nodemean_eigmin": float(jy.min()), "jy_nodemean_trace": float(jy.sum()),
                     "jy_node_eigmin_median": float(np.median(nev)), "jy_node_eigmin_p10": float(np.quantile(nev, .1)),
                     "jy_node_eigmin_min": float(nev.min()), "frac_node_eigmin_lt1": float((nev < 1).mean()),
                     "sample_jx_eig": json.dumps([round(float(v), 6) for v in jx]),
                     "sample_jx_eigmin": float(jx.min()), "sample_jx_trace": float(jx.sum()),
                     "total_eigmin": float(tot.min()), "total_eigmax": float(tot.max()), "total_trace": float(tot.sum()),
                     "x_over_y_trace": float(jx.sum() / jy.sum()), "pred_rmse": pr["pred_rmse"],
                     "pred_rmse_yo": py["pred_rmse"], "x_max_poisson": float(X[:, pc].max()) if pc else float("nan"),
                     "x_zero_frac": float((X == 0).mean())})
    return rows


def preflight() -> dict:
    out = {}
    for kt, rep, ycond, xset, lam in DB.data_keys():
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


# ------------------------------------------------------------------------------------------------ reuse
def _r1_key(kt: int, rep: int, xset: str) -> str:
    return rr3.pkey({"regime": "I", "mode": "", "k_true": kt, "rep": rep, "xset": xset, "d": DB.D, "study": "R1"})


def zk_identity_evidence() -> dict:
    """R1A (Z path) vs R1B v2 (K path) at k = K_TRUE: the reason a K fit can serve as the Z fit."""
    a = list(csv.DictReader(open(R1 / "r1a" / "run" / "per_fit.csv", newline="")))
    b = {(r["arm"], r["k_true"], r["rep"], r["t"]): r for r in csv.DictReader(
        open(R1 / "r1b_v2" / "run" / "per_fit.csv", newline="")) if r["regime"] == "I" and r["k"] == r["k_true"]}
    cols = ["data_seed", "init_seed", "mc_seed", "x_hash", "y_hash", "num_iter", "status", "rmse_c_mean",
            "rmse_u_mean", "rmse_c_last", "Q_strict", "C_Q", "w0_hat", "w_hat", "mu_hat", "f_rownorm_hat",
            "mstep_q_decreases", "max_eta_x", "max_eta_y"]
    pairs = [(r, b[(r["arm"], r["k_true"], r["rep"], r["t"])]) for r in a
             if r["regime"] == "I" and (r["arm"], r["k_true"], r["rep"], r["t"]) in b]
    diff = [(x["fit_id"], c) for x, y in pairs for c in cols if x[c] != y[c]]
    out = {"pairs": len(pairs), "columns_compared": cols, "csv_differences": diff[:20], "n_csv_differences": len(diff)}
    sa, sb = ORIGINAL_RUN_ROOT / R1.relative_to(ROOT) / "r1a/run/states", \
        ORIGINAL_RUN_ROOT / R1.relative_to(ROOT) / "r1b_v2/run/states"
    if sa.exists() and sb.exists():
        bad = 0
        for x, y in pairs:
            A, B = np.load(sa / x["state_file"]), np.load(sb / y["state_file"])
            bad += any(not np.array_equal(A[k], B[k]) for k in A.files)
        out.update(npz_compared=len(pairs), npz_pairs_differing=bad, npz_root=str(ORIGINAL_RUN_ROOT))
    return out


def reuse_checks() -> dict:
    out = {}
    pre_a = json.loads((R1 / "r1a" / "protocol" / "preflight.json").read_text())
    pre_b = json.loads((R1 / "r1b_v2" / "protocol" / "preflight.json").read_text())
    bad = []
    for kt in DB.K_LIST:
        for rep in DB.REPS:
            for xset, pre in (("P", pre_a), ("M", pre_a), ("P", pre_b)):
                g = DB.data(kt, rep, "D020", xset, 2.0)
                ref = pre[_r1_key(kt, rep, xset)]
                if (kd.array_hash(g["X"]), kd.array_hash(g["Y"])) != (ref["x_hash"], ref["y_hash"]):
                    bad.append((kt, rep, xset))
    out["baseline_hash_mismatch"] = bad
    code_diff = {}
    for name, proto in (("r1a", R1 / "r1a" / "protocol" / "protocol.json"),
                        ("r1b_v2", R1 / "r1b_v2" / "protocol" / "protocol.json")):
        pb = json.loads(proto.read_text())["code_sha256"]
        code_diff[name] = [p for p in sorted(set(pb) & set(OWN_CODE)) if pb[p] not in rk.sha_variants(ROOT / p)]
    out["estimator_code_differs"] = code_diff
    a = {r["fit_id"]: r for r in csv.DictReader(open(R1 / "r1a" / "run" / "per_fit.csv", newline=""))}
    b = {r["fit_id"]: r for r in csv.DictReader(open(R1 / "r1b_v2" / "run" / "per_fit.csv", newline=""))}
    for name, need, src in (("r1a", set(DB.r1a_map().values()), a), ("r1b_v2", set(DB.r1b2_map().values()), b)):
        out[f"{name}_reused"] = len(need)
        out[f"{name}_missing"] = sorted(need - set(src))
        out[f"{name}_not_ok"] = sorted(i for i in need if i in src and src[i]["status"] != "OK")
        out[f"{name}_num_iter"] = sorted({src[i]["num_iter"] for i in need if i in src})
    return out


def primary_checks() -> dict:
    out = {}
    for path, (commit, reported) in REUSED_PRIMARY.items():
        disk = (ROOT / path).read_bytes()
        blob = rk._git_blob(commit, path)
        rec = {"sha256_raw": hashlib.sha256(disk).hexdigest(), "sha256_lf": rk.sha_lf(ROOT / path),
               "result_commit": commit, "blob_sha256": hashlib.sha256(blob).hexdigest()}
        rec["lf_equals_blob"] = rec["sha256_lf"] == rec["blob_sha256"]
        if reported:
            rec.update(reported_sha256=reported, lf_equals_reported=rec["sha256_lf"] == reported)
        if path.endswith(".csv"):
            rec["content_vs_blob"] = rk.csv_identity(disk, blob)
        orig = ORIGINAL_RUN_ROOT / path
        if orig.exists() and path.endswith(".csv"):
            rec["content_vs_original"] = rk.csv_identity(disk, orig.read_bytes())
        out[path] = rec
    return out


def cmd_check() -> dict:
    man = DB.manifest()
    return {"new_fits": len(man), "cap": CAP, "unique_ids": len({j["fit_id"] for j in man}),
            "by_kind": {k: sum(j["kind"] == k for j in man) for k in ("Z", "K")},
            "z_from_k_fits": len(DB.zk_map()), "r1a_reused": len(DB.r1a_map()), "r1b_v2_reused": len(DB.r1b2_map()),
            "y_cal": {f"{k}-{y}": DB.y_cal(k, y) for k in DB.K_LIST for y in DB.Y_CONDS}, **reuse_checks()}


# ------------------------------------------------------------------------------------------------ smoke
def pilot_jobs() -> list[dict]:
    jobs = []
    for kind, ycond, lam, arm, kt, k in PILOT_CASES:
        j = DB._job(kind, "PILOT", ycond, lam, arm, kt, DB.PILOT_REP, k, 0)
        j["fit_id"] = "PILOT-" + j["fit_id"]
        jobs.append(j)
    return jobs


def cmd_smoke() -> None:
    pdir = OUT / "pilot"
    pdir.mkdir(parents=True, exist_ok=False)
    jobs = pilot_jobs()
    research = {r3d.dataset_seed(k, r) for k in DB.K_LIST for r in DB.REPS}
    if len(jobs) > DB.PILOT_CAP or any(j["data_seed"] in research or j["rep"] in DB.REPS for j in jobs):
        raise rm.Stop("pilot cap / pilot job uses research data")
    rows = []
    with ProcessPoolExecutor(N_WORKERS) as ex:
        futs = [ex.submit(fit_job, j, None, None) for j in jobs]
        for fu in as_completed(futs):
            r = fu.result()
            g = DB.job_data(r)
            r["x_max_data"] = float(g["X"].max())
            r["isolated_data"] = int((g["Y"].sum(1) == 0).sum())
            rows.append(r)
            print(r["fit_id"], r["status"], r["runtime_s"], r["peak_mem_mb"], r.get("C_Lap_status_40", ""),
                  str(r.get("failure_reason", ""))[:200], flush=True)
    rm.write_csv_new(pdir / "smoke.csv", sorted(rows, key=lambda r: r["fit_id"]),
                     list(dict.fromkeys(FIELDS + ["x_max_data", "isolated_data"])))
    with open(pdir / "pilot_info.json", "x") as f:
        json.dump({"git_head": rm._git("rev-parse", "HEAD"), "git_dirty": rm._git("status", "--porcelain", "--",
                                                                                     *OWN_CODE),
                   "n_fits": len(rows), "pilot_rep": DB.PILOT_REP, "cases": PILOT_CASES,
                   "note": "technical pilot: not a result.  Pilot datasets (rep 100, data seed "
                           "formal_r1r3_design.dataset_seed(K, 100), disjoint from research reps 0..9).  40 "
                           "iterations; K-kind fits on the R1B v2 path (C_Q, C_Lap v2 at 10 / 20 / 40), Z-kind on "
                           "the R1A path.  Up to 14 fits concurrently on 8 workers (runtime includes contention).",
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)


EXTREME_REPS = range(100, 200)   # pilot reps only (research reps are 0..9)


def extreme_pilot_jobs() -> list[dict]:
    """Supplementary pilot (added 2026-12-12 after the first pilot): pilot rep 100 had Poisson X max 62 at lambda 8,
    K_TRUE 9 while research data reach 362.  Rule fixed before running: for K_TRUE 7 and 9 take the pilot rep in
    100..199 with the largest Poisson count at (Y2, lambda 8); run the X8 K cells there.  Plus the heaviest K fit of
    the first pilot (D050, K_TRUE 9, k 12, rep 100) again to record peak memory (psutil)."""
    reps = {k: max(EXTREME_REPS, key=lambda r: (DB.data(k, r, "Y2", "P", 8.0)["X"].max(), -r)) for k in (7, 9)}
    cases = [("K", "Y2", 8.0, "P-COR", 9, 12, reps[9]), ("K", "Y2", 8.0, "P-COR", 9, 9, reps[9]),
             ("K", "Y2", 8.0, "P-COR", 9, 6, reps[9]), ("Z", "Y2", 8.0, "P-FG", 9, 9, reps[9]),
             ("K", "Y2", 8.0, "P-COR", 7, 10, reps[7]), ("K", "Y2", 8.0, "P-COR", 7, 7, reps[7]),
             ("K", "D050", 2.0, "P-COR", 9, 12, DB.PILOT_REP)]
    jobs = []
    for kind, ycond, lam, arm, kt, k, rep in cases:
        j = DB._job(kind, "PILOT", ycond, lam, arm, kt, rep, k, 0)
        j["fit_id"] = "PILOTX-" + j["fit_id"]
        jobs.append(j)
    return jobs


def cmd_smoke_extreme() -> None:
    pdir = OUT / "pilot_extreme"
    pdir.mkdir(parents=True, exist_ok=False)
    jobs = extreme_pilot_jobs()
    research = {r3d.dataset_seed(k, r) for k in DB.K_LIST for r in DB.REPS}
    if any(j["data_seed"] in research or j["rep"] in DB.REPS for j in jobs):
        raise rm.Stop("pilot job uses research data")
    rows = []
    with ProcessPoolExecutor(N_WORKERS) as ex:
        futs = [ex.submit(fit_job, j, None, None) for j in jobs]
        for fu in as_completed(futs):
            r = fu.result()
            g = DB.job_data(r)
            r["x_max_data"] = float(g["X"].max())
            r["isolated_data"] = int((g["Y"].sum(1) == 0).sum())
            rows.append(r)
            print(r["fit_id"], r["status"], r["runtime_s"], r["peak_mem_mb"], r.get("C_Lap_status_40", ""),
                  str(r.get("failure_reason", ""))[:200], flush=True)
    rm.write_csv_new(pdir / "smoke.csv", sorted(rows, key=lambda r: r["fit_id"]),
                     list(dict.fromkeys(FIELDS + ["x_max_data", "isolated_data"])))
    with open(pdir / "pilot_info.json", "x") as f:
        json.dump({"git_head": rm._git("rev-parse", "HEAD"), "git_dirty": rm._git("status", "--porcelain", "--",
                                                                                     *OWN_CODE),
                   "python": sys.executable, "n_fits": len(rows), "note": extreme_pilot_jobs.__doc__,
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)


# ------------------------------------------------------------------------------------------------ freeze
def cmd_freeze() -> None:
    if PDIR.exists():
        raise rm.Stop(f"{PDIR} exists (write-once)")
    man = DB.manifest()
    if len(man) > CAP or len({j["fit_id"] for j in man}) != len(man):
        raise rm.Stop("cap / duplicate ids")
    rc = reuse_checks()
    if (rc["baseline_hash_mismatch"] or any(rc["estimator_code_differs"].values()) or rc["r1a_missing"]
            or rc["r1b_v2_missing"] or rc["r1a_not_ok"] or rc["r1b_v2_not_ok"] or rc["r1a_num_iter"] != ["40"]
            or rc["r1b_v2_num_iter"] != ["40"]):
        raise rm.Stop(f"reuse check failed: {rc}")
    pc = primary_checks()
    if not rk._primary_ok(pc):
        raise rm.Stop(f"reused primary files differ: {pc}")
    zk = zk_identity_evidence()
    if zk["n_csv_differences"] or zk.get("npz_pairs_differing", 0):
        raise rm.Stop(f"Z / K path identity not shown: {zk}")
    pre = preflight()
    bad = [k for k, v in pre.items() if not v["finite"] or v["const_cols"] or not v["y_symmetric"] or not v["count_ok"]]
    if bad:
        raise rm.Stop(f"preflight problems: {bad[:5]}")
    info = information_rows()
    pilot = OUT / "pilot" / "smoke.csv"
    PDIR.mkdir(parents=True, exist_ok=False)
    rm.write_csv_new(PDIR / "manifest.csv", man, list(dict.fromkeys(k for j in man for k in j)))
    rmap = ([{"virtual_fit_id": a, "source": "this_run_K_fit", "source_fit_id": b} for a, b in DB.zk_map().items()]
            + [{"virtual_fit_id": a, "source": "R1A", "source_fit_id": b} for a, b in DB.r1a_map().items()]
            + [{"virtual_fit_id": a, "source": "R1B_v2", "source_fit_id": b} for a, b in DB.r1b2_map().items()])
    rm.write_csv_new(PDIR / "reuse_map.csv", rmap, ["virtual_fit_id", "source", "source_fit_id"])
    with open(PDIR / "preflight.json", "x") as f:
        json.dump(pre, f, indent=2)
    rm.write_csv_new(PDIR / "information_pre_fit.csv", info, list(dict.fromkeys(k for r in info for k in r)))
    proto = {
        "experiment": "FORMAL DENS / BAL (Y density; X-Y information balance)", "design_version": DB.DESIGN_VERSION,
        "protocol_version": PROTOCOL_VERSION, "model": fmod.FORMAL_MODEL_VERSION, "estimator": fmod.ESTIMATOR,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
        "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE, *ANALYSIS_CODE),
        "code_sha256_lf": {p: rk.sha_lf(ROOT / p) for p in OWN_CODE},
        "analysis_code_sha256_lf": {p: rk.sha_lf(ROOT / p) for p in ANALYSIS_CODE},
        "support_files_sha256_lf": {f: rk.sha_lf(PDIR / f) for f in SUPPORT_FILES},
        "reused_primary": pc, "z_k_path_identity": zk,
        "hash_convention": "text files: SHA-256 after CRLF -> LF; protocol/** is -text (protocol.json byte-stable); "
                           "NPZ raw",
        "researcher_decisions_20261212": {
            "data": "plan S: R1 datasets (Z, uniforms, data / init / MC seeds) shared on purpose; NOT an independent "
                    "replication of R1", "scale": "recommended plan", "k_true": list(DB.K_LIST),
            "iy_mid": DB.IY_MID, "poisson_x_8": "kept", "bal_mixed": "recommended plan (no mixed X in BAL)",
            "order": "R2-K / R3-K protocol v2 first"},
        "design_doc": "reports/formal_density_balance_design_20261212/ (01 proposal, 02 final design)",
        "y_conditions": {y: {"kind": DB.Y_CONDS[y][0], "level": DB.Y_CONDS[y][1], "density": DB.Y_CONDS[y][2],
                             **{str(k): DB.y_cal(k, y) for k in DB.K_LIST}} for y in DB.Y_CONDS},
        "z_cells": DB.Z_CELLS, "k_cells": DB.K_CELLS, "baseline": {"z": DB.BASE_Z, "k": DB.BASE_K},
        "arms": DB.ARMS, "k_true": DB.K_LIST, "reps": DB.REPS, "inits": DB.INITS, "n": DB.N, "d": DB.D,
        "num_iter": DB.ITER, "snapshots_k": list(DB.SNAPSHOTS), "primary_state": DB.PRIMARY,
        "criteria": ["C_Q", "C_Lap v2"], "candidate_rule": "max(1, K_TRUE - 3) .. K_TRUE + 3 (centred on the true K)",
        "expected_new_fits": len(man), "by_kind": {k: sum(j["kind"] == k for j in man) for k in ("Z", "K")},
        "cap": CAP, "manifest_sha256": rm.manifest_sha(man),
        "reuse": {"z_from_k_fits": len(DB.zk_map()), "r1a_fits": len(DB.r1a_map()), "r1b_v2_fits": len(DB.r1b2_map()),
                  "map_file": "reuse_map.csv", **{k: v for k, v in rc.items() if not isinstance(v, (list, dict))}},
        "analysis_plan": ANALYSIS_PLAN, "tie_tol": r3d.TIE_TOL, "workers": N_WORKERS,
        "failure_handling": "failed fits recorded with reason, never retried or dropped; C_Lap NO_OK_START etc. -> "
                            "'incomplete' for C_Lap only (C_Q unaffected), never imputed",
        "stop_conditions": STOP_CONDITIONS,
        "pilot": {"file": "pilot/smoke.csv", "sha256_lf": rk.sha_lf(pilot) if pilot.exists() else None,
                  "extreme_file": "pilot_extreme/smoke.csv",
                  "extreme_sha256_lf": rk.sha_lf(OUT / "pilot_extreme" / "smoke.csv")
                  if (OUT / "pilot_extreme" / "smoke.csv").exists() else None},
        "limits": [
            "not a replication independent of R1 (plan S); the baseline cell is R1A / R1B v2 itself",
            "candidate grid centred on the true K (not available on real data); edge hits reported",
            "40 fixed iterations, no convergence claim (KI-024)",
            "10 datasets per cell: descriptive inference only; no equivalence claim",
            "C_Q is not Schwarz BIC (KI-010)",
            "DENS-M equalises the mean I_Y while w and w0 both change: not a pure causal effect of density",
            "predicted RMSE from conditional Fisher information is an approximate reference, not a strict bound",
            "isolated nodes still contribute observed non-edges to the likelihood",
            "YO is not K-selected (C_Q / C_Lap count unestimated X loadings)",
            "DENS-M has no K-selection cells: density vs mean-information for K selection is not separated "
            "(adding M005 / M050 P-COR K cells would cost 800 fits; not added without the researcher)",
            "X information 8 at K_TRUE 7 / 9: Poisson counts up to ~250-360; C_Lap incomplete counted, not imputed",
            "synthetic data only (n 150, d 15, Bernoulli Y)"]}
    with open(PDIR / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol sha256", rm.sha256_file(PDIR / "protocol.json"), "new fits", len(man))


# ------------------------------------------------------------------------------------------------ execute
def cmd_execute(resume: bool) -> None:
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = rk.verify_frozen(proto, PDIR)
    if bad:
        raise rm.Stop(f"differs from the frozen protocol: {bad}")
    jobs = DB.manifest()
    if rm.manifest_sha(jobs) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    sha = rm.sha256_file(PDIR / "protocol.json")
    appr = PDIR / "APPROVAL.txt"
    text = appr.read_text(encoding="utf-8-sig") if appr.exists() else ""
    if sha not in text or APPROVAL_LINE not in text:
        raise rm.Stop("not approved: protocol/APPROVAL.txt must name the protocol SHA-256 and contain "
                      f"'{APPROVAL_LINE}' (written by the researcher)")
    pre = json.loads((PDIR / "preflight.json").read_text())
    rk.run_session(jobs, OUT / "run", fit_job, lambda j: pre[DB.pkey(j)], resume=resume, fields=FIELDS, cap=CAP,
                   runinfo={"protocol_sha256": sha, "protocol_version": PROTOCOL_VERSION,
                            "git_head": rm._git("rev-parse", "HEAD"),
                            "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                            "python": sys.version, "numpy": np.__version__, "workers": N_WORKERS})


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check":
        print(json.dumps(cmd_check(), indent=1, default=str))
    elif mode == "smoke":
        cmd_smoke()
    elif mode == "smoke-extreme":
        cmd_smoke_extreme()
    elif mode == "freeze":
        cmd_freeze()
    elif mode == "execute":
        cmd_execute("--resume" in sys.argv)
    else:
        raise SystemExit(__doc__)
