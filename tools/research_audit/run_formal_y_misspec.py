"""FORMAL Y-MISSPEC runner (design: expfam/src/experimental/formal_y_misspec_design.py; 80 new fits).

modes   check              all freeze checks (pairing with the existing correct-Y fits, data hashes, code identity,
                           initialisation independence, pilot data); writes nothing
        freeze             protocol/{protocol.json, manifest.csv, pair_map.csv, expected_hashes.json,
                           correspondence.json}; refuses unless every check passes and the own code is committed
        pilot              technical pilot (needs the approval): 2 Gaussian-Y fits on pilot data (rep 100, never
                           research data) + 2 reproduction fits of existing correct-Y fits (unchanged jobs; their
                           rmse_c_mean / Q_strict / data hashes must equal the frozen per_fit rows exactly) -> pilot/
        execute [--resume] REFUSES unless protocol/APPROVAL.txt names the protocol SHA-256 and contains
                           'APPROVED-BY-RESEARCHER' (written by the researcher) AND pilot/pilot_info.json says all_ok
        analyze            verifies the protocol, then runs analyze_formal_y_misspec.main
Outputs: expfam/results/formal_y_misspec_20261216/{protocol,pilot,run,analysis}.  Conventions as the other formal
runners: a failed fit is a result (recorded, never retried, never dropped); outputs are write-once; the session is
formal_run_session_v3 (bounded submission, NPZ -> CSV row commit order, resume audit, stop conditions).
Fits: YM-P through run_formal_main.fit_one (the A2 function; only job['family_y'] differs), YM-B through
run_formal_r1r3.fit_one (the R1A function) with its formal_model reference swapped, for that call only, for a proxy
whose fit_formal replaces the hard-coded 'bernoulli' by 'gaussian' (nothing else is changed).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import ast  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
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
import run_mux_comparison as rm  # noqa: E402

ROOT = rm.ROOT
import fair_x_design as fd  # noqa: E402
import formal_main_design as fm  # noqa: E402
import formal_model as fmod  # noqa: E402
import formal_r1r3_design as r3d  # noqa: E402
import formal_y_misspec_design as Y  # noqa: E402
import k_exp2_design as kd  # noqa: E402

OUT = ROOT / "expfam" / "results" / "formal_y_misspec_20261216"
PDIR, RUN, PILOT_DIR = OUT / "protocol", OUT / "run", OUT / "pilot"
N_WORKERS = 8
APPROVAL_LINE = "APPROVED-BY-RESEARCHER"
CORRECT = {"YM-P": {"per_fit": "expfam/results/formal_main_20261207/a2/run/per_fit.csv",
                    "protocol": "expfam/results/formal_main_20261207/a2/protocol/protocol.json",
                    "original_run": ROOT.parent / "kennkyu-fmain" / "expfam/results/formal_main_20261207/a2/run/per_fit.csv",
                    "fit_function": "run_formal_main.fit_one"},
           "YM-B": {"per_fit": "expfam/results/formal_r1r3_20261207/r1a/run/per_fit.csv",
                    "protocol": "expfam/results/formal_r1r3_20261207/r1a/protocol/protocol.json",
                    "original_run": ROOT.parent / "kennkyu-r1r3" / "expfam/results/formal_r1r3_20261207/r1a/run/per_fit.csv",
                    "fit_function": "run_formal_r1r3.fit_one"}}
OWN_CODE = sorted(set(rfm.OWN_CODE) | set(rr3.OWN_CODE) | {
    "expfam/src/experimental/formal_r1r3_design.py", "expfam/src/experimental/formal_y_misspec_design.py",
    "tools/research_audit/run_formal_r1r3.py", "tools/research_audit/run_formal_main.py",
    "tools/research_audit/run_formal_r2k_r3k.py", "tools/research_audit/formal_run_session_v3.py",
    "tools/research_audit/run_formal_y_misspec.py"})
ANALYSIS_CODE = ["tools/research_audit/analyze_formal_y_misspec.py"]
SUPPORT_FILES = ("manifest.csv", "pair_map.csv", "expected_hashes.json", "correspondence.json")
JOB_FIELDS = ["fit_id", "sub", "ym_arm", "correct_fit_id", "true_family_y", "family_y", "exp", "dataset_id", "regime",
              "xset", "how", "ycond", "series", "arm", "fit_family_x", "estimate_mu", "fix_x", "masked", "columns",
              "n", "d", "k_true", "k", "rep", "t", "num_iter", "data_seed", "init_seed", "mc_seed"]
FIELDS = list(dict.fromkeys(
    ["fit_id", "sub", "ym_arm", "correct_fit_id", "true_family_y", "family_y", "n"] + rfm.FIELDS + rr3.FIELDS_R1B))
NOT_USED_COLUMNS = ("heldout_logscore", "constant_logscore")   # log scores across supports are never computed here
TIME_ESTIMATE = {"cpu_h": [5, 7], "wall_h_8_workers": [0.75, 1.25],
                 "basis": "median runtime of the correct-Y fits (A2 F1 239 s, R1A P-COR 276 s at 40 iterations) x 80; "
                          "the Gaussian-Y E-step / M-step have the same cost order; the pilot measures it"}
ANALYSIS_PLAN = {
    "unit": "dataset (the 2 inits are averaged within a dataset: inits are not independent samples)",
    "primary": "per sub-experiment (YM-P, YM-B) and K_TRUE (3, 7): paired difference Delta = rmse_c_mean(Gaussian-Y) - "
               "rmse_c_mean(correct Y) on the same dataset (10 datasets); mean, t 95% CI (df = 9), and the counts of "
               "datasets with Delta > 0 / < 0 / = 0.  rmse_c_mean = centred orthogonal-Procrustes RMSE of the "
               "posterior-mean Z vs the generating Z at K = K_TRUE (the metric of A2 / R1A, same function)",
    "secondary": "the same per sub-experiment pooling K_TRUE (20 datasets, t CI df = 19); dataset-level bootstrap 95% "
                 "CI of the mean Delta (B = 10000, seed 20261216); per-arm means; ratio of arm means (descriptive); "
                 "init spread |rmse_t0 - rmse_t1| per arm; sigma_Y-hat and w-hat of the Gaussian-Y arm (descriptive); "
                 "M-step Q decreases (KI-024)",
    "not_compared": "log-likelihoods, C_Q, Q_strict and held-out log scores are NOT compared between arms (different "
                    "supports / dispersion); K is known (no K selection, no C_Lap: v2 does not support Gaussian Y and "
                    "no new evaluator is developed)",
    "failures": "a failed fit is reported; a dataset with a failed fit in either arm is listed and excluded from that "
                "contrast only; nothing is imputed or re-run",
    "reading_rules": "the contrast includes family, link / conditional-mean structure and variance function: read as "
                     "'value of a relational observation model suited to the data', never as a pure family effect; "
                     "no generalisation beyond n 150, d 15, X Poisson + mu, the two Y conditions and 40 iterations; "
                     "a non-significant difference is not equivalence; the experiment was planned after the correct-arm "
                     "results were known (stated in every report); all 80 results are reported",
}
STOP_CONDITIONS = ["STOP_DATA_HASH on any fit (data differ from the correct-arm fit)",
                   "more than 8 failed fits among the first 80 recorded rows (session v3 rule)",
                   "disk < 5 GB", "exception outside a fit", "pilot reproduction mismatch (execute refuses)"]


# ------------------------------------------------------------------------------------------------ fit
class _GaussianYFormal:
    """Stands in for formal_model inside run_formal_r1r3 during one YM-B fit: only family_y is replaced."""
    last: dict = {}

    @staticmethod
    def fit_formal(X, Yobs, family_y, k, **kw):
        if family_y != "bernoulli":
            raise RuntimeError(f"unexpected family_y {family_y!r} from run_formal_r1r3._fit")
        r = fmod.fit_formal(X, Yobs, Y.FIT_FAMILY_Y, k, **kw)
        _GaussianYFormal.last = {"sigma_y_est": r.get("sigma_y_est")}
        return r


def fit_job(job: dict, state_dir, expected, num_iter=None) -> dict:
    if job["sub"] == "YM-P":
        if job["family_y"] != Y.FIT_FAMILY_Y and not job.get("_reproduce"):
            raise RuntimeError("YM-P job without the Gaussian family")
        row = rfm.fit_one({k: v for k, v in job.items() if k != "_reproduce"}, state_dir, expected, num_iter)
        for c in NOT_USED_COLUMNS:
            row[c] = ""
    else:
        if job.get("_reproduce"):
            row = rr3.fit_one({k: v for k, v in job.items() if k != "_reproduce"}, state_dir, expected, num_iter)
        else:
            orig = rr3.fmod
            rr3.fmod = _GaussianYFormal
            _GaussianYFormal.last = {}
            try:
                row = rr3.fit_one(dict(job), state_dir, expected, num_iter)
            finally:
                rr3.fmod = orig
            s = _GaussianYFormal.last.get("sigma_y_est")
            row["sigma_y_hat"] = repr(float(s)) if s is not None else ""
    row.update({k: job.get(k, "") for k in ("sub", "ym_arm", "correct_fit_id", "true_family_y", "n")},
               family_y=job["family_y"])
    return row


# ------------------------------------------------------------------------------------------------ checks
def sha_lf(p) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _ast_nodoc(src: str) -> str:
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            b0 = node.body[0]
            if isinstance(b0, ast.Expr) and isinstance(b0.value, ast.Constant) and isinstance(b0.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def code_identity(proto_path: str) -> dict:
    """Each file frozen in a correct-arm protocol: identical (raw or LF), or differing only in docstrings (AST)."""
    p = json.loads((ROOT / proto_path).read_text())
    out = {"git_head": p["git_head"], "identical": [], "docstring_only": [], "differs": []}
    for f, h in p["code_sha256"].items():
        raw = (ROOT / f).read_bytes()
        if hashlib.sha256(raw).hexdigest() == h or sha_lf(ROOT / f) == h:
            out["identical"].append(f)
            continue
        old = rm._git("show", f"{p['git_head']}:{f}")
        ok = bool(old) and f.endswith(".py") and _ast_nodoc(old) == _ast_nodoc(raw.decode("utf-8"))
        out["docstring_only" if ok else "differs"].append(f)
    return out


def correct_rows(sub: str) -> dict:
    with open(ROOT / CORRECT[sub]["per_fit"], newline="", encoding="utf-8") as f:
        return {r["fit_id"]: r for r in csv.DictReader(f)}


def _dataset_key(j: dict) -> tuple:
    return (j["sub"], j["data_seed"])


def init_independence(seed: int = 502613300000) -> dict:
    """Initial Z / F / mu / sigma drawn by initialize_params do not depend on family_y (built as in the runner)."""
    import em_runner
    import em_runner_intercept as eri
    states = {}
    for fy in ("poisson", "bernoulli", "gaussian"):
        with eri._patched_build_model(True, None):
            m = em_runner.build_model(150, 15, 3, 10, "poisson", fy, numerics_mode="consistent")
        m.initialize_params(true_params=None, seed=seed)
        st = {k: np.array(v, float) for k, v in m.params.items() if k not in ("w0", "w")}
        st.update({f"attr:{k}": np.array(v, float) for k, v in vars(m).items()
                   if isinstance(v, np.ndarray) and v.dtype.kind == "f" and k not in ("params",)})
        states[fy] = st
    keys = sorted(set.intersection(*[set(s) for s in states.values()]))
    diff = [k for k in keys if any(states[fy][k].shape != states["gaussian"][k].shape
                                   or not np.array_equal(states[fy][k], states["gaussian"][k])
                                   for fy in ("poisson", "bernoulli"))]
    return {"compared": keys, "differ": diff, "ok": bool(keys) and not diff}


def checks(with_data: bool = True) -> dict:
    js = Y.manifest()
    out = {"fits": len(js), "unique_fit_ids": len({j["fit_id"] for j in js}),
           "by_sub_k": {f"{s}-KT{k}": sum(1 for j in js if j["sub"] == s and j["k_true"] == k)
                        for s in Y.SUBEXP for k in Y.K_LIST},
           "datasets": len({_dataset_key(j) for j in js}), "approval_exists": (PDIR / "APPROVAL.txt").exists(),
           "run_dir_exists": RUN.exists(), "pilot_dir_exists": PILOT_DIR.exists()}
    rows = {s: correct_rows(s) for s in Y.SUBEXP}
    pair_bad, field_bad = [], []
    for j in js:
        r = rows[j["sub"]].get(j["correct_fit_id"])
        if r is None or r["status"] != "OK" or str(r["num_iter"]) != str(Y.ITER):
            pair_bad.append(j["fit_id"])
            continue
        for k in set(j) & set(r) - {"fit_id", "family_y", "status"}:
            if str(j[k]) != str(r[k]):
                field_bad.append((j["fit_id"], k, j[k], r[k]))
        if j["sub"] == "YM-P" and r["family_y"] != "poisson":
            field_bad.append((j["fit_id"], "family_y_correct", r["family_y"]))
    out["pair_problems"], out["field_mismatches"] = pair_bad, field_bad[:20]
    out["pair_map_one_to_one"] = len(set(Y.pair_map().values())) == len(js)
    out["correct_per_fit_sha256_lf"] = {s: sha_lf(ROOT / CORRECT[s]["per_fit"]) for s in Y.SUBEXP}
    out["correct_per_fit_equals_original_run"] = {
        s: (sha_lf(CORRECT[s]["original_run"]) == out["correct_per_fit_sha256_lf"][s])
        if Path(CORRECT[s]["original_run"]).exists() else "original run copy not present" for s in Y.SUBEXP}
    out["code_identity"] = {s: code_identity(CORRECT[s]["protocol"]) for s in Y.SUBEXP}
    out["code_ok"] = all(not c["differs"] for c in out["code_identity"].values())
    out["init_independence"] = init_independence()
    pj = Y.pilot_jobs()
    out["pilot_uses_research_data"] = any(j["rep"] in Y.REPS or j["data_seed"] in fm.new_data_seeds()
                                          | r3d.new_data_seeds() for j in pj)
    hashes, hash_bad, mask_bad = {}, [], []
    if with_data:
        for j in js:
            key = j["fit_id"]
            d = Y.data_for(j)
            hx, hy = kd.array_hash(d["X"]), kd.array_hash(d["Y"])
            r = rows[j["sub"]][j["correct_fit_id"]]
            hashes[key] = {"x_hash": hx, "y_hash": hy}
            if (hx, hy) != (r["x_hash"], r["y_hash"]):
                hash_bad.append(key)
            if j["sub"] == "YM-P":
                n_test = int(np.triu(fd.test_mask(int(j["data_seed"])), 1).sum())
                if str(n_test) != str(r["n_test_pairs"]):
                    mask_bad.append(key)
        for j in pj:
            d = Y.data_for(j)
            if not (np.all(np.isfinite(d["X"])) and np.all(np.isfinite(d["Y"]))):
                hash_bad.append(j["fit_id"])
    out["data_hash_mismatch"], out["mask_mismatch"] = hash_bad, mask_bad
    out["data_checked"] = with_data
    out["ok"] = bool(out["fits"] == Y.CAP == out["unique_fit_ids"] and out["datasets"] == 40
                     and not pair_bad and not field_bad and out["pair_map_one_to_one"] and out["code_ok"]
                     and out["init_independence"]["ok"] and not out["pilot_uses_research_data"]
                     and with_data and not hash_bad and not mask_bad and not out["approval_exists"]
                     and not out["run_dir_exists"] and not out["pilot_dir_exists"]
                     and all(v is True or v == "original run copy not present"
                             for v in out["correct_per_fit_equals_original_run"].values()))
    return out, hashes


# ------------------------------------------------------------------------------------------------ freeze
def verify_frozen(proto: dict) -> list[str]:
    bad = [f"code {p}" for p, h in proto["code_sha256_lf"].items() if sha_lf(ROOT / p) != h]
    bad += [f"analysis code {p}" for p, h in proto["analysis_code_sha256_lf"].items() if sha_lf(ROOT / p) != h]
    bad += [f"support {f}" for f, h in proto["support_files_sha256_lf"].items() if sha_lf(PDIR / f) != h]
    bad += [f"reused {s}" for s, h in proto["reused_primary"].items() if sha_lf(ROOT / CORRECT[s]["per_fit"]) != h]
    if rm.manifest_sha(Y.manifest()) != proto["manifest_sha256"]:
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
    js = Y.manifest()
    PDIR.mkdir(parents=True, exist_ok=False)
    rm.write_csv_new(PDIR / "manifest.csv", js, JOB_FIELDS)
    rm.write_csv_new(PDIR / "pair_map.csv", [{"fit_id": a, "correct_fit_id": b} for a, b in Y.pair_map().items()],
                     ["fit_id", "correct_fit_id"])
    with open(PDIR / "expected_hashes.json", "x", newline="\n") as f:
        json.dump(hashes, f, indent=1, sort_keys=True)
    with open(PDIR / "correspondence.json", "x", newline="\n") as f:
        json.dump(ck, f, indent=1, sort_keys=True, default=str)
    import analyze_formal_y_misspec as ay  # noqa: F401  (must import cleanly before freeze)
    proto = {
        "experiment": "FORMAL Y-MISSPEC", "design_version": Y.DESIGN_VERSION, "protocol_version": "y-misspec-v1",
        "design_doc": "reports/formal_y_misspec_design_20261216/01_design.md",
        "decision": "the researcher decided on 2026-12-16 to run the Y-family misspecification experiment (80 fits)",
        "question": "with X fitted with its correct family + mu, how much does fitting Y with the Gaussian family "
                    "(identity link, constant variance, sigma_Y^2 estimated) instead of its generating family change "
                    "the recovery of Z?",
        "contrast_note": "family + link / conditional-mean structure + variance function together; not a pure family "
                         "effect",
        "planned_after_correct_results_known": "yes: A2 (finished 2026-12-06) and R1A (finished 2026-12-08) results, including the "
                                               "correct-arm rmse_c_mean, were known when this experiment was designed; "
                                               "the comparison, metric and analysis are fixed here before any "
                                               "Gaussian-Y fit, and every result is reported",
        "sub_experiments": Y.SUBEXP, "k_true": list(Y.K_LIST), "reps": list(Y.REPS), "inits": list(Y.INITS),
        "num_iter": Y.ITER, "L": 10, "n": 150, "d": 15, "k_fit": "K_TRUE (known)",
        "estimator": "formal_model.fit_formal (frozen formal estimator; family_y = 'gaussian' in the new arm)",
        "pairing": {"rule": "new job = correct-Y job with only family_y changed: same data_seed (data, generating Z), "
                            "mask (YM-P: A2 80 % training pairs; YM-B: all pairs), init_seed, mc_seed, K, 40 "
                            "iterations, L, X family + mu, lineage, metric function, Procrustes processing",
                    "fit_functions": {s: CORRECT[s]["fit_function"] for s in Y.SUBEXP},
                    "family_specific_initial_w": "em_runner moment-matching initial (w0, w) (and sigma_Y for "
                                                 "Gaussian) belongs to each fitted family and differs; initial Z, F, "
                                                 "mu, sigma do not depend on family_y (checked)",
                    "checks": {k: ck[k] for k in ("pair_problems", "field_mismatches", "pair_map_one_to_one",
                                                  "data_hash_mismatch", "mask_mismatch", "code_ok",
                                                  "correct_per_fit_equals_original_run")},
                    "code_identity": ck["code_identity"], "init_independence": ck["init_independence"]},
        "reused_primary": ck["correct_per_fit_sha256_lf"],
        "expected_new_fits": len(js), "cap": len(js), "manifest_sha256": rm.manifest_sha(js),
        "manifest_file_sha256_lf": sha_lf(PDIR / "manifest.csv"),
        "analysis_plan": ANALYSIS_PLAN, "stop_conditions": STOP_CONDITIONS,
        "pilot": {"gaussian_y_pilot_fits": [j["fit_id"] for j in Y.pilot_jobs()],
                  "reproduction_fits": _repro_ids(), "num_iter": Y.ITER,
                  "purpose": "runtime / memory of Gaussian-Y fits and exact reproduction of 2 existing correct-Y fits "
                             "with the current code (rmse_c_mean, Q_strict, data hashes equal to the frozen per_fit "
                             "rows); technical, never a result; execute refuses unless it passed"},
        "approval_scope": "APPROVAL.txt in protocol/ naming this protocol's SHA-256 + 'APPROVED-BY-RESEARCHER' "
                          "approves: the technical pilot (4 fits) and the 80 main fits, resumes with --resume, and "
                          "the single run of the frozen analysis",
        "time_estimate": TIME_ESTIMATE, "workers": N_WORKERS, "session": sv3.SESSION_VERSION,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
        "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE, *ANALYSIS_CODE),
        "code_sha256_lf": {p: sha_lf(ROOT / p) for p in OWN_CODE},
        "analysis_code_sha256_lf": {p: sha_lf(ROOT / p) for p in ANALYSIS_CODE},
        "support_files_sha256_lf": {f: sha_lf(PDIR / f) for f in SUPPORT_FILES},
        "hash_convention": "text files: SHA-256 after CRLF -> LF; protocol/** is -text in .gitattributes so "
                           "protocol.json (named in APPROVAL.txt) is byte-stable; NPZ: raw bytes"}
    with open(PDIR / "protocol.json", "x", newline="\n") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol sha256", rm.sha256_file(PDIR / "protocol.json"), "new fits", len(js),
          "manifest_sha256", proto["manifest_sha256"])


# ------------------------------------------------------------------------------------------------ pilot / run
def _repro_jobs() -> list[dict]:
    out = []
    a = next(j for j in Y.a2_correct_jobs() if j["k_true"] == 7 and j["rep"] == 0 and j["t"] == 0)
    out.append(dict(a, sub="YM-P", ym_arm="REPRO-F1", correct_fit_id=a["fit_id"], true_family_y="poisson", n=fm.N,
                    _reproduce=True))
    b = next(j for j in Y.r1a_correct_jobs() if j["k_true"] == 7 and j["rep"] == 0 and j["t"] == 0)
    out.append(dict(b, sub="YM-B", ym_arm="REPRO-P-COR", correct_fit_id=b["fit_id"], true_family_y="bernoulli",
                    family_y="bernoulli", n=r3d.N, _reproduce=True))
    return out


def _repro_ids() -> list[str]:
    return [j["fit_id"] for j in _repro_jobs()]


def _approved() -> str:
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = verify_frozen(proto)
    if bad:
        raise rm.Stop(f"differs from the frozen protocol: {bad}")
    sha = rm.sha256_file(PDIR / "protocol.json")
    appr = PDIR / "APPROVAL.txt"
    text = appr.read_text(encoding="utf-8-sig") if appr.exists() else ""
    if sha not in text or APPROVAL_LINE not in text:
        raise rm.Stop("not approved: protocol/APPROVAL.txt must name the protocol SHA-256 and contain "
                      f"'{APPROVAL_LINE}' (written by the researcher)")
    return sha


def cmd_pilot() -> None:
    sha = _approved()
    PILOT_DIR.mkdir(parents=True, exist_ok=False)
    pj, rj = Y.pilot_jobs(), _repro_jobs()
    rows = []
    with ProcessPoolExecutor(len(pj) + len(rj)) as ex:
        for fu in as_completed([ex.submit(fit_job, j, None, None) for j in pj + rj]):
            r = fu.result()
            rows.append(r)
            print(r["fit_id"], r["status"], r["runtime_s"], flush=True)
    corr = {s: correct_rows(s) for s in Y.SUBEXP}
    repro = []
    for r in rows:
        if r["fit_id"] in _repro_ids():
            sub = "YM-P" if r["fit_id"].startswith("A2-") else "YM-B"
            c = corr[sub][r["fit_id"]]
            eq = {k: str(r[k]) == str(c[k]) for k in ("x_hash", "y_hash", "rmse_c_mean", "Q_strict", "w_hat")}
            repro.append({"fit_id": r["fit_id"], **eq, "all_equal": all(eq.values())})
    rm.write_csv_new(PILOT_DIR / "pilot.csv", sorted(rows, key=lambda r: r["fit_id"]), FIELDS)
    ok = all(r["status"] == "OK" for r in rows) and all(x["all_equal"] for x in repro) and len(repro) == 2
    with open(PILOT_DIR / "pilot_info.json", "x") as f:
        json.dump({"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"), "n_fits": len(rows),
                   "reproduction": repro, "all_ok": ok, "note": "technical pilot, not a result",
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)
    if not ok:
        raise rm.Stop("pilot failed (a fit failed or a reproduction differs): inspect pilot/ before the main run")


def cmd_execute(resume: bool) -> None:
    sha = _approved()
    info = PILOT_DIR / "pilot_info.json"
    if not info.exists() or not json.loads(info.read_text()).get("all_ok"):
        raise rm.Stop("the technical pilot has not passed (pilot/pilot_info.json all_ok)")
    exp = json.loads((PDIR / "expected_hashes.json").read_text())
    js = Y.manifest()
    sv3.run_session(js, RUN, fit_job, lambda j: exp[j["fit_id"]], resume=resume, cap=len(js), fields=FIELDS,
                    n_workers=N_WORKERS,
                    runinfo={"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"),
                             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                             "python": sys.version, "numpy": np.__version__, "workers": N_WORKERS})


def cmd_analyze() -> None:
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = verify_frozen(proto)
    if bad:
        raise SystemExit(f"refused: differs from the frozen protocol {bad}")
    import analyze_formal_y_misspec as ay
    ay.main()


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
