"""MovieLens 100K real-data experiment with the FORMAL model (mu_x), evaluation design B.

Approved by the researcher on 2026-12-18 (session instruction "MovieLens の実データ実験", sections 1-5): 8 pilot fits
(split 0, training side only) and 240 main fits (30 splits x M0-M3 x 2 inits), K = 3, L = 10, 40 iterations.

modes   check              data / mask / leak invariants on all 30 splits (training side only) + code identity
        freeze             protocol/{protocol.json, manifest.csv, expected_hashes.json, pilot_manifest.csv} (write-once)
        pilot [--resume]   8 technical pilot fits: split 0, own seeds (never part of the main run), pilot/run/
        pilot-eval         technical checks of the pilot; scores against the TRAINING group's hidden pairs only
                           (the evaluation group is not read); pilot/pilot_info.json
        execute [--resume] the 240 main fits (refused unless the protocol is approved and the pilot passed)
        analyze            the frozen analysis (analyze_movielens_formal.py); the only mode that reads Y_eval

Design B: users of split s are permuted with default_rng(130000 + s) -> 471 train / 471 evaluation / 1 unused;
100 movies are chosen from the train group only (Issue #33 rule); 20 % of the 4,950 movie pairs are hidden
(default_rng(260000 + s)); every model is fitted on the train group's co-rating counts with the hidden pairs set to 0
AND excluded by train_mask (the estimator never receives a hidden value); prediction = mean over the L = 10 final
latent samples of the inverse-link conditional mean; scored on the hidden pairs (upper triangle, zeros included)
against the evaluation group's counts.
X: 16 fixed columns for every split = 15 genres (all 19 MovieLens genres minus unknown, Animation, Documentary,
Western) + release year standardised over the 100 selected movies.  Data are read from the local
expfam/data/ml-100k.zip (GroupLens terms: no redistribution); NPZ states hold model outputs, movie ids and masks only.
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
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "expfam" / "src" / "experimental"), str(ROOT / "expfam" / "src")]
import movielens_formal_prep as mp  # noqa: E402
import run_movielens_userdisjoint_validation as mlv  # noqa: E402

OUT = ROOT / "expfam" / "results" / "movielens_formal_20261218"
PDIR, PILOT, RUN, ANALYSIS = OUT / "protocol", OUT / "pilot", OUT / "run", OUT / "analysis"
PROTOCOL_VERSION = "ml-formal-v1"
APPROVAL_LINE = "APPROVED-BY-RESEARCHER"
X_EXCLUDED = ("unknown", "Animation", "Documentary", "Western")
X_GENRES = [g for g in mlv.GENRES if g not in X_EXCLUDED]
X_NAMES = X_GENRES + ["year_z"]
FAMS_PER_COLUMN = ["bernoulli"] * len(X_GENRES) + ["gaussian"]
N_SPLITS, K, L, ITER, INITS = mp.N_SPLITS, mp.K, mp.L, mp.ITER, mp.INITS
CONDS = ("M0", "M1", "M2", "M3")
N_WORKERS = 6
PILOT_SPLIT, PILOT_INIT_BASE, PILOT_MC_BASE = 0, 340000, 350000
N_EVAL_USERS = 471
assert len(X_NAMES) == 16


def sha_lf(p) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def h(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _rm():
    import run_mux_comparison as rm   # Stop, sha256_file, _git, write_csv_new, manifest_sha
    return rm


# ------------------------------------------------------------------------------------------------ data
@lru_cache(maxsize=4)
def data(s: int) -> dict:
    """Training-side inputs of split s.  Hidden pairs: test (symmetric, no diagonal); Y_fit has them set to 0."""
    d = mp.split_train(s)
    g = d["genre19"]
    X = np.column_stack([g[:, [mlv.GENRES.index(x) for x in X_GENRES]].astype(float), d["year_z"]])
    test = mp.pair_test_mask(s)
    y_fit = d["Y_train"].astype(float).copy()
    y_fit[test] = 0.0
    return {"movie_ids": d["movie_ids"], "X": X, "test": test, "train_mask": ~test, "Y_fit": y_fit,
            "count_train": d["count_train"]}


def hashes(s: int) -> dict:
    d = data(s)
    return {"movie_set_sha256": h(d["movie_ids"]), "x_sha256": h(d["X"]), "test_mask_sha256": h(d["test"]),
            "y_fit_sha256": h(d["Y_fit"])}


def fit_kwargs(cond: str) -> dict:
    fi = mp.fit_inputs({"X": None, "fams": FAMS_PER_COLUMN}, cond)
    return {"family_y": mp.CONDITIONS[cond]["family_y"], "family_x": fi["family_x"],
            "family_x_list": fi["family_x_list"], "estimate_mu": fi["estimate_mu"], "fix_x": fi["fix_x"]}


# ------------------------------------------------------------------------------------------------ jobs
def _job(phase: str, s: int, cond: str, t: int) -> dict:
    if phase == "main":
        sd = mp.seeds(s, t)
        fid = f"ML-s{s:02d}-{cond}-t{t}"
    else:
        sd = {"init_seed": PILOT_INIT_BASE + t, "mc_seed": PILOT_MC_BASE + t}
        fid = f"MLP-s{s:02d}-{cond}-t{t}"
    return {"fit_id": fid, "phase": phase, "split": s, "cond": cond, "t": t, "n": 100, "k": K, "L": L,
            "num_iter": ITER, "family_y": mp.CONDITIONS[cond]["family_y"], "x_spec": mp.CONDITIONS[cond]["x"],
            **sd}


def manifest() -> list[dict]:
    return [_job("main", s, c, t) for s in range(N_SPLITS) for c in CONDS for t in INITS]


def pilot_manifest() -> list[dict]:
    return [_job("pilot", PILOT_SPLIT, c, t) for c in CONDS for t in INITS]


JOB_FIELDS = list(_job("main", 0, "M0", 0))
FIELDS = JOB_FIELDS + [
    "status", "failure_reason", "runtime_s", "peak_mem_mb", "retry_count", "replacement_count", "seed_rescue_count",
    "nan_count", "n_warnings", "warning_kinds", "w0_hat", "w_hat", "sigma_y_hat", "Q_strict", "mstep_q_decreases",
    "pred_min", "pred_max", "n_pred_negative_all", "n_pred_negative_hidden", "n_pred_above_471_all",
    "n_pred_above_471_hidden", "train_rmse_insample", "movie_set_sha256", "x_sha256", "test_mask_sha256",
    "y_fit_sha256", "state_file", "state_sha256"]


# ------------------------------------------------------------------------------------------------ fit worker
def fit_job(job: dict, tmpdir, expected: dict | None) -> dict:
    """One fit.  Writes tmpdir/<fit_id>.npz (model outputs, masks, ids; no rating data) and returns the CSV row."""
    import warnings

    import formal_model as fmod
    rm = _rm()
    s, cond = int(job["split"]), job["cond"]
    d = data(s)
    hs = hashes(s)
    row = {k: job[k] for k in JOB_FIELDS}
    row.update(hs)
    if expected and any(hs[k] != expected[k] for k in expected):
        row.update(status="STOP_DATA_HASH", failure_reason="data hash differs from the frozen protocol")
        return row
    kw = fit_kwargs(cond)
    t0 = time.perf_counter()
    r, err = None, ""
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            r = fmod.fit_formal(d["X"], d["Y_fit"], kw["family_y"], K, family_x=kw["family_x"],
                                family_x_list=kw["family_x_list"], estimate_mu=kw["estimate_mu"],
                                num_iter=ITER, init_seed=int(job["init_seed"]), mc_seed=int(job["mc_seed"]),
                                train_mask=d["train_mask"], fix_x=kw["fix_x"])
        except Exception as exc:   # a failed fit is a result
            err = f"exception: {exc!r}"[:300]
    runtime = round(time.perf_counter() - t0, 2)
    kinds = sorted({f"{w.category.__name__}: {str(w.message)[:60]}" for w in wl})
    try:
        import psutil
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None) or mi.rss
        row["peak_mem_mb"] = round(peak / 2**20, 1)
    except Exception:
        row["peak_mem_mb"] = ""
    row.update(runtime_s=runtime, n_warnings=len(wl), warning_kinds=" | ".join(kinds)[:500])
    if r is None:
        row.update(status="FAILED", failure_reason=err)
        return row
    Zs = np.asarray(r["Z_samples"], float)
    pred = mp.predict_mean(kw["family_y"], Zs, float(r["w0"]), float(r["w"]))
    up = np.triu(np.ones((100, 100), bool), 1)
    hid, trn = up & d["test"], up & d["train_mask"]
    bad = [f"{k}={r.get(k)}" for k in ("retry_count", "replacement_count", "seed_rescue_count", "nan_count")
           if int(r.get(k, 0) or 0)]
    if r.get("failure_reason"):
        bad.append(str(r["failure_reason"])[:120])
    finite = bool(np.all(np.isfinite(pred)) and np.all(np.isfinite(Zs)))
    if not finite:
        bad.append("non-finite prediction or latent sample")
    qh = r.get("mstep_q_history") or []
    qarr = np.array([[q["iteration"], q["q_before"], q["q_after"], q["q_diff"], float(bool(q["decreased"]))]
                     for q in qh], float).reshape(-1, 5)
    meta = {"job": job, "x_names": X_NAMES, "families_x": kw["family_x_list"] or [kw["family_x"]] * 16,
            "fit_kwargs": kw, "hashes": hs, "warnings": kinds, "status": "OK" if not bad else "FAILED",
            "failure_reason": "; ".join(bad), "estimator": "formal_model.fit_formal",
            "y_fit_rule": "train-group co-rating counts, hidden pairs set to 0 and excluded by train_mask",
            "python": sys.version, "numpy": np.__version__}
    name = f"{job['fit_id']}.npz"
    tmp = Path(tmpdir) / (name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f, Z_samples=Zs, Z_est=np.asarray(r["Z_est"], float), F=np.asarray(r["F"], float),
            mu=np.asarray(r["mu"], float), mu_init=np.asarray(r["mu_init"], float),
            sigma_x=np.diag(np.asarray(r["sigma"], float)).copy(), w0=float(r["w0"]), w=float(r["w"]),
            var_z=float(r["var_z"]), sigma_y=float(r.get("sigma_y_est") or np.nan),
            Q_strict=float(r["Q_strict"]), mstep_q_history=qarr, movie_ids=np.asarray(d["movie_ids"]),
            test_mask=d["test"], meta_json=np.array(json.dumps(meta, default=str)))
    os.replace(tmp, Path(tmpdir) / name)
    row.update(
        status="OK" if not bad else "FAILED", failure_reason="; ".join(bad),
        retry_count=r.get("retry_count", 0), replacement_count=r.get("replacement_count", 0),
        seed_rescue_count=r.get("seed_rescue_count", 0), nan_count=r.get("nan_count", 0),
        w0_hat=float(r["w0"]), w_hat=float(r["w"]),
        sigma_y_hat=float(r["sigma_y_est"]) if kw["family_y"] == "gaussian" else "",
        Q_strict=float(r["Q_strict"]), mstep_q_decreases=int(qarr[:, 4].sum()) if len(qarr) else 0,
        pred_min=float(pred[up].min()), pred_max=float(pred[up].max()),
        n_pred_negative_all=int((pred[up] < 0).sum()), n_pred_negative_hidden=int((pred[hid] < 0).sum()),
        n_pred_above_471_all=int((pred[up] > N_EVAL_USERS).sum()),
        n_pred_above_471_hidden=int((pred[hid] > N_EVAL_USERS).sum()),
        train_rmse_insample=float(np.sqrt(np.mean((pred[trn] - d["Y_fit"][trn]) ** 2))),
        state_file=name, state_sha256=rm.sha256_file(Path(tmpdir) / name))
    return row


# ------------------------------------------------------------------------------------------------ checks / freeze
def _code_files() -> list[str]:
    """Every repository module that a fit imports (found by importing them after a 1-iteration synthetic fit)."""
    import formal_model as fmod
    g = np.random.default_rng(0)
    X = np.column_stack([(g.random((12, 15)) < .5).astype(float), g.standard_normal(12)])
    Y = np.triu(g.poisson(3, (12, 12)), 1).astype(float)
    Y = Y + Y.T
    for c in CONDS:
        kw = fit_kwargs(c)
        fmod.fit_formal(X, Y, kw["family_y"], 2, family_x=kw["family_x"], family_x_list=kw["family_x_list"],
                        estimate_mu=kw["estimate_mu"], num_iter=1, init_seed=1, mc_seed=2, fix_x=kw["fix_x"])
    import analyze_movielens_formal  # noqa: F401
    import formal_run_session_v3  # noqa: F401
    files = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and Path(f).resolve().is_relative_to(ROOT) and f.endswith(".py"):
            files.add(Path(f).resolve().relative_to(ROOT).as_posix())
    files.add(Path(__file__).resolve().relative_to(ROOT).as_posix())
    return sorted(files)


def checks() -> dict:
    """Training-side invariants for all splits (Y_eval is not read)."""
    out = {"splits": {}, "problems": []}
    up = np.triu(np.ones((100, 100), bool), 1)
    for s in range(N_SPLITS):
        d = data(s)
        X, te, Yf = d["X"], d["test"], d["Y_fit"]
        tr = mp.split_train(s)
        p = []
        if d["movie_ids"].size != 100 or len(np.unique(d["movie_ids"])) != 100:
            p.append("movie set")
        if X.shape != (100, 16) or not np.all(np.isin(X[:, :15], (0, 1))):
            p.append("X shape / genre values")
        if any(X[:, j].min() == X[:, j].max() for j in range(16)):
            p.append("constant X column")
        if abs(X[:, 15].mean()) > 1e-12 or abs(X[:, 15].std() - 1) > 1e-12:
            p.append("year_z not standardised")
        if not (np.array_equal(te, te.T) and not te.diagonal().any() and int((te & up).sum()) == 990):
            p.append("mask")
        if np.any(Yf[te] != 0) or not np.array_equal(Yf[~te], tr["Y_train"].astype(float)[~te]):
            p.append("Y_fit hidden pairs")
        if not set(tr["train_uids"].tolist()).isdisjoint(set(tr["_e_test"].df["uid"].unique().tolist())):
            p.append("user overlap")
        out["splits"][s] = {**hashes(s), "genre_positives_min": int(X[:, :15].sum(0).min()),
                            "genre_positives": dict(zip(X_GENRES, X[:, :15].sum(0).astype(int).tolist())),
                            "hidden_pairs": int((te & up).sum()), "training_pairs": int((~te & up).sum()),
                            "hidden_zero_frac_train_side": float((tr["Y_train"][te & up] == 0).mean())}
        if p:
            out["problems"].append({s: p})
    out["ok"] = not out["problems"]
    return out


TIME_ESTIMATE = "pilot: 8 fits in parallel ~5-10 min; main: 240 fits / 6 workers ~3-3.5 h (CPU ~18 h)"
STOP_CONDITIONS = ["STOP_DATA_HASH (a data hash differs from protocol/expected_hashes.json)",
                   "more than 8 failed fits among the first 80 recorded rows (session v3 rule)",
                   "free disk < 5 GB", "an exception outside a fit"]
CONTRAST_MEANING = {
    "M2-M1": "primary: does specifying each attribute's own family (genres Bernoulli, year Gaussian) improve the "
             "prediction over treating every attribute as Gaussian, with Y Poisson in both",
    "M2-M0": "does adding the attributes (with per-column families) improve the prediction over relations only",
    "M2-M3": "does the relation family matter: Y Poisson (log link) vs Y Gaussian (identity link), X the same",
    "M2-IND_S": "does the latent structure predict better than the independent-rating baseline rescaled on the "
                "training pairs (popularity only)",
    "M2-CONST": "does the latent structure predict better than a constant (the training-pair mean)"}
ANALYSIS_PLAN = {
    "unit": "split (30).  Each fit is scored on the 990 hidden pairs of its split (upper triangle, diagonal "
            "excluded, each pair once, zeros included) against the evaluation group's co-rating counts; a model's "
            "split value is the mean of the 2 inits' RMSE (MAE); baselines have no init",
    "primary_metric": "RMSE on the hidden pairs (original count scale)", "secondary_metric": "MAE",
    "prediction": "mean over the L = 10 final latent samples of the inverse-link conditional mean "
                  "(Poisson exp(w0 + w z_i'z_j), Gaussian w0 + w z_i'z_j); negative Gaussian predictions are scored "
                  "as they are and counted",
    "models": list(CONDS) + ["IND_S", "IND", "CONST"],
    "baselines": {"IND": "n_i n_j / 471 (train-group movie counts, independent rating)",
                  "IND_S": "IND x c, c = sum Y_train / sum IND over the TRAINING pairs only",
                  "CONST": "mean of Y_train over the training pairs",
                  "COPY": "excluded (it would use the hidden pairs' own training-group values)"},
    "contrasts": CONTRAST_MEANING,
    "contrast_summary": "per-split paired difference (model 1 - model 2; negative = M2 better): mean, median, SD, "
                        "10th and 90th percentiles, number of splits improved (< 0) / worse (> 0) / equal (== 0, "
                        "exact float comparison); RMSE and MAE",
    "no_test": "the 30 splits share users (each split permutes the same 943 users), so no test, CI or p-value treats "
               "them as independent samples",
    "init_spread": "per model: |RMSE(t0) - RMSE(t1)| per split, mean and max",
    "failures": "a failed fit is a result (never re-run); a (split, model) is complete only with both inits OK; "
                "each contrast uses the splits where both models are complete; counts are reported",
    "diagnostics": "per model: failed fits, negative predictions (hidden / all pairs), predictions above 471 (the "
                   "number of evaluation users), runtime, peak memory, numerical warnings, M-step Q decreases",
    "auxiliary_target": "the same hidden pairs' TRAINING-group counts (reported as auxiliary, never primary)",
    "interpretation": {
        "representative": "split 0, model M2, the init with the larger final Q_strict (training criterion; fixed "
                          "before any main-run result)",
        "rotation": "only rotation-invariant quantities: posterior mean of w z_i'z_j (mean over the L samples), "
                    "Euclidean distances between posterior-mean latent positions, R^2 of a column regressed on "
                    "[1, Z_bar], cosines between rows of F_hat; no latent axis is named",
        "lists": "15 largest / 15 smallest posterior inner products; 3 nearest movies of the 10 movies with the most "
                 "training-group ratings; 20 hidden pairs with the largest |error| (local only, not in Git)",
        "all_splits": "R^2 of each X column, the training-group mean rating (not an input) and log training count on "
                      "Z_bar for M2 AND M0 (M0 never sees X, so its R^2 is not fitted by construction), per split, "
                      "summarised over the 30 splits; within-genre minus all-pair mean posterior inner product; "
                      "Spearman correlation of |error| with log(n_i n_j), genre overlap and the prediction",
        "caution": "relations with inputs used by the model (genres, year) are a fit check, not independent "
                   "validation; nothing is claimed about a 'true' K or a true latent structure"},
    "not_done": "no re-run, no change of K / columns / seeds / metric after results; no evaluation-group data in "
                "fitting, column selection, K or baseline calibration"}


def cmd_freeze() -> None:
    rm = _rm()
    if PDIR.exists():
        raise rm.Stop(f"{PDIR} exists (write-once)")
    code = _code_files()
    dirty = rm._git("status", "--porcelain", "--", *code)
    if dirty:
        raise rm.Stop(f"commit the code first: {dirty}")
    ck = checks()
    if not ck["ok"]:
        raise rm.Stop(f"checks failed: {ck['problems']}")
    js, pj = manifest(), pilot_manifest()
    PDIR.mkdir(parents=True, exist_ok=False)
    rm.write_csv_new(PDIR / "manifest.csv", js, JOB_FIELDS)
    rm.write_csv_new(PDIR / "pilot_manifest.csv", pj, JOB_FIELDS)
    exp = {j["fit_id"]: hashes(int(j["split"])) for j in js + pj}
    with open(PDIR / "expected_hashes.json", "x", newline="\n") as f:
        json.dump(exp, f, indent=1, sort_keys=True)
    with open(PDIR / "checks.json", "x", newline="\n") as f:
        json.dump(ck, f, indent=1, sort_keys=True, default=str)
    proto = {
        "experiment": "MovieLens 100K, formal model, evaluation design B", "protocol_version": PROTOCOL_VERSION,
        "decision": "the researcher approved on 2026-12-18 the 8 pilot fits and the 240 main fits with: MovieLens "
                    "100K, design B (user split + 20 % movie-pair mask), 100 movies, 471 train / 471 evaluation "
                    "users, 16 fixed X columns (15 genres + standardised year), K = 3, L = 10, 40 iterations, 30 "
                    "splits, 2 inits, formal model with attribute intercepts",
        "data": {"zip": "expfam/data/ml-100k.zip (local input; GroupLens terms: research use, no redistribution)",
                 "zip_sha256": mlv.file_sha256(mlv.ZIP_PATH),
                 "split": "default_rng(130000 + s) permutation of the 943 users -> 471 train / 471 evaluation / 1 "
                          "unused", "movies": "Issue #33 rule on the TRAIN group only (10 genres x 10 movies)",
                 "Y": "number of users of a group who rated both movies (all pairs, zeros included)",
                 "hidden_pairs": "20 % of the 4,950 pairs, default_rng(260000 + s); the same for every model of a "
                                 "split"},
        "x_columns": {
            "names": X_NAMES, "families_M2_M3": FAMS_PER_COLUMN, "excluded": list(X_EXCLUDED),
            "reason": "fixed for every split so that M1 / M2 / M3 receive the same attribute information in every "
                      "split; the 4 excluded genres are absent (or nearly absent) among the 100 train-selected "
                      "movies and become constant columns in some splits (training-group check of PR #216: "
                      "Animation and Western are constant in some splits, unknown and Documentary in all); the rule "
                      "uses only movie metadata of the train-selected movies, never the evaluation group",
            "note": "Children and Musical have as few as 1 positive movie in some splits (see checks.json): very "
                    "sparse Bernoulli columns, kept by the approved rule"},
        "conditions": {c: {**mp.CONDITIONS[c], **fit_kwargs(c)} for c in CONDS},
        "condition_text": {"M0": "no attributes (F fixed at 0, mu not estimated: the E-step sees Y only), Y Poisson",
                           "M1": "all 16 attributes Gaussian + mu, Y Poisson",
                           "M2": "genres Bernoulli, year Gaussian + mu, Y Poisson (main)",
                           "M3": "as M2, Y Gaussian"},
        "k": K, "L": L, "num_iter": ITER, "inits": list(INITS), "splits": N_SPLITS,
        "seeds": {"init": "240000 + 2 s + t", "mc": "250000 + 2 s + t", "pilot_init": "340000 + t",
                  "pilot_mc": "350000 + t"},
        "pilot": {"jobs": [j["fit_id"] for j in pj], "rule": "split 0, own seeds, separate directory; never part "
                  "of the main run; scored only against the training group's hidden pairs (technical check)"},
        "analysis_plan": ANALYSIS_PLAN, "stop_conditions": STOP_CONDITIONS,
        "expected_main_fits": len(js), "cap": len(js), "manifest_sha256": rm.manifest_sha(js),
        "pilot_manifest_sha256": rm.manifest_sha(pj),
        "saved_state": "run/states/<fit_id>.npz: Z_samples (100 x 3 x 10), Z_est, F, mu, mu_init, sigma_x, w0, w, "
                       "var_z, sigma_y, Q_strict, mstep_q_history, movie_ids, test_mask, meta_json (job, seeds, "
                       "hashes, warnings); no rating or co-rating data",
        "approval_scope": "APPROVAL.txt naming this protocol's SHA-256 + 'APPROVED-BY-RESEARCHER' approves the pilot, "
                          "the 240 main fits, resumes and the single frozen analysis",
        "time_estimate": TIME_ESTIMATE, "workers": N_WORKERS,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
        "python": sys.version, "numpy": np.__version__,
        "code_sha256_lf": {p: sha_lf(ROOT / p) for p in code},
        "support_files_sha256_lf": {f: sha_lf(PDIR / f) for f in ("manifest.csv", "pilot_manifest.csv",
                                                                   "expected_hashes.json", "checks.json")},
        "hash_convention": "text files: SHA-256 after CRLF -> LF; arrays: SHA-256 of the C-contiguous bytes"}
    with open(PDIR / "protocol.json", "x", newline="\n") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol sha256", rm.sha256_file(PDIR / "protocol.json"))


def verify_frozen() -> tuple[dict, str]:
    rm = _rm()
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = [p for p, v in proto["code_sha256_lf"].items() if sha_lf(ROOT / p) != v]
    bad += [f for f, v in proto["support_files_sha256_lf"].items() if sha_lf(PDIR / f) != v]
    if rm.manifest_sha(manifest()) != proto["manifest_sha256"]:
        bad.append("manifest")
    if bad:
        raise rm.Stop(f"differs from the frozen protocol: {bad}")
    sha = rm.sha256_file(PDIR / "protocol.json")
    appr = PDIR / "APPROVAL.txt"
    text = appr.read_text(encoding="utf-8-sig") if appr.exists() else ""
    if sha not in text or APPROVAL_LINE not in text:
        raise rm.Stop("not approved: protocol/APPROVAL.txt must name the protocol SHA-256 and the approval line")
    return proto, sha


def _session(js: list[dict], rdir: Path, resume: bool, sha: str) -> None:
    import formal_run_session_v3 as sv3
    rm = _rm()
    exp = json.loads((PDIR / "expected_hashes.json").read_text())
    sv3.run_session(js, rdir, fit_job, lambda j: exp[j["fit_id"]], resume=resume, cap=len(js), fields=FIELDS,
                    n_workers=N_WORKERS,
                    runinfo={"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"),
                             "git_dirty": rm._git("status", "--porcelain"), "python": sys.version,
                             "numpy": np.__version__, "workers": N_WORKERS, "command": " ".join(sys.argv),
                             "zip_sha256": mlv.file_sha256(mlv.ZIP_PATH)})
    rows = list(csv.DictReader(open(rdir / "per_fit.csv", newline="")))
    fin = {"rows": len(rows), "ok": sum(r["status"] == "OK" for r in rows),
           "failed": sum(r["status"] != "OK" for r in rows),
           "missing": sorted({j["fit_id"] for j in js} - {r["fit_id"] for r in rows}),
           "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (rdir / f"finished_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(fin, indent=2))
    print(json.dumps(fin))


def cmd_pilot(resume: bool) -> None:
    _, sha = verify_frozen()
    _session(pilot_manifest(), PILOT / "run", resume, sha)


def cmd_pilot_eval() -> None:
    import analyze_movielens_formal as am
    rm = _rm()
    _, sha = verify_frozen()
    info = am.pilot_checks(PILOT / "run", sha)
    with open(PILOT / "pilot_info.json", "x") as f:
        json.dump(info, f, indent=2, default=str)
    print(json.dumps({k: info[k] for k in ("all_ok", "problems")}, default=str))
    if not info["all_ok"]:
        raise rm.Stop("pilot failed: inspect pilot/ before the main run")


def cmd_execute(resume: bool) -> None:
    rm = _rm()
    _, sha = verify_frozen()
    info = PILOT / "pilot_info.json"
    if not info.exists() or not json.loads(info.read_text()).get("all_ok"):
        raise rm.Stop("the technical pilot has not passed")
    _session(manifest(), RUN, resume, sha)


def cmd_analyze() -> None:
    verify_frozen()
    import analyze_movielens_formal as am
    am.main()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    resume = "--resume" in sys.argv
    if mode == "check":
        ck = checks()
        print(json.dumps({"ok": ck["ok"], "problems": ck["problems"],
                          "genre_positives_min": min(v["genre_positives_min"] for v in ck["splits"].values())}))
        print("code files", len(_code_files()))
    elif mode == "freeze":
        cmd_freeze()
    elif mode == "pilot":
        cmd_pilot(resume)
    elif mode == "pilot-eval":
        cmd_pilot_eval()
    elif mode == "execute":
        cmd_execute(resume)
    elif mode == "analyze":
        cmd_analyze()
    else:
        raise SystemExit(__doc__)
