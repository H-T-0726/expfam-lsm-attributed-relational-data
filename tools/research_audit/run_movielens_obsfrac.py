"""MovieLens 100K, formal model: observation-fraction experiment (540 fits approved by the researcher on 2026-12-19).

Exploratory follow-up to ML-FORMAL_20261218 (designed after the evaluation-group results were seen).
Question: does the value of the attributes (M1 / M2 vs M0) change when fewer training movie pairs are observed?

Everything except the training-pair mask is the frozen ML-FORMAL_20261218 setting (`run_movielens_formal.py`):
same 30 user splits, same 100 movies, same 16 attribute columns, K = 3, L = 10, 40 iterations, 2 inits, formal model,
the same 990 hidden (evaluation) pairs per split, the same scoring.

Training-pair masks (nested by construction, never using any rating or co-rating value):
  the 3,960 training pairs of split s (upper triangle, not hidden) are put in the order of
  default_rng(270000 + s).permutation; the first 1,980 / 990 / 495 of them are the 40 % / 20 % / 10 % masks
  (fractions of all 4,950 pairs).  So 10 % ⊂ 20 % ⊂ 40 % ⊂ 80 % holds exactly, and the order depends only on s and
  on the hidden-pair mask, which itself depends only on s.
The 80 % condition is the existing run (reused, not refitted).
Seeds: init 240000 + 2s + t, MC 250000 + 2s + t, the same as ML-FORMAL for the same (s, t), shared by M0 / M1 / M2
and across fractions, so that within a split the conditions differ only in the model and in the mask.

modes:  check     mask statistics for every split and fraction (no fit, no evaluation data)
        manifest  write the 540-fit manifest
        freeze    write protocol/ (code hashes, manifest, expected data hashes); APPROVAL.txt is written by a human
        execute   [--resume] refuses unless protocol/APPROVAL.txt names the protocol SHA-256 and APPROVED-BY-RESEARCHER
"""
from __future__ import annotations

import csv
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import movielens_formal_prep as mp  # noqa: E402
import run_movielens_formal as rmf  # noqa: E402

ROOT = rmf.ROOT
OUT = ROOT / "expfam" / "results" / "movielens_obsfrac_20261219"
# v1 (protocol/, run/) stopped at its first job by a code bug (RecursionError: data_frac called the patched
# rmf.data); 0 fits recorded.  v1 is kept as it is; v2 fixes only that bug, conditions unchanged.
PDIR = OUT / "protocol_v2"
RUN = OUT / "run_v2"
PROTOCOL_VERSION = "ml-obsfrac-v1-draft"
APPROVAL_LINE = rmf.APPROVAL_LINE
N = 100
N_PAIRS = N * (N - 1) // 2                     # 4,950
NEW_FRACS = (0.4, 0.2, 0.1)
N_KEEP = {0.8: 3960, 0.4: 1980, 0.2: 990, 0.1: 495}
MASK_SEED_BASE = 270000
CONDS = ("M0", "M1", "M2")
REUSED_80 = "expfam/results/movielens_formal_20261218/run/per_fit.csv (fit_id ML-s<ss>-<cond>-t<t>)"
UP = np.triu(np.ones((N, N), bool), 1)
_BASE_DATA = rmf.data            # the unpatched ML-FORMAL data function (fit_job patches rmf.data)


# ------------------------------------------------------------------------------------------------ masks
@lru_cache(maxsize=64)
def train_order(s: int) -> np.ndarray:
    """Flat upper-triangle indices of the 3,960 training pairs of split s, in the fixed random order.
    Uses only the hidden-pair mask (a function of s alone); no rating value is read."""
    test = mp.pair_test_mask(s)
    iu = np.flatnonzero((UP & ~test).ravel())
    assert iu.size == N_KEEP[0.8], iu.size
    return iu[np.random.default_rng(MASK_SEED_BASE + s).permutation(iu.size)]


def train_mask(s: int, frac: float) -> np.ndarray:
    """Symmetric boolean mask of observed training pairs (no diagonal).  frac = 0.8 is the original ~test mask
    without the diagonal; the fitting code treats the diagonal itself, as in ML-FORMAL."""
    m = np.zeros(N * N, bool)
    m[train_order(s)[:N_KEEP[frac]]] = True
    m = m.reshape(N, N)
    return m | m.T


def apply_mask(Y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Values outside the observed mask are set to 0 (they are also excluded by train_mask)."""
    out = Y.astype(float).copy()
    out[~mask] = 0.0
    return out


@lru_cache(maxsize=8)
def data_frac(s: int, frac: float) -> dict:
    d = _BASE_DATA(s)
    if frac == 0.8:
        return d
    m = train_mask(s, frac)
    return {**d, "train_mask": m | np.eye(N, dtype=bool) & d["train_mask"], "Y_fit": apply_mask(d["Y_fit"], m)}


def mask_stats(s: int, frac: float) -> dict:
    m = train_mask(s, frac)
    deg = m.sum(1)
    nc, lab = connected_components(m, directed=False)
    test = mp.pair_test_mask(s)
    return {"split": s, "frac": frac, "n_pairs": int((m & UP).sum()), "deg_min": int(deg.min()),
            "deg_median": float(np.median(deg)), "deg_max": int(deg.max()), "isolated": int((deg == 0).sum()),
            "deg_le2": int((deg <= 2).sum()), "components": int(nc), "giant_frac": float(np.bincount(lab).max() / N),
            "overlap_with_hidden": int((m & test).sum())}


# ------------------------------------------------------------------------------------------------ jobs
def _job(s: int, frac: float, cond: str, t: int) -> dict:
    j = rmf._job("main", s, cond, t)
    pct = int(round(frac * 100))
    return {**j, "fit_id": f"MLF{pct:02d}-s{s:02d}-{cond}-t{t}", "phase": f"obsfrac{pct:02d}", "obs_frac": frac,
            "n_train_pairs": N_KEEP[frac], "mask_seed": MASK_SEED_BASE + s}


def manifest() -> list[dict]:
    return [_job(s, f, c, t) for f in NEW_FRACS for s in range(rmf.N_SPLITS) for c in CONDS for t in rmf.INITS]


def hashes(s: int, frac: float) -> dict:
    d = data_frac(s, frac)
    return {"movie_set_sha256": rmf.h(d["movie_ids"]), "x_sha256": rmf.h(d["X"]), "test_mask_sha256": rmf.h(d["test"]),
            "y_fit_sha256": rmf.h(d["Y_fit"]), "train_mask_sha256": rmf.h(d["train_mask"])}


def fit_job(job: dict, tmpdir, expected: dict | None) -> dict:
    """Runs run_movielens_formal.fit_job with the masked data of this fraction (its `data` is looked up at call
    time, so it is replaced for the duration of the call in this worker process only)."""
    frac = float(job["obs_frac"])
    orig = rmf.data
    rmf.data = lambda s: data_frac(int(s), frac)
    try:
        exp = None if expected is None else {k: v for k, v in expected.items() if k != "train_mask_sha256"}
        row = rmf.fit_job(job, tmpdir, exp)
    finally:
        rmf.data = orig
    hs = hashes(int(job["split"]), frac)
    if expected and hs["train_mask_sha256"] != expected["train_mask_sha256"]:
        row.update(status="STOP_DATA_HASH", failure_reason="train-mask hash differs from the frozen protocol")
    row.update(obs_frac=frac, n_train_pairs=job["n_train_pairs"], mask_seed=job["mask_seed"],
               train_mask_sha256=hs["train_mask_sha256"])
    return row


FIELDS = rmf.FIELDS + ["obs_frac", "n_train_pairs", "mask_seed", "train_mask_sha256"]


# ------------------------------------------------------------------------------------------------ commands
def cmd_check() -> None:
    rows = [mask_stats(s, f) for s in range(rmf.N_SPLITS) for f in (0.8,) + NEW_FRACS]
    out = OUT / "check"
    out.mkdir(parents=True, exist_ok=True)
    p = out / "mask_stats.csv"
    if p.exists():
        raise SystemExit(f"exists, not overwritten: {p}")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    nested = all(np.all(train_mask(s, a) <= train_mask(s, b)) for s in range(rmf.N_SPLITS)
                 for a, b in ((0.1, 0.2), (0.2, 0.4), (0.4, 0.8)))
    orig = all(np.array_equal(train_mask(s, 0.8), ~mp.pair_test_mask(s) & ~np.eye(N, dtype=bool))
               for s in range(rmf.N_SPLITS))
    summ = {f: {k: (min(r[k] for r in rows if r["frac"] == f), max(r[k] for r in rows if r["frac"] == f))
                for k in ("deg_min", "isolated", "components", "overlap_with_hidden")} for f in (0.8,) + NEW_FRACS}
    (out / "summary.json").write_text(json.dumps({"nested": nested, "frac80_equals_original": orig,
                                                  "range_over_splits": {str(k): v for k, v in summ.items()}}, indent=2))
    print(json.dumps({"nested": nested, "frac80_equals_original": orig}), json.dumps(summ))


def cmd_manifest() -> None:
    js = manifest()
    print(len(js), js[0]["fit_id"], js[-1]["fit_id"])


HYPOTHESES = {
    "status": "exploratory follow-up designed after the ML-FORMAL evaluation results were seen; written before any "
              "fit of this experiment; directions only, no significance test",
    "H1_primary": "the attribute benefit grows as fewer relation pairs are observed: the per-split paired difference "
                  "(M2 - M0) on the evaluation-group RMSE becomes more negative as the fraction decreases, i.e. "
                  "(M2 - M0)_f - (M2 - M0)_80 < 0 for f = 40, 20, 10 % (largest at 10 %)",
    "H2": "specifying each attribute's family adds little at every fraction: (M2 - M1) stays near 0 (A1 of the "
          "synthetic study: Bernoulli attributes treated as Gaussian did not change the Z accuracy)",
    "H3": "M1 - M0 behaves like M2 - M0",
    "H4_information": "with the estimates of each fraction, the X/Y information ratio rises as the fraction falls "
                      "and the relative reduction of the approximate posterior sd of z_i due to X grows (reference "
                      "calculation at the 80 % estimates: ratio 0.017 / 0.033 / 0.067 / 0.13, sd reduction about "
                      "2 / 5 / 10 / 21 % at 80 / 40 / 20 / 10 %); the RMSE improvement is expected to be much "
                      "smaller than the sd reduction because most of the evaluation error is between-group variation",
    "H5_stability": "init-to-init differences (latent Procrustes, prediction, RMSE) grow as the fraction falls",
    "reading_rule": "a hypothesis is described as 'consistent' when the median over splits has the predicted sign "
                    "and more than half of the valid splits have that sign; otherwise 'not consistent'; both are "
                    "reported with the full distribution, and neither is a test"}
ANALYSIS_PLAN = {
    "unit": "split (30); each fit scored separately, then the 2 inits averaged within the split",
    "primary_metric": "RMSE on the 990 hidden pairs vs the EVALUATION group's co-rating counts",
    "secondary_metrics": ["MAE vs evaluation group", "RMSE and MAE vs the TRAINING group's own counts on the same "
                          "990 hidden pairs (never given to any fit)", "init-to-init differences",
                          "failures and numerical diagnostics"],
    "prediction": "mean over the L = 10 final samples of exp(w0 + w z_i'z_j)",
    "fractions": "80 % = the ML-FORMAL fits ML-s<ss>-<cond>-t<t> (reused, not refitted); 40 / 20 / 10 % = this run",
    "contrasts": {"M2-M0": "primary of this experiment: value of the attributes (per-column families)",
                  "M2-M1": "value of the per-column family specification (ML-FORMAL primary)",
                  "M1-M0": "value of the attributes treated as Gaussian"},
    "change_of_contrast": "per split: (A - B)_f - (A - B)_80 for f in 40, 20, 10 % and each contrast; same split, "
                          "same seeds",
    "summary": "mean, median, SD, 10th / 90th percentiles, improved (< 0) / worse (> 0) / equal (== 0) split counts, "
               "number of valid splits; negative = first model better / benefit grows",
    "validity": "a (split, fraction, model) is valid only with both inits OK; contrasts use splits valid for both "
                "terms (and for 80 % in the change of contrast); failures are reported with their reasons, never "
                "re-run",
    "no_test": "the splits share users: no test, CI or p-value treating them as independent",
    "information": "per node, J_X,i = sum_c A_c''(mu_c + f_c'z_i)/phi_c f_c f_c', J_Y,i = w^2 sum_{observed j} "
                   "exp(w0 + w z_i'z_j) z_j z_j' (the E-step precision A_i, RESEARCH_MASTER 6; same as "
                   "formal_robust_design.predicted_rmse), averaged over the L samples; (1) reference: 80 % estimates "
                   "with the fraction's mask; (2) the fraction's own estimates and mask; (3) the observed RMSE; "
                   "plug-in values at estimates, not true information",
    "extra": "per fraction: centred Procrustes / Gram correlation / prediction difference between models and between "
             "inits; |F| rows, mu, w0, w; sparse Bernoulli columns; observed-pair degree per movie and the error of "
             "the pairs of low-degree movies",
    "representative_split": "none needed (all 30 splits are summarised)"}


def cmd_freeze() -> None:
    rm = rmf._rm()
    if PDIR.exists():
        raise rm.Stop(f"{PDIR} exists (write-once)")
    code = rmf._code_files() + ["tools/research_audit/run_movielens_obsfrac.py"]
    dirty = rm._git("status", "--porcelain", "--", *code)
    if dirty:
        raise rm.Stop(f"commit the code first: {dirty}")
    old = json.loads((rmf.PDIR / "protocol.json").read_text())
    stale = [p for p, v in old["code_sha256_lf"].items() if rmf.sha_lf(ROOT / p) != v]
    if stale:
        raise rm.Stop(f"code differs from the ML-FORMAL protocol, 80 % reuse invalid: {stale}")
    js = manifest()
    PDIR.mkdir(parents=True, exist_ok=False)
    rm.write_csv_new(PDIR / "manifest.csv", js, list(js[0]))
    exp = {j["fit_id"]: hashes(int(j["split"]), float(j["obs_frac"])) for j in js}
    with open(PDIR / "expected_hashes.json", "x", newline="\n") as f:
        json.dump(exp, f, indent=1, sort_keys=True)
    ms = [mask_stats(s, f) for s in range(rmf.N_SPLITS) for f in (0.8,) + NEW_FRACS]
    with open(PDIR / "mask_stats.json", "x", newline="\n") as f:
        json.dump(ms, f, indent=1)
    proto = {
        "experiment": "MovieLens 100K, formal model, observation fraction of the training movie pairs",
        "protocol_version": "ml-obsfrac-v2",
        "v1_record": "protocol/ and run/ (v1, SHA-256 e8cf8f05...) stopped at the first job: RecursionError in the "
                     "fit wrapper (data_frac called the patched run_movielens_formal.data); 0 fits recorded; v2 "
                     "changes only that line (data_frac uses the unpatched function); conditions unchanged", "exploratory": True,
        "decision": "the researcher approved on 2026-12-19 the 540 fits (3 fractions x M0 / M1 / M2 x 30 splits x 2 "
                    "inits) on the PR #220 design, as the last major MovieLens experiment",
        "base_experiment": {"id": "ML-FORMAL_20261218", "protocol_sha256": rm.sha256_file(rmf.PDIR / "protocol.json"),
                            "reused_80pct": REUSED_80, "code_unchanged": True},
        "masks": {"rule": "the 3,960 training pairs of split s in the order default_rng(270000 + s).permutation; "
                          "the first 1,980 / 990 / 495 are 40 / 20 / 10 %; nested exactly; no rating value read",
                  "n_pairs": {str(k): v for k, v in N_KEEP.items()}},
        "fixed": "30 splits, user split, 100 movies, 16 X columns, K = 3, L = 10, 40 iterations, 2 inits, formal "
                 "model with attribute intercepts, the 990 hidden pairs, scoring",
        "conditions": {c: fit_kwargs_text(c) for c in CONDS},
        "seeds": {"init": "240000 + 2 s + t", "mc": "250000 + 2 s + t", "note": "identical to ML-FORMAL for the same "
                  "(s, t); shared by M0 / M1 / M2 and every fraction"},
        "hypotheses": HYPOTHESES, "analysis_plan": ANALYSIS_PLAN,
        "stop_conditions": rmf.STOP_CONDITIONS,
        "expected_fits": len(js), "cap": len(js), "manifest_sha256": rm.manifest_sha(js),
        "saved_state": "run/states/<fit_id>.npz as ML-FORMAL (Z_samples, Z_est, F, mu, mu_init, sigma_x, w0, w, var_z, "
                       "sigma_y, Q_strict, mstep_q_history, movie_ids, test_mask, meta_json incl. job with obs_frac and "
                       "mask_seed); the train mask is regenerated from (s, fraction) and checked by its hash",
        "approval_scope": "APPROVAL.txt naming this SHA-256 + APPROVED-BY-RESEARCHER approves the 540 fits, resumes "
                          "and the analysis of this plan",
        "time_estimate": "540 fits / 6 workers, about 3.5 h", "workers": rmf.N_WORKERS,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
        "python": sys.version, "numpy": np.__version__,
        "code_sha256_lf": {p: rmf.sha_lf(ROOT / p) for p in code},
        "support_files_sha256_lf": {f: rmf.sha_lf(PDIR / f) for f in ("manifest.csv", "expected_hashes.json",
                                                                       "mask_stats.json")},
        "hash_convention": "text files: SHA-256 after CRLF -> LF; arrays: SHA-256 of the C-contiguous bytes"}
    with open(PDIR / "protocol.json", "x", newline="\n") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol sha256", rm.sha256_file(PDIR / "protocol.json"))


def fit_kwargs_text(c: str) -> dict:
    return {**rmf.fit_kwargs(c), "text": {"M0": "no attributes (F = 0, no mu), Y Poisson",
                                          "M1": "16 attributes Gaussian + mu, Y Poisson",
                                          "M2": "genres Bernoulli, year Gaussian + mu, Y Poisson"}[c]}


def verify_frozen() -> str:
    rm = rmf._rm()
    proto = json.loads((PDIR / "protocol.json").read_text())
    bad = [p for p, v in proto["code_sha256_lf"].items() if rmf.sha_lf(ROOT / p) != v]
    bad += [f for f, v in proto["support_files_sha256_lf"].items() if rmf.sha_lf(PDIR / f) != v]
    if rm.manifest_sha(manifest()) != proto["manifest_sha256"]:
        bad.append("manifest")
    if bad:
        raise rm.Stop(f"differs from the frozen protocol: {bad}")
    sha = rm.sha256_file(PDIR / "protocol.json")
    appr = PDIR / "APPROVAL.txt"
    text = appr.read_text(encoding="utf-8-sig") if appr.exists() else ""
    if sha not in text or APPROVAL_LINE not in text:
        raise rm.Stop("not approved: protocol/APPROVAL.txt must name the protocol SHA-256 and the approval line")
    return sha


def cmd_execute(resume: bool) -> None:
    import formal_run_session_v3 as sv3
    rm = rmf._rm()
    sha = verify_frozen()
    exp = json.loads((PDIR / "expected_hashes.json").read_text())
    js = manifest()
    sv3.run_session(js, RUN, fit_job, lambda j: exp[j["fit_id"]], resume=resume, cap=len(js), fields=FIELDS,
                    n_workers=rmf.N_WORKERS,
                    runinfo={"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"),
                             "git_dirty": rm._git("status", "--porcelain"), "python": sys.version,
                             "numpy": np.__version__, "workers": rmf.N_WORKERS, "command": " ".join(sys.argv),
                             "zip_sha256": rmf.mlv.file_sha256(rmf.mlv.ZIP_PATH)})
    rows = list(csv.DictReader(open(RUN / "per_fit.csv", newline="")))
    fin = {"rows": len(rows), "ok": sum(r["status"] == "OK" for r in rows),
           "failed": sum(r["status"] != "OK" for r in rows),
           "missing": sorted({j["fit_id"] for j in js} - {r["fit_id"] for r in rows}),
           "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (RUN / f"finished_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(fin, indent=2))
    print(json.dumps(fin))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check":
        cmd_check()
    elif mode == "manifest":
        cmd_manifest()
    elif mode == "freeze":
        cmd_freeze()
    elif mode == "execute":
        cmd_execute("--resume" in sys.argv)
    else:
        raise SystemExit(__doc__)
