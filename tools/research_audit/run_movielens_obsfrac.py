"""MovieLens 100K, formal model: observation-fraction experiment (PREPARED, NOT RUN; on hold by the researcher).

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
PDIR = OUT / "protocol"
RUN = OUT / "run"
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
    d = rmf.data(s)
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


def cmd_freeze() -> None:
    rm = rmf._rm()
    PDIR.mkdir(parents=True, exist_ok=True)
    if (PDIR / "protocol.json").exists():
        raise SystemExit("protocol exists; not overwritten")
    rm.write_csv_new(PDIR / "manifest.csv", manifest(), list(manifest()[0]))
    exp = {j["fit_id"]: hashes(int(j["split"]), float(j["obs_frac"])) for j in manifest()}
    (PDIR / "expected_hashes.json").write_text(json.dumps(exp, indent=1))
    code = rmf._code_files() + ["tools/research_audit/run_movielens_obsfrac.py"]
    proto = {"version": PROTOCOL_VERSION, "exploratory": True, "reuses_80pct": REUSED_80,
             "code_sha256_lf": {p: rmf.sha_lf(ROOT / p) for p in code},
             "manifest_sha256": rm.manifest_sha(manifest()),
             "support_files_sha256_lf": {f: rmf.sha_lf(PDIR / f) for f in ("manifest.csv", "expected_hashes.json")},
             "frozen": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD")}
    (PDIR / "protocol.json").write_text(json.dumps(proto, indent=2))
    print("frozen; sha256", rm.sha256_file(PDIR / "protocol.json"))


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
                             "numpy": np.__version__, "workers": rmf.N_WORKERS, "command": " ".join(sys.argv)})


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
