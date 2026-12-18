"""MovieLens 100K with the FORMAL model (mu_x): preprocessing, conditions, evaluation, and a REFUSING runner.

Status 2026-12-18: design + implementation preparation only.  The researcher approved data inspection, preprocessing,
experiment design, runner / evaluation code, unit tests and time estimates; the pilot fits and the main run are NOT
approved ('fit' / 'pilot' modes refuse unless protocol/APPROVAL.txt exists, which this tool never writes).

modes   describe    training-group-only descriptive statistics for all 30 splits (no evaluation-group data is
                    read): movie selection, X columns, Y_train distribution, overdispersion, popularity spread, and a
                    WITHIN-TRAIN half split (235 / 236 train users) that shows how strong the copy and independence
                    baselines are without touching the evaluation group -> reports/movielens_formal_prep_20261218/
        selftest    preprocessing invariants on split 0 (no fit)
        pilot/fit   refuse (not approved)

Data (expfam/data/ml-100k.zip, GroupLens terms: research use, acknowledge, NO redistribution): nothing derived
at the rating / pair level is written to the repository; only aggregates, hashes and movie ids.
Splits and movie selection are those of run_movielens_userdisjoint_validation (Issue #33): default_rng(130000 + s)
permutation of the 943 users -> 471 train / 471 evaluation / 1 unused; 10 target genres x 10 movies chosen from the
TRAIN group only (rate windows 30-200 / 20-300 / 10-500 ratings per 943 users, descending train rate).
X (train-independent metadata only): 19 genre indicators (constant columns over the 100 selected movies dropped,
the same rule for all conditions of a split) + release year standardised over the 100 selected movies.
Y_train / Y_eval: number of train / evaluation users who rated both movies (all 4,950 pairs, zeros included).
Conditions (K = 3, L = 10, 40 iterations, 2 inits, formal_model.fit_formal):
  M0  X unused (fix_x, mu not estimated)                    Y Poisson
  M1  all X columns Gaussian (genre 0/1 and year_z), mu      Y Poisson
  M2  genres Bernoulli, year Gaussian, mu (per column)        Y Poisson
  M3  as M2                                                   Y Gaussian
Baselines (no fit): IND  n_i n_j / 471 from the train marginals (independent rating, same group size);
                    IND_S IND rescaled on the training pairs; CONST mean of the training pairs;
                    COPY Y_train itself (the train group's own count of the same pair; NOT available for masked pairs)
Evaluation design options (the researcher chooses; see the report):
  'userdisjoint' (plan #212): fit on all Y_train pairs, score every pair against Y_eval
  'pairmask'     (recommended): fit on Y_train with 20 % of the pairs masked (pair seed 260000 + s), score the
                 masked pairs against Y_eval (and against the masked Y_train); COPY is then a leak reference only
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
sys.path[:0] = [str(HERE), str(ROOT / "expfam" / "src" / "experimental")]
import run_movielens_userdisjoint_validation as mlv  # noqa: E402

OUT = ROOT / "expfam" / "results" / "movielens_formal_20261218"
REPORT = ROOT / "reports" / "movielens_formal_prep_20261218"
N_SPLITS, K, L, ITER, INITS = 30, 3, 10, 40, (0, 1)
PAIR_MASK_FRAC, PAIR_SEED_BASE = 0.2, 260000
INIT_SEED_BASE, MC_SEED_BASE = 240000, 250000
CONDITIONS = {
    "M0": {"x": "none", "family_y": "poisson"},
    "M1": {"x": "all_gaussian", "family_y": "poisson"},
    "M2": {"x": "per_column", "family_y": "poisson"},
    "M3": {"x": "per_column", "family_y": "gaussian"},
}


def h(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ data
@lru_cache(maxsize=1)
def corpus():
    return mlv.load_corpus()


@lru_cache(maxsize=32)
def split_train(s: int) -> dict:
    """Everything derived from the TRAIN group of split s (the evaluation events are not touched here)."""
    c, meta = corpus()
    sp = mlv.make_split(c, s)
    mids = mlv.select_movies(sp["e_train"], meta)
    a = mlv.build_train_attributes(sp["e_train"], meta, mids)
    g = a["genre19"]
    keep = [j for j in range(g.shape[1]) if 0 < g[:, j].sum() < g.shape[0]]
    X = np.column_stack([g[:, keep], a["year_z"]])
    fams = ["bernoulli"] * len(keep) + ["gaussian"]
    names = [mlv.GENRES[j] for j in keep] + ["year_z"]
    Ytr = mlv.build_Y(sp["e_train"], mids)
    return {"s": s, "movie_ids": mids, "X": X, "fams": fams, "x_names": names, "Y_train": Ytr,
            "count_train": a["count_train_int"], "year": a["year_int"], "train_uids": sp["train_uids"],
            "dropped_genres": [mlv.GENRES[j] for j in range(g.shape[1]) if j not in keep],
            "genre19": g, "year_z": a["year_z"], "mean_rating_train": a["mean_rating_train_raw"],
            "_e_train": sp["e_train"], "_e_test": sp["e_test"]}


def eval_Y(s: int) -> np.ndarray:
    """Evaluation-group counts.  Called ONLY by scoring (never by describe, preprocessing or fitting)."""
    d = split_train(s)
    return mlv.build_Y(d["_e_test"], d["movie_ids"])


def pair_test_mask(s: int, n: int = 100) -> np.ndarray:
    iu = np.triu_indices(n, 1)
    g = np.random.default_rng(PAIR_SEED_BASE + s)
    pick = g.permutation(len(iu[0]))[: int(round(PAIR_MASK_FRAC * len(iu[0])))]
    m = np.zeros((n, n), bool)
    m[iu[0][pick], iu[1][pick]] = True
    return m | m.T


def fit_inputs(d: dict, cond: str) -> dict:
    c = CONDITIONS[cond]
    if c["x"] == "none":
        return {"X": d["X"], "family_x": "gaussian", "family_x_list": None, "estimate_mu": False, "fix_x": True}
    if c["x"] == "all_gaussian":
        return {"X": d["X"], "family_x": "gaussian", "family_x_list": None, "estimate_mu": True, "fix_x": False}
    return {"X": d["X"], "family_x": None, "family_x_list": list(d["fams"]), "estimate_mu": True, "fix_x": False}


def seeds(s: int, t: int) -> dict:
    return {"init_seed": INIT_SEED_BASE + 2 * s + t, "mc_seed": MC_SEED_BASE + 2 * s + t}


# ------------------------------------------------------------------------------------------------ prediction / scoring
def predict_mean(family_y: str, Z_samples: np.ndarray, w0: float, w: float) -> np.ndarray:
    """MC average over the L final samples of the inverse-link conditional mean (original count scale)."""
    out = np.zeros(Z_samples.shape[:1] * 2)
    for l in range(Z_samples.shape[2]):
        eta = w0 + w * (Z_samples[:, :, l] @ Z_samples[:, :, l].T)
        out += np.exp(eta) if family_y == "poisson" else eta
    return out / Z_samples.shape[2]


def baselines(d: dict, train_pairs: np.ndarray | None = None) -> dict:
    """IND: n_i n_j / 471 (independent rating); IND_S: IND times c, c = sum Y_train / sum IND over the TRAINING
    pairs (corrects the user-activity heterogeneity that makes co-rating more frequent than independence);
    CONST: mean of Y_train over the training pairs; COPY: Y_train (leak reference for masked pairs)."""
    n = d["count_train"].astype(float)
    ind = np.outer(n, n) / float(mlv.N_TRAIN_USERS)
    tp = np.triu(np.ones(ind.shape, bool), 1) if train_pairs is None else train_pairs
    Y = d["Y_train"].astype(float)
    c = Y[tp].sum() / ind[tp].sum()
    return {"IND": ind, "IND_S": c * ind, "CONST": np.full(ind.shape, Y[tp].mean()), "COPY": Y, "ind_scale": c}


def score(pred: np.ndarray, target: np.ndarray, pairs: np.ndarray) -> dict:
    e = pred[pairs] - target[pairs]
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))), "n_pairs": int(pairs.sum()),
            "n_negative_pred": int((pred[pairs] < 0).sum()), "bias": float(e.mean())}


def scored_pairs(design: str, s: int, n: int = 100) -> np.ndarray:
    up = np.triu(np.ones((n, n), bool), 1)
    return up & pair_test_mask(s, n) if design == "pairmask" else up


# ------------------------------------------------------------------------------------------------ describe / selftest
def describe() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    rows, half = [], []
    up = np.triu(np.ones((100, 100), bool), 1)
    for s in range(N_SPLITS):
        d = split_train(s)
        y = d["Y_train"][up]
        cnt = d["count_train"]
        rows.append({"split": s, "movie_set_sha256": h(d["movie_ids"]), "n_x_cols": d["X"].shape[1],
                     "dropped_genres": ";".join(d["dropped_genres"]), "y_mean": y.mean(), "y_var": y.var(),
                     "y_var_over_mean": y.var() / y.mean(), "y_zero_frac": float((y == 0).mean()),
                     "y_max": int(y.max()), "y_q50": float(np.median(y)), "y_q90": float(np.quantile(y, .9)),
                     "count_train_min": int(cnt.min()), "count_train_max": int(cnt.max()),
                     "count_train_ratio_max_min": float(cnt.max() / cnt.min()),
                     "year_min": int(d["year"].min()), "year_max": int(d["year"].max()),
                     "genre_positive_rate_mean": float(d["X"][:, :-1].mean())})
        # within-train half split: baselines' strength WITHOUT the evaluation group
        tr = d["_e_train"].df
        uids = np.sort(tr["uid"].unique())
        g = np.random.default_rng(270000 + s).permutation(uids)
        A, B = set(g[: len(g) // 2].tolist()), set(g[len(g) // 2:].tolist())
        idx = {int(m): i for i, m in enumerate(d["movie_ids"])}

        def yc(us):
            sub = tr[tr["uid"].isin(us) & tr["mid"].isin(idx)]
            _, ui = np.unique(sub["uid"].to_numpy(), return_inverse=True)
            M = np.zeros((ui.max() + 1, 100))
            M[ui, [idx[int(m)] for m in sub["mid"]]] = 1
            return M.T @ M, M.sum(axis=0)
        YA, nA = yc(A)
        YB, _ = yc(B)
        scale = len(B) / len(A)
        ind = np.outer(nA, nA) / len(A) * scale
        e_copy, e_ind = (YA * scale - YB)[up], (ind - YB)[up]
        e_const = (np.full(up.sum(), YA[up].mean() * scale) - YB[up])
        half.append({"split": s, "n_A": len(A), "n_B": len(B), "rmse_copy": float(np.sqrt(np.mean(e_copy ** 2))),
                     "rmse_ind": float(np.sqrt(np.mean(e_ind ** 2))),
                     "rmse_const": float(np.sqrt(np.mean(e_const ** 2))),
                     "corr_copy": float(np.corrcoef(YA[up], YB[up])[0, 1]),
                     "corr_ind": float(np.corrcoef(ind[up], YB[up])[0, 1]),
                     "log_resid_sd_ind": float(np.std(np.log1p(YB[up]) - np.log1p(ind[up])))})
    for name, rs in (("train_descriptives.csv", rows), ("within_train_half_baselines.csv", half)):
        with open(REPORT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rs)
    info = {"zip_sha256": mlv.file_sha256(mlv.ZIP_PATH), "n_splits": N_SPLITS, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "evaluation_group_read": False, "note": "aggregates only; no pair-level data written"}
    (REPORT / "describe_info.json").write_text(json.dumps(info, indent=2))
    for k in ("y_mean", "y_var_over_mean", "y_zero_frac", "count_train_ratio_max_min", "n_x_cols"):
        v = np.array([r[k] for r in rows], float)
        print(k, f"mean {v.mean():.3f} min {v.min():.3f} max {v.max():.3f}")
    for k in ("rmse_copy", "rmse_ind", "rmse_const", "corr_copy", "corr_ind"):
        v = np.array([r[k] for r in half], float)
        print("half", k, f"mean {v.mean():.3f} min {v.min():.3f} max {v.max():.3f}")


def selftest() -> None:
    d = split_train(0)
    assert d["movie_ids"].size == 100 and len(np.unique(d["movie_ids"])) == 100
    assert d["X"].shape[0] == 100 and np.all(np.isin(d["X"][:, :-1], (0, 1)))
    assert abs(d["X"][:, -1].mean()) < 1e-12 and abs(d["X"][:, -1].std() - 1) < 1e-12
    Y = d["Y_train"]
    assert np.allclose(Y, Y.T) and np.all(np.diag(Y) == 0) and np.all(Y >= 0)
    assert np.all(Y <= d["count_train"][:, None]) and np.all(Y <= d["count_train"][None, :])
    m = pair_test_mask(0)
    assert np.array_equal(m, m.T) and not m.diagonal().any() and np.triu(m, 1).sum() == 990
    assert set(d["train_uids"].tolist()).isdisjoint(set(d["_e_test"].df["uid"].unique().tolist()))
    for cnd in CONDITIONS:
        fi = fit_inputs(d, cnd)
        assert fi["X"].shape == d["X"].shape
    print("selftest OK", {"x_cols": d["X"].shape[1], "dropped": d["dropped_genres"], "movie_set": h(d["movie_ids"])[:12]})


def fit_arrays(X, Ytr, cond: str, fams, init_seed: int, mc_seed: int, num_iter: int = ITER,
               train_mask=None, k: int = K) -> dict:
    """One formal-model fit on given arrays (used by the future runner and by the synthetic unit test)."""
    import formal_model as fmod
    d = {"X": X, "fams": fams}
    fi = fit_inputs(d, cond)
    t0 = time.perf_counter()
    r = fmod.fit_formal(fi["X"], Ytr, CONDITIONS[cond]["family_y"], k, family_x=fi["family_x"],
                        family_x_list=fi["family_x_list"], estimate_mu=fi["estimate_mu"], num_iter=num_iter,
                        init_seed=init_seed, mc_seed=mc_seed, train_mask=train_mask, fix_x=fi["fix_x"])
    pred = predict_mean(CONDITIONS[cond]["family_y"], np.asarray(r["Z_samples"], float), float(r["w0"]),
                        float(r["w"]))
    bad = [f"{key}={r.get(key)}" for key in ("retry_count", "replacement_count", "seed_rescue_count", "nan_count")
           if int(r.get(key, 0) or 0)]
    if not np.all(np.isfinite(pred)):
        bad.append("non-finite prediction")
    return {"result": r, "pred": pred, "status": "OK" if not bad else "FAILED", "failure_reason": "; ".join(bad),
            "runtime_s": round(time.perf_counter() - t0, 2)}


def _refuse() -> None:
    raise SystemExit("refused: the MovieLens pilot / main fits are not approved (protocol/APPROVAL.txt absent); "
                     "the researcher decides the dataset, conditions and evaluation design first")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "describe":
        describe()
    elif mode == "selftest":
        selftest()
    elif mode in ("pilot", "fit", "execute"):
        if not (OUT / "protocol" / "APPROVAL.txt").exists():
            _refuse()
        raise SystemExit("fit runner is written after the researcher's decision on the design (see report)")
    else:
        raise SystemExit(__doc__)
