"""Per-column diagnosis of the Bernoulli loading / intercept errors in SAVED formal fits (no new model fit).

Question (researcher, 2026-12-18): why are Bernoulli columns' F (norm over-estimated) and mu less accurate than
Poisson / Gaussian columns?  Only existing NPZ states and the frozen data generators are used.

Per Bernoulli column (fitted Bernoulli, generated Bernoulli) of every OK fit with K = K_TRUE in A1 (BB, PB-free),
A2 (P-bernoulli F1) and R1A, and per Poisson / Gaussian column in the same fits (within-fit comparison):
  true |f_c|, true mu_c, positive rate, estimated |f_c| (rotation invariant), mu_hat, norm ratio, mu error,
  and a REFERENCE computation that is not a model fit of this study: the logistic-regression MLE of the column on
  the TRUE latent positions (with intercept, Newton, 60 iterations), to separate the finite-sample behaviour of the
  logistic likelihood itself from the effect of estimating Z.  A non-converged / diverging reference is flagged.
Outputs: expfam/results/param_accuracy_20261218/bernoulli_diagnosis/{per_column.csv, summary.csv, runinfo.json}
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import param_accuracy_formal as pa  # noqa: E402

OUT = pa.OUT / "bernoulli_diagnosis"


def logistic_oracle(x: np.ndarray, Z: np.ndarray, iters: int = 60) -> tuple[np.ndarray, float, bool]:
    A = np.column_stack([np.ones(len(x)), Z])
    b = np.zeros(A.shape[1])
    ok = False
    for _ in range(iters):
        eta = np.clip(A @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p) + 1e-10
        step = np.linalg.solve(A.T @ (A * W[:, None]) + 1e-10 * np.eye(A.shape[1]), A.T @ (x - p))
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            ok = True
            break
    return b[1:], float(b[0]), bool(ok and np.linalg.norm(b) < 50)


def _work(args):
    exp, items, sdir = args
    out = []
    for row, job in items:
        p = Path(sdir) / row["state_file"]
        if pa.sha256(p) != row["state_sha256"]:
            out.append({"fit_id": row["fit_id"], "status": "NPZ_SHA_MISMATCH"})
            continue
        d, c = pa.data_ctx(exp, job)
        if (pa.kd.array_hash(d["X"]), pa.kd.array_hash(d["Y"])) != (row["x_hash"], row["y_hash"]):
            out.append({"fit_id": row["fit_id"], "status": "DATA_HASH_MISMATCH"})
            continue
        if c["fix_x"]:
            continue
        with np.load(p, allow_pickle=False) as z:
            Fh, muh = np.asarray(z["F"], float), np.asarray(z["mu"], float).ravel()
            Zm = np.asarray(z["Z_samples"], float).mean(axis=2)
        cols = c["cols"]
        X = np.asarray(d["X"], float)[:, cols] if np.asarray(d["X"]).shape[1] != len(cols) else np.asarray(d["X"],
                                                                                                           float)
        Ft, mut = np.asarray(d["F"], float)[cols], np.asarray(d["mu"], float)[cols]
        Zt = np.asarray(d["Z"], float)
        cond = pa.condition(exp, job)
        for j, (tf, ff) in enumerate(zip(c["true_f"], c["fit_f"])):
            if tf != ff:
                continue
            rec = {"exp": exp, "fit_id": row["fit_id"], **cond, "rep": job["rep"], "t": job["t"],
                   "k_true": job["k_true"], "col": j, "family": tf, "true_f_norm": float(np.linalg.norm(Ft[j])),
                   "est_f_norm": float(np.linalg.norm(Fh[j])), "true_mu": float(mut[j]), "est_mu": float(muh[j]),
                   "x_mean": float(X[:, j].mean()), "z_meansq_hat": float(np.mean(Zm ** 2)),
                   "z_meansq_true": float(np.mean(Zt ** 2)), "status": "OK"}
            rec["norm_ratio"] = rec["est_f_norm"] / rec["true_f_norm"] if rec["true_f_norm"] > 0 else float("nan")
            rec["mu_err"] = rec["est_mu"] - rec["true_mu"]
            if tf == "bernoulli":
                fo, mo, conv = logistic_oracle(X[:, j], Zt)
                rec.update(n_pos=int(X[:, j].sum()), oracle_f_norm=float(np.linalg.norm(fo)), oracle_mu=mo,
                           oracle_converged=conv,
                           oracle_norm_ratio=float(np.linalg.norm(fo)) / rec["true_f_norm"],
                           oracle_mu_err=mo - rec["true_mu"])
            out.append(rec)
    return out


def main(states_root: Path | None, workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    rows_all = []
    for exp in ("A1", "A2", "R1A"):
        with open(pa.ROOT / pa.RESULT_DIR[exp] / "per_fit.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        jobs = pa.jobs_of(exp)
        sdir = (states_root or pa.DEFAULT_STATES[exp]) / pa.RESULT_DIR[exp] / "states"
        items = []
        for row in rows:
            job = jobs.get(row["fit_id"])
            if job is None or row["status"] != "OK" or str(row["k"]) != str(row["k_true"]):
                continue
            if exp == "A1" and job["series"] != "BB":
                continue
            if exp == "A2" and not (job["series"].startswith("P-bernoulli") and job["arm"] == "F1"):
                continue
            items.append((row, job))
        tasks = [(exp, items[i:i + 40], str(sdir)) for i in range(0, len(items), 40)]
        with ProcessPoolExecutor(workers) as ex:
            for res in ex.map(_work, tasks):
                rows_all.extend(res)
    fields = list(dict.fromkeys(k for r in rows_all for k in r))
    with open(OUT / "per_column.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows_all)
    summ = summarize([r for r in rows_all if r.get("status") == "OK"])
    with open(OUT / "summary.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in summ for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(summ)
    (OUT / "runinfo.json").write_text(json.dumps({
        "script": "tools/research_audit/bernoulli_column_diagnosis.py", "git_head": pa.git("rev-parse", "HEAD"),
        "states_root": str(states_root), "rows": len(rows_all), "wall_s": round(time.time() - t0, 1),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version, "numpy": np.__version__,
        "note": "no model fit; the logistic oracle on the TRUE Z is a reference computation"}, indent=2))
    print(len(rows_all), "rows", round(time.time() - t0, 1), "s")


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    g = defaultdict(list)
    for r in rows:
        key = (r["exp"], r.get("regime") or r.get("series") or "", int(r["k_true"]), r["family"])
        g[key].append(r)
    for (exp, grp, k, fam), rs in sorted(g.items()):
        nr = np.array([r["norm_ratio"] for r in rs], float)
        rec = {"exp": exp, "group": grp, "k_true": k, "family": fam, "n_columns": len(rs),
               "norm_ratio_median": float(np.nanmedian(nr)), "norm_ratio_mean": float(np.nanmean(nr)),
               "mu_abs_err_mean": float(np.mean([abs(r["mu_err"]) for r in rs]))}
        if fam == "bernoulli":
            conv = [r for r in rs if r["oracle_converged"]]
            orr = np.array([r["oracle_norm_ratio"] for r in conv], float)
            xm = np.array([r["x_mean"] for r in rs])
            tfn = np.array([r["true_f_norm"] for r in rs])
            lr = np.log(nr)
            rare = np.minimum(xm, 1 - xm)
            rec.update(oracle_converged_frac=len(conv) / len(rs),
                       oracle_norm_ratio_median=float(np.median(orr)) if len(orr) else float("nan"),
                       oracle_mu_abs_err_mean=float(np.mean([abs(r["oracle_mu_err"]) for r in conv]))
                       if conv else float("nan"),
                       corr_logratio_minority_rate=float(np.corrcoef(lr, rare)[0, 1]),
                       corr_logratio_true_f_norm=float(np.corrcoef(lr, tfn)[0, 1]),
                       norm_ratio_median_rare_cols=float(np.median(nr[rare < np.quantile(rare, .25)])),
                       norm_ratio_median_common_cols=float(np.median(nr[rare >= np.quantile(rare, .75)])),
                       norm_ratio_median_strong_f=float(np.median(nr[tfn >= np.quantile(tfn, .75)])),
                       norm_ratio_median_weak_f=float(np.median(nr[tfn < np.quantile(tfn, .25)])))
            by_fit = defaultdict(dict)
            for r in rs:
                by_fit[(r["fit_id"].rsplit("-t", 1)[0], r["col"])][int(r["t"])] = r["norm_ratio"]
            pairs = np.array([[v[0], v[1]] for v in by_fit.values() if 0 in v and 1 in v], float)
            if len(pairs) > 2:
                rec["corr_norm_ratio_between_inits"] = float(np.corrcoef(np.log(pairs[:, 0]),
                                                                         np.log(pairs[:, 1]))[0, 1])
        out.append(rec)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-root", default=None)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    main(Path(a.states_root) if a.states_root else None, a.workers)
