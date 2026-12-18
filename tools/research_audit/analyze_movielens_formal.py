"""Frozen analysis of the MovieLens formal-model experiment (design B).  See run_movielens_formal.ANALYSIS_PLAN.

main()          the single analysis of the 240 main fits -> expfam/results/movielens_formal_20261218/analysis/
                (the only function that reads the evaluation group's counts, through movielens_formal_prep.eval_Y)
pilot_checks()  technical checks of the 8 pilot fits; scores ONLY against the training group's hidden pairs

Pair-level rating data are not written to the repository: Git-side outputs hold scores, aggregates, model outputs,
movie ids / titles / genres / years.  The list of the largest-error pairs with their counts goes to a local folder
outside the repository (LOCAL).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import movielens_formal_prep as mp  # noqa: E402
import run_movielens_formal as rmf  # noqa: E402

UP = np.triu(np.ones((100, 100), bool), 1)
LOCAL = rmf.ROOT.parent / "kennkyu_artifacts" / "movielens_formal_20261218_local"
MODELS = list(rmf.CONDS) + ["IND_S", "IND", "CONST"]
CONTRASTS = [("M2", "M1"), ("M2", "M0"), ("M2", "M3"), ("M2", "IND_S"), ("M2", "CONST")]


# ------------------------------------------------------------------------------------------------ helpers
def read_rows(p) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_state(rdir: Path, row: dict) -> dict:
    p = rdir / "states" / row["state_file"]
    rm = rmf._rm()
    if rm.sha256_file(p) != row["state_sha256"]:
        raise rm.Stop(f"NPZ hash differs: {p}")
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def prediction(st: dict, family_y: str) -> np.ndarray:
    return mp.predict_mean(family_y, st["Z_samples"], float(st["w0"]), float(st["w"]))


def score(pred: np.ndarray, target: np.ndarray, pairs: np.ndarray) -> dict:
    e = pred[pairs] - target[pairs]
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))), "bias": float(e.mean()),
            "n_pairs": int(pairs.sum())}


def summary(v) -> dict:
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if not v.size:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"), "p10": float(np.quantile(v, .1)),
            "p90": float(np.quantile(v, .9)), "min": float(v.min()), "max": float(v.max())}


def baseline_preds(s: int) -> dict:
    tr = mp.split_train(s)
    d = rmf.data(s)
    b = mp.baselines({"count_train": tr["count_train"], "Y_train": tr["Y_train"]}, train_pairs=UP & ~d["test"])
    return {"IND_S": b["IND_S"], "IND": b["IND"], "CONST": b["CONST"], "ind_scale": b["ind_scale"]}


def r2(y: np.ndarray, Z: np.ndarray) -> float:
    A = np.column_stack([np.ones(len(y)), Z])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    tot = ((y - y.mean()) ** 2).sum()
    return float(1 - (res ** 2).sum() / tot) if tot > 0 else float("nan")


def inner(st: dict) -> np.ndarray:
    Zs = st["Z_samples"]
    return float(st["w"]) * np.mean([Zs[:, :, l] @ Zs[:, :, l].T for l in range(Zs.shape[2])], axis=0)


# ------------------------------------------------------------------------------------------------ pilot
def pilot_checks(rdir: Path, sha: str) -> dict:
    rows = read_rows(rdir / "per_fit.csv")
    pj = {j["fit_id"]: j for j in rmf.pilot_manifest()}
    main_ids = {j["fit_id"] for j in rmf.manifest()}
    problems = []
    if sorted(r["fit_id"] for r in rows) != sorted(pj):
        problems.append("pilot rows differ from the pilot manifest (missing or duplicated)")
    if main_ids & {r["fit_id"] for r in rows}:
        problems.append("a pilot fit id is a main fit id")
    d = rmf.data(rmf.PILOT_SPLIT)
    tr = mp.split_train(rmf.PILOT_SPLIT)
    hid = UP & d["test"]
    if int(hid.sum()) != 990 or np.any(d["Y_fit"][d["test"]] != 0):
        problems.append("mask / hidden values")
    target = tr["Y_train"].astype(float)           # TRAINING group's hidden pairs (technical check only)
    scores, per = [], {}
    for r in rows:
        if r["status"] != "OK":
            problems.append(f"{r['fit_id']} {r['status']} {r['failure_reason']}")
            continue
        st = load_state(rdir, r)
        if not np.array_equal(st["test_mask"], d["test"]):
            problems.append(f"{r['fit_id']} mask in NPZ")
        pred = prediction(st, r["family_y"])
        fin = bool(np.all(np.isfinite(pred)) and all(np.all(np.isfinite(st[k])) for k in
                                                      ("Z_samples", "F", "mu", "sigma_x")))
        if not fin:
            problems.append(f"{r['fit_id']} non-finite")
        sc = score(pred, target, hid)
        scores.append({"fit_id": r["fit_id"], "cond": r["cond"], "t": r["t"], "target": "train-group hidden pairs",
                       **sc, "runtime_s": r["runtime_s"], "peak_mem_mb": r["peak_mem_mb"],
                       "n_warnings": r["n_warnings"], "n_pred_negative_hidden": r["n_pred_negative_hidden"],
                       "mstep_q_decreases": r["mstep_q_decreases"], "finite": fin})
        per.setdefault(r["cond"], []).append(sc["rmse"])
    b = baseline_preds(rmf.PILOT_SPLIT)
    for m in ("IND_S", "IND", "CONST"):
        scores.append({"fit_id": m, "cond": m, "target": "train-group hidden pairs", **score(b[m], target, hid)})
    write_csv(rdir.parent / "pilot_scores_train_side.csv", scores)
    resumes = sorted(p.name for p in rdir.glob("runinfo_resume_*.json"))
    quarantine = sorted(p.name for p in rdir.glob("quarantine_*"))
    stops = sorted(p.name for p in rdir.glob("stop_*.json"))
    rt = [float(r["runtime_s"]) for r in rows if r["runtime_s"]]
    mem = [float(r["peak_mem_mb"]) for r in rows if r["peak_mem_mb"]]
    if not resumes:
        problems.append("no resume session recorded (interrupt / resume not exercised)")
    return {"protocol_sha256": sha, "git_head": rmf._rm()._git("rev-parse", "HEAD"), "n_rows": len(rows),
            "n_ok": sum(r["status"] == "OK" for r in rows), "runtime_s": summary(rt), "peak_mem_mb": summary(mem),
            "warnings_total": sum(int(r["n_warnings"] or 0) for r in rows),
            "warning_kinds": sorted({k for r in rows for k in r["warning_kinds"].split(" | ") if k}),
            "resume_sessions": resumes, "quarantine_dirs": quarantine, "stop_records": stops,
            "evaluation_group_read": False, "scores_file": "pilot/pilot_scores_train_side.csv",
            "note": "technical pilot (own seeds, split 0, training side only); never part of the main run",
            "problems": problems, "all_ok": not problems, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


# ------------------------------------------------------------------------------------------------ main analysis
def main() -> None:
    rm = rmf._rm()
    rdir, out = rmf.RUN, rmf.ANALYSIS
    rows = read_rows(rdir / "per_fit.csv")
    ids = [r["fit_id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != {j["fit_id"] for j in rmf.manifest()}:
        raise rm.Stop("per_fit.csv does not match the manifest")
    out.mkdir(parents=True, exist_ok=False)
    LOCAL.mkdir(parents=True, exist_ok=True)
    meta = mp.corpus()[1].df.set_index("mid")
    by = {(int(r["split"]), r["cond"], int(r["t"])): r for r in rows}
    per_fit, per_split, diag_rows = [], [], []
    fit_preds = {}
    for s in range(rmf.N_SPLITS):
        d = rmf.data(s)
        tr = mp.split_train(s)
        hid = UP & d["test"]
        y_ev = mp.eval_Y(s).astype(float)
        y_trh = tr["Y_train"].astype(float)
        b = baseline_preds(s)
        vals = {}
        for c in rmf.CONDS:
            sc = []
            for t in rmf.INITS:
                r = by[(s, c, t)]
                rec = {"fit_id": r["fit_id"], "split": s, "cond": c, "t": t, "status": r["status"]}
                if r["status"] == "OK":
                    st = load_state(rdir, r)
                    pred = prediction(st, r["family_y"])
                    fit_preds[(s, c, t)] = (pred, st, float(r["Q_strict"]))
                    e = score(pred, y_ev, hid)
                    a = score(pred, y_trh, hid)
                    rec.update(rmse=e["rmse"], mae=e["mae"], bias=e["bias"], n_pairs=e["n_pairs"],
                               rmse_aux_train_hidden=a["rmse"], mae_aux_train_hidden=a["mae"],
                               n_pred_negative_hidden=int((pred[hid] < 0).sum()),
                               n_pred_above_471_hidden=int((pred[hid] > rmf.N_EVAL_USERS).sum()),
                               n_pred_above_train_pair_bound_hidden=int(
                                   (pred[hid] > np.minimum.outer(tr["count_train"], tr["count_train"])[hid]).sum()))
                    sc.append(rec)
                per_fit.append(rec)
            ok = [x for x in sc if "rmse" in x]
            complete = len(ok) == len(rmf.INITS)
            vals[c] = {"rmse": np.mean([x["rmse"] for x in ok]) if complete else np.nan,
                       "mae": np.mean([x["mae"] for x in ok]) if complete else np.nan,
                       "init_diff_rmse": abs(ok[0]["rmse"] - ok[1]["rmse"]) if complete else np.nan,
                       "init_diff_mae": abs(ok[0]["mae"] - ok[1]["mae"]) if complete else np.nan,
                       "rmse_aux": np.mean([x["rmse_aux_train_hidden"] for x in ok]) if complete else np.nan,
                       "n_ok_inits": len(ok)}
        for m in ("IND_S", "IND", "CONST"):
            e, a = score(b[m], y_ev, hid), score(b[m], y_trh, hid)
            vals[m] = {"rmse": e["rmse"], "mae": e["mae"], "init_diff_rmse": np.nan, "init_diff_mae": np.nan,
                       "rmse_aux": a["rmse"], "n_ok_inits": ""}
        for m in MODELS:
            per_split.append({"split": s, "model": m, **vals[m], "ind_scale": b["ind_scale"],
                              "y_eval_hidden_mean": float(y_ev[hid].mean()),
                              "y_eval_hidden_zero_frac": float((y_ev[hid] == 0).mean())})
    write_csv(out / "per_fit_scores.csv", per_fit)
    write_csv(out / "per_split.csv", per_split)
    ps = {(r["split"], r["model"]): r for r in per_split}
    desc = []
    for m in MODELS:
        for metric in ("rmse", "mae", "rmse_aux", "init_diff_rmse"):
            v = [ps[(s, m)][metric] for s in range(rmf.N_SPLITS)]
            if metric == "init_diff_rmse" and m not in rmf.CONDS:
                continue
            desc.append({"model": m, "metric": metric, **summary(v),
                         "failed_fits": sum(r["status"] != "OK" for r in rows if r["cond"] == m)
                         if m in rmf.CONDS else 0})
    write_csv(out / "descriptive.csv", desc)
    con = []
    for a, bm in CONTRASTS:
        for metric in ("rmse", "mae"):
            dv = np.array([ps[(s, a)][metric] - ps[(s, bm)][metric] for s in range(rmf.N_SPLITS)], float)
            ok = dv[np.isfinite(dv)]
            con.append({"contrast": f"{a}-{bm}", "metric": metric, "primary": a == "M2" and bm == "M1"
                        and metric == "rmse", **summary(ok), "n_improved": int((ok < 0).sum()),
                        "n_worse": int((ok > 0).sum()), "n_equal": int((ok == 0).sum()),
                        "n_splits_missing": int((~np.isfinite(dv)).sum()),
                        "meaning": rmf.CONTRAST_MEANING[f"{a}-{bm}"]})
    write_csv(out / "contrasts.csv", con)
    for c in rmf.CONDS:
        rr = [r for r in rows if r["cond"] == c]
        pf = [x for x in per_fit if x["cond"] == c and "rmse" in x]
        diag_rows.append({
            "cond": c, "fits": len(rr), "ok": sum(r["status"] == "OK" for r in rr),
            "failed": sum(r["status"] != "OK" for r in rr),
            "failure_reasons": " | ".join(sorted({r["failure_reason"] for r in rr if r["failure_reason"]}))[:300],
            "n_pred_negative_hidden_total": sum(x["n_pred_negative_hidden"] for x in pf),
            "fits_with_negative_hidden": sum(x["n_pred_negative_hidden"] > 0 for x in pf),
            "n_pred_negative_all_total": sum(int(r["n_pred_negative_all"] or 0) for r in rr),
            "n_pred_above_471_hidden_total": sum(x["n_pred_above_471_hidden"] for x in pf),
            "n_pred_above_train_pair_bound_hidden_total": sum(x["n_pred_above_train_pair_bound_hidden"] for x in pf),
            "runtime_mean_s": float(np.mean([float(r["runtime_s"]) for r in rr])),
            "runtime_max_s": float(np.max([float(r["runtime_s"]) for r in rr])),
            "peak_mem_max_mb": float(np.max([float(r["peak_mem_mb"] or 0) for r in rr])),
            "warnings_total": sum(int(r["n_warnings"] or 0) for r in rr),
            "warning_kinds": " | ".join(sorted({k for r in rr for k in r["warning_kinds"].split(" | ") if k}))[:500],
            "mstep_q_decreases_total": sum(int(r["mstep_q_decreases"] or 0) for r in rr),
            "sigma_y_hat_mean": float(np.mean([float(r["sigma_y_hat"]) for r in rr if r["sigma_y_hat"]]))
            if c == "M3" else ""})
    write_csv(out / "diagnostics.csv", diag_rows)
    interpretation(out, fit_preds, meta)
    integrity = {"n_fit_rows": len(rows), "n_ok": sum(r["status"] == "OK" for r in rows),
                 "npz_sha_verified": len(fit_preds), "evaluation_group_read": "only here, for scoring",
                 "analysis_plan": rmf.ANALYSIS_PLAN, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "git_head": rm._git("rev-parse", "HEAD"), "local_only_dir": str(LOCAL)}
    (out / "integrity.json").write_text(json.dumps(integrity, indent=2, default=str))
    for r in con:
        if r["metric"] == "rmse":
            print(f"{r['contrast']:9s} mean {r['mean']:+.3f} median {r['median']:+.3f} "
                  f"p10 {r['p10']:+.3f} p90 {r['p90']:+.3f} improved {r['n_improved']}/{r['n']}")


def _genres(meta, mid) -> str:
    return ";".join(g for g in rmf.mlv.GENRES if int(meta.loc[int(mid), g]) == 1)


def interpretation(out: Path, fit_preds: dict, meta) -> None:
    idir = out / "interpretation"
    idir.mkdir()
    chosen = {}
    for (s, c, t), v in fit_preds.items():
        if c in ("M2", "M0") and ((s, c) not in chosen or v[2] > chosen[(s, c)][1]):
            chosen[(s, c)] = (t, v[2])
    # ---- all splits: R^2 of columns on Z_bar (M2 and M0), within-genre inner product, error features
    r2_rows, gip_rows, err_rows = [], [], []
    for (s, c), (t, _) in sorted(chosen.items()):
        pred, st, _ = fit_preds[(s, c, t)]
        d = rmf.data(s)
        tr = mp.split_train(s)
        Zb = st["Z_samples"].mean(axis=2)
        cols = {n: d["X"][:, j] for j, n in enumerate(rmf.X_NAMES)}
        cols["mean_rating_train (not an input)"] = tr["mean_rating_train"]
        cols["log_count_train (not an X input)"] = np.log(tr["count_train"])
        r2_rows.append({"split": s, "model": c, "t": t, **{n: r2(v, Zb) for n, v in cols.items()}})
        ip = inner(st)
        base = ip[UP].mean()
        g = {}
        for j, n in enumerate(rmf.X_GENRES):
            idx = np.where(d["X"][:, j] == 1)[0]
            if len(idx) >= 2:
                sub = ip[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)]
                g[n] = float(sub.mean() - base)
            else:
                g[n] = float("nan")
        gip_rows.append({"split": s, "model": c, "t": t, **g})
        hid = UP & d["test"]
        y_ev = mp.eval_Y(s).astype(float)
        p2 = np.mean([fit_preds[(s, c, tt)][0] for tt in rmf.INITS if (s, c, tt) in fit_preds], axis=0)
        ae = np.abs(p2 - y_ev)[hid]
        n = tr["count_train"].astype(float)
        feats = {"log_ni_nj": np.log(np.outer(n, n))[hid], "genre_overlap": (d["X"][:, :15] @ d["X"][:, :15].T)[hid],
                 "prediction": p2[hid], "abs_year_diff": np.abs(np.subtract.outer(tr["year"], tr["year"]))[hid]}
        err_rows.append({"split": s, "model": c, **{f"spearman_abs_error_{k}": _spearman(ae, v)
                                                     for k, v in feats.items()}})
    write_csv(idir / "latent_r2_all_splits.csv", r2_rows)
    write_csv(idir / "within_genre_inner_product_all_splits.csv", gip_rows)
    write_csv(idir / "error_feature_correlation_all_splits.csv", err_rows)
    summ = []
    for name, rws in (("latent_r2", r2_rows), ("within_genre_ip", gip_rows), ("error_corr", err_rows)):
        for c in ("M2", "M0"):
            sub = [r for r in rws if r["model"] == c]
            for k in sub[0]:
                if k in ("split", "model", "t"):
                    continue
                summ.append({"table": name, "model": c, "quantity": k, **summary([r[k] for r in sub])})
    write_csv(idir / "summary_over_splits.csv", summ)
    # ---- representative split (fixed in the protocol): split 0, M2, init with the larger Q_strict
    s, c = 0, "M2"
    t = chosen[(s, c)][0]
    pred, st, q = fit_preds[(s, c, t)]
    d = rmf.data(s)
    tr = mp.split_train(s)
    mids = d["movie_ids"]
    ip = inner(st)
    iu = np.triu_indices(100, 1)
    order = np.argsort(ip[iu])

    def pair(k, rank, kind):
        i, j = iu[0][k], iu[1][k]
        return {"kind": kind, "rank": rank, "mid_i": int(mids[i]), "title_i": meta.loc[int(mids[i]), "title"],
                "genres_i": _genres(meta, mids[i]), "mid_j": int(mids[j]), "title_j": meta.loc[int(mids[j]), "title"],
                "genres_j": _genres(meta, mids[j]), "year_i": int(tr["year"][i]), "year_j": int(tr["year"][j]),
                "w_inner_product": float(ip[i, j]), "predicted_mean": float(pred[i, j]),
                "shared_genres": int(d["X"][i, :15] @ d["X"][j, :15]), "hidden_pair": bool(d["test"][i, j]),
                "train_count_rank_i": int((tr["count_train"] > tr["count_train"][i]).sum() + 1),
                "train_count_rank_j": int((tr["count_train"] > tr["count_train"][j]).sum() + 1)}
    top = [pair(k, r + 1, "largest") for r, k in enumerate(order[::-1][:15])]
    bot = [pair(k, r + 1, "smallest") for r, k in enumerate(order[:15])]
    write_csv(idir / "rep_split0_M2_inner_product_extremes.csv", top + bot)
    Zb = st["Z_samples"].mean(axis=2)
    D = np.sqrt(((Zb[:, None, :] - Zb[None, :, :]) ** 2).sum(-1))
    nb = []
    for i in np.argsort(-tr["count_train"], kind="stable")[:10]:
        for r, j in enumerate([j for j in np.argsort(D[i]) if j != i][:3]):
            nb.append({"mid": int(mids[i]), "title": meta.loc[int(mids[i]), "title"], "genres": _genres(meta, mids[i]),
                       "year": int(tr["year"][i]), "neighbour_rank": r + 1, "nb_mid": int(mids[j]),
                       "nb_title": meta.loc[int(mids[j]), "title"], "nb_genres": _genres(meta, mids[j]),
                       "nb_year": int(tr["year"][j]), "distance": float(D[i, j]),
                       "median_distance_from_movie": float(np.median(D[i][np.arange(100) != i]))})
    write_csv(idir / "rep_split0_M2_nearest_neighbours.csv", nb)
    F = st["F"]
    nrm = np.linalg.norm(F, axis=1)
    cos = (F @ F.T) / np.outer(nrm, nrm)
    fr = []
    for a, na in enumerate(rmf.X_NAMES):
        fr.append({"column": na, "family": rmf.FAMS_PER_COLUMN[a], "mu_hat": float(st["mu"][a]),
                   "observed_mean": float(d["X"][:, a].mean()), "F_row_norm": float(nrm[a]),
                   **{f"cos_{nb_}": float(cos[a, b_]) for b_, nb_ in enumerate(rmf.X_NAMES)}})
    write_csv(idir / "rep_split0_M2_F_rows.csv", fr)
    cs = []
    for (s2, c2), (t2, _) in sorted(chosen.items()):
        if c2 != "M2":
            continue
        F2 = fit_preds[(s2, c2, t2)][1]["F"]
        n2 = np.linalg.norm(F2, axis=1)
        cs.append((F2 @ F2.T) / np.outer(n2, n2))
    med = np.median(np.array(cs), axis=0)
    write_csv(idir / "F_row_cosine_median_over_splits_M2.csv",
              [{"column": na, **{f"cos_{nb_}": float(med[a, b_]) for b_, nb_ in enumerate(rmf.X_NAMES)}}
               for a, na in enumerate(rmf.X_NAMES)])
    # ---- largest errors (local only: contains evaluation counts)
    hid = UP & d["test"]
    y_ev = mp.eval_Y(s).astype(float)
    p2 = np.mean([fit_preds[(s, c, tt)][0] for tt in rmf.INITS], axis=0)
    err = p2 - y_ev
    hu = np.where(hid[iu])[0]
    big = hu[np.argsort(-np.abs(err[iu][hu]))][:20]
    loc, git = [], []
    for r, k in enumerate(big):
        i, j = iu[0][k], iu[1][k]
        base = {"rank": r + 1, "title_i": meta.loc[int(mids[i]), "title"], "genres_i": _genres(meta, mids[i]),
                "title_j": meta.loc[int(mids[j]), "title"], "genres_j": _genres(meta, mids[j]),
                "shared_genres": int(d["X"][i, :15] @ d["X"][j, :15]),
                "train_count_rank_i": int((tr["count_train"] > tr["count_train"][i]).sum() + 1),
                "train_count_rank_j": int((tr["count_train"] > tr["count_train"][j]).sum() + 1),
                "error_sign": "over" if err[i, j] > 0 else "under"}
        git.append(base)
        loc.append({**base, "prediction": float(p2[i, j]), "y_eval": float(y_ev[i, j]), "error": float(err[i, j])})
    write_csv(idir / "rep_split0_M2_largest_errors_features.csv", git)
    lp = LOCAL / f"rep_split0_M2_largest_errors_with_counts_{time.strftime('%Y%m%dT%H%M%S')}.csv"
    write_csv(lp, loc)
    (idir / "representative.json").write_text(json.dumps({"split": 0, "model": "M2", "init": int(t),
                                                         "Q_strict": q, "rule": rmf.ANALYSIS_PLAN["interpretation"],
                                                         "local_only_file": str(lp)}, indent=2, default=str))


def _spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else float("nan")


if __name__ == "__main__":
    main()
