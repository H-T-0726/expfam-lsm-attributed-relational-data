"""Analysis of the MovieLens observation-fraction experiment (protocol_v2, plan in protocol.json "analysis_plan").

Written and committed while the 540 fits were running, before any of their scores was inspected.

    python tools/research_audit/analyze_movielens_obsfrac.py            -> OUT/analysis_v2/ (write-once)
    python tools/research_audit/analyze_movielens_obsfrac.py --fake DIR  plumbing test: every fraction reads the
                                                                         80 % states; output to DIR
80 % = ML-FORMAL fits (states from the verified backup); 40 / 20 / 10 % = run_v2 (states checked by SHA-256).

Outputs
  per_fit.csv            every fit: scores (eval / train-group targets), diagnostics, information (own estimates)
  per_split.csv          (frac, split, model): init-mean scores, init spread
  contrasts.csv          per fraction: M2-M0 (primary), M2-M1, M1-M0 x 4 targets; summary statistics
  contrast_change.csv    (A-B)_f - (A-B)_80 per split, summarised
  hypotheses.json        reading of H1-H5 by the frozen rule
  information.csv        (frac, split, model): (1) reference at the 80 % estimates with the fraction's mask,
                         (2) the fraction's own estimates and mask; (3) observed RMSE is joined in table2.csv
  table1.csv, table2.csv thesis tables
  similarity.csv         per fraction: between models (same t) and between inits
  parameters.csv         per fit: w0, w, |F| rows, mu (16 columns), max |eta_X|
  degree_error.csv       per fit: RMSE on the hidden pairs split into thirds by the smaller observed degree of the
                         two movies under the fraction's mask (low / mid / high; ties broken by pair order)
  diagnostics.json       failures, warnings, Q decreases, runtimes
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_movielens_extra as ame  # noqa: E402
import analyze_movielens_formal as amf  # noqa: E402
import movielens_formal_prep as mp  # noqa: E402
import run_movielens_formal as rmf  # noqa: E402
import run_movielens_obsfrac as rof  # noqa: E402

FRACS = (0.8, 0.4, 0.2, 0.1)
CONDS = ("M0", "M1", "M2")
CONTRASTS = (("M2", "M0"), ("M2", "M1"), ("M1", "M0"))
TARGETS = ("rmse_eval", "mae_eval", "rmse_train", "mae_train")
UP = amf.UP
STATES80 = ame.STATES                      # verified backup of ML-FORMAL run/
K = 3
FAMS = {"M0": None, "M1": ["gaussian"] * 16, "M2": rmf.FAMS_PER_COLUMN}
DEG_GROUPS = ("low", "mid", "high")   # thirds of the hidden pairs by the smaller observed degree (per split/fraction)


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summ(v) -> dict:
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if not v.size:
        return {"n_valid": 0}
    return {"n_valid": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"), "p10": float(np.quantile(v, .1)),
            "p90": float(np.quantile(v, .9)), "improved": int((v < 0).sum()), "worse": int((v > 0).sum()),
            "equal": int((v == 0).sum())}


def info(st: dict, cond: str, mask: np.ndarray) -> dict:
    JX = np.zeros((100, K, K)) if FAMS[cond] is None else ame.jx(st, FAMS[cond])
    JY = ame.jy(st, mask)
    tx, ty = np.einsum("iaa->i", JX), np.einsum("iaa->i", JY)
    I = np.eye(K)
    var_xy = np.mean([np.trace(np.linalg.inv(I + JX[i] + JY[i])) for i in range(100)]) / K
    var_y = np.mean([np.trace(np.linalg.inv(I + JY[i])) for i in range(100)]) / K
    return {"jx_trace_per_dir": float(tx.mean() / K), "jy_trace_per_dir": float(ty.mean() / K),
            "x_over_y_trace": float(tx.mean() / ty.mean()), "jx_nodemean_eigmin": float(np.linalg.eigvalsh(JX.mean(0))[0]),
            "jy_nodemean_eigmin": float(np.linalg.eigvalsh(JY.mean(0))[0]),
            "jy_node_eigmin_min": float(np.linalg.eigvalsh(JY)[:, 0].min()),
            "post_var": float(var_xy), "post_sd": float(np.sqrt(var_xy)), "post_sd_without_x": float(np.sqrt(var_y)),
            "sd_reduction_by_x": float(1 - np.sqrt(var_xy) / np.sqrt(var_y))}


def load_rows(fake: bool) -> dict:
    out = {}
    for r in amf.read_rows(rmf.RUN / "per_fit.csv"):
        if r["cond"] in CONDS:
            out[(0.8, int(r["split"]), r["cond"], int(r["t"]))] = (r, STATES80)
    if fake:
        for f in rof.NEW_FRACS:
            for (fr, s, c, t), v in list(out.items()):
                if fr == 0.8:
                    out[(f, s, c, t)] = v
    else:
        for r in amf.read_rows(rof.RUN / "per_fit.csv"):
            out[(float(r["obs_frac"]), int(r["split"]), r["cond"], int(r["t"]))] = (r, rof.RUN)
    return out


def main(argv: list[str]) -> None:
    fake = "--fake" in argv
    out = Path(argv[argv.index("--fake") + 1]) if fake else rof.OUT / "analysis_v2"
    out.mkdir(parents=True, exist_ok=False)
    rows = load_rows(fake)
    per_fit, info_rows, sim, par, degerr = [], [], [], [], []
    fails = []
    for s in range(rmf.N_SPLITS):
        d = rmf.data(s)
        hid = UP & d["test"]
        y_ev = mp.eval_Y(s).astype(float)
        y_tr = mp.split_train(s)["Y_train"].astype(float)
        st80 = {}
        for f in FRACS:
            mask = rof.train_mask(s, f)
            deg = mask.sum(1)
            mindeg = np.minimum.outer(deg, deg)
            hi_, hj_ = np.nonzero(hid)
            order = np.argsort(mindeg[hi_, hj_], kind="stable")
            groups = {}
            for gi, gname in enumerate(DEG_GROUPS):
                sel = np.zeros_like(hid)
                part = order[gi * len(order) // 3:(gi + 1) * len(order) // 3]
                sel[hi_[part], hj_[part]] = True
                groups[gname] = sel
            st, pr = {}, {}
            for c in CONDS:
                for t in (0, 1):
                    key = (f, s, c, t)
                    if key not in rows:
                        fails.append({"key": str(key), "reason": "missing"})
                        continue
                    r, rdir = rows[key]
                    if r["status"] != "OK":
                        fails.append({"key": str(key), "reason": r.get("failure_reason", "")})
                        continue
                    x = amf.load_state(rdir, r)
                    st[(c, t)] = x
                    if f == 0.8:
                        st80[(c, t)] = x
                    p = amf.prediction(x, "poisson")
                    pr[(c, t)] = p
                    e_ev, e_tr = p[hid] - y_ev[hid], p[hid] - y_tr[hid]
                    own = info(x, c, mask)
                    per_fit.append({
                        "frac": f, "split": s, "cond": c, "t": t, "fit_id": r["fit_id"],
                        "rmse_eval": float(np.sqrt(np.mean(e_ev ** 2))), "mae_eval": float(np.mean(np.abs(e_ev))),
                        "rmse_train": float(np.sqrt(np.mean(e_tr ** 2))), "mae_train": float(np.mean(np.abs(e_tr))),
                        "bias_eval": float(e_ev.mean()), "pred_max_hidden": float(p[hid].max()),
                        "Q_strict": float(r["Q_strict"]), "n_warnings": int(r["n_warnings"] or 0),
                        "mstep_q_decreases": int(r["mstep_q_decreases"] or 0), "runtime_s": float(r["runtime_s"]),
                        "train_rmse_insample": float(r["train_rmse_insample"]), **{f"own_{k}": v for k, v in own.items()}})
                    X = d["X"]
                    eta = x["mu"][None, :] + x["Z_samples"].mean(2) @ x["F"].T
                    par.append({"frac": f, "split": s, "cond": c, "t": t, "w0": float(x["w0"]), "w": float(x["w"]),
                                "max_abs_eta_x": float(np.abs(eta).max()) if c != "M0" else 0.0,
                                **{f"mu_{n}": float(x["mu"][i]) for i, n in enumerate(rmf.X_NAMES)},
                                **{f"fnorm_{n}": float(np.linalg.norm(x["F"][i])) for i, n in enumerate(rmf.X_NAMES)},
                                **{f"pos_{n}": int(X[:, i].sum()) for i, n in enumerate(rmf.X_GENRES)}})
                    for gname, sel in groups.items():
                        ee = p[sel] - y_ev[sel]
                        degerr.append({"frac": f, "split": s, "cond": c, "t": t, "group": gname,
                                       "deg_min": int(mindeg[sel].min()), "deg_max": int(mindeg[sel].max()),
                                       "n_pairs": int(sel.sum()), "rmse_eval": float(np.sqrt(np.mean(ee ** 2)))})
            # information (1) reference at the 80 % estimates, (2) own estimates; per init
            for c in CONDS:
                for t in (0, 1):
                    if (c, t) in st80 and (c, t) in st:
                        ref = info(st80[(c, t)], c, mask)
                        own = info(st[(c, t)], c, mask)
                        info_rows.append({"frac": f, "split": s, "cond": c, "t": t,
                                          **{f"ref80_{k}": v for k, v in ref.items()},
                                          **{f"own_{k}": v for k, v in own.items()}})
            for t in (0, 1):
                for a, b in (("M0", "M1"), ("M0", "M2"), ("M1", "M2")):
                    if (a, t) in st and (b, t) in st:
                        sim.append({"frac": f, "split": s, "kind": "between_models", "pair": f"{a}-{b}", "t": t,
                                    **ame.similarity(st[(a, t)], st[(b, t)]),
                                    **ame.pred_diff(pr[(a, t)], pr[(b, t)], hid)})
            for c in CONDS:
                if (c, 0) in st and (c, 1) in st:
                    sim.append({"frac": f, "split": s, "kind": "between_inits", "pair": c, "t": -1,
                                **ame.similarity(st[(c, 0)], st[(c, 1)]), **ame.pred_diff(pr[(c, 0)], pr[(c, 1)], hid)})
        print("split", s, flush=True)
    # per split
    ps = []
    for f in FRACS:
        for s in range(rmf.N_SPLITS):
            for c in CONDS:
                rr = [r for r in per_fit if r["frac"] == f and r["split"] == s and r["cond"] == c]
                row = {"frac": f, "split": s, "cond": c, "n_inits_ok": len(rr)}
                for k in TARGETS:
                    row[k] = float(np.mean([r[k] for r in rr])) if len(rr) == 2 else float("nan")
                row["init_abs_diff_rmse_eval"] = abs(rr[0]["rmse_eval"] - rr[1]["rmse_eval"]) if len(rr) == 2 else float("nan")
                ps.append(row)
    P = {(r["frac"], r["split"], r["cond"]): r for r in ps}
    con, chg = [], []
    for f in FRACS:
        for a, b in CONTRASTS:
            for k in TARGETS:
                v = [P[(f, s, a)][k] - P[(f, s, b)][k] for s in range(rmf.N_SPLITS)]
                con.append({"frac": f, "contrast": f"{a}-{b}", "target": k, **summ(v)})
                if f != 0.8:
                    w = [v[s] - (P[(0.8, s, a)][k] - P[(0.8, s, b)][k]) for s in range(rmf.N_SPLITS)]
                    chg.append({"frac": f, "contrast": f"{a}-{b}", "target": k, **summ(w)})
    # descriptive per (frac, model)
    desc = []
    for f in FRACS:
        for c in CONDS:
            rr = [P[(f, s, c)] for s in range(rmf.N_SPLITS)]
            desc.append({"frac": f, "cond": c, **{f"{k}_{q}": v for k in TARGETS + ("init_abs_diff_rmse_eval",)
                                                  for q, v in summ([r[k] for r in rr]).items()
                                                  if q in ("n_valid", "mean", "median", "sd", "p10", "p90")}})
    # table 2: information vs observed improvement (M2 and M1 vs M0), split medians
    t2 = []
    for f in FRACS:
        for c in ("M2", "M1"):
            ir = [r for r in info_rows if r["frac"] == f and r["cond"] == c]
            i0 = [r for r in info_rows if r["frac"] == f and r["cond"] == "M0"]
            imp = [-(P[(f, s, c)]["rmse_eval"] - P[(f, s, "M0")]["rmse_eval"]) / P[(f, s, "M0")]["rmse_eval"]
                   for s in range(rmf.N_SPLITS)]
            imp_tr = [-(P[(f, s, c)]["rmse_train"] - P[(f, s, "M0")]["rmse_train"]) / P[(f, s, "M0")]["rmse_train"]
                      for s in range(rmf.N_SPLITS)]
            sd_vs_m0 = [1 - np.mean([r["own_post_sd"] for r in ir if r["split"] == s])
                        / np.mean([r["own_post_sd"] for r in i0 if r["split"] == s]) for s in range(rmf.N_SPLITS)]
            t2.append({"frac": f, "model": c,
                       "ref80_x_over_y": np.median([r["ref80_x_over_y_trace"] for r in ir]),
                       "own_x_over_y": np.median([r["own_x_over_y_trace"] for r in ir]),
                       "ref80_sd_reduction_by_x": np.median([r["ref80_sd_reduction_by_x"] for r in ir]),
                       "own_sd_reduction_by_x": np.median([r["own_sd_reduction_by_x"] for r in ir]),
                       "own_post_sd": np.median([r["own_post_sd"] for r in ir]),
                       "M0_own_post_sd": np.median([r["own_post_sd"] for r in i0]),
                       "sd_reduction_vs_M0_fit": float(np.nanmedian(sd_vs_m0)),
                       "rmse_eval_improvement_vs_M0": float(np.nanmedian(imp)),
                       "rmse_train_improvement_vs_M0": float(np.nanmedian(imp_tr))})
    t1 = [{"frac": r["frac"], "model": r["cond"], "rmse_eval_mean": r["rmse_eval_mean"],
           "rmse_eval_median": r["rmse_eval_median"], "mae_eval_mean": r["mae_eval_mean"],
           "rmse_train_mean": r["rmse_train_mean"], "mae_train_mean": r["mae_train_mean"],
           "init_abs_diff_rmse_eval_mean": r["init_abs_diff_rmse_eval_mean"], "n_valid": r["rmse_eval_n_valid"]}
          for r in desc]
    hyp = read_hypotheses(con, chg, info_rows, sim)
    diag = {"failures": fails, "n_fits_scored": len(per_fit),
            "warnings_total": int(sum(r["n_warnings"] for r in per_fit)),
            "q_decreases_total": int(sum(r["mstep_q_decreases"] for r in per_fit)),
            "runtime_mean_by_frac_cond": {f"{f}_{c}": float(np.mean([r["runtime_s"] for r in per_fit
                                                                     if r["frac"] == f and r["cond"] == c]))
                                          for f in FRACS for c in CONDS},
            "fake": fake}
    for name, rs in (("per_fit", per_fit), ("per_split", ps), ("descriptive", desc), ("contrasts", con),
                     ("contrast_change", chg), ("information", info_rows), ("similarity", sim),
                     ("parameters", par), ("degree_error", degerr), ("table1", t1), ("table2", t2)):
        write_csv(out / f"{name}.csv", rs)
    (out / "hypotheses.json").write_text(json.dumps(hyp, indent=2), encoding="utf-8")
    (out / "diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(json.dumps(hyp, indent=1))


def _consistent(sm: dict, sign: int) -> str:
    if not sm.get("n_valid"):
        return "no valid split"
    n_sign = sm["improved"] if sign < 0 else sm["worse"]
    ok = (np.sign(sm["median"]) == sign) and n_sign > sm["n_valid"] / 2
    return "consistent" if ok else "not consistent"


def read_hypotheses(con, chg, info_rows, sim) -> dict:
    g = lambda rs, **kw: next(r for r in rs if all(r[k] == v for k, v in kw.items()))  # noqa: E731
    out = {"rule": "consistent = median has the predicted sign and more than half of the valid splits have it; "
                   "descriptive, not a test"}
    out["H1_primary"] = {f"{f}": {"change_median": g(chg, frac=f, contrast="M2-M0", target="rmse_eval")["median"],
                                  "reading": _consistent(g(chg, frac=f, contrast="M2-M0", target="rmse_eval"), -1)}
                         for f in rof.NEW_FRACS}
    out["H2"] = {f"{f}": {"median": g(con, frac=f, contrast="M2-M1", target="rmse_eval")["median"],
                          "improved": g(con, frac=f, contrast="M2-M1", target="rmse_eval")["improved"],
                          "n_valid": g(con, frac=f, contrast="M2-M1", target="rmse_eval")["n_valid"]}
                 for f in FRACS}
    out["H3"] = {f"{f}": {"change_median": g(chg, frac=f, contrast="M1-M0", target="rmse_eval")["median"],
                          "reading": _consistent(g(chg, frac=f, contrast="M1-M0", target="rmse_eval"), -1)}
                 for f in rof.NEW_FRACS}
    out["H4_information_M2"] = {f"{f}": {
        "own_x_over_y_median": float(np.median([r["own_x_over_y_trace"] for r in info_rows
                                                if r["frac"] == f and r["cond"] == "M2"])),
        "own_sd_reduction_median": float(np.median([r["own_sd_reduction_by_x"] for r in info_rows
                                                    if r["frac"] == f and r["cond"] == "M2"]))} for f in FRACS}
    out["H5_init_spread_procrustes_median"] = {f"{f}": {c: float(np.median([r["procrustes_disparity"] for r in sim
                                                                           if r["frac"] == f and r["kind"] == "between_inits"
                                                                           and r["pair"] == c])) for c in CONDS}
                                               for f in FRACS}
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
