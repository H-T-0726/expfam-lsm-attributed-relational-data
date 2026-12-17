"""FORMAL-MAIN analysis (pre-specified in protocol.json 'analysis_plan'; written before any main-run result was read).

usage: analyze_formal_main.py EXP          -> expfam/results/formal_main_20261207/<exp>/analysis/ (write-once)
Reads only run/per_fit.csv of the experiment and the frozen comparator CSVs.  Dataset = unit; inits averaged.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_main as rf  # noqa: E402

fm = rf.fm
BOOT_B, BOOT_SEED = 10_000, 20_261_207
LOWER_BETTER = {"rmse_c_mean", "rmse_u_mean", "mu_rmse_all"}


def read(p: Path) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r)) if rows else ["empty"]
    with open(path, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fnum(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def ci(d: np.ndarray) -> dict:
    out = {"n": len(d), "mean": float(d.mean()) if len(d) else float("nan"),
           "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum()), "n_zero": int((d == 0).sum())}
    if len(d) >= 2:
        se = d.std(ddof=1) / math.sqrt(len(d))
        q = stats.t.ppf(0.975, len(d) - 1)
        out.update(t_lo=float(d.mean() - q * se), t_hi=float(d.mean() + q * se))
        m = np.random.default_rng(BOOT_SEED).choice(d, size=(BOOT_B, len(d)), replace=True).mean(axis=1)
        out.update(boot_lo=float(np.quantile(m, 0.025)), boot_hi=float(np.quantile(m, 0.975)))
        out["sign_p"] = float(stats.binomtest(out["n_pos"], out["n_pos"] + out["n_neg"]).pvalue) \
            if out["n_pos"] + out["n_neg"] else float("nan")
    return out


def by_dataset_arm(rows: list[dict], metric: str) -> tuple[dict, list[dict]]:
    """(dataset_id, arm) -> init-mean metric, only if every init is OK and finite; else listed as excluded."""
    g = defaultdict(list)
    for r in rows:
        g[(r["dataset_id"], r["arm"])].append(r)
    out, excl = {}, []
    for key, rs in g.items():
        vals = [fnum(r[metric]) for r in rs]
        if all(r["status"] == "OK" for r in rs) and all(np.isfinite(vals)) and len(rs) == len(fm.INITS):
            out[key] = float(np.mean(vals))
        else:
            excl.append({"dataset_id": key[0], "arm": key[1], "metric": metric,
                         "statuses": ";".join(r["status"] for r in rs)})
    return out, excl


def contrast(vals: dict, first: str, second: str, datasets: list[str], metric: str, cell: dict) -> dict:
    d = np.array([vals[(ds, first)] - vals[(ds, second)] for ds in datasets
                  if (ds, first) in vals and (ds, second) in vals])
    rec = {**cell, "metric": metric, "contrast": f"{first} - {second}", **ci(d),
           "n_missing": len(datasets) - len(d)}
    if len(d) >= 2:
        lo, hi = rec["t_lo"], rec["t_hi"]
        lower = metric in LOWER_BETTER
        if lo > 0:
            rec["reading"] = f"{second if lower else first} better (CI > 0)"
        elif hi < 0:
            rec["reading"] = f"{first if lower else second} better (CI < 0)"
        else:
            rec["reading"] = "CI includes 0"
    return rec


def common(rows: list[dict], exp: str) -> dict:
    fails = [{k: r[k] for k in ("fit_id", "status", "failure_reason")} for r in rows if r["status"] != "OK"]
    q = defaultdict(list)
    for r in rows:
        if r["status"] == "OK":
            q[r["arm"]].append(r)
    qd = [{"arm": a, "fits": len(rs), "fits_with_q_decrease": sum(int(r["mstep_q_decreases"] or 0) > 0 for r in rs),
           "total_q_decreases": sum(int(r["mstep_q_decreases"] or 0) for r in rs),
           "min_q_diff": min((fnum(r["q_min_diff"]) for r in rs), default=float("nan")),
           "median_q_rel_change_last": float(np.nanmedian([fnum(r["q_rel_change_last"]) for r in rs])),
           "max_q_rel_change_last": float(np.nanmax([fnum(r["q_rel_change_last"]) for r in rs]))}
          for a, rs in sorted(q.items())]
    return {"failures": fails, "qdiag": qd}


def init_spread(rows: list[dict], metric: str) -> list[dict]:
    g = defaultdict(dict)
    for r in rows:
        if r["status"] == "OK" and np.isfinite(fnum(r[metric])):
            g[(r["arm"], r["dataset_id"])][r["t"]] = fnum(r[metric])
    a = defaultdict(list)
    for (arm, _), v in g.items():
        if len(v) == 2:
            a[arm].append(abs(v["0"] - v["1"]))
    return [{"arm": k, "metric": metric, "n": len(v), "mean_abs_init_diff": float(np.mean(v)),
             "max_abs_init_diff": float(np.max(v))} for k, v in sorted(a.items())]


def cell_summary(rows: list[dict], keys: tuple, metrics: tuple) -> list[dict]:
    g = defaultdict(list)
    for r in rows:
        if r["status"] == "OK":
            g[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, rs in sorted(g.items()):
        rec = dict(zip(keys, key), fits=len(rs))
        for m in metrics:
            v = np.array([fnum(r[m]) for r in rs])
            v = v[np.isfinite(v)]
            if len(v):
                rec[f"{m}_mean"], rec[f"{m}_sd"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
        out.append(rec)
    return out


# ------------------------------------------------------------------------------------------------ selection
def select(scores: dict) -> int | None:
    """scores: k -> mean criterion; argmin, ties within TIE_TOL -> smaller K."""
    if not scores:
        return None
    best = min(scores.values())
    return min(k for k, v in scores.items() if v <= best + fm.TIE_TOL)


def selections(rows: list[dict], ks: list[int], crit: str, ok_col: str | None, key=("dataset_id", "arm"),
               kcol="k", tcol="t") -> dict:
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        ok = r["status"] == "OK" and (ok_col is None or r.get(ok_col) == "OK") and np.isfinite(fnum(r[crit]))
        g[tuple(r[k] for k in key)][int(r[kcol])].append(fnum(r[crit]) if ok else float("nan"))
    out = {}
    for kk, byk in g.items():
        sc = {k: float(np.mean(byk[k])) for k in ks if len(byk.get(k, [])) == 2 and np.all(np.isfinite(byk[k]))}
        out[kk] = select(sc) if len(sc) == len(ks) else None
    return out


def outcome(sel, kt) -> str:
    if sel is None:
        return "incomplete"
    return "correct" if sel == kt else ("under" if sel < kt else "over")


# ------------------------------------------------------------------------------------------------ per exp
def analyze_A1(rows):
    res = {}
    vals, excl = by_dataset_arm(rows, "rmse_c_mean")
    cells = defaultdict(list)
    for r in rows:
        cells[(r["series"], r["mu_on"], r["k_true"])].append(r["dataset_id"])
    # frozen FAIR-X COR (mu fixed 0) on the same mu = 0 data
    cor = defaultdict(list)
    for r in read(fm.FAIRX_DIR / "run" / "per_fit.csv"):
        if r["arm"] == "COR" and r["num_iter"] == "40":
            did = f"A1-{r['series']}-KT{r['k_true']}-r{r['rep']}-M0"
            cor[did].append(r)
    for did, rs in cor.items():
        if len(rs) == 2 and all(r["status"] == "OK" for r in rs):
            vals[(did, "COR0_frozen")] = float(np.mean([fnum(r["rmse_c_mean"]) for r in rs]))
    con = []
    for (s, mu_on, kt), dss in sorted(cells.items()):
        dss = sorted(set(dss))
        cell = {"series": s, "mu_on": mu_on, "k_true": kt}
        if s in ("PB", "BB"):
            con.append(contrast(vals, "FG", "F1", dss, "rmse_c_mean", cell))
            if mu_on == "False":
                con.append(contrast(vals, "COR0_frozen", "F1", dss, "rmse_c_mean", cell))
        else:
            con.append(contrast(vals, "F0", "F1", dss, "rmse_c_mean", cell))
    res["contrasts"] = con
    res["excluded"] = excl
    res["cell_summary"] = cell_summary(rows, ("series", "mu_on", "k_true", "arm"),
                                       ("rmse_c_mean", "mu_rmse_all", "w0_hat", "w_hat", "mstep_q_decreases"))
    res["init_spread"] = init_spread(rows, "rmse_c_mean")
    return res


def _restricted_selection(path: Path, fid_filter, ds_map, ks) -> dict:
    rows = [r for r in read(path) if fid_filter(r)]
    for r in rows:
        r["_ds"] = ds_map(r)
    s = selections(rows, ks, "C_Q", None, key=("_ds",))
    return {k[0]: v for k, v in s.items()}


def analyze_C2(rows):
    ks = list(range(1, 11))
    sq = selections(rows, ks, "C_Q", None)
    sl = selections(rows, ks, "C_Lap", "C_Lap_status")
    kt = {r["dataset_id"]: int(r["k_true"]) for r in rows}
    no_mu = {}
    no_mu["COR"] = _restricted_selection(fm.KEXP2_DIR / "per_fit.csv",
                                         lambda r: r["regime"] == "a" and r["series"] in ("A", "C")
                                         and int(r["k_true"]) in (3, 7) and int(r["rep"]) < 10,
                                         lambda r: f"C2-{r['series']}-a-KT{r['k_true']}-r{r['rep']}", ks)
    no_mu["W"] = _restricted_selection(fm.MISSPEC_DIR / "per_fit.csv",
                                       lambda r: r["regime"] == "a" and r["arm"] in ("W1", "W3")
                                       and ((r["arm"] == "W1") == (r["series"] == "A"))
                                       and int(r["k_true"]) in (3, 7) and int(r["rep"]) < 10,
                                       lambda r: f"C2-{r['series']}-a-KT{r['k_true']}-r{r['rep']}", ks)
    sel = []
    for (ds, arm), k in sorted(sq.items()):
        nm = no_mu["COR" if arm.endswith("COR") else "W"].get(ds)
        sel.append({"dataset_id": ds, "arm": arm, "k_true": kt[ds], "C_Q_selected": k,
                    "C_Q_outcome": outcome(k, kt[ds]), "C_Lap_selected": sl.get((ds, arm)),
                    "C_Lap_outcome": outcome(sl.get((ds, arm)), kt[ds]),
                    "no_mu_frozen_C_Q_selected": nm, "no_mu_frozen_outcome": outcome(nm, kt[ds])})
    summ = []
    g = defaultdict(list)
    for s in sel:
        g[(s["arm"], s["k_true"])].append(s)
    for (arm, k_t), ss in sorted(g.items()):
        rec = {"arm": arm, "k_true": k_t, "datasets": len(ss)}
        for crit in ("C_Q", "C_Lap", "no_mu_frozen"):
            oc = [s[f"{crit}_outcome"] for s in ss]
            ksel = [s[f"{crit}_selected" if crit != "no_mu_frozen" else "no_mu_frozen_C_Q_selected"] for s in ss]
            ksel = [k for k in ksel if k is not None]
            rec.update({f"{crit}_{o}": oc.count(o) for o in ("correct", "under", "over", "incomplete")})
            rec[f"{crit}_mean_K"] = float(np.mean(ksel)) if ksel else float("nan")
        summ.append(rec)
    # paired: formal correct vs formal wrong (same dataset), selected K difference
    pairs = []
    for series, (a, b) in (("A", ("A-COR", "A-W1")), ("C", ("C-COR", "C-W3"))):
        for crit, s_ in (("C_Q", sq), ("C_Lap", sl)):
            for k_t in (3, 7):
                dss = sorted({ds for ds, _ in s_ if ds.startswith(f"C2-{series}-a-KT{k_t}-")})
                d = np.array([s_[(ds, b)] - s_[(ds, a)] for ds in dss
                              if s_.get((ds, a)) is not None and s_.get((ds, b)) is not None], float)
                pairs.append({"series": series, "k_true": k_t, "criterion": crit,
                              "contrast": f"K_sel({b}) - K_sel({a})", **ci(d)})
    return {"selection": sel, "summary": summ, "paired": pairs}


def analyze_C1(rows):
    ks = list(range(5, 11))
    sq = selections(rows, ks, "C_Q", None)
    sl = selections(rows, ks, "C_Lap", "C_Lap_status")
    g_rows = [r for r in read(fm.G_DIR / "run" / "per_fit.csv")
              if r["regime"] == "b" and int(r["k_true"]) == 9 and r["series"] in ("A", "B") and int(r["k"]) >= 5]
    for r in g_rows:
        r["_ds"] = f"C1-{r['series']}-b-9-r{r['rep']}-M0"
    gq = {k[0]: v for k, v in selections(g_rows, ks, "C_Q", None, key=("_ds",)).items()}
    gl = {k[0]: v for k, v in selections(g_rows, ks, "v2_C_Lap", "v2_status", key=("_ds",)).items()}
    sel = [{"dataset_id": ds, "C_Q_selected": k, "C_Q_outcome": outcome(k, 9), "C_Lap_selected": sl.get((ds, a)),
            "C_Lap_outcome": outcome(sl.get((ds, a)), 9), "G_frozen_C_Q_selected": gq.get(ds, ""),
            "G_frozen_C_Lap_selected": gl.get(ds, "")} for (ds, a), k in sorted(sq.items())]
    summ = []
    for cell in ("C1-A-b-9", "C1-B-b-9"):
        for mu in ("M0", "MU"):
            ss = [s for s in sel if s["dataset_id"].startswith(cell) and s["dataset_id"].endswith(mu)]
            if not ss:
                continue
            rec = {"cell": cell, "mu": mu, "datasets": len(ss)}
            for crit in ("C_Q", "C_Lap"):
                oc = [s[f"{crit}_outcome"] for s in ss]
                rec.update({f"{crit}_{o}": oc.count(o) for o in ("correct", "under", "over", "incomplete")})
            for crit in ("G_frozen_C_Q", "G_frozen_C_Lap"):
                oc = [outcome(s[f"{crit}_selected"] if s[f"{crit}_selected"] != "" else None, 9) for s in ss]
                rec.update({f"{crit}_{o}": oc.count(o) for o in ("correct", "under", "over", "incomplete")})
            summ.append(rec)
    return {"selection": sel, "summary": summ}


B1_CONTRASTS = [("S_M10", "S_B10"), ("S_M10", "S_P10"), ("S_M10", "S_G10"), ("S_M20", "S_M10"),
                ("S_ALL30", "S_M20"), ("FG_M10", "S_M10"), ("FG_ALL30", "S_ALL30"), ("YO", "S_ALL30")]


def b1_information() -> list[dict]:
    """Descriptive: mean over columns of mean_i A''(eta_ic) ||f_c||^2 / phi_c per block (true parameters)."""
    out = []
    for kt in (3, 7):
        acc = defaultdict(list)
        for rep in range(10):
            d = fm.b1_data(kt, rep)
            eta = d["mu"][None, :] + d["Z"] @ d["F"].T
            fn = (d["F"] ** 2).sum(axis=1)
            for c, fam in enumerate(fm.B1_FAMS):
                if fam == "bernoulli":
                    a2 = (p := 1 / (1 + np.exp(-eta[:, c]))) * (1 - p)
                elif fam == "poisson":
                    a2 = np.exp(eta[:, c])
                else:
                    a2 = np.full(fm.N, 1.0 / fm.SIGMA_G ** 2)
                acc[fam].append(float(a2.mean() * fn[c]))
        for fam, v in acc.items():
            out.append({"k_true": kt, "block": fam, "mean_info_per_column": float(np.mean(v)),
                        "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))})
    return out


def analyze_B1(rows):
    vals, excl = by_dataset_arm(rows, "rmse_c_mean")
    con = []
    for kt in ("3", "7"):
        dss = sorted({r["dataset_id"] for r in rows if r["k_true"] == kt})
        for a, b in B1_CONTRASTS:
            con.append(contrast(vals, a, b, dss, "rmse_c_mean", {"k_true": kt}))
    return {"contrasts": con, "excluded": excl, "information": b1_information(),
            "cell_summary": cell_summary(rows, ("k_true", "arm"), ("rmse_c_mean", "mu_rmse_all", "mu_rmse_bernoulli",
                                                                   "mu_rmse_poisson", "mu_rmse_gaussian")),
            "init_spread": init_spread(rows, "rmse_c_mean")}


def analyze_A2(rows):
    con, excl_all = [], []
    for metric in ("rmse_c_mean", "heldout_logscore"):
        vals, excl = by_dataset_arm(rows, metric)
        excl_all += excl
        cells = defaultdict(set)
        for r in rows:
            cells[(r["ycond"], r["series"].split("-")[1], r["k_true"])].add(r["dataset_id"])
        for (yc, xf, kt), dss in sorted(cells.items()):
            cell = {"ycond": yc, "x_family": xf, "k_true": kt}
            pairs = [("FG", "F1"), ("YO", "F1"), ("YO", "FG")] if xf != "gaussian" else [("YO", "F1")]
            for a, b in pairs:
                con.append(contrast(vals, a, b, sorted(dss), metric, cell))
    return {"contrasts": con, "excluded": excl_all,
            "cell_summary": cell_summary(rows, ("ycond", "series", "k_true", "arm"),
                                         ("rmse_c_mean", "heldout_logscore", "constant_logscore", "mu_rmse_all",
                                          "w_hat", "sigma_y_hat")),
            "init_spread": init_spread(rows, "rmse_c_mean")}


def main(exp: str) -> None:
    out = rf.OUT / exp.lower()
    rows = read(out / "run" / "per_fit.csv")
    if len(rows) != fm.PLANNED[exp]:
        print(f"WARNING: {len(rows)} rows, planned {fm.PLANNED[exp]}")
    adir = out / "analysis"
    adir.mkdir(exist_ok=False)
    res = {"A1": analyze_A1, "C2": analyze_C2, "C1": analyze_C1, "B1": analyze_B1, "A2": analyze_A2}[exp](rows)
    res.update(common(rows, exp))
    for name, tab in res.items():
        write(adir / f"{name}.csv", tab)
    with open(adir / "analysis_info.json", "x") as f:
        json.dump({"rows": len(rows), "ok": sum(r["status"] == "OK" for r in rows),
                   "per_fit_sha256": rf.rm.sha256_file(out / "run" / "per_fit.csv"),
                   "script_sha256": rf.rm.sha256_file(Path(__file__)), "git_head": rf.rm._git("rev-parse", "HEAD"),
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)
    print("wrote", adir)


if __name__ == "__main__":
    main(sys.argv[1])
