"""Phase 7 recomputation for MUX-EXT (same author as the runner: NOT an independent third-party review).

Independent code path for the numbers the reports use:
  * Z-RMSE from the saved NPZ states and regenerated true Z (own SVD Procrustes, not fd.procrustes_rmse)
  * held-out log scores from the saved Z samples with scipy.stats (Bernoulli / Gaussian / Poisson)
  * paired contrasts (own mean / bootstrap / t), K selection (own argmin), ITER 40-iteration match
Writes ROOT/<exp>/recompute/ (write-once).  Does not import run_mux_ext.
usage: python recompute_mux_ext.py RESULTS_ROOT
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
import fair_x_design as fd  # noqa: E402  (test mask only)
import mu_x_ext_design as xd  # noqa: E402  (data generation only)
import mu_x_hetero_design as hd  # noqa: E402

HET = ROOT / "expfam" / "results" / "mu_x_intercept_20261204" / "mux_het"


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def proc_rmse(Zh, Z, center=True):
    if center:
        Zh, Z = Zh - Zh.mean(0), Z - Z.mean(0)
    U, _, Vt = np.linalg.svd(Zh.T @ Z)
    return float(np.sqrt(np.mean((Zh @ (U @ Vt) - Z) ** 2)))


def truth(exp, r, job):
    kt, rep = int(r["k_true"]), int(r["rep"])
    if exp == "ABL":
        return hd.generate(kt, rep, hd.calibration(kt))
    if exp == "YD":
        return xd.yd_generate(r["family_y"], kt, rep)
    if exp == "KSEL":
        return xd.ks_generate(r["series"], kt, rep)
    return xd.it_generate(job)


def score(fy, Y, test, Zs, w0, w, sy):
    iu = np.where(np.triu(test, 1))
    eta = np.stack([w0 + w * (Zs[:, :, l] @ Zs[:, :, l].T)[iu] for l in range(Zs.shape[2])])
    y = Y[iu]
    if fy == "bernoulli":
        lp = stats.bernoulli.logpmf(y, 1 / (1 + np.exp(-eta)))
    elif fy == "gaussian":
        lp = stats.norm.logpdf(y, eta, sy)
    else:
        lp = stats.poisson.logpmf(y, np.exp(eta))
    return float(np.mean(logsumexp(lp, axis=0) - np.log(eta.shape[0])))


def pair(vals, a, b):
    D = []
    for did, d in vals.items():
        ts = [t for t in d.get(a, {}) if t in d.get(b, {})]
        if ts:
            D.append(np.mean([d[a][t] for t in ts]) - np.mean([d[b][t] for t in ts]))
    D = np.array(D)
    if len(D) < 2:
        return dict(n=len(D))
    bm = np.random.default_rng(7).choice(D, (10_000, len(D))).mean(1)
    h = stats.t.ppf(0.975, len(D) - 1) * D.std(ddof=1) / np.sqrt(len(D))
    return dict(n=len(D), mean_D=float(D.mean()), boot=[float(np.quantile(bm, .025)), float(np.quantile(bm, .975))],
                t=[float(D.mean() - h), float(D.mean() + h)], n_neg=int((D < 0).sum()), n_pos=int((D > 0).sum()))


def main(root: Path, exps=("ABL", "YD", "KSEL", "ITER")):
    out_all = {}
    for exp in exps:
        d = root / exp.lower()
        if not (d / "run" / "per_fit.csv").exists():
            continue
        rs = rows(d / "run" / "per_fit.csv")
        man = {j["fit_id"]: j for j in xd.MANIFESTS[exp]()}
        rec, diffs = [], defaultdict(list)
        cache = {}
        for r in rs:
            if r["status"] != "OK":
                continue
            key = (r["dataset_id"], r.get("source_fit_id", "") if exp == "ITER" else "")
            if key not in cache:
                cache.clear()
                cache[key] = truth(exp, r, man[r["fit_id"]])
            t = cache[key]
            s = np.load(d / "run" / "states" / r["state_file"])
            x = dict(fit_id=r["fit_id"])
            if r["rmse_c_mean"]:
                x["rmse_c_mean"] = proc_rmse(s["Z_samples"].mean(2), t["Z"])
                x["rmse_c_last"] = proc_rmse(s["Z_est"], t["Z"])
                diffs["rmse_c_mean"].append(abs(x["rmse_c_mean"] - float(r["rmse_c_mean"])))
                diffs["rmse_c_last"].append(abs(x["rmse_c_last"] - float(r["rmse_c_last"])))
            if r["heldout_logscore"]:
                test = fd.test_mask(int(r["data_seed"]))
                x["heldout"] = score(r["family_y"], t["Y"], test, s["Z_samples"], float(s["w0"]), float(s["w"]),
                                     float(s["sigma_y"]))
                diffs["heldout"].append(abs(x["heldout"] - float(r["heldout_logscore"])))
            if exp == "ITER":
                x["at40_rmse"] = proc_rmse(s["at40_Z_samples"].mean(2), t["Z"])
                diffs["at40_rmse"].append(abs(x["at40_rmse"] - float(r["at40_rmse_c_mean"])))
            rec.append(x)
        res = {"fits_recomputed": len(rec), "max_abs_diff": {k: float(max(v)) for k, v in diffs.items()}}
        # contrasts on the recomputed values
        if exp in ("ABL", "YD"):
            vals = defaultdict(lambda: defaultdict(dict))
            hv = defaultdict(lambda: defaultdict(dict))
            by = {x["fit_id"]: x for x in rec}
            src = [r for r in rs if r["status"] == "OK"]
            if exp == "ABL":
                src += [r for r in rows(HET / "run" / "per_fit.csv") if r["status"] == "OK"]
            for r in src:
                v = by.get(r["fit_id"], {}).get("rmse_c_mean", float(r["rmse_c_mean"]) if r["rmse_c_mean"] else None)
                grp = r.get("family_y", "") if exp == "YD" else ""
                if v is not None and (exp == "YD" or r["kind"] == "main"):
                    vals[grp][r["dataset_id"]].setdefault(r["arm"], {})[r["t"]] = v
                if exp == "YD" and r["fit_id"] in by:
                    hv[grp][r["dataset_id"]].setdefault(r["arm"], {})[r["t"]] = by[r["fit_id"]]["heldout"]
            if exp == "ABL":
                for r in [r for r in rs if r["kind"] == "heldout" and r["status"] == "OK"]:
                    hv[""][r["dataset_id"]].setdefault("M5", {})["0"] = by[r["fit_id"]]["heldout"]
                for r in rows(HET / "run" / "heldout.csv"):
                    if r["status"] == "OK" and r["arm"] == "M1":
                        hv[""][r["dataset_id"]].setdefault("M1", {})["0"] = float(r["heldout_logscore"])
                res["contrasts"] = {f"{a}-{b}": pair(vals[""], a, b) for a, b in
                                    (("M5", "M1"), ("M6", "M1"), ("M7", "M1"), ("M8", "M1"), ("M5", "M4"))}
                res["heldout M5-M1"] = pair(hv[""], "M5", "M1")
            else:
                res["contrasts"] = {f"{g} {a}-{b}": pair(vals[g], a, b) for g in xd.YD_FAMILIES
                                    for a, b in (("Y2", "Y1"), ("Y3", "Y1"), ("Y3", "Y2"))}
                res["heldout"] = {f"{g} {a}-{b}": pair(hv[g], a, b) for g in xd.YD_FAMILIES
                                  for a, b in (("Y1", "Y2"), ("Y1", "Y3"))}
        if exp == "KSEL":
            sel = defaultdict(dict)
            for r in rs:
                for c in ("C_Q", "C_Lap"):
                    ok = r["status"] == "OK" and r[c] and (c == "C_Q" or r["C_Lap_status"] == "OK")
                    sel[(r["dataset_id"], r["arm"], c)][int(r["k"])] = float(r[c]) if ok else None
            pick = {k: (min(v, key=v.get) if len(v) == 3 and None not in v.values() else None) for k, v in sel.items()}
            frozen = {(x["dataset_id"], x["arm"], c): (int(x[f"{c}_selected"]) if x[f"{c}_selected"] else None)
                      for x in rows(d / "analysis" / "selection.csv") for c in ("C_Q", "C_Lap")} \
                if (d / "analysis" / "selection.csv").exists() else {}
            res["selection"] = {"|".join(k): v for k, v in pick.items()}
            res["selection_matches_analysis"] = all(frozen.get(k) == v for k, v in pick.items()) if frozen else None
        if exp == "ITER":
            res["at40_matches_frozen_all"] = all(r["at40_matches_frozen"] == "True" for r in rs if r["status"] == "OK")
        out = d / "recompute"
        out.mkdir(exist_ok=False)
        with open(out / "recompute.json", "x") as f:
            json.dump(res, f, indent=2)
        out_all[exp] = res
        print(exp, json.dumps({k: v for k, v in res.items() if k != "selection"})[:1500])
    return out_all


if __name__ == "__main__":
    main(Path(sys.argv[1]), [e.upper() for e in sys.argv[2:]] or ("ABL", "YD", "KSEL", "ITER"))
