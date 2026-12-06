"""KSEL-C recomputation by a second code path (same author: NOT an independent third-party review).

Does not import run_ksel_confirm / run_mux_ext.  From the primary per_fit.csv and the NPZ states it recomputes:
  * Z RMSE at K = K_TRUE (own SVD Procrustes on regenerated true Z)
  * K selection (mean of the criterion over the 2 inits, ties -> smaller K) and outcome tallies
  * the exact one-sided McNemar p-values (math.comb) and Holm adjustment
  * the mechanism probe (offset share, implied intercept F zbar vs true mu)
and compares with analysis/.  Writes OUT/recompute/ (write-once).
usage: python recompute_ksel_confirm.py OUT
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
import mu_x_ksel_confirm_design as cd  # noqa: E402  (data regeneration only)


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def proc(Zh, Z):
    Zh, Z = Zh - Zh.mean(0), Z - Z.mean(0)
    U, _, Vt = np.linalg.svd(Zh.T @ Z)
    return float(np.sqrt(np.mean((Zh @ U @ Vt - Z) ** 2)))


def binom_tail(b, n):
    return sum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n if n else 1.0


def main(out: Path):
    rs = rows(out / "run" / "per_fit.csv")
    res = {"fits": len(rs), "ok": sum(r["status"] == "OK" for r in rs)}
    # 1. RMSE
    diffs, truth = [], {}
    for r in rs:
        if r["status"] != "OK" or r["k"] != r["k_true"]:
            continue
        if r["dataset_id"] not in truth:
            truth.clear()
            truth[r["dataset_id"]] = cd.generate(r["series"], int(r["k_true"]), int(r["rep"]))
        s = np.load(out / "run" / "states" / r["state_file"])
        diffs.append(abs(proc(s["Z_samples"].mean(2), truth[r["dataset_id"]]["Z"]) - float(r["rmse_c_mean"])))
    res["rmse_max_abs_diff"] = float(max(diffs))
    # 2. selection
    vals = defaultdict(dict)
    for r in rs:
        for c in ("C_Q", "C_Lap"):
            ok = r["status"] == "OK" and r[c] != "" and (c == "C_Q" or r["C_Lap_status"] == "OK")
            vals[(r["dataset_id"], r["arm"], c)][(int(r["k"]), int(r["t"]))] = float(r[c]) if ok else None
    kt_of = {r["dataset_id"]: int(r["k_true"]) for r in rs}
    sel = {}
    for key, v in vals.items():
        if len(v) != 6 or any(x is None for x in v.values()):
            sel[key] = None
            continue
        m = {k: (v[(k, 0)] + v[(k, 1)]) / 2 for k in sorted({k for k, _ in v})}
        best = min(m.values())
        sel[key] = min(k for k, x in m.items() if x <= best + 1e-9)
    ana = {(x["dataset_id"], x["arm"], x["criterion"]): (int(x["K_hat"]) if x["K_hat"] else None)
           for x in rows(out / "analysis" / "selection.csv")}
    res["selection_matches_analysis"] = all(ana.get(k) == v for k, v in sel.items()) and len(ana) == len(sel)

    def oc(k, kt):
        return "INCOMPLETE" if k is None else ("correct" if k == kt else "under" if k < kt else "over")

    tally, conf = {}, {}
    dids = sorted(kt_of)
    for c in ("C_Q", "C_Lap"):
        for arm in ("A", "B"):
            for grp in ("all", "PB-3", "PB-7", "BB-3", "BB-7"):
                ds = [d for d in dids if grp == "all" or d.startswith(f"KC-{grp[:2]}-KT{grp[3:]}")]
                t = defaultdict(int)
                for d in ds:
                    t[oc(sel[(d, arm, c)], kt_of[d])] += 1
                tally[f"{c} {arm} {grp}"] = dict(t)
        b = sum(oc(sel[(d, "A", c)], kt_of[d]) == "over" and oc(sel[(d, "B", c)], kt_of[d]) != "over" for d in dids)
        cc = sum(oc(sel[(d, "B", c)], kt_of[d]) == "over" and oc(sel[(d, "A", c)], kt_of[d]) != "over" for d in dids)
        conf[c] = {"b": b, "c": cc, "p_one_sided": binom_tail(b, b + cc)}
    p = sorted(conf, key=lambda k: conf[k]["p_one_sided"])
    conf[p[0]]["p_holm"] = min(1, 2 * conf[p[0]]["p_one_sided"])
    conf[p[1]]["p_holm"] = min(1, max(conf[p[0]]["p_holm"], conf[p[1]]["p_one_sided"]))
    res["tally"], res["confirmatory"] = tally, conf
    summ = json.loads((out / "analysis" / "summary.json").read_text())
    res["confirmatory_matches_analysis"] = all(
        abs(conf[c]["p_holm"] - summ["confirmatory"][c]["p_holm"]) < 1e-12 and
        conf[c]["b"] == summ["confirmatory"][c]["b_A_over_only"] for c in ("C_Q", "C_Lap"))
    # 3. mechanism probe
    pre = {p["dataset_id"]: np.array(p["mu_true"]) for p in
           json.loads((out / "protocol" / "preflight.json").read_text())["datasets"]}
    mech = {m["fit_id"]: m for m in rows(out / "analysis" / "mechanism_probe_per_fit.csv")}
    md = []
    for r in rs:
        if r["status"] != "OK":
            continue
        s = np.load(out / "run" / "states" / r["state_file"])
        Zm = s["Z_samples"].mean(2)
        zb = Zm.mean(0)
        share = zb @ zb / np.mean(np.sum(Zm ** 2, 1))
        mu_eff = np.asarray(s["F"]) @ zb + (np.asarray(s["mu"]) if r["arm"] == "B" else 0)
        corr = np.corrcoef(mu_eff, pre[r["dataset_id"]])[0, 1]
        md.append(max(abs(share - float(mech[r["fit_id"]]["offset_share"])),
                      abs(corr - float(mech[r["fit_id"]]["mu_eff_corr"]))))
    res["mechanism_max_abs_diff"] = float(max(md))
    o = out / "recompute"
    o.mkdir(exist_ok=False)
    with open(o / "recompute.json", "x") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
