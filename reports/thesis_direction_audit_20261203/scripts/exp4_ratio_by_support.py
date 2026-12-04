"""Exp4 RMSE(Z) ratio vs oracle by arm, tagged by support validity of the fitted families.
Reads committed CSVs only; lineages are reported separately (KI-002).
    python reports/thesis_direction_audit_20261203/scripts/exp4_ratio_by_support.py OUT.csv
"""
import csv
import sys
from collections import defaultdict

TRUE = {"A": ("poisson", "bernoulli"), "B": ("gaussian", "poisson"), "C": ("bernoulli", "gaussian")}


def violation(scen, fx, fy):
    tx, ty = TRUE[scen]
    v = []
    if fx == "bernoulli" and tx != "bernoulli":
        v.append("X:bernoulli on non-binary")
    if fx == "poisson" and tx == "gaussian":
        v.append("X:poisson on real-valued")
    if fy == "bernoulli" and ty != "bernoulli":
        v.append("Y:bernoulli on non-binary")
    if fy == "poisson" and ty == "gaussian":
        v.append("Y:poisson on real-valued")
    return "; ".join(v)


rows = []
# fixed lineage (C): ratios CSV
for s in "abc":
    for x in csv.DictReader(open(f"expfam/results/fixed_official/exp4/fixed_exp4_scen_{s}_ratios.csv", encoding="utf-8")):
        S = s.upper()
        rows.append(dict(lineage="fixed (C)", scenario=S, arm=x["condition_name"], est_x=x["est_x"], est_y=x["est_y"],
                         ablation=x["fix_w"] == "True" or x["fix_x"] == "True",
                         support_violation=violation(S, x["est_x"], x["est_y"]),
                         ratio_vs_oracle=round(float(x["ratio_vs_oracle"]), 3),
                         source=f"expfam/results/fixed_official/exp4/fixed_exp4_scen_{s}_ratios.csv"))
# old 0.5 lineage: per-trial CSV -> ratio of means vs the correct condition
for S in "ABC":
    p = f"expfam/results/exp_scenario_{S}_exp4_mismatch.csv"
    g = defaultdict(list)
    meta = {}
    for x in csv.DictReader(open(p, encoding="utf-8")):
        key = x["condition"]
        g[key].append(float(x["rmse_Z"]))
        meta[key] = x
    oracle = [k for k, m in meta.items() if m["correct"] == "True" and m["fix_w"] == "False" and m["fix_x"] == "False"][0]
    om = sum(g[oracle]) / len(g[oracle])
    for k, v in g.items():
        m = meta[k]
        rows.append(dict(lineage="old 0.5", scenario=S, arm=k, est_x=m["model_fx"], est_y=m["model_fy"],
                         ablation=m["fix_w"] == "True" or m["fix_x"] == "True",
                         support_violation=violation(S, m["model_fx"], m["model_fy"]),
                         ratio_vs_oracle=round(sum(v) / len(v) / om, 3), source=p))
with open(sys.argv[1], "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for lin in ("fixed (C)", "old 0.5"):
    for S in "ABC":
        rs = [r for r in rows if r["lineage"] == lin and r["scenario"] == S and not r["ablation"]]
        ok = [r for r in rs if not r["support_violation"]]
        bad = [r for r in rs if r["support_violation"]]
        mo = max(ok, key=lambda r: r["ratio_vs_oracle"])
        mb = max(bad, key=lambda r: r["ratio_vs_oracle"])
        print(lin, S, "support-valid max %.2f (%s/%s)" % (mo["ratio_vs_oracle"], mo["est_x"], mo["est_y"]),
              "| violating max %.2f (%s/%s)" % (mb["ratio_vs_oracle"], mb["est_x"], mb["est_y"]),
              "| G-X/B-Y %.2f" % [r for r in rs if r["est_x"] == "gaussian" and r["est_y"] == "bernoulli"][0]["ratio_vs_oracle"])
