"""Final statistical check of experiment G before the freeze (no data; exact computations).

1. EXACT coverage (full enumeration of the 5,456 tables of a 4-cell multinomial, n = 30; no
   Monte Carlo error) of the 95 % CI for the paired difference p(v2 correct) - p(C_Q correct):
   Newcombe (1998) method 10 (primary descriptive interval) and method 11 (continuity-
   corrected; conservative sensitivity interval). Grid step 0.05 over (p11, p10, p01) and the
   planning scenarios over their whole p11 range.
2. The Monte Carlo coverage numbers behind the earlier statement ">= 0.92" (re-run of the unit
   test's procedure, seed 2, 3,000 replicates, with Monte Carlo standard errors).
3. McNemar / Holm: critical b for every m = b + c at 0.025 and 0.05; exact power of each
   hypothesis at 0.025 and 0.05; exact joint Holm power (independent cells); type-I error at
   p10 = p01; sensitivity to reverse discordance (p01 > 0).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import k_confirm_g_stats as gs  # noqa: E402

N = 30
TABLES = [(a, b, c, N - a - b - c) for a in range(N + 1) for b in range(N + 1 - a) for c in range(N + 1 - a - b)]
LF = [math.lgamma(i + 1) for i in range(N + 1)]


def prob(t, ps):
    if any(x > 0 and p <= 0 for x, p in zip(t, ps)):
        return 0.0
    return math.exp(LF[N] - sum(LF[x] for x in t) + sum(x * math.log(p) for x, p in zip(t, ps) if x > 0))


def coverage(ci, p11, p10, p01):
    ps = (p11, p10, p01, max(0.0, 1 - p11 - p10 - p01))
    d = p10 - p01
    return sum(prob(t, ps) for t in TABLES if ci[t]["lo"] - 1e-12 <= d <= ci[t]["hi"] + 1e-12)


# ---- McNemar / Holm
def p_one(b, c):
    return gs.mcnemar_one_sided_exact(b, c)


def crit(m, alpha):
    return next((b for b in range(m + 1) if p_one(b, m - b) <= alpha), None)


def dist_p(p10, p01):
    """Exact distribution of the one-sided p-value for one cell: {p: probability}."""
    q = 1 - p10 - p01
    out = {}
    for b in range(N + 1):
        for c in range(N + 1 - b):
            r = N - b - c
            pr = math.exp(LF[N] - LF[b] - LF[c] - LF[r]) * (p10 ** b if b else 1) * (p01 ** c if c else 1) * (q ** r if r else 1)
            if pr:
                p = p_one(b, c)
                out[p] = out.get(p, 0.0) + pr
    return out


def power_single(p10, p01, alpha):
    return sum(pr for p, pr in dist_p(p10, p01).items() if p <= alpha)


def holm_joint(s1, s2):
    d1, d2 = dist_p(*s1), dist_p(*s2)
    r1 = r2 = both = anyr = 0.0
    for p1, w1 in d1.items():
        for p2, w2 in d2.items():
            w = w1 * w2
            rej = {k: v["reject"] for k, v in gs.holm({"H1": p1, "H2": p2}).items()}
            r1 += w * rej["H1"]
            r2 += w * rej["H2"]
            both += w * (rej["H1"] and rej["H2"])
            anyr += w * (rej["H1"] or rej["H2"])
    return {"P_reject_H1": r1, "P_reject_H2": r2, "P_reject_both": both, "P_reject_any": anyr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"n": N, "method": "exact enumeration (no Monte Carlo error) unless stated"}
    ci10 = {t: gs.newcombe_paired_diff(*t) for t in TABLES}
    ci11 = {t: gs.newcombe_paired_diff_cc(*t) for t in TABLES}
    grid = [i / 20 for i in range(21)]
    pts = [(x, y, z) for x in grid for y in grid for z in grid if x + y + z <= 1 + 1e-12]
    cov = {}
    for name, ci in (("method10", ci10), ("method11_cc", ci11)):
        vals = sorted((coverage(ci, *p), p) for p in pts)
        cov[name] = {"grid_points": len(vals), "min": vals[0][0], "argmin_p11_p10_p01": vals[:4],
                     "mean": sum(v for v, _ in vals) / len(vals),
                     "share_below_0.95": sum(v < 0.95 for v, _ in vals) / len(vals),
                     "share_below_0.93": sum(v < 0.93 for v, _ in vals) / len(vals),
                     "share_below_0.90": sum(v < 0.90 for v, _ in vals) / len(vals)}
    plan = {"A-b-9 K-exp2 (0.6/0)": (0.6, 0.0), "A-b-9 half (0.3/0)": (0.3, 0.0),
            "B-b-9 K-exp2 (0.5/0)": (0.5, 0.0), "B-b-9 half (0.25/0)": (0.25, 0.0),
            "weak (0.2/0.05)": (0.2, 0.05), "null (0.1/0.1)": (0.1, 0.1)}
    cov["planning_scenarios_over_p11"] = {}
    for name, (p10, p01) in plan.items():
        p11s = [i / 100 for i in range(0, int(round((1 - p10 - p01) * 100)) + 1)]
        r = {}
        for mname, ci in (("method10", ci10), ("method11_cc", ci11)):
            v = [coverage(ci, p11, p10, p01) for p11 in p11s]
            r[mname] = {"min": min(v), "max": max(v), "at_p11_min": p11s[v.index(min(v))]}
        cov["planning_scenarios_over_p11"][name] = r
    # K-exp2-shaped scenarios (p11 = observed both-correct share)
    cov["kexp2_shaped"] = {
        "A-b-9 (p11 0, p10 0.6, p01 0)": {m: coverage(ci, 0.0, 0.6, 0.0) for m, ci in (("method10", ci10), ("method11_cc", ci11))},
        "B-b-9 (p11 0.5, p10 0.5, p01 0)": {m: coverage(ci, 0.5, 0.5, 0.0) for m, ci in (("method10", ci10), ("method11_cc", ci11))}}
    out["coverage"] = cov
    # earlier Monte Carlo statement (unit test procedure)
    rng = random.Random(2)
    mc = []
    for p11, p10, p01 in ((0.3, 0.3, 0.05), (0.5, 0.2, 0.1)):
        reps, cover = 3000, 0
        for _ in range(reps):
            t = {"a": 0, "b": 0, "c": 0, "d": 0}
            for _ in range(N):
                u = rng.random()
                t["a" if u < p11 else "b" if u < p11 + p10 else "c" if u < p11 + p10 + p01 else "d"] += 1
            r = gs.newcombe_paired_diff(**t)
            cover += r["lo"] <= p10 - p01 <= r["hi"]
        cv = cover / reps
        mc.append({"p11_p10_p01": [p11, p10, p01], "reps": reps, "mc_coverage": cv,
                   "mc_se": math.sqrt(cv * (1 - cv) / reps), "exact_coverage": coverage(ci10, p11, p10, p01)})
    out["earlier_monte_carlo_statement"] = {"meaning": "the unit test asserted each of the two Monte Carlo coverages >= 0.92 (a floor for a test, not a summary)", "values": mc}
    # McNemar / Holm
    out["critical_b"] = {str(m): {"alpha_0.025": crit(m, 0.025), "alpha_0.05": crit(m, 0.05)} for m in range(1, N + 1)}
    scen = {"A-b-9 K-exp2 (0.6/0)": (0.6, 0.0), "A-b-9 half (0.3/0)": (0.3, 0.0),
            "B-b-9 K-exp2 (0.5/0)": (0.5, 0.0), "B-b-9 half (0.25/0)": (0.25, 0.0),
            "weak (0.2/0.05)": (0.2, 0.05)}
    out["power_single_hypothesis"] = {k: {"alpha_0.025": power_single(*v, 0.025), "alpha_0.05": power_single(*v, 0.05)}
                                      for k, v in scen.items()}
    out["reverse_discordance_sensitivity_alpha_0.025"] = {
        f"p10={p10}, p01={p01}": power_single(p10, p01, 0.025)
        for p10 in (0.25, 0.3, 0.5, 0.6) for p01 in (0.0, 0.05, 0.1, 0.15)}
    out["type_I_error_at_p10_eq_p01_alpha_0.025"] = {f"{p}": power_single(p, p, 0.025) for p in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)}
    out["reject_when_reversed_alpha_0.025"] = {f"p10={x}, p01={y}": power_single(x, y, 0.025) for x, y in ((0.05, 0.3), (0.0, 0.5))}
    out["holm_joint_exact"] = {
        "both K-exp2": holm_joint((0.6, 0.0), (0.5, 0.0)),
        "both half": holm_joint((0.3, 0.0), (0.25, 0.0)),
        "both half with reverse 0.05": holm_joint((0.3, 0.05), (0.25, 0.05)),
        "A half, B null (0.1/0.1)": holm_joint((0.3, 0.0), (0.1, 0.1))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("coverage", "earlier_monte_carlo_statement", "power_single_hypothesis",
                                          "holm_joint_exact")}, indent=1))


if __name__ == "__main__":
    main()
