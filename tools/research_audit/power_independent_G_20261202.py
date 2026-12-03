"""Independent re-computation of the planned power of experiment G (no scipy; different method
from design_check_G_20261202.py).

Model: per dataset the paired outcome (v2 correct, C_Q correct) falls in the discordant cells
with probabilities p10 = P(v2 only) and p01 = P(C_Q only); concordant otherwise. n = 30.
Test: exact one-sided McNemar (sign test on b | b + c). Two computations:
  (1) exact enumeration over the trinomial (b, c, rest) with stdlib arithmetic;
  (2) Monte Carlo (random.Random, 200,000 replicates per scenario).
Power is reported at alpha = 0.025 (Holm's first step = Bonferroni, the smallest power) and at
alpha = 0.05 (Holm's second step, reached only after the first rejection), and as the joint
Holm power for both primary cells under paired scenarios.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def p_sign(b, c):
    m = b + c
    return 1.0 if m == 0 else sum(math.comb(m, i) for i in range(b, m + 1)) / 2 ** m


def reject_set(n, alpha):
    return {(b, c) for b in range(n + 1) for c in range(n + 1 - b) if p_sign(b, c) <= alpha}


def exact_power(n, p10, p01, alpha):
    rs = reject_set(n, alpha)
    q = 1 - p10 - p01
    tot = 0.0
    for b, c in rs:
        r = n - b - c
        tot += (math.factorial(n) / (math.factorial(b) * math.factorial(c) * math.factorial(r))
                * p10 ** b * p01 ** c * q ** r)
    return tot


def draw(rng, n, p10, p01):
    b = c = 0
    for _ in range(n):
        u = rng.random()
        if u < p10:
            b += 1
        elif u < p10 + p01:
            c += 1
    return b, c


def mc_power(n, p10, p01, alpha, reps, seed):
    rng = random.Random(seed)
    return sum(p_sign(*draw(rng, n, p10, p01)) <= alpha for _ in range(reps)) / reps


def holm_joint(n, s1, s2, reps, seed):
    """P(reject H1), P(reject H2) under Holm (alpha 0.05) with independent cells."""
    rng = random.Random(seed)
    r1 = r2 = 0
    for _ in range(reps):
        p1 = p_sign(*draw(rng, n, *s1))
        p2 = p_sign(*draw(rng, n, *s2))
        lo, hi = sorted([(p1, 1), (p2, 2)])
        rej = set()
        if lo[0] <= 0.025:
            rej.add(lo[1])
            if hi[0] <= 0.05:
                rej.add(hi[1])
        r1 += 1 in rej
        r2 += 2 in rej
    return r1 / reps, r2 / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=200_000)
    a = ap.parse_args()
    n = 30
    scen = {"A-b-9 K-exp2 (0.6/0)": (0.6, 0.0), "A-b-9 half (0.3/0)": (0.3, 0.0),
            "B-b-9 K-exp2 (0.5/0)": (0.5, 0.0), "B-b-9 half (0.25/0)": (0.25, 0.0),
            "weak mixed (0.2/0.05)": (0.2, 0.05)}
    out = {"n": n, "method": "exact trinomial enumeration + Monte Carlo (stdlib)",
           "single_test": {}, "holm_joint": {}}
    for i, (name, (p10, p01)) in enumerate(scen.items()):
        out["single_test"][name] = {
            "p10": p10, "p01": p01,
            "exact_alpha_0.025": round(exact_power(n, p10, p01, 0.025), 4),
            "exact_alpha_0.05": round(exact_power(n, p10, p01, 0.05), 4),
            "mc_alpha_0.025": round(mc_power(n, p10, p01, 0.025, a.reps, 100 + i), 4)}
    pairs = {"both K-exp2": ((0.6, 0.0), (0.5, 0.0)), "both half": ((0.3, 0.0), (0.25, 0.0)),
             "A half, B null-like (0.05/0.05)": ((0.3, 0.0), (0.05, 0.05))}
    for i, (name, (s1, s2)) in enumerate(pairs.items()):
        h1, h2 = holm_joint(n, s1, s2, a.reps, 900 + i)
        out["holm_joint"][name] = {"A-b-9": s1, "B-b-9": s2, "P_reject_H1": round(h1, 4),
                                   "P_reject_H2": round(h2, 4)}
    # minimum b with c = 0 that rejects at each level
    out["min_b_rejecting_with_c0"] = {str(al): min(b for b in range(1, n + 1) if p_sign(b, 0) <= al)
                                      for al in (0.025, 0.05)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
