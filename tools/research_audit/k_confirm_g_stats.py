"""Pre-specified statistics of confirmation experiment G (used by analyze_k_confirm_g.py).

All functions are pure. The independent audit re-implements them separately (stdlib only).

Paired 2x2 table per primary cell (unit = dataset, R = 30; the 2 inits are averaged inside the
selection rule and never counted as replicates):

                 C_Q correct   C_Q not correct
  v2 correct          a              b
  v2 not correct      c              d

INCOMPLETE counts as "not correct" for that criterion in the primary analysis.

* exact one-sided McNemar test of H1: P(v2 correct, C_Q not) > P(C_Q correct, v2 not):
  conditional on m = b + c discordant datasets, b ~ Binomial(m, 1/2) under H0;
  p = P(Binomial(m, 1/2) >= b); m = 0 -> p = 1.
* Holm step-down over the fixed primary family (familywise alpha 0.05).
* paired difference of correct rates  delta = (b - c) / n, 95 % CI by Newcombe (1998)
  method 10 (Wilson score limits for each margin combined with the phi correlation).
* single rates: Clopper-Pearson exact 95 % interval.
"""
from __future__ import annotations

import math

from scipy.stats import beta

Z95 = 1.959963984540054


def mcnemar_one_sided_exact(b: int, c: int) -> float:
    m = b + c
    if m == 0:
        return 1.0
    return sum(math.comb(m, i) for i in range(b, m + 1)) / 2 ** m


def holm(pvals: dict, alpha: float = 0.05) -> dict:
    """{name: p} -> {name: {"p": p, "p_holm": adjusted p, "reject": bool}}."""
    order = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(order)
    out, running, still = {}, 0.0, True
    for i, k in enumerate(order):
        adj = min(1.0, (m - i) * pvals[k])
        running = max(running, adj)
        rej = still and pvals[k] <= alpha / (m - i)
        still = rej
        out[k] = {"p": pvals[k], "p_holm": running, "reject": rej}
    return out


def wilson(x: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = x / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, cen - half), min(1.0, cen + half))


def newcombe_paired_diff(a: int, b: int, c: int, d: int, z: float = Z95) -> dict:
    """CI for p1 - p2, p1 = (a+b)/n (v2 correct), p2 = (a+c)/n (C_Q correct); method 10."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / math.sqrt(den) if den > 0 else 0.0
    delta = p1 - p2
    lo = delta - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = delta + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return {"delta": delta, "lo": max(-1.0, lo), "hi": min(1.0, hi), "phi": phi}


def wilson_cc(x: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Continuity-corrected Wilson score interval (Newcombe 1998, single proportion method 4)."""
    p = x / n
    lo = 0.0 if x == 0 else (2 * n * p + z * z - 1
                             - z * math.sqrt(z * z - 2 - 1 / n + 4 * p * (n * (1 - p) + 1))) / (2 * (n + z * z))
    hi = 1.0 if x == n else (2 * n * p + z * z + 1
                             + z * math.sqrt(z * z + 2 - 1 / n + 4 * p * (n * (1 - p) - 1))) / (2 * (n + z * z))
    return (max(0.0, lo), min(1.0, hi))


def newcombe_paired_diff_cc(a: int, b: int, c: int, d: int, z: float = Z95) -> dict:
    """Newcombe (1998) method 11 (continuity corrected): conservative SENSITIVITY interval.

    Same combination as method 10 with continuity-corrected Wilson limits and
    phi* = max(ad - bc - n/2, 0) / sqrt(efgh) if ad > bc, else (ad - bc) / sqrt(efgh).
    """
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson_cc(a + b, n, z)
    l2, u2 = wilson_cc(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    phi = 0.0 if den == 0 else (max(num - n / 2, 0.0) if num > 0 else num) / math.sqrt(den)
    delta = p1 - p2
    lo = delta - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = delta + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return {"delta": delta, "lo": max(-1.0, lo), "hi": min(1.0, hi), "phi": phi}


def clopper_pearson(x: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    a = (1 - conf) / 2
    lo = 0.0 if x == 0 else float(beta.ppf(a, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a, x + 1, n - x))
    return (lo, hi)


def one_sided_upper(x: int, n: int, conf: float = 0.95) -> float:
    return 1.0 if x == n else float(beta.ppf(conf, x + 1, n - x))


def paired_table(pairs) -> dict:
    """pairs: iterable of (v2_correct: bool, q_correct: bool) -> {a, b, c, d}."""
    t = {"a": 0, "b": 0, "c": 0, "d": 0}
    for v, q in pairs:
        t["a" if v and q else "b" if v else "c" if q else "d"] += 1
    return t
