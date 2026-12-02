"""Final re-check of experiment G from the committed primary artifacts (commit 4fc4480).

Standard library only. Reads nothing outside the repository and writes only --out.
Re-derives, independently of analyze_k_confirm_g.py / audit_k_confirm_g_independent.py:
  * SHA256SUMS of the result directory, frozen-protocol SHA-256
  * completeness of the 2,400 fits (cells x 30 datasets x K 1..10 x 2 inits)
  * selection per dataset and criterion (mean over the 2 inits -> argmin, ties <= 1e-9 -> smaller K,
    INCOMPLETE if any of the 20 values is not OK)
  * paired tables, exact one-sided McNemar, Holm, Newcombe method 10 / 11, Clopper-Pearson
  * comparison with the committed primary.json / selection_by_dataset.csv / audit.json
  * v1 vs v2 numerical failures; the residual A-b-9 under-selections with their K=8 vs K=9 gaps
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

RES = Path("expfam/results/k_selection/k_confirmation_G_main_20261202")
PROTO = Path("reports/k_selection_confirmation_G_20261202/protocol_G_FROZEN.json")
FROZEN_TXT = Path("reports/k_selection_confirmation_G_20261202/FROZEN_SHA256_G.txt")
CELLS = {"G-A-b-9": 9, "G-B-b-9": 9, "G-A-b-3": 3, "G-A-a-9": 9}
Z = 1.959963984540054


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ---------------- statistics (own implementation)
def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else sum(math.comb(m, i) for i in range(b, m + 1)) / 2 ** m


def holm2(p):
    (k1, p1), (k2, p2) = sorted(p.items(), key=lambda kv: (kv[1], kv[0]))
    r1 = p1 <= 0.025
    r2 = r1 and p2 <= 0.05
    a1 = min(1.0, 2 * p1)
    a2 = max(a1, min(1.0, p2))
    return {k1: (a1, r1), k2: (a2, r2)}


def wilson(x, n, cc=False):
    p = x / n
    if not cc:
        den = 1 + Z * Z / n
        c = (p + Z * Z / (2 * n)) / den
        h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
        return max(0.0, c - h), min(1.0, c + h)
    lo = 0.0 if x == 0 else (2 * n * p + Z * Z - 1 - Z * math.sqrt(Z * Z - 2 - 1 / n + 4 * p * (n * (1 - p) + 1))) / (2 * (n + Z * Z))
    hi = 1.0 if x == n else (2 * n * p + Z * Z + 1 + Z * math.sqrt(Z * Z + 2 - 1 / n + 4 * p * (n * (1 - p) - 1))) / (2 * (n + Z * Z))
    return max(0.0, lo), min(1.0, hi)


def newcombe(a, b, c, d, cc=False):
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, cc)
    l2, u2 = wilson(a + c, n, cc)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    if den == 0:
        phi = 0.0
    elif cc:
        phi = (max(num - n / 2, 0.0) if num > 0 else num) / math.sqrt(den)
    else:
        phi = num / math.sqrt(den)
    dl = p1 - p2
    lo = dl - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = dl + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return dl, max(-1.0, lo), min(1.0, hi)


def betainc_cdf(x, a, b):
    """Regularized incomplete beta I_x(a, b) for integer a, b via the binomial sum."""
    n = a + b - 1
    return sum(math.comb(n, j) * x ** j * (1 - x) ** (n - j) for j in range(a, n + 1))


def cp(x, n, conf=0.95):
    al = (1 - conf) / 2

    def solve(f, target):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if f(mid) < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    # P(X >= x | p) = I_p(x, n-x+1) increasing in p
    lo = 0.0 if x == 0 else solve(lambda p: betainc_cdf(p, x, n - x + 1), al)
    hi = 1.0 if x == n else solve(lambda p: betainc_cdf(p, x + 1, n - x), 1 - al)
    return lo, hi


# ---------------- selection
def select(vals_by_k):
    """vals_by_k: {k: [v_t0, v_t1] or None} -> (K_hat or None, margin)."""
    if any(v is None for v in vals_by_k.values()):
        return None, None
    means = {k: sum(v) / len(v) for k, v in vals_by_k.items()}
    best = min(means.values())
    kh = min(k for k, v in means.items() if v <= best + 1e-9)
    rest = sorted(v for k, v in means.items() if k != kh)
    return kh, rest[0] - means[kh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, problems = {}, []

    # 1. checksums and protocol
    sums = [ln.split(" *", 1) for ln in (RES / "SHA256SUMS.txt").read_text().splitlines() if ln.strip()]
    bad = [p for h, p in sums if sha(RES / p) != h]
    out["sha256sums"] = {"n_files": len(sums), "mismatch": bad}
    frozen = FROZEN_TXT.read_text().split()[0]
    out["protocol_sha256"] = {"file": sha(PROTO), "recorded": frozen, "equal": sha(PROTO) == frozen}
    proto = json.loads(PROTO.read_text(encoding="utf-8"))
    out["protocol_status"] = proto.get("status")
    if bad or sha(PROTO) != frozen:
        problems.append("checksum/protocol")

    # 2. completeness
    recs = [json.loads(ln) for ln in (RES / "run/fits.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = [r["fit_id"] for r in recs]
    exp_ids = {f"{d}-k{k:02d}-t{t}" for c, kt in CELLS.items() for rep in range(30)
               for d in [f"G-{c.split('-')[1]}-{c.split('-')[2]}-KT{kt}-r{rep}"] for k in range(1, 11) for t in (0, 1)}
    summ = json.loads((RES / "run/run_summary.json").read_text())
    out["completeness"] = {
        "records": len(recs), "unique": len(set(ids)), "expected": len(exp_ids),
        "missing": len(exp_ids - set(ids)), "extra": len(set(ids) - exp_ids),
        "fit_status": dict(Counter(r["status"] for r in recs)),
        "v1_status": dict(Counter(r["v1_status"] for r in recs)),
        "v2_status": dict(Counter(r["v2_status"] for r in recs)),
        "G1_all": all(bool(r["G1_pass"]) for r in recs), "data_equal_all": all(bool(r["data_equal"]) for r in recs),
        "retry_replacement_rescue_nan": [sum(int(r[k]) for r in recs) for k in
                                         ("retry_count", "replacement_count", "seed_rescue_count", "nan_count")],
        "mstep_q_decreases": sum(int(r["mstep_q_decreases"]) for r in recs),
        "run_summary": {k: summ[k] for k in ("status", "stop_reason", "n_done", "protocol_sha256", "git_head",
                                             "manifest_sha256", "n_fit_failed", "n_v2_error")},
        "per_fit_sha256_matches_summary": sha(RES / "run/per_fit.csv") == summ["per_fit_sha256"],
    }
    if len(set(ids)) != 2400 or exp_ids != set(ids) or summ["status"] != "COMPLETE":
        problems.append("completeness")

    # 3. selection
    by = defaultdict(lambda: defaultdict(dict))
    meta = {}
    for r in recs:
        by[r["dataset_id"]][r["k"]][r["t"]] = r
        meta[r["dataset_id"]] = (r["cell"], r["k_true"])
    crit = {"Q": ("C_Q", None), "v1": ("v1_C_Lap", "v1_status"), "v2": ("v2_C_Lap", "v2_status")}
    sel = {}
    for d, ks in by.items():
        sel[d] = {}
        for name, (col, st) in crit.items():
            vals = {}
            for k, ts in ks.items():
                v = [fnum(ts[t][col]) if ts[t]["status"] == "OK" and (st is None or ts[t][st] == "OK") else None
                     for t in (0, 1)]
                vals[k] = None if None in v else v
            kh, mg = select(vals)
            kt = meta[d][1]
            oc = "INCOMPLETE" if kh is None else "exact" if kh == kt else "under" if kh < kt else "over"
            sel[d][name] = (kh, oc, mg)
    committed = {r["dataset_id"]: r for r in csv.DictReader(open(RES / "analysis/selection_by_dataset.csv", encoding="utf-8"))}
    mism = []
    for d, s in sel.items():
        for name in crit:
            c = committed[d]
            kh = None if c[f"K_hat_{name}"] in ("", "None") else int(c[f"K_hat_{name}"])
            if kh != s[name][0] or c[f"outcome_{name}"] != s[name][1]:
                mism.append((d, name))
    out["selection_mismatch_vs_committed"] = mism
    if mism:
        problems.append("selection")
    cells = {}
    for c in CELLS:
        ds = sorted((d for d in sel if meta[d][0] == c), key=lambda x: int(x.split("-r")[1]))
        cells[c] = {name: dict(Counter(sel[d][name][1] for d in ds)) for name in crit}
        cells[c]["K_hat"] = {name: dict(sorted(Counter(str(sel[d][name][0]) for d in ds).items())) for name in crit}
        cells[c]["n"] = len(ds)
    out["cells"] = cells

    # 4. primary statistics
    prim_c = json.loads((RES / "analysis/primary.json").read_text())
    p, tabs = {}, {}
    for c in ("G-A-b-9", "G-B-b-9"):
        t = Counter()
        for d in sel:
            if meta[d][0] != c:
                continue
            v, q = sel[d]["v2"][1] == "exact", sel[d]["Q"][1] == "exact"
            t["a" if v and q else "b" if v else "c" if q else "d"] += 1
        tabs[c] = {k: t[k] for k in "abcd"}
        p[c] = mcnemar(t["b"], t["c"])
    hol = holm2(p)
    prim = {}
    for c, t in tabs.items():
        n10 = newcombe(t["a"], t["b"], t["c"], t["d"])
        n11 = newcombe(t["a"], t["b"], t["c"], t["d"], cc=True)
        n = sum(t.values())
        prim[c] = {"table": t, "p_one_sided": p[c], "p_holm": hol[c][0], "reject_H0": hol[c][1],
                   "delta": n10[0], "newcombe10": n10[1:], "newcombe11": n11[1:],
                   "rate_v2": (t["a"] + t["b"]) / n, "cp_v2": cp(t["a"] + t["b"], n),
                   "rate_Q": (t["a"] + t["c"]) / n, "cp_Q": cp(t["a"] + t["c"], n)}
        cc = prim_c[c]
        agree = (cc["table"] == t and abs(cc["p_one_sided"] - p[c]) < 1e-15 and abs(cc["p_holm"] - hol[c][0]) < 1e-15
                 and cc["reject_holm"] == hol[c][1]
                 and all(abs(cc["diff_ci95_newcombe10"][k] - v) < 1e-12 for k, v in zip(("lo", "hi"), n10[1:]))
                 and all(abs(cc["diff_ci95_newcombe11_cc_sensitivity"][k] - v) < 1e-12 for k, v in zip(("lo", "hi"), n11[1:])))
        prim[c]["agrees_with_committed_primary_json"] = agree
        if not agree:
            problems.append(f"primary {c}")
    out["primary"] = prim

    # 5. controls and regime pairing (A-a-9 vs A-b-9, same Z/Q, 30 pairs)
    pair = {}
    for name in crit:
        t = Counter()
        for rep in range(30):
            ea = sel[f"G-A-a-KT9-r{rep}"][name][1] == "exact"
            eb = sel[f"G-A-b-KT9-r{rep}"][name][1] == "exact"
            t["both" if ea and eb else "a_only" if ea else "b_only" if eb else "neither"] += 1
        pair[name] = dict(t)
    out["regime_pairing_A9"] = pair
    out["over_selection_any_cell"] = {name: sum(sel[d][name][1] == "over" for d in sel) for name in crit}

    # 6. audit
    aud = json.loads((RES / "audit/audit.json").read_text())
    bkeys = {k: v for k, v in aud.items() if k.startswith("B")}
    out["audit"] = {"PASS": aud["PASS"], "B_items": sorted({k.split("_")[0] for k in bkeys}), "values": bkeys}
    if not aud["PASS"]:
        problems.append("audit")

    # 7. v1 vs v2 failures
    nf = [r for r in recs if r["v1_status"] != "OK"]
    out["v1_v2_failures"] = {
        "v1_not_ok_fits": len(nf), "v1_status": dict(Counter(r["v1_status"] for r in nf)),
        "v1_not_ok_by_cell_k": sorted(Counter((r["cell"], r["k"] - r["k_true"]) for r in nf).items()),
        "v1_not_ok_v2_ok": sum(r["v2_status"] == "OK" for r in nf),
        "v1_incomplete_datasets": sorted(d for d in sel if sel[d]["v1"][1] == "INCOMPLETE"),
        "v1_incomplete_to_v2": dict(Counter(sel[d]["v2"][1] for d in sel if sel[d]["v1"][1] == "INCOMPLETE")),
        "v1_complete_but_v2_changed_khat": sum(1 for d in sel if sel[d]["v1"][0] is not None and sel[d]["v1"][0] != sel[d]["v2"][0]),
        "v2_mode_different": sum(r["mode_relation"] == "DIFFERENT" for r in recs),
    }

    # 8. residual A-b-9 under-selections
    resid = []
    for d in sel:
        if meta[d][0] == "G-A-b-9" and sel[d]["v2"][1] != "exact":
            m = {k: sum(float(by[d][k][t]["v2_C_Lap"]) for t in (0, 1)) / 2 for k in by[d]}
            per_t = {t: min(by[d], key=lambda k: float(by[d][k][t]["v2_C_Lap"])) for t in (0, 1)}
            fl = {k: [(bool(by[d][k][t]["flag_multimodal"]), by[d][k][t]["mode_relation"]) for t in (0, 1)] for k in (8, 9)}
            resid.append({"dataset": d, "K_hat_v2": sel[d]["v2"][0], "K_hat_per_init": per_t, "K_hat_Q": sel[d]["Q"][0],
                          "K_hat_v1": sel[d]["v1"][0],
                          "C_Lap_mean_K8": m[8], "C_Lap_mean_K9": m[9], "gap_K9_minus_K8": m[9] - m[8],
                          "flags_K8_K9": fl})
    out["residual_under_A_b_9"] = sorted(resid, key=lambda x: x["dataset"])
    out["problems"] = problems
    out["PASS"] = not problems
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("sha256sums", "protocol_sha256", "completeness", "selection_mismatch_vs_committed",
                                           "cells", "primary", "regime_pairing_A9", "over_selection_any_cell",
                                           "v1_v2_failures", "residual_under_A_b_9", "problems", "PASS")},
                     indent=1, default=str))
    print("audit PASS", out["audit"]["PASS"], out["audit"]["B_items"])


if __name__ == "__main__":
    main()
