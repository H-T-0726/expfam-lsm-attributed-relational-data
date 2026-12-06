"""Derived (non-frozen) outputs that correct the inverted RMSE `reading` labels of the frozen MUX analyses and
add dataset-level t intervals.  The frozen files are read only; nothing in them is changed.

Why: the frozen run_mux_comparison.reading(lo, hi) returns "first-arm better" when lo > 0.  For RMSE contrasts
(lower is better) D = RMSE(first) - RMSE(second) > 0 means the SECOND arm is better, so every RMSE label is
inverted.  held-out log-score rows (higher is better) are labelled correctly.  The numbers are correct.

This script does NOT import the frozen runner or analyze_mux_all.py.  From the primary run/per_fit.csv and
run/heldout.csv it recomputes, per contrast and cell: per-dataset paired differences (inits averaged), mean,
median, count, arm means, ratio, the percentile bootstrap (same algorithm and seed as the frozen runner:
numpy default_rng(20_261_206).choice, B = 10 000) and a two-sided 95% t interval over datasets.  It then
checks every numeric column against the frozen paired_summary.csv and writes

    <exp>/analysis_derived/paired_summary_reading_corrected.csv   frozen rows + corrected label + t interval
    <exp>/analysis_derived/verification.json                     max abs differences, label changes
    combined_analysis_derived/contrasts_with_t_intervals.csv     P1, P2, P1+P2, P3 (primary + held-out)

usage: python derive_mux_reading_corrected.py RESULTS_DIR      (write-once output directories)
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

BOOT_B, BOOT_SEED = 10_000, 20_261_206
HIGHER_BETTER = {"heldout_logscore"}


def read(p: Path) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write(p: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def boot(d: np.ndarray, seed: int = BOOT_SEED) -> tuple[float, float]:
    m = np.random.default_rng(seed).choice(d, size=(BOOT_B, len(d)), replace=True).mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def t_ci(d: np.ndarray) -> tuple[float, float]:
    se = d.std(ddof=1) / np.sqrt(len(d))
    q = stats.t.ppf(0.975, len(d) - 1)
    return float(d.mean() - q * se), float(d.mean() + q * se)


def label(metric: str, lo: float, hi: float, first: str, second: str) -> str:
    """Correct direction: lower RMSE is better, higher log score is better."""
    if lo > 0:
        return f"{first} better" if metric in HIGHER_BETTER else f"{second} better"
    if hi < 0:
        return f"{second} better" if metric in HIGHER_BETTER else f"{first} better"
    return "no clear difference"


def per_dataset(rows: list[dict], first: str, second: str, metric: str, sel) -> tuple[np.ndarray, np.ndarray]:
    v = defaultdict(list)
    for r in rows:
        if r["status"] != "OK":
            raise SystemExit(f"non-OK row {r['fit_id']}: the frozen pairing rule would need re-implementation")
        if sel(r) and r[metric] != "":
            v[(r["_ds"], r["arm"])].append(float(r[metric]))
    ds = sorted({k[0] for k in v})
    a = np.array([np.mean(v[(d, first)]) for d in ds if (d, first) in v and (d, second) in v])
    b = np.array([np.mean(v[(d, second)]) for d in ds if (d, first) in v and (d, second) in v])
    return a, b


def summarise(a, b, metric, first, second) -> dict:
    D = a - b
    lo, hi = boot(D)
    tl, th = t_ci(D)
    return dict(n=len(D), mean_first=a.mean(), mean_second=b.mean(), mean_D=D.mean(), median_D=float(np.median(D)),
                ratio=a.mean() / b.mean(), count_D_pos=int((D > 0).sum()), boot_lo=lo, boot_hi=hi, t_lo=tl, t_hi=th,
                reading_boot=label(metric, lo, hi, first, second), reading_t=label(metric, tl, th, first, second))


def load(res: Path, sub: str, tag: str) -> tuple[list[dict], list[dict]]:
    main, held = read(res / sub / "run" / "per_fit.csv"), read(res / sub / "run" / "heldout.csv")
    for r in main + held:
        r["_ds"] = f"{tag}:{r['dataset_id']}"
    return main, held


def correct_frozen(res: Path, sub: str, tag: str) -> None:
    out = res / sub / "analysis_derived"
    out.mkdir(exist_ok=False)
    main, held = load(res, sub, tag)
    frozen = read(res / sub / "analysis" / "paired_summary.csv")
    rows, maxdiff, changed = [], defaultdict(float), 0
    for fr in frozen:
        first, second = fr["contrast"].split("-")
        metric = fr["metric"]
        src = held if metric in HIGHER_BETTER else main
        kt = fr["k_true"]
        a, b = per_dataset(src, first, second, metric,
                           lambda r: r["series"] == fr["series"] and (kt == "pooled" or r["k_true"] == kt))
        s = summarise(a, b, metric, first, second)
        for fk, sk in (("mean_D", "mean_D"), ("median_D", "median_D"), ("mean_first", "mean_first"),
                       ("mean_second", "mean_second"), ("ratio", "ratio"), ("ci_lo", "boot_lo"), ("ci_hi", "boot_hi")):
            maxdiff[fk] = max(maxdiff[fk], abs(float(fr[fk]) - s[sk]))
        maxdiff["n"] = max(maxdiff["n"], abs(int(fr["n"]) - s["n"]))
        maxdiff["count_D_pos"] = max(maxdiff["count_D_pos"], abs(int(fr["count_D_pos"]) - s["count_D_pos"]))
        corrected = label(metric, float(fr["ci_lo"]), float(fr["ci_hi"]), first, second)
        generic = {"first-arm better": f"{first} better", "second-arm better": f"{second} better"}.get(
            fr["reading"], fr["reading"])
        changed += generic != corrected
        rows.append(dict(fr, frozen_reading=fr["reading"], corrected_reading=corrected,
                         label_changed=generic != corrected, t_lo=s["t_lo"], t_hi=s["t_hi"],
                         reading_t=s["reading_t"]))
        rows[-1].pop("reading")
    write(out / "paired_summary_reading_corrected.csv", rows)
    ver = {"source": f"{sub}/analysis/paired_summary.csv (frozen, unchanged)", "rows": len(rows),
           "labels_changed": changed, "max_abs_diff_vs_frozen": dict(maxdiff),
           "numbers_identical": all(v == 0 for v in maxdiff.values()),
           "note": "only the label changes; every numeric column is copied from the frozen file and was "
                   "independently recomputed from run/per_fit.csv and run/heldout.csv (max_abs_diff_vs_frozen)"}
    with open(out / "verification.json", "x") as f:
        json.dump(ver, f, indent=2)
    print(sub, json.dumps(ver))


def combined_t(res: Path) -> None:
    out = res / "combined_analysis_derived"
    out.mkdir(exist_ok=False)
    p1, h1 = load(res, "mux", "P1")
    p2, h2 = load(res, "mux_r2", "P2")
    p3, h3 = load(res, "mux_het", "P3")
    sets = {"P1": (p1, h1), "P2": (p2, h2), "P1+P2": (p1 + p2, h1 + h2)}
    rows = []
    for ph, (m, h) in sets.items():
        for series in ("PB", "BB"):
            for kt in ("3", "7", "pooled"):
                sel = (lambda r, s=series, k=kt: r["series"] == s and (k == "pooled" or r["k_true"] == k))
                for first, second in (("D", "B"), ("A", "B"), ("C", "D"), ("R", "B"), ("R", "D"), ("C", "A")):
                    rows.append(dict(phase=ph, series=series, k_true=kt, first=first, second=second, metric="rmse_c_mean",
                                     **summarise(*per_dataset(m, first, second, "rmse_c_mean", sel), "rmse_c_mean",
                                                 first, second)))
                rows.append(dict(phase=ph, series=series, k_true=kt, first="B", second="D", metric="heldout_logscore",
                                 **summarise(*per_dataset(h, "B", "D", "heldout_logscore", sel), "heldout_logscore",
                                             "B", "D")))
    for kt in ("3", "7", "pooled"):
        sel = (lambda r, k=kt: k == "pooled" or r["k_true"] == k)
        for first, second in (("M3", "M1"), ("M2", "M1"), ("M4", "M1"), ("M3", "M2")):
            rows.append(dict(phase="P3", series="HX", k_true=kt, first=first, second=second, metric="rmse_c_mean",
                             **summarise(*per_dataset(p3, first, second, "rmse_c_mean", sel), "rmse_c_mean", first, second)))
        rows.append(dict(phase="P3", series="HX", k_true=kt, first="M1", second="M3", metric="heldout_logscore",
                         **summarise(*per_dataset(h3, "M1", "M3", "heldout_logscore", sel), "heldout_logscore",
                                     "M1", "M3")))
    for r in rows:
        r["boot_and_t_agree"] = r["reading_boot"] == r["reading_t"]
    write(out / "contrasts_with_t_intervals.csv", rows)
    dis = [f"{r['phase']} {r['series']} K{r['k_true']} {r['first']}-{r['second']} {r['metric']}: boot={r['reading_boot']} "
           f"t={r['reading_t']}" for r in rows if not r["boot_and_t_agree"]]
    with open(out / "README.txt", "x", encoding="utf-8") as f:
        f.write("Derived by tools/research_audit/derive_mux_reading_corrected.py from the primary run CSVs.\n"
                "Bootstrap: percentile, B=10000, seed 20261206 (dataset level; n=5 per K cell, 10 pooled, 20 for P1+P2).\n"
                "t interval: two-sided 95%, df = n-1, dataset level.  With n=5 the percentile bootstrap is known to be\n"
                "too narrow; K-specific cells should be read with the t interval.\n"
                f"Rows where the bootstrap and t readings disagree ({len(dis)}):\n" + "\n".join(dis) + "\n")
    print("combined rows", len(rows), "boot/t disagreements", len(dis))
    for d in dis:
        print("  ", d)


if __name__ == "__main__":
    res = Path(sys.argv[1])
    correct_frozen(res, "mux", "P1")
    correct_frozen(res, "mux_r2", "P2")
    combined_t(res)
