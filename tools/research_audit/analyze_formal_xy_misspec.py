"""Pre-specified analysis of FORMAL XY-MISSPEC (2 x 2: X family x Y family; A, B, C existing, D new).

Run through `python tools/research_audit/run_formal_xy_misspec.py analyze` (verifies the frozen protocol first).
Reads only the per_fit.csv files; no estimation.  Writes expfam/results/formal_xy_misspec_20261218/analysis/
(write-once): per_fit_cells.csv, per_dataset.csv, descriptive.csv, contrasts.csv, excluded.csv, integrity.json.
Unit = dataset: the 2 inits are averaged within a dataset first.  Raw likelihoods are never compared across cells.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_xy_misspec as rx  # noqa: E402
import run_formal_y_misspec as ym  # noqa: E402

ADIR = rx.OUT / "analysis"
CELLS = ("A", "B", "C", "D")
CONTRASTS = {"D-A": {"D": 1, "A": -1}, "B-A": {"B": 1, "A": -1}, "C-A": {"C": 1, "A": -1},
             "D-B": {"D": 1, "B": -1}, "D-C": {"D": 1, "C": -1},
             "interaction D-B-C+A": {"D": 1, "B": -1, "C": -1, "A": 1}}
PRIMARY = "D-A"
BOOT_B, BOOT_SEED = 10000, 20261218
T975 = {4: 2.776445, 5: 2.570582, 6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
        11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450, 16: 2.119905, 17: 2.109816,
        18: 2.100922, 19: 2.093024}
SERIES_LABEL = {"YM-P": "true Y Poisson (A2 condition P, 80 % training pairs)",
                "YM-B": "true Y Bernoulli (R1 regime I, all pairs)"}
EXTRA = ("w_hat", "w0_hat", "sigma_y_hat", "mstep_q_decreases", "runtime_s")


def _rows(path: Path) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["fit_id"]: r for r in csv.DictReader(f)}


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def summarize(values: list[float], rng: np.random.Generator) -> dict:
    n = len(values)
    out = {"n_datasets": n}
    if n == 0:
        return out
    m = mean(values)
    sd = stdev(values) if n > 1 else float("nan")
    out.update(mean=m, sd=sd, median=median(values), min=min(values), max=max(values),
               n_pos=sum(v > 0 for v in values), n_neg=sum(v < 0 for v in values), n_zero=sum(v == 0 for v in values))
    if n > 1:
        h = T975.get(n - 1, 1.959964) * sd / math.sqrt(n)
        out.update(t_ci_low=m - h, t_ci_high=m + h)
        arr = np.asarray(values, float)
        bs = arr[rng.integers(0, n, size=(BOOT_B, n))].mean(axis=1)
        out.update(boot_ci_low=float(np.quantile(bs, 0.025)), boot_ci_high=float(np.quantile(bs, 0.975)))
    return out


def collect() -> tuple[list[dict], dict]:
    a_rows = {s: ym.correct_rows(s) for s in ym.CORRECT}
    c_rows = rx._rows(rx.C_PER_FIT)
    d_rows = _rows(rx.RUN / "per_fit.csv")
    fits, problems = [], []
    for j in rx.XY.manifest():
        ids = {"A": j["correct_fit_id"], "B": j["b_fit_id"], "C": j["c_fit_id"], "D": j["fit_id"]}
        src = {"A": a_rows[j["sub"]], "B": a_rows[j["sub"]], "C": c_rows, "D": d_rows}
        hashes = set()
        for cell in CELLS:
            r = src[cell].get(ids[cell])
            rec = {"sub": j["sub"], "k_true": j["k_true"], "rep": j["rep"], "t": j["t"], "data_seed": j["data_seed"],
                   "cell": cell, "fit_id": ids[cell], "status": "MISSING" if r is None else r["status"],
                   "failure_reason": "" if r is None else r.get("failure_reason", ""),
                   "rmse_c_mean": "" if r is None else r.get("rmse_c_mean", ""),
                   "init_seed": "" if r is None else r.get("init_seed", ""),
                   "mc_seed": "" if r is None else r.get("mc_seed", "")}
            for e in EXTRA:
                rec[e] = "" if r is None else r.get(e, "")
            if r is not None:
                hashes.add((r.get("x_hash"), r.get("y_hash")))
                for key in ("init_seed", "mc_seed", "data_seed"):
                    if str(r.get(key)) != str(j[key]):
                        problems.append((ids[cell], key))
            fits.append(rec)
        if len(hashes) > 1:
            problems.append((j["fit_id"], "x/y hash differ across cells"))
    return fits, {"seed_or_hash_problems": problems}


def main() -> None:
    ADIR.mkdir(parents=True, exist_ok=False)
    fits, integ = collect()
    rm = rx.rm
    rm.write_csv_new(ADIR / "per_fit_cells.csv", fits, list(fits[0]))
    by_ds: dict = {}
    for r in fits:
        by_ds.setdefault((r["sub"], r["k_true"], r["rep"]), []).append(r)
    per_ds, excluded = [], []
    for (sub, k, rep), rs in sorted(by_ds.items()):
        ok = {(r["cell"], r["t"]) for r in rs if r["status"] == "OK" and math.isfinite(_f(r["rmse_c_mean"]))}
        need = {(c, t) for c in CELLS for t in rx.XY.INITS}
        if ok != need:
            excluded.append({"sub": sub, "k_true": k, "rep": rep, "missing_cell_init": ";".join(
                f"{c}-t{t}" for c, t in sorted(need - ok)),
                "reasons": " | ".join(f"{r['cell']}-t{r['t']}: {r['status']} {r['failure_reason']}"[:200]
                                      for r in rs if (r["cell"], r["t"]) in need - ok)})
            continue
        rec = {"sub": sub, "k_true": k, "rep": rep}
        for c in CELLS:
            v = [_f(r["rmse_c_mean"]) for r in rs if r["cell"] == c]
            rec[c] = mean(v)
            rec[f"{c}_init_spread"] = abs(v[0] - v[1])
        for name, wts in CONTRASTS.items():
            rec[name] = sum(w * rec[c] for c, w in wts.items())
        per_ds.append(rec)
    rm.write_csv_new(ADIR / "per_dataset.csv", per_ds, list(per_ds[0]) if per_ds else ["sub"])
    rm.write_csv_new(ADIR / "excluded.csv", excluded, ["sub", "k_true", "rep", "missing_cell_init", "reasons"])
    rng = np.random.default_rng(BOOT_SEED)
    desc, cons = [], []
    groups = [(s, k) for s in ("YM-B", "YM-P") for k in rx.XY.K_LIST] + [(s, "pooled") for s in ("YM-B", "YM-P")]
    for sub, k in groups:
        rows = [r for r in per_ds if r["sub"] == sub and (k == "pooled" or r["k_true"] == k)]
        nfail = {c: sum(1 for r in fits if r["sub"] == sub and (k == "pooled" or r["k_true"] == k)
                        and r["cell"] == c and r["status"] != "OK") for c in CELLS}
        for c in CELLS:
            s = summarize([r[c] for r in rows], rng)
            s.pop("n_pos", None), s.pop("n_neg", None), s.pop("n_zero", None)
            s.pop("t_ci_low", None), s.pop("t_ci_high", None), s.pop("boot_ci_low", None), s.pop("boot_ci_high", None)
            desc.append({"sub": sub, "series": SERIES_LABEL[sub], "k_true": k, "cell": c, "failed_fits": nfail[c],
                         **s, "mean_init_spread": mean(r[f"{c}_init_spread"] for r in rows) if rows else ""})
        for name in CONTRASTS:
            cons.append({"sub": sub, "series": SERIES_LABEL[sub], "k_true": k, "contrast": name,
                         "primary": name == PRIMARY, "ratio_of_means": (
                             mean(r[name.split("-")[0][-1] if name != "interaction D-B-C+A" else "D"] for r in rows)
                             / mean(r["A"] for r in rows) if rows and name.endswith("-A") else ""),
                         **summarize([r[name] for r in rows], rng)})
    rm.write_csv_new(ADIR / "descriptive.csv", desc, list(dict.fromkeys(k for r in desc for k in r)))
    rm.write_csv_new(ADIR / "contrasts.csv", cons, list(dict.fromkeys(k for r in cons for k in r)))
    integ.update(n_fit_records=len(fits), n_datasets=len(by_ds), n_complete=len(per_ds), n_excluded=len(excluded),
                 failed_by_cell={c: sum(1 for r in fits if r["cell"] == c and r["status"] != "OK") for c in CELLS},
                 bootstrap={"B": BOOT_B, "seed": BOOT_SEED}, ci_note="descriptive t and bootstrap 95% CIs over "
                 "datasets; inits averaged first; not a confirmatory test", plan=rx.ANALYSIS_PLAN)
    with open(ADIR / "integrity.json", "x") as f:
        json.dump(integ, f, indent=2, default=str)
    for r in cons:
        if r["k_true"] != "pooled":
            print(r["sub"], r["k_true"], r["contrast"], f"{r.get('mean', float('nan')):+.6f}",
                  f"[{r.get('t_ci_low', float('nan')):+.4f}, {r.get('t_ci_high', float('nan')):+.4f}]",
                  f"+{r.get('n_pos')}/-{r.get('n_neg')}")


if __name__ == "__main__":
    raise SystemExit("run through: python tools/research_audit/run_formal_xy_misspec.py analyze")
