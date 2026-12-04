"""Derive analysis/paired_per_dataset_float.csv from the frozen FAIR-X analysis output (no fit is run).

The frozen file analysis/paired_per_dataset.csv stores the columns D, comp and cor as ``np.float64(<repr>)`` strings
(the runner wrote ``repr`` of a numpy scalar).  That file is kept unchanged.  This script writes a new, write-once
file with the same rows in the same order, D / comp / cor as plain floats, plus two bookkeeping columns:

* source_row   - 1-based data-row number in the frozen file (the frozen file lists every dataset twice per
                 comparator x budget x metric block: once for its K_TRUE cell and once for the pooled series cell)
* cell_scope   - "k_true" for the first pass, "pooled" for the second

Checks (the script stops without writing if any fails):
1. 1,440 data rows, the same header as the frozen file, no empty field, every key (source_row) unique, and the
   row sequence equals the one implied by the frozen design (3 comparators x 2 budgets x 3 metrics x 80 rows).
2. Every ``np.float64(x)`` string parses to float(x) and repr() of the result gives back x exactly (lossless).
3. The values equal an independent recomputation from the primary run/per_fit.csv, bit for bit
   (D = mean_t RMSE(comp) - mean_t RMSE(COR); means over the two inits with numpy.mean, as in the runner).

usage: python derive_fair_x_per_dataset_float.py expfam/results/fair_x_comparison_20261204
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np

WRAP = re.compile(r"^np\.float64\((.+)\)$")
COMPS, BUDGETS, METRICS = ("GS", "GC", "GR"), (10, 40), ("rmse_c_mean", "rmse_u_mean", "rmse_c_last")
SERIES, K_TRUES, REPS = ("PB", "BB"), (3, 7), range(10)
N_ROWS = 1440


def parse(s: str) -> float:
    m = WRAP.match(s)
    inner = m.group(1) if m else s
    v = float(inner)
    if repr(v) != inner:
        raise SystemExit(f"lossy parse: {s!r}")
    return v


def expected_sequence():
    for comp in COMPS:
        for budget in BUDGETS:
            for metric in METRICS:
                for scope, groups in (("k_true", [(s, (kt,)) for s in SERIES for kt in K_TRUES]),
                                      ("pooled", [(s, K_TRUES) for s in SERIES])):
                    for s, kts in groups:
                        for did in sorted(f"FX-{s}-KT{kt}-r{r}" for kt in kts for r in REPS):
                            yield comp, budget, metric, scope, did


def main(res: Path) -> None:
    src, out = res / "analysis" / "paired_per_dataset.csv", res / "analysis" / "paired_per_dataset_float.csv"
    with open(src, newline="") as f:
        reader = csv.DictReader(f)
        header, rows = list(reader.fieldnames or []), list(reader)
    if len(rows) != N_ROWS:
        raise SystemExit(f"expected {N_ROWS} rows, found {len(rows)}")
    if any(v in ("", None) for r in rows for v in r.values()) or any(None in r for r in rows):
        raise SystemExit("empty field or misaligned row")
    seq = list(expected_sequence())
    for i, (r, (comp, budget, metric, _scope, did)) in enumerate(zip(rows, seq)):
        if (r["comparator"], int(r["budget"]), r["metric"], r["dataset_id"]) != (comp, budget, metric, did):
            raise SystemExit(f"row {i + 1} does not follow the frozen design order")

    with open(res / "run" / "per_fit.csv", newline="") as f:
        prim = {(r["dataset_id"], r["arm"], r["t"], int(r["num_iter"])): r for r in csv.DictReader(f)}
    if any(r["status"] != "OK" for r in prim.values()):
        raise SystemExit("primary file has non-OK fits; recheck the INCOMPLETE handling")

    new_rows, n_bit = [], 0
    for i, (r, (_c, _b, _m, scope, _d)) in enumerate(zip(rows, seq)):
        d = {k: r[k] for k in header}
        for k in ("D", "comp", "cor", "D_t0", "D_t1"):
            d[k] = parse(r[k])
        a = [float(prim[(r["dataset_id"], r["comparator"], t, int(r["budget"]))][r["metric"]]) for t in ("0", "1")]
        c = [float(prim[(r["dataset_id"], "COR", t, int(r["budget"]))][r["metric"]]) for t in ("0", "1")]
        vc, vo = float(np.mean(a)), float(np.mean(c))
        recomputed = dict(comp=vc, cor=vo, D=vc - vo, D_t0=a[0] - c[0], D_t1=a[1] - c[1])
        bad = [k for k, v in recomputed.items() if v != d[k]]
        if bad:
            raise SystemExit(f"row {i + 1}: not bit-identical to the recomputation from per_fit.csv: {bad}")
        n_bit += 1
        d.update(source_row=i + 1, cell_scope=scope)
        new_rows.append(d)
    # the k_true and pooled passes of one dataset must carry identical values
    by = {}
    for d in new_rows:
        key = (d["comparator"], d["budget"], d["metric"], d["dataset_id"])
        by.setdefault(key, []).append(tuple(d[k] for k in ("D", "comp", "cor", "D_t0", "D_t1")))
    if any(len(v) != 2 or v[0] != v[1] for v in by.values()):
        raise SystemExit("k_true and pooled passes disagree")

    fields = ["source_row", "cell_scope"] + header
    with open(out, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for d in new_rows:
            w.writerow({k: (repr(d[k]) if isinstance(d[k], float) else d[k]) for k in fields})
    print(f"wrote {out} ({len(new_rows)} rows; {n_bit} rows bit-identical to per_fit.csv recomputation; "
          f"{len(by)} distinct dataset keys, each listed twice)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
