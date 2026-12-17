"""Pre-specified analysis of FORMAL R2-K / R3-K protocol v4 (written and tested on fake fits BEFORE any research fit).

usage: python analyze_formal_r2k_r3k_v4.py   (or run_formal_r2k_r3k_v4.py analyze)
The frozen v3 analysis functions of analyze_formal_r2k_r3k (load, selection, tally, _compare, comparisons, truncation,
q1, information_relation, runtime, twins) are used UNCHANGED.  Differences (PLAN_V4):
  * PAIRS without d = 5: n075 / n300 vs n150 and n300 vs n075 (unpaired); A-d60 vs A-d15, B-d60 vs B-d15, A-d60 vs
    B-d60 (paired); C_Lap vs C_Q within each cell (paired);
  * the planned set (integrity: missing / extra / duplicates) is the v4 manifest;
  * f_rank_diagnostics.csv: per new OK fit and state (10, 20, 40), the singular values of F-hat (d x K), condition number
    and numerical rank (numpy default tolerance); diagnostic only, never changes a selection.
outputs: formal_r2k_r3k_20261211/analysis/*.csv, integrity.json (write-once)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_formal_r1r3 as a1  # noqa: E402
import analyze_formal_r2k_r3k as ak  # noqa: E402

DROP = "d05"
PAIRS_V4 = [p for p in ak.PAIRS if DROP not in p[0] and DROP not in p[1]]
PLAN_V4 = {
    "pairs_v4": [list(p) for p in PAIRS_V4],
    "planned_set_v4": "integrity (missing / extra / duplicates) against the v4 manifest (1,600 fits)",
    "f_rank_diagnostic": "per new OK fit and state 10 / 20 / 40: singular values of F-hat, s_min / s_max, numerical "
                         "rank (numpy matrix_rank default tolerance); counts of fits with rank < K_fit per cell; "
                         "diagnostic only (selection unchanged)",
    "reading_rules_v4": "(R2-K) n changes the observed relations, the per-node relation information (w fixed), the "
                        "global-parameter sample size and log n together: results are 'at fixed density and (w0, w)', "
                        "never 'at fixed information'.  (R3-K) mode A vs B separates per-column and total X "
                        "information; better Z recovery (R3 twins) is not assumed to imply better K selection.  "
                        "Non-significant differences are not equivalence.",
}


def v4_manifest() -> list[dict]:
    import run_formal_r2k_r3k_v4 as v4
    return v4.jobs()


def comparisons(sel: pd.DataFrame) -> pd.DataFrame:
    old = ak.PAIRS
    ak.PAIRS = PAIRS_V4
    try:
        return ak.comparisons(sel)
    finally:
        ak.PAIRS = old


def integrity(new: pd.DataFrame, planned: set, states: Path, per_fit: Path, proto_path: Path) -> dict:
    ids = new.fit_id.tolist()
    ok = new[new.status == "OK"]
    return {"rows": len(new), "planned": len(planned), "missing": sorted(planned - set(ids)),
            "duplicates": sorted({i for i in ids if ids.count(i) > 1}), "extra": sorted(set(ids) - planned),
            "status": new.status.value_counts().to_dict(),
            "failures": new.loc[new.status != "OK", ["fit_id", "failure_reason"]].to_dict("records"),
            "npz_hash_mismatch": [r.fit_id for r in ok.itertuples() if not (states / r.state_file).exists()
                                  or a1.sha(states / r.state_file) != r.state_sha256] if states.exists()
            else "no states dir",
            "clap_status_40": new.get("C_Lap_status_40", pd.Series(dtype=str)).value_counts().to_dict(),
            "mstep_q_decreases_total": int(pd.to_numeric(new.mstep_q_decreases, errors="coerce").fillna(0).sum()),
            "peak_mem_mb_max": float(new.peak_mem_mb.max()) if "peak_mem_mb" in new else None,
            "per_fit_sha256_lf": ak.run.sha_lf(per_fit) if per_fit.exists() else None,
            "protocol_sha256": a1.sha(proto_path) if proto_path.exists() else None}


def f_rank_rows(new: pd.DataFrame, states: Path) -> pd.DataFrame:
    rows = []
    for r in new[new.status == "OK"].itertuples():
        p = states / str(r.state_file)
        if not p.exists():
            rows.append({"fit_id": r.fit_id, "state": "", "status": "npz_missing"})
            continue
        z = np.load(p)
        for s, key in ((10, "F_10"), (20, "F_20"), (40, "F")):
            if key not in z:
                continue
            F = np.asarray(z[key], float)
            sv = np.linalg.svd(F, compute_uv=False)
            rk_ = int(np.linalg.matrix_rank(F))
            rows.append({"fit_id": r.fit_id, "exp": r.exp, "mode": r.mode, "n": int(r.n), "d": int(r.d),
                         "k_true": int(r.k_true), "k": int(r.k), "state": s, "status": "ok",
                         "s_min": float(sv.min()), "s_max": float(sv.max()),
                         "s_ratio": float(sv.min() / sv.max()) if sv.max() > 0 else np.nan,
                         "numerical_rank": rk_, "rank_deficient": rk_ < int(r.k)})
    return pd.DataFrame(rows)


def f_rank_summary(fr: pd.DataFrame) -> pd.DataFrame:
    if fr.empty or "state" not in fr or not (fr.status == "ok").any():
        return pd.DataFrame()
    g = fr[fr.status == "ok"].copy()
    g["mode"] = g["mode"].fillna("").astype(str).replace("nan", "")
    return (g.groupby(["exp", "mode", "n", "d", "k_true", "k", "state"])
            .agg(fits=("fit_id", "size"), rank_deficient=("rank_deficient", "sum"), s_ratio_min=("s_ratio", "min"),
                 s_ratio_median=("s_ratio", "median")).reset_index())


def main() -> None:
    import run_formal_r2k_r3k_v4 as v4
    proto_path = v4.PDIR / "protocol.json"
    proto = json.loads(proto_path.read_text())
    bad = ak.run.verify_frozen(proto, v4.PDIR)
    if bad:
        raise SystemExit(f"refused: differs from protocol_v4 {bad}")
    AN = ak.AN
    AN.mkdir(parents=True, exist_ok=True)
    df = ak.load()                    # new per_fit + the R1B v2 baseline via reuse_map (identical in v2 / v3 / v4)
    new = df[df.exp.isin(["R2K", "R3K"]) & ~df.fit_id.isin(ak.D.reuse_map())]
    planned = {j["fit_id"] for j in v4.jobs()}
    states, per_fit = ak.OUT / "run" / "states", ak.OUT / "run" / "per_fit.csv"
    rep = integrity(new, planned, states, per_fit, proto_path)
    rep["verified_against_protocol_v4"] = {"protocol_sha256": a1.sha(proto_path), "problems": []}
    sel = ak.selection(df)
    tab = ak.tally(sel)
    a1.write_new(AN / "selection.csv", sel)
    a1.write_new(AN / "selection_tally.csv", tab)
    a1.write_new(AN / "comparisons.csv", comparisons(sel))
    a1.write_new(AN / "truncation.csv", ak.truncation(sel))
    a1.write_new(AN / "information_relation.csv",
                 ak.information_relation(sel, pd.read_csv(v4.PDIR / "information_pre_fit.csv")))
    a1.write_new(AN / "runtime.csv", ak.runtime(df))
    fr = f_rank_rows(new, states)
    a1.write_new(AN / "f_rank_diagnostics.csv", fr)
    a1.write_new(AN / "f_rank_summary.csv", f_rank_summary(fr))
    rep["f_rank_deficient_fits_state40"] = int(fr[(fr.get("state") == 40) & (fr.get("rank_deficient") == True)]  # noqa
                                               .shape[0]) if not fr.empty and "rank_deficient" in fr else 0
    rep["q1_reading_rule"] = ak.q1(tab)
    rep["r3_twins"] = ak.twins(df)
    with open(AN / "integrity.json", "x") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != "failures"}, default=str)[:3000])


if __name__ == "__main__":
    main()
