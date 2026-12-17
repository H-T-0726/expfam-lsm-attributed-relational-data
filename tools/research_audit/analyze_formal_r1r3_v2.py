"""Analysis additions registered by the pre-execution audit (2026-12-08), BEFORE any research fit.

usage: python analyze_formal_r1r3_v2.py R1B2 | R3S
  R1B2  analysis of R1B protocol v2 (states 10 / 20 / 40, primary 40) incl. the truncation analysis and the
        comparison of the K = K_TRUE fits with their R1A twins (if R1A has run)
  R3S   supplementary R3 outputs: d trends restricted to d >= K_TRUE, and the list of stress cells
        (the v1 R3 analysis, analyze_formal_r1r3.py, is unchanged and still runs as frozen)
analyze_formal_r1r3.py (v1) is not modified; its helpers are reused.  Outputs are write-once under analysis/.
Tested on synthetic tables (test_formal_r1b_v2.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_formal_r1r3 as a1  # noqa: E402
import run_formal_r1b_v2 as rb2  # noqa: E402

r3d, v2 = a1.r3d, rb2.v2
AN = a1.AN
STRESS_CELLS = [  # fixed before any fit, from audit_20261208/generation_by_cell_family.csv
    {"mode": "A", "d": 5, "k_true": 7, "reason": "d < K_TRUE: rank F = 5, X informs 5 of 7 directions"},
    {"mode": "B", "d": 5, "k_true": 7, "reason": "d < K_TRUE and saturated Bernoulli columns in the mixed set "
                                                 "(loading norm 7.39; 54% of P(x = 1) outside [0.01, 0.99])"},
]


def _tests(base: pd.DataFrame) -> list[dict]:
    def correct(arm, crit):
        s = base[(base.arm == arm) & (base.criterion == crit) & (base.outcome != "incomplete")]
        return s.set_index("dataset_id").outcome.eq("correct")
    tests = []
    for name, x, y in (("C_Lap vs C_Q (P-COR)", correct("P-COR", "C_Lap"), correct("P-COR", "C_Q")),
                       ("P-COR vs P-FG (C_Q)", correct("P-COR", "C_Q"), correct("P-FG", "C_Q"))):
        both = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna().astype(bool)
        n10, n01 = int((both.a & ~both.b).sum()), int((~both.a & both.b).sum())
        tests.append({"comparison": name, "n_datasets": len(both), "a_correct": int(both.a.sum()),
                      "b_correct": int(both.b.sum()), "a_only": n10, "b_only": n01,
                      "p_exact": a1.mcnemar_exact(n10, n01)})
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p_exact"])
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, tests[i]["p_exact"] * (len(tests) - rank)))
        tests[i]["p_holm"] = run
    return tests


def analyze_r1b_v2(df: pd.DataFrame, an: Path, r1a: pd.DataFrame | None = None) -> dict:
    ok = a1._ds(df[df.status == "OK"])
    sel, cand = [], []
    for (reg, arm, kt, ds), g in ok.groupby(["regime", "arm", "k_true", "dataset_id"]):
        complete = set(g.k) == set(r3d.candidates(int(kt))) and (g.groupby("k").t.nunique() == 2).all()
        for crit in ("C_Q", "C_Lap"):
            means = {}
            for it in v2.STATES:
                col, st = f"{crit}_{it}", (f"C_Lap_status_{it}" if crit == "C_Lap" else None)
                m = g.groupby("k")[col].mean()
                means[it] = m
                ks = a1.select(g, col, st) if complete else np.nan
                other = m.drop(kt, errors="ignore")
                sel.append({"regime": reg, "arm": arm, "k_true": kt, "dataset_id": ds, "iter": it, "criterion": crit,
                            "complete": bool(complete), "k_selected": ks,
                            "gap_plus1": m.get(kt + 1, np.nan) - m.get(kt, np.nan),
                            "gap_minus1": m.get(kt - 1, np.nan) - m.get(kt, np.nan),
                            "margin": (other.min() - m.get(kt, np.nan)) if len(other) else np.nan,
                            "sel_t0": a1.select(g[g.t == 0], col, st) if complete else np.nan,
                            "sel_t1": a1.select(g[g.t == 1], col, st) if complete else np.nan})
            for k in means[v2.PRIMARY].index:
                cand.append({"regime": reg, "arm": arm, "k_true": kt, "dataset_id": ds, "criterion": crit,
                             "dk": int(k - kt), "change_10_to_40": means[40][k] - means[10][k],
                             "change_20_to_40": means[40][k] - means[20][k]})
    sel = pd.DataFrame(sel)
    sel["outcome"] = np.where(sel.k_selected.isna(), "incomplete",
                              np.where(sel.k_selected == sel.k_true, "correct",
                                       np.where(sel.k_selected < sel.k_true, "under", "over")))
    a1.write_new(an / "r1b2_selection.csv", sel)
    tab = []
    for key, g in sel.groupby(["regime", "arm", "criterion", "iter", "k_true"]):
        n, c = int((g.outcome != "incomplete").sum()), int((g.outcome == "correct").sum())
        lo, hi = a1.wilson(c, n)
        tab.append({**dict(zip(["regime", "arm", "criterion", "iter", "k_true"], key)), "n": n, "correct": c,
                    "under": int((g.outcome == "under").sum()), "over": int((g.outcome == "over").sum()),
                    "incomplete": int((g.outcome == "incomplete").sum()), "wilson_lo": lo, "wilson_hi": hi,
                    "gap_plus1_median": g.gap_plus1.median(), "gap_minus1_median": g.gap_minus1.median(),
                    "margin_median": g.margin.median(), "margin_min": g.margin.min()})
    a1.write_new(an / "r1b2_selection_tally.csv", tab)
    # truncation analysis
    wide = sel.pivot_table(index=["regime", "arm", "criterion", "k_true", "dataset_id"], columns="iter",
                           values="k_selected")
    marg = sel.pivot_table(index=["regime", "arm", "criterion", "k_true", "dataset_id"], columns="iter",
                           values="margin")
    trunc = []
    for key, g in wide.dropna().groupby(level=["regime", "arm", "criterion", "k_true"]):
        mg = marg.loc[g.index]
        trunc.append({**dict(zip(["regime", "arm", "criterion", "k_true"], key)), "n": len(g),
                      "changed_10_vs_40": int((g[10] != g[40]).sum()), "changed_20_vs_40": int((g[20] != g[40]).sum()),
                      "mean_shift_20_to_40": float((g[40] - g[20]).mean()),
                      "margin_change_20_to_40_median": float((mg[40] - mg[20]).median())})
    a1.write_new(an / "r1b2_truncation.csv", trunc)
    cand = pd.DataFrame(cand)
    a1.write_new(an / "r1b2_candidate_drift.csv",
                 cand.groupby(["regime", "arm", "criterion", "dk"])[["change_10_to_40", "change_20_to_40"]]
                 .agg(["mean", "median", "count"]).reset_index())
    tests = {}
    for it in v2.STATES:
        t = _tests(sel[(sel.regime == "I") & (sel.iter == it) & (sel.k_true >= 2)])
        for r in t:
            r["iter"] = it
            r["direction"] = int(np.sign(r["a_only"] - r["b_only"]))
        tests[it] = t
    rows = [r for it in v2.STATES for r in tests[it]]
    for r in rows:
        ref = next(x for x in tests[20] if x["comparison"] == r["comparison"])
        prim = next(x for x in tests[v2.PRIMARY] if x["comparison"] == r["comparison"])
        r["truncation_dependent"] = bool(ref["direction"] != prim["direction"]
                                         or (ref["p_holm"] < 0.05) != (prim["p_holm"] < 0.05))
    a1.write_new(an / "r1b2_confirmatory_tests.csv", rows)
    out = {"tests_primary": tests[v2.PRIMARY],
           "truncation_dependent": {r["comparison"]: r["truncation_dependent"] for r in tests[v2.PRIMARY]},
           "datasets_changed_20_vs_40": int(sum(t["changed_20_vs_40"] for t in trunc))}
    if r1a is not None:
        tw = v2.r1a_twin_map()
        a = ok[ok.fit_id.isin(tw)].set_index("fit_id")[f"rmse_c_mean_{v2.PRIMARY}"]
        b = r1a.set_index("fit_id").rmse_c_mean.reindex([tw[i] for i in a.index])
        d = np.abs(a.to_numpy(float) - b.to_numpy(float))
        out["r1a_twins_compared"] = int(np.isfinite(d).sum())
        out["r1a_twins_max_abs_diff_rmse"] = float(np.nanmax(d)) if np.isfinite(d).any() else None
    return out


def r3_supplement(df: pd.DataFrame, r1a: pd.DataFrame, an: Path) -> dict:
    reuse = r3d.r3_reuse_map()
    inv = {v: k for k, v in reuse.items()}
    add = r1a[r1a.fit_id.isin(inv)].copy()
    add["mode"], add["d"] = "A", r3d.D_R1
    ok = a1._ds(pd.concat([df, add], ignore_index=True))
    ok = ok[(ok.status == "OK") & (ok.arm != "YO")]
    dup = ok[(ok["mode"] == "A") & (ok.d == r3d.D_R1) & ok.xset.isin(["P", "M"])].copy()
    dup["mode"] = "B"
    ok = pd.concat([ok, dup], ignore_index=True)
    per = ok.groupby(["mode", "d", "k_true", "dataset_id", "arm"]).rmse_c_mean.mean().reset_index()
    rows = []
    for (mode, k, arm), g in per.groupby(["mode", "k_true", "arm"]):
        g2 = g[g.d >= k]
        if g2.d.nunique() >= 3:
            rows.append({"mode": mode, "k_true": k, "arm": arm, "x": "log d", "d_used": sorted(g2.d.unique().tolist()),
                         "excluded_d": sorted(set(g.d) - set(g2.d)), **a1.slope(np.log(g2.d), g2.rmse_c_mean)})
    a1.write_new(an / "r3_d_trend_d_ge_k.csv", rows)
    a1.write_new(an / "r3_stress_cells.csv", STRESS_CELLS)
    return {"trend_rows": len(rows), "stress_cells": len(STRESS_CELLS)}


def integrity_r1b_v2() -> tuple[pd.DataFrame, dict]:
    rdir = rb2.OUT / "run"
    df = pd.read_csv(rdir / "per_fit.csv")
    man = {j["fit_id"]: j for j in v2.manifest()}
    ids = df.fit_id.tolist()
    ok = df[df.status == "OK"]
    rep = {"exp": "R1B v2", "rows": len(df), "planned": len(man), "missing": sorted(set(man) - set(ids)),
           "duplicates": sorted({i for i in ids if ids.count(i) > 1}), "extra": sorted(set(ids) - set(man)),
           "status": df.status.value_counts().to_dict(),
           "failures": df.loc[df.status != "OK", ["fit_id", "failure_reason"]].to_dict("records"),
           "npz_hash_mismatch": [r.fit_id for r in ok.itertuples()
                                 if not (rdir / "states" / r.state_file).exists()
                                 or a1.sha(rdir / "states" / r.state_file) != r.state_sha256],
           "mstep_q_decreases_total": int(df.mstep_q_decreases.fillna(0).sum()),
           "per_fit_sha256": a1.sha(rdir / "per_fit.csv"),
           "protocol_sha256": a1.sha(rb2.OUT / "protocol" / "protocol.json")}
    return df, rep


def main(argv: list[str]) -> None:
    AN.mkdir(parents=True, exist_ok=True)
    r1a_path = a1.OUT / "r1a" / "run" / "per_fit.csv"
    for what in argv:
        if what == "R1B2":
            df, rep = integrity_r1b_v2()
            rep["analysis"] = analyze_r1b_v2(df, AN, pd.read_csv(r1a_path) if r1a_path.exists() else None)
            name = "r1b2_integrity.json"
        elif what == "R3S":
            rep = r3_supplement(pd.read_csv(a1.OUT / "r3" / "run" / "per_fit.csv"), pd.read_csv(r1a_path), AN)
            name = "r3_supplement.json"
        else:
            raise SystemExit(__doc__)
        with open(AN / name, "x") as f:
            json.dump(rep, f, indent=1, default=str)
        print(what, json.dumps({k: v for k, v in rep.items() if k != "failures"}, default=str)[:1500])


if __name__ == "__main__":
    main(sys.argv[1:])
