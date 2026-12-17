"""FORMAL R1 / R3 analysis (pre-specified in the frozen protocols' analysis_plan) and integrity checks.

usage: python analyze_formal_r1r3.py EXP [EXP ...]      EXP in R1A R1B R3
outputs (write-once): expfam/results/formal_r1r3_20261207/analysis/<exp>_*.csv / .json
Written and committed BEFORE any research fit; tested on synthetic per_fit tables (test_analyze_formal_r1r3.py).
Integrity: manifest coverage, status, non-finite values, NPZ SHA-256, independent recomputation of the Z RMSE from
the NPZ with regenerated data (a different code path from the runner).
R3 reads the R1A regime-I fits for the cells listed in formal_r1r3_design.r3_reuse_map (same jobs, not refitted).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_r1r3 as rr3  # noqa: E402

r3d = rr3.r3d
OUT = rr3.OUT
AN = OUT / "analysis"
B = 10_000
RNG_SEED = 20261208


# ------------------------------------------------------------------------------------------------ stats
def tci(x) -> tuple[float, float]:
    from scipy import stats
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def bci(x) -> tuple[float, float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    m = x[np.random.default_rng(RNG_SEED).integers(0, len(x), (B, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = 1.959963984540054
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(c - h), float(c + h)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    from scipy import stats
    n = b + c
    return 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))


def slope(x, y) -> dict:
    """OLS slope of y on x with a t 95% CI (descriptive)."""
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = stats.linregress(x, y)
    h = stats.t.ppf(0.975, len(x) - 2) * r.stderr
    return {"slope": float(r.slope), "slope_lo": float(r.slope - h), "slope_hi": float(r.slope + h),
            "intercept": float(r.intercept), "n": int(len(x))}


def paired(piv: pd.DataFrame, a: str, b: str) -> dict | None:
    if a not in piv or b not in piv:
        return None
    diff = (piv[a] - piv[b]).dropna().to_numpy()
    if len(diff) == 0:
        return None
    lo, hi = tci(diff)
    blo, bhi = bci(diff)
    return {"contrast": f"{a} - {b}", "n_datasets": len(diff), "mean": float(diff.mean()),
            "sd": float(diff.std(ddof=1)) if len(diff) > 1 else float("nan"), "t_lo": lo, "t_hi": hi,
            "boot_lo": blo, "boot_hi": bhi, "n_neg": int((diff < 0).sum()), "n_pos": int((diff > 0).sum())}


def write_new(path: Path, rows) -> None:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", newline="", encoding="utf-8") as f:
        df.to_csv(f, index=False, lineterminator="\n")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ integrity
def integrity(exp: str) -> tuple[pd.DataFrame, dict]:
    rdir = OUT / exp.lower() / "run"
    df = pd.read_csv(rdir / "per_fit.csv")
    man = {j["fit_id"]: j for j in r3d.manifest(exp)}
    ids = df.fit_id.tolist()
    ok = df[df.status == "OK"]
    rep = {"exp": exp, "rows": len(df), "planned": len(man), "missing": sorted(set(man) - set(ids)),
           "duplicates": sorted({i for i in ids if ids.count(i) > 1}), "extra": sorted(set(ids) - set(man)),
           "status": df.status.value_counts().to_dict(),
           "failures": df.loc[df.status != "OK", ["fit_id", "failure_reason"]].to_dict("records")}
    num = ok.select_dtypes("number")
    rep["nonfinite_cells_in_ok_rows"] = int((~np.isfinite(num.to_numpy(float)) & num.notna().to_numpy()).sum())
    bad = [r.fit_id for r in ok.itertuples()
           if not (rdir / "states" / r.state_file).exists() or sha(rdir / "states" / r.state_file) != r.state_sha256]
    rep["npz_checked"], rep["npz_hash_mismatch"] = len(ok), bad

    def proc(zh, zt):
        zh, zt = zh - zh.mean(0), zt - zt.mean(0)
        u, _, vt = np.linalg.svd(zh.T @ zt)
        return float(np.sqrt(np.mean((zh @ (u @ vt) - zt) ** 2)))
    diffs = []
    for r in ok.itertuples():
        if int(r.k) != int(r.k_true):
            continue
        z = np.load(rdir / "states" / r.state_file)
        diffs.append(abs(proc(z["Z_samples"].mean(axis=2), r3d.latent(int(r.k_true), int(r.rep))["Z"])
                         - float(r.rmse_c_mean)))
    rep["recompute_rmse_n"] = len(diffs)
    rep["recompute_rmse_max_abs_diff"] = float(max(diffs)) if diffs else None
    rep["mstep_q_decreases_total"] = int(df.mstep_q_decreases.fillna(0).sum())
    rep["fits_with_q_decrease"] = int((df.mstep_q_decreases.fillna(0) > 0).sum())
    rep["per_fit_sha256"] = sha(rdir / "per_fit.csv")
    rep["protocol_sha256"] = sha(OUT / exp.lower() / "protocol" / "protocol.json")
    return df, rep


def _ds(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dataset_id"] = "KT" + df.k_true.astype(int).astype(str) + "-r" + df.rep.astype(int).astype(str)
    return df


# ------------------------------------------------------------------------------------------------ R1A
def analyze_r1a(df: pd.DataFrame, info: pd.DataFrame, an: Path) -> dict:
    ok = _ds(df[df.status == "OK"])
    info = info.copy()
    info["arm_x"] = info.xset
    pred = info.groupby(["regime", "k_true", "rep", "xset"]).pred_rmse.mean()
    rows, con, trend = [], [], []
    per = ok.groupby(["regime", "k_true", "rep", "dataset_id", "arm"]).agg(
        rmse=("rmse_c_mean", "mean"), spread=("rmse_c_mean", lambda v: float(v.max() - v.min())),
        runtime=("runtime_s", "mean"), qdec=("mstep_q_decreases", "sum")).reset_index()
    per["xset"] = per.arm.map(lambda a: "none" if a == "YO" else a.split("-")[0])
    per["pred"] = [pred.get((r.regime, r.k_true, r.rep, r.xset), np.nan) for r in per.itertuples()]
    per["gap"] = per.rmse - per.pred
    for (reg, k, arm), g in per.groupby(["regime", "k_true", "arm"]):
        lo, hi = tci(g.rmse)
        rows.append({"regime": reg, "k_true": k, "arm": arm, "n_datasets": len(g), "mean": g.rmse.mean(),
                     "t_lo": lo, "t_hi": hi, "pred_mean": g.pred.mean(), "gap_mean": g.gap.mean(),
                     "init_spread_mean": g.spread.mean(), "init_spread_max": g.spread.max(),
                     "runtime_mean_s": g.runtime.mean(), "q_decreases": int(g.qdec.sum())})
    for (reg, k), g in per.groupby(["regime", "k_true"]):
        piv = g.pivot(index="dataset_id", columns="arm", values="rmse")
        for a, b in (("P-FG", "P-COR"), ("M-FG", "M-COR"), ("YO", "P-COR"), ("YO", "M-COR"), ("M-COR", "P-COR")):
            c = paired(piv, a, b)
            if c:
                con.append({"regime": reg, "k_true": k, **c})
    for (reg, arm), g in per.groupby(["regime", "arm"]):
        if g.k_true.nunique() < 3:
            continue
        trend.append({"regime": reg, "arm": arm, "y": "rmse", **slope(g.k_true, g.rmse)})
        if g.gap.notna().all():
            trend.append({"regime": reg, "arm": arm, "y": "observed - predicted", **slope(g.k_true, g.gap)})
    # regime T vs I (same Z, U, uniforms)
    ti = []
    wide = per.pivot_table(index=["k_true", "rep", "arm"], columns="regime", values="rmse")
    if {"I", "T"} <= set(wide.columns):
        for (k, arm), g in wide.dropna().groupby(level=["k_true", "arm"]):
            d = (g["T"] - g["I"]).to_numpy()
            lo, hi = tci(d)
            ti.append({"k_true": k, "arm": arm, "contrast": "T - I", "n_datasets": len(d), "mean": float(d.mean()),
                       "t_lo": lo, "t_hi": hi, "n_neg": int((d < 0).sum()), "n_pos": int((d > 0).sum())})
    write_new(an / "r1a_arm_summary.csv", rows)
    write_new(an / "r1a_contrasts.csv", con)
    write_new(an / "r1a_k_trend.csv", trend)
    write_new(an / "r1a_regime_T_vs_I.csv", ti)
    gaps = [t for t in trend if t["y"] == "observed - predicted" and t["regime"] == "I"]
    return {"gap_slope_ci_contains_0": {t["arm"]: bool(t["slope_lo"] <= 0 <= t["slope_hi"]) for t in gaps}}


# ------------------------------------------------------------------------------------------------ R1B
def select(g: pd.DataFrame, col: str, status: str | None = None) -> float:
    if status is not None and not (g[status] == "OK").all():
        return np.nan
    m = g.groupby("k")[col].mean()
    if m.isna().any():
        return np.nan
    best = m.min()
    return float(min(k for k, v in m.items() if v <= best + r3d.TIE_TOL))


def analyze_r1b(df: pd.DataFrame, an: Path) -> dict:
    ok = _ds(df[df.status == "OK"])
    sel = []
    for (reg, arm, kt, ds), g in ok.groupby(["regime", "arm", "k_true", "dataset_id"]):
        complete = set(g.k) == set(r3d.candidates(int(kt))) and (g.groupby("k").t.nunique() == 2).all()
        for it in (10, 20):
            for crit, col, st in (("C_Q", f"C_Q_{it}", None), ("C_Lap", f"C_Lap_{it}", f"C_Lap_status_{it}")):
                ks = select(g, col, st) if complete else np.nan
                m = g.groupby("k")[col].mean()
                row = {"regime": reg, "arm": arm, "k_true": kt, "dataset_id": ds, "iter": it, "criterion": crit,
                       "complete": bool(complete), "k_selected": ks,
                       "gap_plus1": m.get(kt + 1, np.nan) - m.get(kt, np.nan),
                       "gap_minus1": m.get(kt - 1, np.nan) - m.get(kt, np.nan)}
                for t in (0, 1):
                    row[f"sel_t{t}"] = select(g[g.t == t], col, st) if complete else np.nan
                sel.append(row)
    sel = pd.DataFrame(sel)
    sel["outcome"] = np.where(sel.k_selected.isna(), "incomplete",
                              np.where(sel.k_selected == sel.k_true, "correct",
                                       np.where(sel.k_selected < sel.k_true, "under", "over")))
    write_new(an / "r1b_selection.csv", sel)
    tab = []
    for key, g in sel.groupby(["regime", "arm", "criterion", "iter", "k_true"]):
        n = int((g.outcome != "incomplete").sum())
        c = int((g.outcome == "correct").sum())
        lo, hi = wilson(c, n)
        tab.append({**dict(zip(["regime", "arm", "criterion", "iter", "k_true"], key)), "n": n, "correct": c,
                    "under": int((g.outcome == "under").sum()), "over": int((g.outcome == "over").sum()),
                    "incomplete": int((g.outcome == "incomplete").sum()), "wilson_lo": lo, "wilson_hi": hi,
                    "gap_plus1_median": g.gap_plus1.median(), "gap_minus1_median": g.gap_minus1.median()})
    write_new(an / "r1b_selection_tally.csv", tab)
    # confirmatory comparisons: K_TRUE 2..9, regime I, iteration 20
    base = sel[(sel.regime == "I") & (sel.iter == 20) & (sel.k_true >= 2)]

    def correct(arm, crit):
        s = base[(base.arm == arm) & (base.criterion == crit) & (base.outcome != "incomplete")]
        return s.set_index("dataset_id").outcome.eq("correct")
    tests = []
    for name, a, b in (("C_Lap vs C_Q (P-COR)", correct("P-COR", "C_Lap"), correct("P-COR", "C_Q")),
                       ("P-COR vs P-FG (C_Q)", correct("P-COR", "C_Q"), correct("P-FG", "C_Q"))):
        both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        n10, n01 = int((both.a & ~both.b).sum()), int((~both.a & both.b).sum())
        tests.append({"comparison": name, "n_datasets": len(both), "a_correct": int(both.a.sum()),
                      "b_correct": int(both.b.sum()), "a_only": n10, "b_only": n01, "p_exact": mcnemar_exact(n10, n01)})
    ps = sorted(range(len(tests)), key=lambda i: tests[i]["p_exact"])
    run = 0.0
    for rank, i in enumerate(ps):
        run = max(run, min(1.0, tests[i]["p_exact"] * (len(tests) - rank)))
        tests[i]["p_holm"] = run
    write_new(an / "r1b_confirmatory_tests.csv", tests)
    agree = sel.pivot_table(index=["regime", "arm", "k_true", "dataset_id", "criterion"], columns="iter",
                            values="k_selected").dropna()
    return {"tests": tests, "iter10_vs_20_same_selection": float((agree[10] == agree[20]).mean()) if len(agree) else None}


# ------------------------------------------------------------------------------------------------ R3
def analyze_r3(df: pd.DataFrame, r1a: pd.DataFrame, info: pd.DataFrame, an: Path) -> dict:
    reuse = r3d.r3_reuse_map()
    inv = {v: k for k, v in reuse.items()}
    add = r1a[r1a.fit_id.isin(inv)].copy()
    add["fit_id"] = add.fit_id.map(inv)
    add["mode"], add["d"] = "A", r3d.D_R1
    ok = _ds(pd.concat([df, add], ignore_index=True))
    ok = ok[ok.status == "OK"]
    yo = ok[ok.arm == "YO"]
    ok = ok[ok.arm != "YO"]
    # mode B at d = 15 equals mode A at d = 15 (same data): duplicate the P / M rows for the B curves
    dup = ok[(ok["mode"] == "A") & (ok.d == r3d.D_R1) & ok.xset.isin(["P", "M"])].copy()
    dup["mode"] = "B"
    ok = pd.concat([ok, dup], ignore_index=True)
    per = ok.groupby(["mode", "d", "k_true", "rep", "dataset_id", "arm"]).agg(
        rmse=("rmse_c_mean", "mean"), spread=("rmse_c_mean", lambda v: float(v.max() - v.min())),
        runtime=("runtime_s", "median")).reset_index()
    yo_ds = yo.groupby(["k_true", "dataset_id"]).rmse_c_mean.mean()
    rows, con, trend, steps = [], [], [], []
    for (mode, d, k, arm), g in per.groupby(["mode", "d", "k_true", "arm"]):
        lo, hi = tci(g.rmse)
        rows.append({"mode": mode, "d": d, "k_true": k, "arm": arm, "n_datasets": len(g), "mean": g.rmse.mean(),
                     "t_lo": lo, "t_hi": hi, "init_spread_mean": g.spread.mean(), "runtime_median_s": g.runtime.median(),
                     "d_lt_k": bool(d < k)})
    for (mode, d, k), g in per.groupby(["mode", "d", "k_true"]):
        piv = g.pivot(index="dataset_id", columns="arm", values="rmse")
        piv["YO"] = yo_ds.xs(k, level="k_true").reindex(piv.index) if k in yo_ds.index.get_level_values(0) else np.nan
        for a, b in (("B-FG", "B-COR"), ("P-FG", "P-COR"), ("M-FG", "M-COR"), ("YO", "G-COR"), ("YO", "B-COR"),
                     ("YO", "P-COR"), ("YO", "M-COR"), ("M-COR", "P-COR")):
            c = paired(piv, a, b)
            if c:
                con.append({"mode": mode, "d": d, "k_true": k, **c})
    for (mode, k, arm), g in per.groupby(["mode", "k_true", "arm"]):
        if g.d.nunique() >= 3:
            trend.append({"mode": mode, "k_true": k, "arm": arm, "x": "log d", **slope(np.log(g.d), g.rmse)})
        piv = g.pivot(index="dataset_id", columns="d", values="rmse")
        ds_ = sorted(piv.columns)
        for a, b in zip(ds_[1:], ds_[:-1]):
            c = paired(piv.rename(columns=str), str(a), str(b))
            if c:
                steps.append({"mode": mode, "k_true": k, "arm": arm, **c})
    ab = []
    wide = per.pivot_table(index=["d", "k_true", "arm", "dataset_id"], columns="mode", values="rmse").dropna()
    if {"A", "B"} <= set(wide.columns):
        for (d, k, arm), g in wide.groupby(level=["d", "k_true", "arm"]):
            if d == r3d.D_R1:
                continue
            dd = (g["A"] - g["B"]).to_numpy()
            lo, hi = tci(dd)
            ab.append({"d": d, "k_true": k, "arm": arm, "contrast": "A - B", "n_datasets": len(dd),
                       "mean": float(dd.mean()), "t_lo": lo, "t_hi": hi, "n_neg": int((dd < 0).sum()),
                       "n_pos": int((dd > 0).sum())})
    write_new(an / "r3_arm_summary.csv", rows)
    write_new(an / "r3_contrasts.csv", con)
    write_new(an / "r3_d_trend.csv", trend)
    write_new(an / "r3_d_steps.csv", steps)
    write_new(an / "r3_mode_A_vs_B.csv", ab)
    return {"n_reused_r1a_rows": int(len(add)), "cells": len(rows)}


def main(argv: list[str]) -> None:
    AN.mkdir(parents=True, exist_ok=True)
    for exp in argv:
        df, rep = integrity(exp)
        info = pd.read_csv(OUT / exp.lower() / "protocol" / "information_pre_fit.csv")
        if exp == "R1A":
            rep["analysis"] = analyze_r1a(df, info, AN)
        elif exp == "R1B":
            rep["analysis"] = analyze_r1b(df, AN)
        else:
            rep["analysis"] = analyze_r3(df, pd.read_csv(OUT / "r1a" / "run" / "per_fit.csv"), info, AN)
        with open(AN / f"{exp.lower()}_integrity.json", "x") as f:
            json.dump(rep, f, indent=1, default=str)
        print(exp, json.dumps({k: v for k, v in rep.items() if k != "failures"}, default=str)[:1500])


if __name__ == "__main__":
    main(sys.argv[1:])
