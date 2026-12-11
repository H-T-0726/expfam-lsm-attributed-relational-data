"""Pre-specified analysis of FORMAL R2-K / R3-K (written and tested on synthetic tables BEFORE any research fit).

usage: python analyze_formal_r2k_r3k.py
inputs : formal_r2k_r3k_20261211/run/per_fit.csv (new fits), the 400 R1B v2 fits listed in protocol/reuse_map.csv
         (baseline n 150 / d 15, read for R2-K and both R3-K modes), protocol/information_pre_fit.csv, R3 per_fit.csv
         (twins, reproducibility only)
outputs: formal_r2k_r3k_20261211/analysis/*.csv, integrity.json (write-once)
Plan: run_formal_r2k_r3k.ANALYSIS_PLAN (frozen in protocol.json).  Unit = dataset; inits averaged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_formal_r1r3 as a1  # noqa: E402
import run_formal_r2k_r3k as run  # noqa: E402

D, r3d = run.D, run.r3d
OUT = run.OUT
AN = OUT / "analysis"
KEYS = ["exp", "mode", "n", "d"]
CELL = KEYS + ["k_true"]


def cond_label(exp, mode, n, d) -> str:
    return f"n{int(n):03d}" if exp == "R2K" else f"{mode}-d{int(d):02d}"


# ------------------------------------------------------------------------------------------------ load
def load() -> pd.DataFrame:
    new = pd.read_csv(OUT / "run" / "per_fit.csv")
    base = pd.read_csv(run.R1B2 / "run" / "per_fit.csv")
    rmap = pd.read_csv(OUT / "protocol" / "reuse_map.csv")
    virt = {j["fit_id"]: j for j in D.baseline_jobs()}
    b = base.set_index("fit_id")
    rows = []
    for v, src in zip(rmap.virtual_fit_id, rmap.r1b_v2_fit_id):
        r = b.loc[src].to_dict()
        j = virt[v]
        r.update(fit_id=v, source_fit_id=src, exp=j["exp"], mode=j["mode"], n=j["n"], d=j["d"])
        rows.append(r)
    new["source_fit_id"] = new.fit_id
    return pd.concat([new, pd.DataFrame(rows)], ignore_index=True)


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["mode"] = df["mode"].fillna("").astype(str).replace("nan", "")
    for c in ("n", "d", "k_true", "rep", "k", "t"):
        df[c] = df[c].astype(int)
    df["cond"] = [cond_label(*x) for x in zip(df.exp, df["mode"], df.n, df.d)]
    df["dataset_id"] = "KT" + df.k_true.astype(str) + "-r" + df.rep.astype(str)
    return df


# ------------------------------------------------------------------------------------------------ selection
def selection(df: pd.DataFrame) -> pd.DataFrame:
    df = _norm(df)
    out = []
    for key, g in df.groupby(CELL + ["cond", "dataset_id"]):
        exp, mode, n, d, kt, cond, ds = key
        cands = set(r3d.candidates(kt))
        ok = g[g.status == "OK"]
        complete = (set(ok.k) == cands and len(g) == 2 * len(cands)
                    and (ok.groupby("k").t.nunique() == 2).all())
        lo, hi = min(cands), max(cands)
        for crit in ("C_Q", "C_Lap"):
            for it in D.STATES:
                col = f"{crit}_{it}"
                st = f"C_Lap_status_{it}" if crit == "C_Lap" else None
                ks = a1.select(ok, col, st) if complete else np.nan
                m = ok.groupby("k")[col].mean() if complete else pd.Series(dtype=float)
                other = m.drop(kt, errors="ignore")
                rec = {"exp": exp, "mode": mode, "n": n, "d": d, "k_true": kt, "cond": cond, "dataset_id": ds,
                       "criterion": crit, "iter": it, "complete": bool(complete), "k_selected": ks,
                       "rank_deficient": D.rank_deficient(d, kt),
                       "gap_minus1": m.get(kt - 1, np.nan) - m.get(kt, np.nan),
                       "gap_plus1": m.get(kt + 1, np.nan) - m.get(kt, np.nan),
                       "margin": (other.min() - m.get(kt, np.nan)) if len(other) else np.nan,
                       "sel_t0": a1.select(ok[ok.t == 0], col, st) if complete else np.nan,
                       "sel_t1": a1.select(ok[ok.t == 1], col, st) if complete else np.nan,
                       "lower_end": lo, "upper_end": hi}
                out.append(rec)
    sel = pd.DataFrame(out)
    sel["outcome"] = np.where(sel.k_selected.isna(), "incomplete",
                              np.where(sel.k_selected == sel.k_true, "correct",
                                       np.where(sel.k_selected < sel.k_true, "under", "over")))
    sel["abs_err"] = (sel.k_selected - sel.k_true).abs()
    sel["edge_hit"] = ((sel.k_selected == sel.upper_end) | ((sel.k_selected == sel.lower_end) & (sel.lower_end > 1)))
    sel["natural_lower_bound"] = (sel.k_selected == 1)
    for c in ("gap_minus1", "gap_plus1", "margin"):
        sel[c + "_per_n"] = sel[c] / sel.n
    sel["init_agree"] = np.where(sel.sel_t0.isna() | sel.sel_t1.isna(), np.nan,
                                 (sel.sel_t0 == sel.sel_t1).astype(float))
    return sel


def tally(sel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in sel.groupby(CELL + ["cond", "criterion", "iter"]):
        v = g[g.outcome != "incomplete"]
        n, c = len(v), int((v.outcome == "correct").sum())
        lo, hi = a1.wilson(c, n)
        rows.append({**dict(zip(CELL + ["cond", "criterion", "iter"], key)), "n_datasets": n,
                     "rank_deficient": bool(g.rank_deficient.iloc[0]), "correct": c,
                     "under": int((v.outcome == "under").sum()), "over": int((v.outcome == "over").sum()),
                     "incomplete": int((g.outcome == "incomplete").sum()), "correct_rate": c / n if n else np.nan,
                     "wilson_lo": lo, "wilson_hi": hi, "abs_err_mean": v.abs_err.mean(), "abs_err_max": v.abs_err.max(),
                     "edge_hits": int(v.edge_hit.sum()), "at_k1": int(v.natural_lower_bound.sum()),
                     "gap_minus1_median": v.gap_minus1.median(), "gap_plus1_median": v.gap_plus1.median(),
                     "gap_minus1_per_n_median": v.gap_minus1_per_n.median(),
                     "gap_plus1_per_n_median": v.gap_plus1_per_n.median(),
                     "margin_median": v.margin.median(), "margin_min": v.margin.min(),
                     "margin_per_n_median": v.margin_per_n.median(),
                     "init_agree": int(v.init_agree.sum()),
                     "t0_correct": int((v.sel_t0 == v.k_true).sum()), "t1_correct": int((v.sel_t1 == v.k_true).sum()),
                     "mean_selected": v.k_selected.mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ comparisons
def newcombe(c1, n1, c2, n2) -> tuple[float, float]:
    p1, p2 = c1 / n1, c2 / n2
    l1, u1 = a1.wilson(c1, n1)
    l2, u2 = a1.wilson(c2, n2)
    dd = p1 - p2
    return float(dd - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)), float(dd + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def _fisher(a, n1, b, n2) -> float:
    from scipy.stats import fisher_exact
    return float(fisher_exact([[a, n1 - a], [b, n2 - b]])[1])


PAIRS = ([("n075", "n150", "unpaired"), ("n300", "n150", "unpaired"), ("n300", "n075", "unpaired")]
         + [(f"{m}-d{d:02d}", f"{m}-d15", "paired") for m in D.MODES for d in D.NEW_D]
         + [(f"A-d{d:02d}", f"B-d{d:02d}", "paired") for d in D.NEW_D])


def comparisons(sel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    s = sel[sel.outcome != "incomplete"]
    idx = s.set_index(["cond", "k_true", "criterion", "iter", "dataset_id"]).sort_index()
    for a, b, pairing in PAIRS:
        for kt in D.K_LIST:
            for crit in ("C_Q", "C_Lap"):
                for it in D.STATES:
                    try:
                        A = idx.loc[(a, kt, crit, it)]
                        B = idx.loc[(b, kt, crit, it)]
                    except KeyError:
                        continue
                    r = {"comparison": f"{a} vs {b}", "pairing": pairing, "k_true": kt, "criterion": crit,
                         "iter": it, "rank_deficient": bool(A.rank_deficient.any() or B.rank_deficient.any())}
                    if pairing == "paired":
                        j = A[["outcome"]].join(B[["outcome"]], lsuffix="_a", rsuffix="_b", how="inner")
                        ca, cb = j.outcome_a.eq("correct"), j.outcome_b.eq("correct")
                        n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                        r.update(n_a=len(j), n_b=len(j), a_correct=int(ca.sum()), b_correct=int(cb.sum()),
                                 a_under=int(j.outcome_a.eq("under").sum()), b_under=int(j.outcome_b.eq("under").sum()),
                                 a_over=int(j.outcome_a.eq("over").sum()), b_over=int(j.outcome_b.eq("over").sum()),
                                 a_only_correct=n10, b_only_correct=n01, p_descriptive=a1.mcnemar_exact(n10, n01),
                                 test="exact McNemar (descriptive)")
                    else:
                        na, nb = len(A), len(B)
                        ca, cb = int(A.outcome.eq("correct").sum()), int(B.outcome.eq("correct").sum())
                        lo, hi = newcombe(ca, na, cb, nb)
                        r.update(n_a=na, n_b=nb, a_correct=ca, b_correct=cb, a_under=int(A.outcome.eq("under").sum()),
                                 b_under=int(B.outcome.eq("under").sum()), a_over=int(A.outcome.eq("over").sum()),
                                 b_over=int(B.outcome.eq("over").sum()), diff_correct_rate=ca / na - cb / nb,
                                 newcombe_lo=lo, newcombe_hi=hi, p_descriptive=_fisher(ca, na, cb, nb),
                                 test="Fisher exact (descriptive)")
                    rows.append(r)
    # C_Lap vs C_Q within each cell (paired)
    for (cond, kt, it), g in s.groupby(["cond", "k_true", "iter"]):
        q = g[g.criterion == "C_Q"].set_index("dataset_id").outcome
        lp = g[g.criterion == "C_Lap"].set_index("dataset_id").outcome
        j = pd.concat([lp, q], axis=1, keys=["a", "b"]).dropna()
        ca, cb = j.a.eq("correct"), j.b.eq("correct")
        n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        rows.append({"comparison": f"C_Lap vs C_Q @ {cond}", "pairing": "paired", "k_true": kt, "criterion": "both",
                     "iter": it, "rank_deficient": bool(g.rank_deficient.any()), "n_a": len(j), "n_b": len(j),
                     "a_correct": int(ca.sum()), "b_correct": int(cb.sum()), "a_under": int(j.a.eq("under").sum()),
                     "b_under": int(j.b.eq("under").sum()), "a_over": int(j.a.eq("over").sum()),
                     "b_over": int(j.b.eq("over").sum()), "a_only_correct": n10, "b_only_correct": n01,
                     "p_descriptive": a1.mcnemar_exact(n10, n01), "test": "exact McNemar (descriptive)"})
    return pd.DataFrame(rows)


def truncation(sel: pd.DataFrame) -> pd.DataFrame:
    w = sel.pivot_table(index=["cond", "k_true", "criterion", "dataset_id"], columns="iter", values="k_selected")
    rows = []
    for key, g in w.dropna().groupby(level=["cond", "k_true", "criterion"]):
        rows.append({**dict(zip(["cond", "k_true", "criterion"], key)), "n": len(g),
                     "changed_10_vs_40": int((g[10] != g[40]).sum()), "changed_20_vs_40": int((g[20] != g[40]).sum()),
                     "mean_shift_20_to_40": float((g[40] - g[20]).mean())})
    return pd.DataFrame(rows)


def q1(tab: pd.DataFrame) -> dict:
    """Reading rule (1) of the frozen plan, evaluated at iterations 20 and 40."""
    out = {}
    for crit in ("C_Q", "C_Lap"):
        res = {}
        for it in (20, 40):
            t = tab[(tab.exp == "R2K") & (tab.k_true == 9) & (tab.criterion == crit) & (tab.iter == it)]
            u = {int(r.n): int(r.under) for r in t.itertuples()}
            res[it] = {"under_by_n": u, "decreases_150_to_300": u.get(300, 99) < u.get(150, -1),
                       "monotone_75_150_300": u.get(75, -1) >= u.get(150, -1) >= u.get(300, 99),
                       "appears_at_75": u.get(75, 0) > 0, "none_at_300": u.get(300, 1) == 0}
        key = "decreases_150_to_300" if crit == "C_Q" else "appears_at_75"
        res["evaluated"] = key if crit == "C_Q" else "appears_at_75, none_at_300"
        res["truncation_dependent"] = (res[20][key] != res[40][key]
                                       or (crit == "C_Lap" and res[20]["none_at_300"] != res[40]["none_at_300"]))
        out[crit] = res
    return out


def information_relation(sel: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import spearmanr
    info = info.copy()
    info["mode"] = info["mode"].fillna("").astype(str).replace("nan", "")
    info["dataset_id"] = "KT" + info.k_true.astype(str) + "-r" + info.rep.astype(str)
    m = sel[(sel.iter == D.PRIMARY) & (sel.outcome != "incomplete")].merge(
        info, on=["exp", "mode", "n", "d", "k_true", "dataset_id"], how="left")
    rows = []
    for (crit, scope), g in [((c, s), m[(m.criterion == c) & f]) for c in ("C_Q", "C_Lap")
                             for s, f in (("all", m.n > 0), ("excluding d < K_TRUE", ~m.rank_deficient))]:
        for y in ("gap_minus1_per_n", "margin_per_n"):
            for x in ("sample_total_eig_min", "pop_total_dir_min"):
                v = g[[x, y]].dropna()
                rho, p = spearmanr(v[x], v[y]) if len(v) > 2 else (np.nan, np.nan)
                rows.append({"criterion": crit, "scope": scope, "x": x, "y": y, "n_datasets": len(v),
                             "spearman": float(rho), "p_descriptive": float(p)})
    return pd.DataFrame(rows)


def runtime(df: pd.DataFrame) -> pd.DataFrame:
    df = _norm(df)
    g = df.groupby(["cond", "k"]).agg(runtime_median=("runtime_s", "median"), runtime_max=("runtime_s", "max"),
                                      fits=("fit_id", "count")).reset_index()
    return g


def twins(df: pd.DataFrame) -> dict:
    r3 = pd.read_csv(run.R3 / "run" / "per_fit.csv").set_index("fit_id")
    tw = D.r3_twin_map()
    a = df[df.fit_id.isin(tw) & (df.status == "OK")].set_index("fit_id")
    out = {"compared": int(len(a))}
    for mine, theirs in (("rmse_c_mean_40", "rmse_c_mean"), ("C_Q_40", "C_Q")):
        x = a[mine].astype(float).to_numpy()
        y = r3[theirs].reindex([tw[i] for i in a.index]).astype(float).to_numpy()
        out[f"max_abs_diff_{mine}"] = float(np.nanmax(np.abs(x - y))) if len(x) else None
    return out


def integrity(new: pd.DataFrame) -> dict:
    man = {j["fit_id"] for j in D.manifest()}
    ids = new.fit_id.tolist()
    ok = new[new.status == "OK"]
    sd = OUT / "run" / "states"
    return {"rows": len(new), "planned": len(man), "missing": sorted(man - set(ids)),
            "duplicates": sorted({i for i in ids if ids.count(i) > 1}), "extra": sorted(set(ids) - man),
            "status": new.status.value_counts().to_dict(),
            "failures": new.loc[new.status != "OK", ["fit_id", "failure_reason"]].to_dict("records"),
            "npz_hash_mismatch": [r.fit_id for r in ok.itertuples() if not (sd / r.state_file).exists()
                                  or a1.sha(sd / r.state_file) != r.state_sha256] if sd.exists() else "no states dir",
            "mstep_q_decreases_total": int(new.mstep_q_decreases.fillna(0).sum()),
            "peak_mem_mb_max": float(new.peak_mem_mb.max()) if "peak_mem_mb" in new else None,
            "per_fit_sha256": a1.sha(OUT / "run" / "per_fit.csv"),
            "protocol_sha256": a1.sha(OUT / "protocol" / "protocol.json")}


def main() -> None:
    AN.mkdir(parents=True, exist_ok=True)
    df = load()
    new = df[df.exp.isin(["R2K", "R3K"]) & ~df.fit_id.isin(D.reuse_map())]
    rep = integrity(new)
    sel = selection(df)
    tab = tally(sel)
    a1.write_new(AN / "selection.csv", sel)
    a1.write_new(AN / "selection_tally.csv", tab)
    a1.write_new(AN / "comparisons.csv", comparisons(sel))
    a1.write_new(AN / "truncation.csv", truncation(sel))
    a1.write_new(AN / "information_relation.csv",
                 information_relation(sel, pd.read_csv(OUT / "protocol" / "information_pre_fit.csv")))
    a1.write_new(AN / "runtime.csv", runtime(df))
    rep["q1_reading_rule"] = q1(tab)
    rep["r3_twins"] = twins(df)
    with open(AN / "integrity.json", "x") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != "failures"}, default=str)[:3000])


if __name__ == "__main__":
    main()
