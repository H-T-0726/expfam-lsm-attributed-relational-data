"""FORMAL-ROBUST analysis (pre-specified in the frozen protocols' analysis_plan) and integrity checks.

usage: python analyze_formal_robust.py EXP [EXP ...]      EXP in B2 C2R DIAG NS
outputs (write-once): expfam/results/formal_robust_20261207/analysis/<exp>_*.csv / .json
Integrity (per experiment): manifest coverage (missing / duplicate / extra fit_id), status, non-finite values,
NPZ SHA-256 against per_fit.csv, independent recomputation of the Z RMSE from the NPZ with regenerated data
(a different code path from the runner), and (C2R / DIAG) agreement of the 10-iteration state with the frozen
C2 / K-exp2 / MISSPEC-K records.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_robust as rr  # noqa: E402

rd, fd, kd = rr.rd, rr.fd, rr.kd
import formal_main_design as fm  # noqa: E402

OUT = rr.OUT
AN = OUT / "analysis"
B = 10_000
RNG_SEED = 20261207


# ------------------------------------------------------------------------------------------------ stats
def tci(x: np.ndarray) -> tuple[float, float]:
    from scipy import stats
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def bci(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(RNG_SEED)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def contrast(df: pd.DataFrame, cell_cols: list[str], a: str, b: str, metric: str = "rmse_c_mean",
             extra: dict | None = None) -> list[dict]:
    """a - b per dataset (2-init mean), per cell."""
    out = []
    piv = df.pivot_table(index=cell_cols + ["dataset_id"], columns="arm", values=metric, aggfunc="mean")
    for cell, g in piv.groupby(level=list(range(len(cell_cols)))):
        if a not in g or b not in g:
            continue
        diff = (g[a] - g[b]).dropna().to_numpy()
        lo, hi = tci(diff)
        blo, bhi = bci(diff)
        cell = cell if isinstance(cell, tuple) else (cell,)
        out.append({**dict(zip(cell_cols, cell)), "contrast": f"{a} - {b}", "n_datasets": len(diff),
                    "mean": float(diff.mean()), "sd": float(diff.std(ddof=1)), "t_lo": lo, "t_hi": hi,
                    "boot_lo": blo, "boot_hi": bhi, "n_neg": int((diff < 0).sum()), "n_pos": int((diff > 0).sum()),
                    **(extra or {})})
    return out


def write_new(path: Path, rows: list[dict] | pd.DataFrame) -> None:
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    with open(path, "x", newline="", encoding="utf-8") as f:
        df.to_csv(f, index=False, lineterminator="\n")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ integrity
def integrity(exp: str) -> tuple[pd.DataFrame, dict]:
    rdir = OUT / exp.lower() / "run"
    df = pd.read_csv(rdir / "per_fit.csv")
    man = {j["fit_id"]: j for j in rd.manifest(exp)}
    ids = df.fit_id.tolist()
    rep = {"exp": exp, "rows": len(df), "planned": len(man), "missing": sorted(set(man) - set(ids)),
           "duplicates": sorted({i for i in ids if ids.count(i) > 1}), "extra": sorted(set(ids) - set(man)),
           "status": df.status.value_counts().to_dict(),
           "failures": df.loc[df.status != "OK", ["fit_id", "failure_reason"]].to_dict("records")}
    num = df.select_dtypes("number")
    rep["nonfinite_cells_in_ok_rows"] = int((~np.isfinite(num[df.status == "OK"].to_numpy(float))
                                             & num[df.status == "OK"].notna().to_numpy()).sum())
    bad_hash, n_checked = [], 0
    for r in df[df.status == "OK"].itertuples():
        p = rdir / "states" / r.state_file
        n_checked += 1
        if not p.exists() or sha(p) != r.state_sha256:
            bad_hash.append(r.fit_id)
    rep["npz_checked"], rep["npz_hash_mismatch"] = n_checked, bad_hash
    # independent recomputation of the Z RMSE from the NPZ (regenerated data; numpy Procrustes written here)
    def proc(zh, zt):
        zh = zh - zh.mean(0)
        zt = zt - zt.mean(0)
        u, _, vt = np.linalg.svd(zh.T @ zt)
        return float(np.sqrt(np.mean((zh @ (u @ vt) - zt) ** 2)))
    diffs = []
    for r in df[df.status == "OK"].itertuples():
        if exp in ("C2R", "DIAG") and int(r.k) != int(r.k_true):
            continue
        job = man[r.fit_id]
        d = rr.job_data(job)
        z = np.load(rdir / "states" / r.state_file)
        if exp in ("C2R", "DIAG"):
            for s in rd.SNAPSHOTS:
                zs = z["Z_samples"] if s == 80 else z[f"Z_samples_{s}"]
                diffs.append(abs(proc(zs.mean(axis=2), d["Z"]) - float(getattr(r, f"rmse_c_mean_{s}"))))
        else:
            diffs.append(abs(proc(z["Z_samples"].mean(axis=2), d["Z"]) - float(r.rmse_c_mean)))
    rep["recompute_rmse_n"] = len(diffs)
    rep["recompute_rmse_max_abs_diff"] = float(max(diffs)) if diffs else None
    if exp not in ("C2R", "DIAG"):
        rep["mstep_q_decreases_total"] = int(df.mstep_q_decreases.sum())
        rep["fits_with_q_decrease"] = int((df.mstep_q_decreases > 0).sum())
    else:
        rep["mstep_q_decreases_total"] = int(df.mstep_q_decreases.sum())
        rep["fits_with_q_decrease"] = int((df.mstep_q_decreases > 0).sum())
        rep["q_decreases_by_window"] = {f"<= {s}": int(df[f"q_decreases_upto_{s}"].sum()) for s in rd.SNAPSHOTS}
    return df, rep


# ------------------------------------------------------------------------------------------------ B2
def analyze_b2(df: pd.DataFrame) -> dict:
    ok = df[df.status == "OK"].copy()
    info = pd.read_csv(OUT / "b2" / "protocol" / "information_pre_fit.csv")
    arm_x = {a: x for a, (x, _) in rd.B2_ARMS.items()}
    # per arm summary
    ds = ok.groupby(["k_true", "dataset_id", "arm"]).rmse_c_mean.mean().reset_index()
    spread = ok.groupby(["k_true", "dataset_id", "arm"]).rmse_c_mean.agg(lambda s: s.max() - s.min()).reset_index()
    summ = ds.groupby(["k_true", "arm"]).rmse_c_mean.agg(["mean", "std", "count"]).reset_index()
    summ["init_spread_mean"] = spread.groupby(["k_true", "arm"]).rmse_c_mean.mean().to_numpy()
    pred = info.assign(arm_x=info.xset).groupby(["k_true", "xset"]).pred_rmse.mean()
    summ["pred_rmse"] = [pred.get((k, "none" if a == "YO" else arm_x[a]), np.nan) for k, a in zip(summ.k_true, summ.arm)]
    for col, key in (("w_hat", "w_hat"), ("q_dec", "mstep_q_decreases"), ("mu_rmse_all", "mu_rmse_all")):
        summ[col] = ok.groupby(["k_true", "arm"])[key].mean().reindex(pd.MultiIndex.from_frame(summ[["k_true", "arm"]])).to_numpy()
    fn = ok.assign(fmax=ok.f_rownorm_hat.map(lambda s: max(json.loads(s)) if isinstance(s, str) else np.nan))
    summ["f_rownorm_hat_max"] = fn.groupby(["k_true", "arm"]).fmax.mean().reindex(
        pd.MultiIndex.from_frame(summ[["k_true", "arm"]])).to_numpy()
    write_new(AN / "b2_arm_summary.csv", summ)
    # contrasts
    pairs = [("MA-COR", "P10"), ("MA-COR", "G10"), ("MA-COR", "B10"), ("MB-COR", "P10"), ("MB-COR", "G10"),
             ("MB-COR", "B10"), ("MA-COR", "MB-COR"), ("MA-FG", "MA-COR"), ("MB-FG", "MB-COR"), ("YO", "MA-COR"),
             ("YO", "MB-COR"), ("YO", "P10"), ("YO", "G10"), ("YO", "B10")]
    # predicted difference per dataset (true-parameter predictor; FG arms have no predictor)
    pdd = info.pivot_table(index=["k_true", "dataset_id"], columns="xset", values="pred_rmse")
    rows = []
    for a, b in pairs:
        for r in contrast(ok, ["k_true"], a, b):
            xa = "none" if a == "YO" else arm_x[a]
            xb = "none" if b == "YO" else arm_x[b]
            if a.endswith("FG") or b.endswith("FG"):
                r.update(pred_mean=np.nan, beyond_pred_mean=np.nan, beyond_t_lo=np.nan, beyond_t_hi=np.nan)
            else:
                obs = ds[ds.k_true == r["k_true"]].pivot_table(index="dataset_id", columns="arm", values="rmse_c_mean")
                pdiff = (pdd.loc[r["k_true"]][xa] - pdd.loc[r["k_true"]][xb]).reindex(obs.index)
                beyond = ((obs[a] - obs[b]) - pdiff).dropna().to_numpy()
                lo, hi = tci(beyond)
                r.update(pred_mean=float(pdiff.mean()), beyond_pred_mean=float(beyond.mean()), beyond_t_lo=lo,
                         beyond_t_hi=hi)
            rows.append(r)
    con = pd.DataFrame(rows)
    write_new(AN / "b2_contrasts.csv", con)
    # pre-registered reading rule for a diversity effect
    verdict = {}
    for kt in (3, 7):
        c = con[con.k_true == kt].set_index("contrast")
        if c.empty:
            continue
        per_rule = {}
        for mix in ("MA-COR", "MB-COR"):
            per_rule[mix] = all(c.loc[f"{mix} - {s}", "t_hi"] < 0 for s in ("P10", "G10", "B10"))
        verdict[f"K{kt}"] = {"mixed_better_than_every_single_family_arm": per_rule,
                             "diversity_effect_claimed": all(per_rule.values())}
    info_s = info.groupby(["k_true", "xset"])[["pop_trace", "pop_eig_min", "pop_eig_max", "sample_trace",
                                               "sample_eig_min", "sample_eig_max", "x_node_cv", "pred_rmse",
                                               "mu_mean", "mu_min", "mu_max", "f_norm_min", "f_norm_max"]].mean()
    write_new(AN / "b2_information.csv", info_s.reset_index())
    return verdict


# ------------------------------------------------------------------------------------------------ C2R
def _frozen_10(job: dict) -> dict | None:
    s, kt, rep, arm, k, t = job["series"], job["k_true"], job["rep"], job["arm"], job["k"], job["t"]
    if arm.endswith("MU"):
        fid = f"C2-{s}-a-KT{kt}-r{rep}-{s}-{'COR' if arm.startswith('COR') else ('W1' if s == 'A' else 'W3')}-k{k:02d}-t{t}"
        path = rr.FM_OUT / "c2" / "run" / "per_fit.csv"
    elif arm.startswith("COR"):
        fid, path = f"{s}-a-KT{kt}-r{rep}-k{k:02d}-t{t}", fm.KEXP2_DIR / "per_fit.csv"
    else:
        fid, path = f"MK-{'W1' if s == 'A' else 'W3'}-{s}-a-KT{kt}-r{rep}-k{k:02d}-t{t}", fm.MISSPEC_DIR / "per_fit.csv"
    return _load(path).get(fid)


_CACHE: dict = {}


def _load(path: Path) -> dict:
    if path not in _CACHE:
        with open(path, newline="") as f:
            _CACHE[path] = {r["fit_id"]: r for r in csv.DictReader(f)}
    return _CACHE[path]


def select(g: pd.DataFrame, col: str) -> float:
    m = g.groupby("k")[col].mean()
    if m.isna().any():
        return np.nan
    best = m.min()
    return float(min(k for k, v in m.items() if v <= best + rd.TIE_TOL))


def analyze_c2r(df: pd.DataFrame, exp: str) -> dict:
    ok = df[df.status == "OK"].copy()
    man = {j["fit_id"]: j for j in rd.manifest(exp)}
    # agreement with frozen records at iteration 10
    agree = []
    for r in ok.itertuples():
        ref = _frozen_10(man[r.fit_id]) if exp == "C2R" else None
        if ref is None:
            continue
        row = {"fit_id": r.fit_id, "frozen_fit_id": ref["fit_id"]}
        for ours, theirs in (("Q_strict_10", "Q_strict"), ("C_Q_10", "C_Q"), ("w0_10", "w0_hat"), ("w_10", "w_hat"),
                             ("C_Lap_10", "C_Lap")):
            if ref.get(theirs) not in (None, ""):
                row[f"{theirs}_identical"] = float(getattr(r, ours)) == float(ref[theirs])
        agree.append(row)
    agree = pd.DataFrame(agree)
    if len(agree):
        write_new(AN / f"{exp.lower()}_frozen_agreement_iter10.csv", agree)
    # selections and gaps
    sel, gaps = [], []
    crits = [("C_Q", "C_Q"), ("C_Lap", "C_Lap")]
    for (ds_, arm), g in ok.groupby(["dataset_id", "arm"]):
        kt = int(g.k_true.iloc[0])
        series = g.series.iloc[0]
        for s in rd.SNAPSHOTS:
            for name, base in crits:
                col = f"{base}_{s}"
                if name == "C_Lap" and (series != "A" or (g[f"C_Lap_status_{s}"] != "OK").any()):
                    k_sel = np.nan
                else:
                    k_sel = select(g, col)
                m = g.groupby("k")[col].mean()
                per_init = {f"sel_t{t}": select(g[g.t == t], col) if not np.isnan(k_sel) else np.nan for t in (0, 1)}
                sel.append({"dataset_id": ds_, "series": series, "k_true": kt, "arm": arm, "iter": s,
                            "criterion": name, "k_selected": k_sel, **per_init,
                            "gap_plus1": float(m.get(kt + 1, np.nan) - m.get(kt, np.nan)),
                            "gap_minus1": float(m.get(kt - 1, np.nan) - m.get(kt, np.nan)) if (kt - 1) in m else np.nan,
                            "gap_plus2": float(m.get(kt + 2, np.nan) - m.get(kt, np.nan)) if (kt + 2) in m else np.nan})
    sel = pd.DataFrame(sel)
    write_new(AN / f"{exp.lower()}_selection.csv", sel)
    # parameter trajectories at k = K_TRUE and K_TRUE + 1
    traj = []
    for r in ok.itertuples():
        for s in rd.SNAPSHOTS:
            traj.append({"fit_id": r.fit_id, "dataset_id": r.dataset_id, "arm": r.arm, "k": r.k, "k_true": r.k_true,
                         "t": r.t, "iter": s, "Q_strict": getattr(r, f"Q_strict_{s}"), "w": getattr(r, f"w_{s}"),
                         "w0": getattr(r, f"w0_{s}"), "mu_mean": getattr(r, f"mu_mean_{s}"),
                         "FFt_relchange_to80": getattr(r, f"FFt_relchange_to80_{s}"),
                         "zmean_procrustes_to80": getattr(r, f"zmean_procrustes_to80_{s}"),
                         "rmse_c_mean": getattr(r, f"rmse_c_mean_{s}"),
                         "q_decreases_upto": getattr(r, f"q_decreases_upto_{s}")})
    traj = pd.DataFrame(traj)
    write_new(AN / f"{exp.lower()}_trajectory.csv", traj)
    summ = sel.groupby(["series", "k_true", "arm", "criterion", "iter"]).agg(
        n=("k_selected", "count"), correct=("k_selected", lambda x: int((x == sel.loc[x.index, "k_true"]).sum())),
        over=("k_selected", lambda x: int((x > sel.loc[x.index, "k_true"]).sum())),
        under=("k_selected", lambda x: int((x < sel.loc[x.index, "k_true"]).sum())),
        gap_plus1_mean=("gap_plus1", "mean"), gap_plus1_min=("gap_plus1", "min"),
        gap_plus1_max=("gap_plus1", "max")).reset_index()
    write_new(AN / f"{exp.lower()}_selection_summary.csv", summ)
    out = {"n_agreement_rows": int(len(agree))}
    if len(agree):
        out["agreement_all_identical"] = {c: bool(agree[c].dropna().all()) for c in agree.columns if c.endswith("identical")}
    return out


# ------------------------------------------------------------------------------------------------ NS
def analyze_ns(df: pd.DataFrame) -> dict:
    ok = df[df.status == "OK"].copy()
    info = pd.read_csv(OUT / "ns" / "protocol" / "information_pre_fit.csv")
    ds = ok.groupby(["n", "k_true", "dataset_id", "arm"]).rmse_c_mean.mean().reset_index()
    spread = ok.groupby(["n", "k_true", "dataset_id", "arm"]).rmse_c_mean.agg(lambda s: s.max() - s.min())
    summ = ds.groupby(["n", "k_true", "arm"]).rmse_c_mean.agg(["mean", "std", "count"])
    summ["init_spread_mean"] = spread.groupby(["n", "k_true", "arm"]).mean()
    summ["init_spread_max"] = spread.groupby(["n", "k_true", "arm"]).max()
    summ["q_dec"] = ok.groupby(["n", "k_true", "arm"]).mstep_q_decreases.mean()
    summ["fits_with_q_dec"] = ok.groupby(["n", "k_true", "arm"]).mstep_q_decreases.apply(lambda s: int((s > 0).sum()))
    summ["w_hat"] = ok.groupby(["n", "k_true", "arm"]).w_hat.mean()
    summ["mu_rmse_all"] = ok.groupby(["n", "k_true", "arm"]).mu_rmse_all.mean()
    write_new(AN / "ns_arm_summary.csv", summ.reset_index())
    rows = []
    for a, b in (("P10-FG", "P10-COR"), ("MA-FG", "MA-COR"), ("YO", "P10-COR"), ("YO", "MA-COR"),
                 ("MA-COR", "P10-COR")):
        rows += contrast(ok, ["n", "k_true"], a, b)
    # n = 150 reference from B2 (different datasets, same generator): same contrasts where arms exist
    b2 = pd.read_csv(OUT / "b2" / "run" / "per_fit.csv")
    b2 = b2[b2.status == "OK"].replace({"arm": {"P10": "P10-COR"}}).assign(n=150)
    for a, b in (("MA-FG", "MA-COR"), ("YO", "P10-COR"), ("YO", "MA-COR"), ("MA-COR", "P10-COR")):
        rows += contrast(b2, ["n", "k_true"], a, b, extra={"note": "B2 reference, n = 150, different datasets"})
    write_new(AN / "ns_contrasts.csv", rows)
    inf = info.groupby(["n", "k_true", "xset"])[["x_trace_node_mean", "y_trace_node_mean", "pred_rmse"]].mean()
    inf["x_over_y"] = inf.x_trace_node_mean / inf.y_trace_node_mean
    write_new(AN / "ns_information.csv", inf.reset_index())
    return {}


# ------------------------------------------------------------------------------------------------ main
def main(exps: list[str]) -> None:
    AN.mkdir(exist_ok=True)
    for exp in exps:
        df, rep = integrity(exp)
        if exp == "B2":
            rep["analysis"] = analyze_b2(df)
        elif exp in ("C2R", "DIAG"):
            rep["analysis"] = analyze_c2r(df, exp)
        elif exp == "NS":
            rep["analysis"] = analyze_ns(df)
        rep["per_fit_sha256"] = sha(OUT / exp.lower() / "run" / "per_fit.csv")
        rep["protocol_sha256"] = sha(OUT / exp.lower() / "protocol" / "protocol.json")
        with open(AN / f"{exp.lower()}_integrity.json", "x") as f:
            json.dump(rep, f, indent=2, default=str)
        print(exp, json.dumps({k: v for k, v in rep.items() if k != "failures"}, default=str)[:1500])


if __name__ == "__main__":
    main(sys.argv[1:])
