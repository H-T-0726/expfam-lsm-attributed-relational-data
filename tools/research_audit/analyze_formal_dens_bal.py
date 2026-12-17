"""Pre-specified analysis of FORMAL DENS / BAL (written and tested on synthetic tables BEFORE any research fit).

usage: python analyze_formal_dens_bal.py
inputs : formal_dens_bal_20261212/run/per_fit.csv (new fits), protocol/reuse_map.csv (Z from K fits, R1A, R1B v2),
         protocol/information_pre_fit.csv, NPZ states (new: run/states; reused: the R1A / R1B v2 states directories,
         searched in this checkout and in run_formal_r2k_r3k.ORIGINAL_RUN_ROOT; every NPZ is checked against its
         recorded SHA-256 before use)
outputs: formal_dens_bal_20261212/analysis/*.csv, integrity.json (write-once)
Plan: run_formal_dens_bal.ANALYSIS_PLAN (frozen in protocol.json).  Refuses unless code, analysis code, support files
and reused primary files equal the frozen protocol (run_formal_r2k_r3k.verify_frozen).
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
import run_formal_dens_bal as run  # noqa: E402

DB, r3d, rd, rk = run.DB, run.r3d, run.rd, run.rk
OUT = run.OUT
AN = OUT / "analysis"
BASE_CELL = DB.cell_name(*DB.BASE)
WITHIN = [("P-FG", "P-COR"), ("M-FG", "M-COR"), ("YO", "P-COR"), ("YO", "M-COR"), ("M-COR", "P-COR")]
K_PAIRS = ([(DB.cell_name(y, lam), BASE_CELL) for _, y, lam, _ in DB.K_CELLS]
           + [(DB.cell_name("Y2", 8.0), DB.cell_name("Y8", 2.0)), (DB.cell_name("D002", 2.0), DB.cell_name("D005", 2.0))])
SRC_STATES = {"this_run": [OUT / "run" / "states"],
              "R1A": [run.R1 / "r1a" / "run" / "states",
                      run.ORIGINAL_RUN_ROOT / run.R1.relative_to(run.ROOT) / "r1a" / "run" / "states"],
              "R1B_v2": [run.R1 / "r1b_v2" / "run" / "states",
                         run.ORIGINAL_RUN_ROOT / run.R1.relative_to(run.ROOT) / "r1b_v2" / "run" / "states"]}


# ------------------------------------------------------------------------------------------------ load
def load(new: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Z table over every virtual Z job, K table over every K fit incl. the R1B v2 baseline)."""
    new = pd.read_csv(OUT / "run" / "per_fit.csv") if new is None else new
    new = new.assign(source="this_run", source_fit_id=new.fit_id)
    by_new = new.set_index("fit_id")
    r1a = pd.read_csv(run.R1 / "r1a" / "run" / "per_fit.csv").set_index("fit_id")
    r1b = pd.read_csv(run.R1 / "r1b_v2" / "run" / "per_fit.csv").set_index("fit_id")
    zk, ra, rb = DB.zk_map(), DB.r1a_map(), DB.r1b2_map()
    zrows = []
    for j in DB.virtual_z_jobs():
        fid = j["fit_id"]
        if fid in ra:
            src, sid, r = "R1A", ra[fid], r1a.loc[ra[fid]]
        elif fid in zk:
            src, sid, r = "this_run", zk[fid], by_new.loc[zk[fid]] if zk[fid] in by_new.index else None
        else:
            src, sid, r = "this_run", fid, by_new.loc[fid] if fid in by_new.index else None
        rec = {**{k: j[k] for k in ("fit_id", "block", "cell", "ycond", "lam", "arm", "xset", "k_true", "rep", "t")},
               "source": src, "source_fit_id": sid}
        if r is None:
            rec["status"] = "MISSING"
        else:
            for c in ("status", "rmse_c_mean", "runtime_s", "state_file", "state_sha256", "mstep_q_decreases",
                      "max_eta_x", "max_eta_y", "w0_hat", "w_hat", "mu_hat", "retry_count", "nan_count"):
                rec[c] = r.get(c, np.nan)
        zrows.append(rec)
    z = pd.DataFrame(zrows)
    kn = new[new.kind == "K"].copy() if "kind" in new else new.iloc[:0].copy()
    brow = []
    for j in DB.base_k_jobs():
        r = r1b.loc[rb[j["fit_id"]]].to_dict()
        r.update({k: j[k] for k in ("fit_id", "kind", "block", "cell", "ycond", "lam", "arm")},
                 source="R1B_v2", source_fit_id=rb[j["fit_id"]])
        brow.append(r)
    k = pd.concat([kn, pd.DataFrame(brow)], ignore_index=True)
    k = k.assign(exp="DB", mode=k.cell, n=DB.N, d=DB.D)      # keys of analyze_formal_r2k_r3k.selection
    return z, k


# ------------------------------------------------------------------------------------------------ Z
def _ds(z: pd.DataFrame) -> pd.DataFrame:
    z = z.copy()
    z["dataset_id"] = "KT" + z.k_true.astype(int).astype(str) + "-r" + z.rep.astype(int).astype(str)
    return z


def z_dataset_means(z: pd.DataFrame, col: str = "rmse_c_mean") -> pd.DataFrame:
    ok = _ds(z[z.status == "OK"])
    return ok.groupby(["cell", "ycond", "lam", "arm", "k_true", "dataset_id"])[col].mean().reset_index()


def z_contrasts(z: pd.DataFrame, col: str = "rmse_c_mean") -> pd.DataFrame:
    m = z_dataset_means(z, col)
    rows = []
    for (cell, kt), g in m.groupby(["cell", "k_true"]):
        piv = g.pivot(index="dataset_id", columns="arm", values=col)
        for a, b in WITHIN:
            r = a1.paired(piv, a, b)
            if r:
                rows.append({"type": "within_cell", "cell": cell, "k_true": kt, "metric": col, **r})
    base = m[m.cell == BASE_CELL]
    for (cell, arm, kt), g in m[m.cell != BASE_CELL].groupby(["cell", "arm", "k_true"]):
        b = base[(base.arm == arm) & (base.k_true == kt)].set_index("dataset_id")[col]
        piv = pd.DataFrame({cell: g.set_index("dataset_id")[col], BASE_CELL: b})
        r = a1.paired(piv, cell, BASE_CELL)
        if r:
            rows.append({"type": "cell_vs_baseline", "cell": cell, "arm": arm, "k_true": kt, "metric": col, **r})
    for (cell, kt), g in m[m.cell != BASE_CELL].groupby(["cell", "k_true"]):
        pc = g.pivot(index="dataset_id", columns="arm", values=col)
        pb = base[base.k_true == kt].pivot(index="dataset_id", columns="arm", values=col)
        for a, b in WITHIN:
            if a in pc and b in pc and a in pb and b in pb:
                piv = pd.DataFrame({"cell": pc[a] - pc[b], "base": pb[a] - pb[b]})
                r = a1.paired(piv, "cell", "base")
                if r:
                    rows.append({"type": "interaction", "cell": cell, "k_true": kt, "metric": col,
                                 **dict(r, contrast=f"({a} - {b}) in {cell} - in {BASE_CELL}")})
    return pd.DataFrame(rows)


def z_summary(z: pd.DataFrame) -> pd.DataFrame:
    zz = _ds(z)
    rows = []
    for (cell, ycond, lam, arm, kt), g in zz.groupby(["cell", "ycond", "lam", "arm", "k_true"]):
        ok = g[g.status == "OK"]
        dm = ok.groupby("dataset_id").rmse_c_mean.mean()
        it = ok.pivot_table(index="dataset_id", columns="t", values="rmse_c_mean")
        lo, hi = a1.tci(dm)
        rows.append({"cell": cell, "ycond": ycond, "lam": lam, "arm": arm, "k_true": kt, "fits": len(g),
                     "fits_ok": len(ok), "datasets": int(dm.size), "rmse_mean": dm.mean(), "rmse_t_lo": lo,
                     "rmse_t_hi": hi, "rmse_sd": dm.std(ddof=1),
                     "init_absdiff_mean": float((it[0] - it[1]).abs().mean()) if {0, 1} <= set(it) else np.nan,
                     "init_absdiff_max": float((it[0] - it[1]).abs().max()) if {0, 1} <= set(it) else np.nan,
                     "mstep_q_decreases_total": int(pd.to_numeric(ok.mstep_q_decreases, errors="coerce").fillna(0).sum()),
                     "runtime_median": float(pd.to_numeric(ok.runtime_s, errors="coerce").median()),
                     "sources": ",".join(sorted(set(g.source)))})
    return pd.DataFrame(rows)


def prediction(z: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    m = z_dataset_means(z)
    m["rep"] = m.dataset_id.str.split("-r").str[1].astype(int)
    m["xset"] = m.arm.map(lambda a: DB.ARMS[a][0])
    inf = info.copy()
    j = m.merge(inf, on=["k_true", "rep", "ycond", "xset", "lam"], how="left")
    j["pred"] = np.where(j.arm == "YO", j.pred_rmse_yo, j.pred_rmse)
    j["obs_minus_pred"] = j.rmse_c_mean - j.pred
    j["obs_over_pred"] = j.rmse_c_mean / j.pred
    return (j.groupby(["cell", "ycond", "lam", "arm", "k_true"])
            .agg(obs=("rmse_c_mean", "mean"), pred_true_params=("pred", "mean"),
                 obs_minus_pred=("obs_minus_pred", "mean"), obs_over_pred=("obs_over_pred", "mean"),
                 obs_over_pred_min=("obs_over_pred", "min"), obs_over_pred_max=("obs_over_pred", "max"),
                 isolated=("isolated", "mean"), density_obs=("density_obs", "mean"),
                 jy_node_eigmin_median=("jy_node_eigmin_median", "mean"), sample_jx_eigmin=("sample_jx_eigmin", "mean"),
                 total_eigmin=("total_eigmin", "mean"), x_over_y_trace=("x_over_y_trace", "mean"))
            .reset_index())


def _find_state(src: str, name: str) -> Path | None:
    for d in SRC_STATES[src]:
        if (d / name).exists():
            return d / name
    return None


def node_errors(Zhat: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Per-node squared error after the primary alignment (fair_x_design.procrustes_rmse, center=True): the mean of
    the returned values over nodes / K is the primary RMSE squared."""
    A = Zhat - Zhat.mean(axis=0, keepdims=True)
    B = Z - Z.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(A.T @ B)
    return ((A @ (U @ Vt) - B) ** 2).sum(axis=1)


def secondary(z: pd.DataFrame) -> pd.DataFrame:
    """Isolated / non-isolated / largest-component RMSE and plug-in predicted RMSE (estimates), from the NPZ."""
    from scipy.sparse.csgraph import connected_components
    rows = []
    for r in z[z.status == "OK"].itertuples():
        p = _find_state(r.source, r.state_file) if isinstance(r.state_file, str) else None
        rec = {"fit_id": r.fit_id, "cell": r.cell, "arm": r.arm, "k_true": r.k_true, "rep": r.rep, "t": r.t,
               "npz": "missing" if p is None else "ok"}
        if p is not None and a1.sha(p) != r.state_sha256:
            rec["npz"] = "sha_mismatch"
        if rec["npz"] == "ok":
            s = np.load(p)
            g = DB.data(int(r.k_true), int(r.rep), r.ycond, r.xset, float(r.lam))
            e = node_errors(s["Z_samples"].mean(axis=2), g["Z"])
            k = g["Z"].shape[1]
            deg = g["Y"].sum(1)
            _, lab = connected_components(g["Y"], directed=False)
            giant = lab == np.bincount(lab).argmax()
            iso = deg == 0
            rec.update(rmse_all=float(np.sqrt(e.mean() / k)), n_isolated=int(iso.sum()),
                       rmse_isolated=float(np.sqrt(e[iso].mean() / k)) if iso.any() else np.nan,
                       rmse_non_isolated=float(np.sqrt(e[~iso].mean() / k)),
                       rmse_giant=float(np.sqrt(e[giant].mean() / k)), n_giant=int(giant.sum()))
            if r.arm in ("P-COR", "M-COR", "YO"):
                Zh = s["Z_samples"].mean(axis=2)
                if r.arm == "YO":
                    pp = rd.predicted_rmse(Zh, [], [], np.zeros((0, k)), float(s["w0"]), float(s["w"]), use_x=False)
                else:
                    pp = rd.predicted_rmse(Zh, g["fams"], np.asarray(s["mu"], float), np.asarray(s["F"], float),
                                           float(s["w0"]), float(s["w"]))
                rec["pred_rmse_plugin"] = pp["pred_rmse"]
        rows.append(rec)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ K
def k_comparisons(sel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    idx = sel.set_index(["mode", "k_true", "criterion", "iter", "dataset_id"]).sort_index()
    for a, b in K_PAIRS:
        for kt in DB.K_LIST:
            for crit in ("C_Q", "C_Lap"):
                for it in DB.STATES:
                    try:
                        A, B = idx.loc[(a, kt, crit, it)], idx.loc[(b, kt, crit, it)]
                    except KeyError:
                        continue
                    for scope in ("selectable", "planned"):
                        rows.append({"comparison": f"{a} vs {b}", "pairing": "paired", "k_true": kt,
                                     "criterion": crit, "iter": it, **ak._compare(A.outcome, B.outcome, "paired",
                                                                                   scope)})
    for (cell, kt, it), g in sel.groupby(["mode", "k_true", "iter"]):
        q = g[g.criterion == "C_Q"].set_index("dataset_id").outcome
        lp = g[g.criterion == "C_Lap"].set_index("dataset_id").outcome
        for scope in ("selectable", "planned"):
            rows.append({"comparison": f"C_Lap vs C_Q @ {cell}", "pairing": "paired", "k_true": kt, "criterion": "both",
                         "iter": it, **ak._compare(lp, q, "paired", scope)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ integrity
def integrity(new: pd.DataFrame, z: pd.DataFrame) -> dict:
    man = {j["fit_id"] for j in DB.manifest()}
    ids = new.fit_id.tolist()
    ok = new[new.status == "OK"]
    sd = OUT / "run" / "states"
    num = lambda c: pd.to_numeric(new.get(c, pd.Series(dtype=float)), errors="coerce").fillna(0)  # noqa: E731
    return {"rows": len(new), "planned": len(man), "missing": sorted(man - set(ids)),
            "duplicates": sorted({i for i in ids if ids.count(i) > 1}), "extra": sorted(set(ids) - man),
            "status": new.status.value_counts().to_dict(),
            "failures": new.loc[new.status != "OK", ["fit_id", "failure_reason"]].to_dict("records"),
            "npz_hash_mismatch": [r.fit_id for r in ok.itertuples() if not (sd / r.state_file).exists()
                                  or a1.sha(sd / r.state_file) != r.state_sha256] if sd.exists() else "no states dir",
            "z_missing_virtual": int((z.status == "MISSING").sum()),
            "mstep_q_decreases_total": int(num("mstep_q_decreases").sum()),
            "retry_total": int(num("retry_count").sum()), "nan_total": int(num("nan_count").sum()),
            "clap_status_40": new.get("C_Lap_status_40", pd.Series(dtype=str)).value_counts().to_dict(),
            "peak_mem_mb_max": float(new.peak_mem_mb.max()) if "peak_mem_mb" in new else None,
            "per_fit_sha256": a1.sha(OUT / "run" / "per_fit.csv"),
            "per_fit_sha256_lf": rk.sha_lf(OUT / "run" / "per_fit.csv"),
            "protocol_sha256": a1.sha(run.PDIR / "protocol.json")}


def main() -> None:
    proto = json.loads((run.PDIR / "protocol.json").read_text())
    bad = rk.verify_frozen(proto, run.PDIR)
    if bad:
        raise SystemExit(f"refused: differs from the frozen protocol {bad}")
    AN.mkdir(parents=True, exist_ok=True)
    new = pd.read_csv(OUT / "run" / "per_fit.csv")
    z, k = load(new)
    rep = integrity(new, z)
    rep["verified_against_protocol"] = {"protocol_sha256": rep["protocol_sha256"], "problems": []}
    info = pd.read_csv(run.PDIR / "information_pre_fit.csv")
    a1.write_new(AN / "z_fits.csv", z)
    a1.write_new(AN / "z_summary.csv", z_summary(z))
    a1.write_new(AN / "z_contrasts.csv", z_contrasts(z))
    a1.write_new(AN / "z_prediction.csv", prediction(z, info))
    sec = secondary(z)
    a1.write_new(AN / "z_secondary_fits.csv", sec)
    if "rmse_isolated" in sec:
        sz = z.merge(sec[["fit_id", "rmse_isolated", "rmse_non_isolated", "rmse_giant"]], on="fit_id", how="left")
        a1.write_new(AN / "z_contrasts_non_isolated.csv", z_contrasts(sz, "rmse_non_isolated"))
    rep["secondary_npz"] = sec.npz.value_counts().to_dict() if len(sec) else {}
    sel = ak.selection(k)
    tab = ak.tally(sel)
    a1.write_new(AN / "k_selection.csv", sel)
    a1.write_new(AN / "k_selection_tally.csv", tab)
    a1.write_new(AN / "k_comparisons.csv", k_comparisons(sel))
    a1.write_new(AN / "k_truncation.csv", ak.truncation(sel))
    with open(AN / "integrity.json", "x") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps({x: v for x, v in rep.items() if x != "failures"}, default=str)[:3000])


if __name__ == "__main__":
    main()
