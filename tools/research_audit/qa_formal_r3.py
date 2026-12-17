"""R3: independent QA, descriptive supplements and figures.  Written and committed BEFORE any R3 result was read.

NOT the pre-specified analysis (analyze_formal_r1r3.py R3 and analyze_formal_r1r3_v2.py R3S are frozen).  Everything here
is a re-check by an independent code path (QA) or a DESCRIPTIVE supplement.

  python qa_formal_r3.py      ->  expfam/results/formal_r1r3_20261207/r3/qa/   (refuses to overwrite)

Fixed here before the results:
  * the 200 d = 15 fits (P / M arms) come from R1A.  Each is re-checked: status OK, NPZ hash, data hash equal to the data
    that the R3 design generates for the d = 15 cell, 40 iterations, same init / MC seeds, same fit specification.
  * cell labels (never used to drop data, only to report separately):
      rank_deficient   d < K_TRUE                      (d = 5, K_TRUE = 7; pre-registered stress cells, amendment A1-2)
      bern_saturation  share of P(x = 1) outside [0.01, 0.99] in the Bernoulli columns of the cell, read from the
                       pre-fit generation audit (audit_20261208/generation_by_cell_family.csv);
                       'strong' when > 0.20.  The continuous value is always reported next to the label.
  * the number of attributes d and the total X information are different things: every table carries the pre-fit
    total X information (trace of the per-node X information, mean over nodes) next to d.
Unit of replication = dataset (K_TRUE, rep); the 2 initial values are averaged.  No convergence claim (KI-024).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa_formal_r1a as q1  # noqa: E402

an = q1.an
r3d, kd, rr3 = an.r3d, q1.kd, an.rr3
RUN = an.OUT / "r3" / "run"
QA = an.OUT / "r3" / "qa"
STRONG = 0.20
COL = {"G-COR": "#555555", "B-COR": "#D55E00", "B-FG": "#F0A070", "P-COR": "#0072B2", "P-FG": "#E69F00",
       "M-COR": "#009E73", "M-FG": "#CC79A7"}


def per_fit(df: pd.DataFrame, man: dict, run: Path, pre: dict | None, relabel: dict | None = None) -> tuple[pd.DataFrame, dict]:
    rows, bad_npz, bad_data, bad_pre, nonfinite, cache = [], [], [], [], [], {}
    for r in df[df.status == "OK"].itertuples():
        j = man[r.fit_id]
        p = run / "states" / r.state_file
        if not p.exists() or an.sha(p) != r.state_sha256:
            bad_npz.append(r.fit_id)
            continue
        z = np.load(p)
        if not all(np.all(np.isfinite(np.asarray(z[k], float))) for k in z.files):
            nonfinite.append(r.fit_id)
        key = rr3.pkey(j)
        if key not in cache:
            d = r3d.job_data(j)
            cache = {key: (d, kd.array_hash(d["X"]), kd.array_hash(d["Y"]))}
        d, xh, yh = cache[key]
        if (xh, yh) != (r.x_hash, r.y_hash):
            bad_data.append(r.fit_id)
        if pre is not None and key in pre and (pre[key]["x_hash"], pre[key]["y_hash"]) != (xh, yh):
            bad_pre.append(r.fit_id)
        zm = z["Z_samples"].mean(axis=2)
        qa_ = np.asarray(z["q_after"], float)
        step = np.diff(qa_)
        F = np.atleast_2d(np.asarray(z["F"], float))
        fams = list(d["fams"])
        fn = np.linalg.norm(F, axis=1) if F.size else np.array([])
        bern = np.array([f == "bernoulli" for f in fams], bool)
        rows.append({
            "fit_id": (relabel or {}).get(r.fit_id, r.fit_id), "source_fit_id": r.fit_id, "mode": j.get("mode", "A") or "A",
            "d": int(j["d"]), "k_true": int(j["k_true"]), "rep": int(j["rep"]), "arm": j["arm"], "xset": j["xset"], "t": int(j["t"]),
            "rmse_csv": float(r.rmse_c_mean), "rmse_indep": q1.rmse_indep(zm, d["Z"]),
            "q_rise_last10": float(qa_[30:40].mean() - qa_[20:30].mean()), "q_step_sd_21_40": float(step[19:].std(ddof=1)),
            "mstep_q_decreases": int(r.mstep_q_decreases), "f_rownorm_max": float(fn.max()) if fn.size else np.nan,
            "f_rownorm_max_bernoulli_cols": float(fn[bern].max()) if fn.size and bern.any() and len(bern) == len(fn) else np.nan,
            "f_rownorm_true_max": float(np.linalg.norm(d["F"], axis=1).max()),
            "mu_abs_max": float(np.abs(np.asarray(z["mu"], float)).max()) if np.asarray(z["mu"]).size else np.nan,
            "w_hat": float(z["w"]), "w_true": float(d["w"]), "max_eta_x": r.max_eta_x, "max_eta_y": float(r.max_eta_y),
            "znorm2_max_hat": float((zm ** 2).sum(1).max()), "znorm2_max_true": float((d["Z"] ** 2).sum(1).max()),
            "mu_rmse_all": r.mu_rmse_all, "runtime_s": float(r.runtime_s), "num_iter": int(r.num_iter),
            "init_seed": int(r.init_seed), "mc_seed": int(r.mc_seed), "fit_family_x": r.fit_family_x})
    q = pd.DataFrame(rows)
    q["rmse_abs_diff"] = (q.rmse_csv - q.rmse_indep).abs()
    q["q_rise_over_sd"] = q.q_rise_last10 / q.q_step_sd_21_40
    rep = {"ok_fits": int((df.status == "OK").sum()), "npz_missing_or_hash_mismatch": bad_npz, "nonfinite_npz": nonfinite,
           "data_hash_mismatch_vs_csv": bad_data, "data_hash_mismatch_vs_preflight": bad_pre,
           "rmse_recomputed": len(q), "rmse_max_abs_diff": float(q.rmse_abs_diff.max()) if len(q) else None}
    return q, rep


def reuse_check(r1a: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """The 200 R1A fits re-labelled as R3 mode A d = 15: every identity that makes them the SAME fit is re-checked."""
    reuse = r3d.r3_reuse_map()                       # R3 id -> R1A id
    inv = {v: k for k, v in reuse.items()}
    man1 = {j["fit_id"]: j for j in r3d.manifest("R1A")}
    src = r1a[r1a.fit_id.isin(inv)]
    man = {}
    problems = []
    for r in src.itertuples():
        j1 = man1[r.fit_id]
        j3 = dict(j1, study="R3A", mode="A")
        man[r.fit_id] = j3
        d1, d3 = r3d.job_data(j1), r3d.job_data(j3)
        s1, s3 = rr3.fit_spec(j1, d1), rr3.fit_spec(j3, d3)
        ok = (np.array_equal(d1["X"], d3["X"]) and np.array_equal(d1["Y"], d3["Y"]) and np.array_equal(d1["Z"], d3["Z"])
              and kd.array_hash(d3["X"]) == r.x_hash and kd.array_hash(d3["Y"]) == r.y_hash
              and int(r.num_iter) == r3d.manifest("R3")[0]["num_iter"] and int(r.init_seed) == int(j3["init_seed"])
              and int(r.mc_seed) == int(j3["mc_seed"]) and json.dumps(s1, sort_keys=True, default=str) == json.dumps(s3, sort_keys=True, default=str)
              and r.status == "OK" and int(j1["d"]) == r3d.D_R1 and j1["regime"] == "I")
        if not ok:
            problems.append(r.fit_id)
    p1 = json.loads((an.OUT / "r1a" / "protocol" / "protocol.json").read_text())
    p3 = json.loads((an.OUT / "r3" / "protocol" / "protocol.json").read_text())
    shared = [k for k in p3["code_sha256"] if k in p1["code_sha256"]]
    rep = {"reuse_planned": len(reuse), "reuse_found_in_r1a": int(len(src)), "reuse_problems": problems,
           "r3_ids_absent_from_r3_manifest": int(len(set(reuse) - {j["fit_id"] for j in r3d.manifest("R3")})) == len(reuse),
           "protocol_reuse_map_equal": p3.get("reuse") == reuse,
           "code_hash_equal_on_shared_files": all(p1["code_sha256"][k] == p3["code_sha256"][k] for k in shared),
           "estimator_equal": p1["estimator"] == p3["estimator"],
           "r1a_per_fit_sha256": an.sha(an.OUT / "r1a" / "run" / "per_fit.csv")}
    return src, man, {**rep, "inv": inv}


def cell_labels() -> pd.DataFrame:
    g = pd.read_csv(an.OUT / "audit_20261208" / "generation_by_cell_family.csv")
    g = g[(g.family == "bernoulli") & g.study.isin(["R3A", "R3B", "R1"])]
    g = g[(g.study != "R1") | ((g.regime == "I") & g.k_true.isin(r3d.R3_K))].copy()
    g["mode"] = g["mode"].fillna("A").replace("", "A")
    out = g.groupby(["mode", "d", "k_true", "xset"]).frac_p_outside_01_99.max().reset_index(name="bern_frac_outside_01_99")
    return out


def tables(q: pd.DataFrame) -> dict[str, pd.DataFrame]:
    info3 = pd.read_csv(an.OUT / "r3" / "protocol" / "information_pre_fit.csv")
    info1 = pd.read_csv(an.OUT / "r1a" / "protocol" / "information_pre_fit.csv")
    info1 = info1[(info1.regime == "I") & info1.k_true.isin(r3d.R3_K)].assign(mode="A")
    info = pd.concat([info3, info1], ignore_index=True)
    info["mode"] = info["mode"].fillna("A")
    key = ["mode", "d", "k_true", "rep", "xset"]
    info = info.groupby(key).agg(pred=("pred_rmse", "mean"), x_info_total=("x_trace_node_mean", "mean"),
                                 rank_F=("rank_F", "min")).reset_index()
    ds = q.groupby(["mode", "d", "k_true", "rep", "arm", "xset"]).agg(
        rmse=("rmse_csv", "mean"), init_absdiff=("rmse_csv", lambda v: float(v.max() - v.min())),
        runtime=("runtime_s", "mean"), q_rise_over_sd=("q_rise_over_sd", "mean"),
        f_bern_max=("f_rownorm_max_bernoulli_cols", "max"), znorm2_max_hat=("znorm2_max_hat", "max")).reset_index()
    # mode B at d = 15 is the same data as mode A at d = 15 (P / M): duplicate for the B curves, flagged
    dup = ds[(ds["mode"] == "A") & (ds.d == r3d.D_R1) & ds.xset.isin(["P", "M"])].assign(mode="B")
    ds = pd.concat([ds.assign(shared_with_mode_A=False), dup.assign(shared_with_mode_A=True)], ignore_index=True)
    ds = ds.merge(info.assign(mode=info["mode"]), on=key, how="left")
    i15 = info[(info["mode"] == "A") & (info.d == r3d.D_R1)].drop(columns="mode")
    m = ds.pred.isna() & (ds["mode"] == "B")
    if m.any():
        fill = ds[m].drop(columns=["pred", "x_info_total", "rank_F"]).merge(i15, on=["d", "k_true", "rep", "xset"], how="left")
        ds.loc[m, ["pred", "x_info_total", "rank_F"]] = fill[["pred", "x_info_total", "rank_F"]].to_numpy()
    ds["gap"], ds["ratio"] = ds.rmse - ds.pred, ds.rmse / ds.pred
    lab = cell_labels()
    ds = ds.merge(lab, on=["mode", "d", "k_true", "xset"], how="left")
    b15 = lab[(lab["mode"] == "A") & (lab.d == r3d.D_R1)].drop(columns="mode").rename(columns={"bern_frac_outside_01_99": "_b"})
    ds = ds.merge(b15, on=["d", "k_true", "xset"], how="left")
    ds["bern_frac_outside_01_99"] = ds.bern_frac_outside_01_99.fillna(ds.pop("_b"))
    ds["rank_deficient"] = ds.d < ds.k_true
    ds["bern_saturation"] = np.where(ds.bern_frac_outside_01_99.isna(), "no Bernoulli columns",
                                     np.where(ds.bern_frac_outside_01_99 > STRONG, "strong", "not strong"))
    rows = []
    for (mode, d, k, arm), g in ds.groupby(["mode", "d", "k_true", "arm"]):
        lo, hi = an.tci(g.rmse)
        glo, ghi = an.tci(g.gap)
        rows.append({"mode": mode, "d": d, "k_true": k, "arm": arm, "n_datasets": len(g), "rmse_mean": g.rmse.mean(),
                     "rmse_t_lo": lo, "rmse_t_hi": hi, "pred_mean": g.pred.mean(), "gap_mean": g.gap.mean(), "gap_t_lo": glo,
                     "gap_t_hi": ghi, "ratio_mean": g.ratio.mean(), "x_info_total": g.x_info_total.mean(),
                     "x_info_per_column": g.x_info_total.mean() / d, "rank_deficient": bool(d < k),
                     "bern_frac_outside_01_99": g.bern_frac_outside_01_99.mean(), "bern_saturation": g.bern_saturation.iloc[0],
                     "shared_with_mode_A": bool(g.shared_with_mode_A.iloc[0]), "init_absdiff_mean": g.init_absdiff.mean(),
                     "q_rise_over_sd_mean": g.q_rise_over_sd.mean(), "f_bern_max": g.f_bern_max.max(),
                     "znorm2_max_hat": g.znorm2_max_hat.max(), "runtime_mean_s": g.runtime.mean()})
    cell = pd.DataFrame(rows)
    # gain per doubling of d, on three sets of cells (descriptive): all d, d >= K_TRUE, and d >= K_TRUE without strong saturation
    tr = []
    for (mode, k, arm), g in ds.groupby(["mode", "k_true", "arm"]):
        for name, sub in (("all d", g), ("d >= K_TRUE", g[~g.rank_deficient]),
                          ("d >= K_TRUE, no strong Bernoulli saturation", g[~g.rank_deficient & (g.bern_saturation != "strong")])):
            if sub.d.nunique() >= 3:
                for y in ("rmse", "gap"):
                    s = an.slope(np.log2(sub.d), sub[y])
                    tr.append({"mode": mode, "k_true": k, "arm": arm, "cells": name, "y": y, "x": "log2 d",
                               "d_used": sorted(sub.d.unique().tolist()), **s})
    return {"qa_dataset_level.csv": ds, "qa_rmse_by_cell.csv": cell, "qa_trend_per_doubling.csv": pd.DataFrame(tr)}


def figures(ds: pd.DataFrame) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "savefig.dpi": 200})
    made = []
    dd = sorted(ds.d.unique())

    def band(ax, g, x, y, col, label, ls="-", marker="o"):
        s = g.groupby(x)[y].agg(["mean", "std", "count"])
        h = stats.t.ppf(0.975, s["count"] - 1) * s["std"] / np.sqrt(s["count"])
        ax.errorbar(s.index, s["mean"], yerr=h, color=col, ls=ls, marker=marker, ms=5, capsize=2, lw=2, label=label)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(QA / name)
        plt.close(fig)
        made.append(name)

    def xaxis(ax):
        ax.set_xscale("log", base=2)
        ax.set_xticks(dd)
        ax.set_xticklabels([str(v) for v in dd])
        ax.set_xlabel("number of attributes d")

    for y, ylab, name in (("rmse", "RMSE(Z), t 95% CI", "fig_r3_rmse_vs_d.png"),
                          ("gap", "observed - predicted RMSE, t 95% CI", "fig_r3_gap_vs_d.png")):
        fig, axs = plt.subplots(2, 2, figsize=(11.5, 8), sharey="row")
        for i, k in enumerate(sorted(ds.k_true.unique())):
            for jx, (mode, ttl) in enumerate((("A", "mode A: information per column fixed (total grows with d)"),
                                              ("B", "mode B: total X information fixed"))):
                ax = axs[i, jx]
                g = ds[(ds.k_true == k) & (ds["mode"] == mode)]
                for arm in COL:
                    if arm in set(g.arm):
                        band(ax, g[g.arm == arm], "d", y, COL[arm], arm, ls="--" if arm.endswith("FG") else "-",
                             marker="s" if arm.endswith("FG") else "o")
                if y == "rmse":
                    pr = g[g.arm == "P-COR"].groupby("d").pred.mean()
                    ax.plot(pr.index, pr.values, color=COL["P-COR"], ls=":", lw=1.5, label="predicted (P)")
                else:
                    ax.axhline(0, color="#999", lw=1)
                if k > min(dd):
                    ax.axvspan(min(dd) / 1.25, k, color="#f3e9c6", alpha=0.6, lw=0)
                    ax.text(min(dd) / 1.2, ax.get_ylim()[1], " d < K", va="top", fontsize=8, color="#7a6a1f")
                ax.set_title(f"K_TRUE = {k} - {ttl}", fontsize=9)
                xaxis(ax)
                ax.legend(frameon=False, fontsize=7, ncol=2)
            axs[i, 0].set_ylabel(ylab)
        save(fig, name)

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, k in zip(axs, sorted(ds.k_true.unique())):
        for mode, mk, ls in (("A", "o", "-"), ("B", "s", "--")):
            for arm in ("P-COR", "M-COR"):
                g = ds[(ds.k_true == k) & (ds["mode"] == mode) & (ds.arm == arm)]
                s = g.groupby("d").agg(x=("x_info_total", "mean"), y=("rmse", "mean"))
                ax.plot(s.x, s.y, color=COL[arm], marker=mk, ls=ls, lw=2, ms=6, label=f"{arm}, mode {mode}")
                for d_, r_ in s.iterrows():
                    ax.annotate(f"d={d_}", (r_.x, r_.y), textcoords="offset points", xytext=(4, 4), fontsize=7, color="#444")
        ax.set_xscale("log", base=2)
        ax.set(title=f"K_TRUE = {k}: RMSE(Z) against the total X information", xlabel="total X information per node (trace, pre-fit)")
        ax.legend(frameon=False, fontsize=8)
    axs[0].set_ylabel("RMSE(Z), mean of 10 datasets")
    save(fig, "fig_r3_rmse_vs_total_information.png")

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
    w = ds.pivot_table(index=["mode", "d", "k_true", "rep"], columns="arm", values="rmse").reset_index()
    for a, b, c in (("P-FG", "P-COR", COL["P-FG"]), ("M-FG", "M-COR", COL["M-FG"]), ("B-FG", "B-COR", COL["B-COR"])):
        if a not in w or b not in w:
            continue
        w["dlt"] = w[a] - w[b]
        for k, ax in zip(sorted(ds.k_true.unique()), axs):
            for mode, ls, mk in (("A", "-", "o"), ("B", "--", "s")):
                g = w[(w.k_true == k) & (w["mode"] == mode)].dropna(subset=["dlt"])
                if len(g):
                    band(ax, g, "d", "dlt", c, f"{a} - {b}, mode {mode}", ls=ls, marker=mk)
    for k, ax in zip(sorted(ds.k_true.unique()), axs):
        ax.axhline(0, color="#999", lw=1)
        ax.set(title=f"K_TRUE = {k}: cost of fitting X as Gaussian", ylabel="paired RMSE(Z) difference (t 95% CI)")
        xaxis(ax)
        ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_r3_misspecification_vs_d.png")

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
    A = ds[ds["mode"] == "A"]
    for arm in COL:
        if arm in set(A.arm):
            for k, ax in zip(sorted(ds.k_true.unique()), axs):
                band(ax, A[(A.arm == arm) & (A.k_true == k)], "d", "runtime", COL[arm], arm, ls="--" if arm.endswith("FG") else "-")
    for k, ax in zip(sorted(ds.k_true.unique()), axs):
        ax.set(title=f"K_TRUE = {k}: runtime per fit, mode A (8 parallel workers)", ylabel="seconds")
        xaxis(ax)
        ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, "fig_r3_runtime_vs_d.png")
    return made


def main() -> None:
    QA.mkdir(parents=True, exist_ok=False)
    df = pd.read_csv(RUN / "per_fit.csv")
    r1a = pd.read_csv(an.OUT / "r1a" / "run" / "per_fit.csv")
    man3 = {j["fit_id"]: j for j in r3d.manifest("R3")}
    pre = json.loads((an.OUT / "r3" / "protocol" / "preflight.json").read_text())
    q3, rep = per_fit(df, man3, RUN, pre)
    src, man_r, reuse = reuse_check(r1a)
    inv = reuse.pop("inv")
    qr, rep_r = per_fit(src, man_r, an.OUT / "r1a" / "run", None, relabel=inv)
    q3["reused_from_r1a"], qr["reused_from_r1a"] = False, True
    allq = pd.concat([q3, qr], ignore_index=True)
    yo = allq[allq.arm == "YO"]                      # Y-only does not depend on X: one reference value per K_TRUE
    q = allq[allq.arm != "YO"]
    tabs = tables(q)
    yo_ds = yo.groupby(["k_true", "rep"]).rmse_csv.mean().reset_index(name="rmse_yo")
    tabs["qa_y_only_reference.csv"] = yo_ds
    dsl = tabs["qa_dataset_level.csv"].merge(yo_ds, on=["k_true", "rep"], how="left")
    dsl["yo_minus_arm"] = dsl.rmse_yo - dsl.rmse
    tabs["qa_dataset_level.csv"] = dsl
    gain = []
    for (mode, d, k, arm), g in dsl.groupby(["mode", "d", "k_true", "arm"]):
        lo, hi = an.tci(g.yo_minus_arm)
        gain.append({"mode": mode, "d": d, "k_true": k, "arm": arm, "n_datasets": len(g), "yo_minus_arm_mean": g.yo_minus_arm.mean(),
                     "t_lo": lo, "t_hi": hi, "n_pos": int((g.yo_minus_arm > 0).sum()), "x_info_total": g.x_info_total.mean()})
    tabs["qa_gain_over_y_only.csv"] = pd.DataFrame(gain)
    allq.to_csv(QA / "qa_per_fit.csv", index=False, lineterminator="\n")
    for name, t in tabs.items():
        t.to_csv(QA / name, index=False, lineterminator="\n")
    rep.update(reuse=reuse, reuse_fit_recheck=rep_r, figures=figures(tabs["qa_dataset_level.csv"]),
               rows=len(df), status=df.status.value_counts().to_dict(), yo_rows_all_from_r1a=bool(yo.reused_from_r1a.all()), yo_rows=int(len(yo)),
               per_fit_sha256=an.sha(RUN / "per_fit.csv"),
               protocol_sha256=an.sha(an.OUT / "r3" / "protocol" / "protocol.json"),
               mstep_q_decreases_by_arm=df.groupby("arm").mstep_q_decreases.sum().astype(int).to_dict(),
               q_rise_over_sd_max=float(q.q_rise_over_sd.max()), f_rownorm_max=float(q.f_rownorm_max.max()),
               mu_abs_max=float(q.mu_abs_max.max()), w_hat_range=[float(q.w_hat.min()), float(q.w_hat.max())],
               strong_saturation_threshold=STRONG, external_backup_of_npz="none (states exist only on this PC)")
    (QA / "qa_summary.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rep, indent=1, default=str)[:3500])


if __name__ == "__main__":
    main()
