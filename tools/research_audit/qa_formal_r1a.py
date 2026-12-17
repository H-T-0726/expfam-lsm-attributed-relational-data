"""R1A: independent QA, descriptive supplements and figures.  Written and committed BEFORE any R1A result was read.

This is NOT the pre-specified analysis (that is analyze_formal_r1r3.py, frozen in the protocol).  Everything written
here is either a re-check of the primary results by an independent code path (QA) or a DESCRIPTIVE / EXPLORATORY
supplement; nothing here defines a confirmatory conclusion.

  python qa_formal_r1a.py      ->  expfam/results/formal_r1r3_20261207/r1a/qa/   (refuses to overwrite)

QA
  * every OK fit: the NPZ exists and has the recorded SHA-256; all saved arrays are finite
  * the data are regenerated from the seeds; their hashes are compared with per_fit.csv and with the frozen preflight
  * RMSE(Z) is recomputed from the NPZ with scipy.linalg.orthogonal_procrustes (a code path that shares nothing with
    the runner's own SVD-based function)
  * parameter magnitudes (|F| row norms, |mu|, w0, w, sigma), the largest linear predictors
  * the Q trajectory of each fit (q_after of the M-step): rise over the last 10 iterations, step SD, how many
    iteration-to-iteration decreases (Q is a Monte-Carlo estimate, so decreases are expected and are only described)
  * the two initial values of a (dataset, arm): |RMSE difference| and the Procrustes distance between the two Z estimates
Unit of replication = dataset (K_TRUE, rep).  The two initial values are averaged, never treated as independent samples.
C_Q is a Q-based complete-data criterion, not the Schwarz BIC (KI-010).  No convergence claim (KI-024).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_formal_r1r3 as an  # noqa: E402

r3d, kd = an.r3d, an.rr3.kd
RUN = an.OUT / "r1a" / "run"
QA = an.OUT / "r1a" / "qa"
ARMS = ("P-COR", "P-FG", "M-COR", "M-FG", "YO")
COL = {"P-COR": "#0072B2", "P-FG": "#E69F00", "M-COR": "#009E73", "M-FG": "#CC79A7", "YO": "#555555"}
LAB = {"P-COR": "Poisson X, correct family", "P-FG": "Poisson X, fitted as Gaussian", "M-COR": "mixed X, correct family",
       "M-FG": "mixed X, fitted as Gaussian", "YO": "Y only (no X)"}


def rmse_indep(zh: np.ndarray, zt: np.ndarray) -> float:
    a, b = zh - zh.mean(0), zt - zt.mean(0)
    r, _ = orthogonal_procrustes(a, b)
    return float(np.sqrt(np.mean((a @ r - b) ** 2)))


def per_fit_qa(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    man = {j["fit_id"]: j for j in r3d.manifest("R1A")}
    pre = json.loads((an.OUT / "r1a" / "protocol" / "preflight.json").read_text())
    rows, zest, data_cache = [], {}, {}
    bad_hash, bad_data, bad_pre, nonfinite = [], [], [], []
    for r in df[df.status == "OK"].itertuples():
        j = man[r.fit_id]
        p = RUN / "states" / r.state_file
        if not p.exists() or an.sha(p) != r.state_sha256:
            bad_hash.append(r.fit_id)
            continue
        z = np.load(p)
        if not all(np.all(np.isfinite(np.asarray(z[k], float))) for k in z.files):
            nonfinite.append(r.fit_id)
        key = an.rr3.pkey(j)
        if key not in data_cache:
            d = r3d.job_data(j)
            data_cache = {key: (d, kd.array_hash(d["X"]), kd.array_hash(d["Y"]))}
        d, xh, yh = data_cache[key]
        if (xh, yh) != (r.x_hash, r.y_hash):
            bad_data.append(r.fit_id)
        e = pre.get(key) if isinstance(pre, dict) else None
        if e is not None and (e.get("x_hash"), e.get("y_hash")) != (xh, yh):
            bad_pre.append(r.fit_id)
        zm = z["Z_samples"].mean(axis=2)
        zest[r.fit_id] = zm
        q = np.asarray(z["q_after"], float)
        step = np.diff(q)
        F = np.atleast_2d(np.asarray(z["F"], float))
        sig = np.asarray(z["sigma"], float).ravel()
        rows.append({
            "fit_id": r.fit_id, "regime": r.regime, "k_true": int(r.k_true), "rep": int(r.rep), "arm": r.arm, "t": int(r.t),
            "rmse_csv": float(r.rmse_c_mean), "rmse_indep": rmse_indep(zm, d["Z"]),
            "rmse_last_sample_basis": float(r.rmse_c_last),
            "n_iter_q": len(q), "q_final": float(q[-1]),
            "q_mean_21_30": float(q[20:30].mean()), "q_mean_31_40": float(q[30:40].mean()),
            "q_rise_last10": float(q[30:40].mean() - q[20:30].mean()),
            "q_rise_first10_to_last10": float(q[30:40].mean() - q[:10].mean()),
            "q_step_sd_21_40": float(step[19:].std(ddof=1)), "q_iter_decreases": int((step < 0).sum()),
            "q_iter_decreases_last20": int((step[19:] < 0).sum()),
            "mstep_q_decreases": int(r.mstep_q_decreases),
            "f_rownorm_max": float(np.linalg.norm(F, axis=1).max()) if F.size else np.nan,
            "f_abs_max": float(np.abs(F).max()) if F.size else np.nan,
            "mu_abs_max": float(np.abs(np.asarray(z["mu"], float)).max()) if np.asarray(z["mu"]).size else np.nan,
            "sigma_min": float(sig.min()) if sig.size else np.nan, "sigma_max": float(sig.max()) if sig.size else np.nan,
            "w0_hat": float(z["w0"]), "w_hat": float(z["w"]), "w_true": float(d["w"]), "w0_true": float(d["w0"]),
            "max_eta_x": r.max_eta_x, "max_eta_y": float(r.max_eta_y), "runtime_s": float(r.runtime_s)})
    q = pd.DataFrame(rows)
    q["rmse_abs_diff"] = (q.rmse_csv - q.rmse_indep).abs()
    q["q_rise_last10_over_sd"] = q.q_rise_last10 / q.q_step_sd_21_40
    q["w_rel_err"] = q.w_hat / q.w_true - 1
    pair = []
    for (reg, k, rep, arm), g in q.groupby(["regime", "k_true", "rep", "arm"]):
        if len(g) != 2:
            continue
        a, b = (zest[f] for f in g.sort_values("t").fit_id)
        pair.append({"regime": reg, "k_true": k, "rep": rep, "arm": arm,
                     "rmse_absdiff_inits": float(abs(g.rmse_csv.diff().iloc[-1])),
                     "z_dist_between_inits": rmse_indep(a, b), "rmse_mean": float(g.rmse_csv.mean()),
                     "q_final_absdiff": float(abs(g.q_final.diff().iloc[-1]))})
    rep = {"ok_fits": int((df.status == "OK").sum()), "npz_missing_or_hash_mismatch": bad_hash,
           "nonfinite_npz": nonfinite, "data_hash_mismatch_vs_csv": bad_data, "data_hash_mismatch_vs_preflight": bad_pre,
           "preflight_keys_checked": bool(isinstance(pre, dict)),
           "rmse_recomputed": len(q), "rmse_max_abs_diff": float(q.rmse_abs_diff.max()) if len(q) else None}
    return q, {"pairs": pd.DataFrame(pair), **rep}


def tables(q: pd.DataFrame, pairs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    info = pd.read_csv(an.OUT / "r1a" / "protocol" / "information_pre_fit.csv")
    pred = info.groupby(["regime", "k_true", "rep", "xset"]).pred_rmse.mean()
    ds = q.groupby(["regime", "k_true", "rep", "arm"]).agg(rmse=("rmse_csv", "mean"), runtime=("runtime_s", "mean"),
                                                             w_rel_err=("w_rel_err", "mean")).reset_index()
    ds["xset"] = ds.arm.map(lambda a: "none" if a == "YO" else a.split("-")[0])
    ds["pred"] = [pred.get((r.regime, r.k_true, r.rep, r.xset), np.nan) for r in ds.itertuples()]
    ds["gap"], ds["ratio"] = ds.rmse - ds.pred, ds.rmse / ds.pred
    k_tab = []
    for (reg, k, arm), g in ds.groupby(["regime", "k_true", "arm"]):
        lo, hi = an.tci(g.rmse)
        glo, ghi = an.tci(g.gap)
        k_tab.append({"regime": reg, "k_true": k, "arm": arm, "n_datasets": len(g), "rmse_mean": g.rmse.mean(),
                      "rmse_t_lo": lo, "rmse_t_hi": hi, "rmse_sd": g.rmse.std(ddof=1), "pred_mean": g.pred.mean(),
                      "gap_mean": g.gap.mean(), "gap_t_lo": glo, "gap_t_hi": ghi, "ratio_mean": g.ratio.mean(),
                      "w_rel_err_mean": g.w_rel_err.mean(), "runtime_mean_s": g.runtime.mean()})
    qt = q.groupby(["regime", "k_true", "arm"]).agg(
        n_fits=("fit_id", "size"), q_rise_last10_mean=("q_rise_last10", "mean"), q_rise_last10_max=("q_rise_last10", "max"),
        q_step_sd=("q_step_sd_21_40", "mean"), rise_over_sd_mean=("q_rise_last10_over_sd", "mean"),
        frac_rise_gt_1sd=("q_rise_last10_over_sd", lambda v: float((v > 1).mean())),
        q_iter_decreases_mean=("q_iter_decreases", "mean"), q_iter_decreases_last20_mean=("q_iter_decreases_last20", "mean"),
        mstep_q_decreases=("mstep_q_decreases", "sum"), f_rownorm_max=("f_rownorm_max", "max"),
        mu_abs_max=("mu_abs_max", "max"), w_hat_min=("w_hat", "min"), w_hat_max=("w_hat", "max"),
        max_eta_y=("max_eta_y", "max"), runtime_mean_s=("runtime_s", "mean"), runtime_max_s=("runtime_s", "max")).reset_index()
    it = pairs.groupby(["regime", "k_true", "arm"]).agg(
        n_datasets=("rep", "size"), rmse_absdiff_mean=("rmse_absdiff_inits", "mean"),
        rmse_absdiff_max=("rmse_absdiff_inits", "max"), z_dist_mean=("z_dist_between_inits", "mean"),
        z_dist_max=("z_dist_between_inits", "max"), rmse_mean=("rmse_mean", "mean")).reset_index()
    it["z_dist_over_rmse"] = it.z_dist_mean / it.rmse_mean
    return {"qa_dataset_level.csv": ds, "qa_rmse_by_k.csv": pd.DataFrame(k_tab), "qa_q_trajectory_by_k.csv": qt,
            "qa_init_dependence_by_k.csv": it}


def figures(ds: pd.DataFrame, q: pd.DataFrame, pairs: pd.DataFrame) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2, "savefig.dpi": 200})
    made = []
    ks = sorted(ds.k_true.unique())

    def band(ax, g, col, yname, label, ls="-", marker="o"):
        s = g.groupby("k_true")[yname].agg(["mean", "std", "count"])
        from scipy import stats
        h = stats.t.ppf(0.975, s["count"] - 1) * s["std"] / np.sqrt(s["count"])
        ax.errorbar(s.index, s["mean"], yerr=h, color=col, ls=ls, marker=marker, ms=5, capsize=2, label=label, lw=2)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(QA / name)
        plt.close(fig)
        made.append(name)

    I = ds[ds.regime == "I"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, arms, ttl in ((axs[0], ("P-COR", "P-FG", "YO"), "Poisson X (d = 15)"), (axs[1], ("M-COR", "M-FG", "YO"), "mixed X (d = 15)")):
        for a in arms:
            band(ax, I[I.arm == a], COL[a], "rmse", LAB[a])
        pr = I[I.arm == arms[0]].groupby("k_true").pred.mean()
        ax.plot(pr.index, pr.values, color=COL[arms[0]], ls=":", lw=1.5, label="predicted from the true parameters (with X)")
        ax.set(title=f"Regime I: RMSE(Z) vs true K - {ttl}", xlabel="true K", xticks=ks)
        ax.legend(frameon=False, fontsize=8)
    axs[0].set_ylabel("RMSE(Z), mean of 10 datasets, t 95% CI")
    save(fig, "fig_r1a_rmse_vs_k_regimeI.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for a in ARMS:
        band(ax, I[I.arm == a], COL[a], "gap", LAB[a])
    ax.axhline(0, color="#999", lw=1)
    ax.set(title="Regime I: observed RMSE(Z) minus predicted RMSE", xlabel="true K", xticks=ks,
           ylabel="observed - predicted (t 95% CI)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_r1a_gap_vs_k_regimeI.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    w = I.pivot_table(index=["k_true", "rep"], columns="arm", values="rmse").reset_index()
    for (a, b, c) in (("P-FG", "P-COR", COL["P-FG"]), ("M-FG", "M-COR", COL["M-FG"])):
        w["d"] = w[a] - w[b]
        band(axs[0], w, c, "d", f"{a} - {b}")
    for (a, b, c) in (("YO", "P-COR", COL["P-COR"]), ("YO", "M-COR", COL["M-COR"])):
        w["d"] = w[a] - w[b]
        band(axs[1], w, c, "d", f"{a} - {b}")
    for ax, ttl in zip(axs, ("Cost of fitting X as Gaussian (misspecified - correct)", "Gain from using X (Y only - with X)")):
        ax.axhline(0, color="#999", lw=1)
        ax.set(title=f"Regime I: {ttl}", xlabel="true K", xticks=ks, ylabel="paired RMSE(Z) difference (t 95% CI)")
        ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_r1a_paired_contrasts_regimeI.png")

    T = ds[ds.regime == "T"]
    if len(T):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for a in ("P-COR", "P-FG", "YO"):
            band(ax, I[(I.arm == a) & I.k_true.isin(T.k_true.unique())], COL[a], "rmse", f"{a}, regime I")
            band(ax, T[T.arm == a], COL[a], "rmse", f"{a}, regime T", ls="--", marker="s")
        ax.set(title="Regime I (per-direction information fixed) vs T (total fixed)", xlabel="true K",
               xticks=sorted(T.k_true.unique()), ylabel="RMSE(Z) (t 95% CI)")
        ax.legend(frameon=False, fontsize=8, ncol=2)
        save(fig, "fig_r1a_regime_I_vs_T.png")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    qI, pI = q[q.regime == "I"], pairs[pairs.regime == "I"]
    for a in ARMS:
        band(axs[0], qI[qI.arm == a], COL[a], "runtime_s", a)
        band(axs[1], qI[qI.arm == a], COL[a], "q_rise_last10_over_sd", a)
        band(axs[2], pI[pI.arm == a], COL[a], "z_dist_between_inits", a)
    axs[0].set(title="Runtime per fit (8 parallel workers)", ylabel="seconds")
    axs[1].set(title="Rise of Q, iterations 31-40 vs 21-30, in units of the step SD", ylabel="rise / SD")
    axs[1].axhline(0, color="#999", lw=1)
    axs[2].set(title="Distance between the Z estimates of the 2 initial values", ylabel="RMSE between inits (after rotation)")
    for ax in axs:
        ax.set(xlabel="true K", xticks=ks)
        ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_r1a_runtime_q_init_regimeI.png")
    return made


def main() -> None:
    QA.mkdir(parents=True, exist_ok=False)
    df = pd.read_csv(RUN / "per_fit.csv")
    q, rep = per_fit_qa(df)
    pairs = rep.pop("pairs")
    tabs = tables(q, pairs)
    q.to_csv(QA / "qa_per_fit.csv", index=False, lineterminator="\n")
    pairs.to_csv(QA / "qa_init_pairs.csv", index=False, lineterminator="\n")
    for name, t in tabs.items():
        t.to_csv(QA / name, index=False, lineterminator="\n")
    rep["figures"] = figures(tabs["qa_dataset_level.csv"], q, pairs)
    rep.update(per_fit_sha256=an.sha(RUN / "per_fit.csv"), protocol_sha256=an.sha(an.OUT / "r1a" / "protocol" / "protocol.json"),
               status=df.status.value_counts().to_dict(), rows=len(df),
               q_rise_last10_over_sd_max=float(q.q_rise_last10_over_sd.max()),
               f_rownorm_max=float(q.f_rownorm_max.max()), mu_abs_max=float(q.mu_abs_max.max()),
               w_hat_range=[float(q.w_hat.min()), float(q.w_hat.max())], max_eta_y=float(q.max_eta_y.max()),
               external_backup_of_npz="none (states exist only on this PC)")
    (QA / "qa_summary.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rep, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
