"""R1B v2: independent QA, descriptive tables and figures.  Written and committed BEFORE any R1B v2 fit was run.

NOT the pre-specified analysis (analyze_formal_r1r3_v2.py R1B2 is frozen in the v2 protocol).  Everything here is a
re-check by an independent code path (QA) or a DESCRIPTIVE supplement.  Run it AFTER `analyze_formal_r1r3_v2.py R1B2`.

  python qa_formal_r1b_v2.py      ->  expfam/results/formal_r1r3_20261207/r1b_v2/qa/   (refuses to overwrite)

Fixed here before the results:
  * the selection is recomputed from per_fit.csv by a second implementation (dataset = (regime, arm, K_TRUE, rep); mean
    of the 2 initial values per candidate; argmin; ties within 1e-9 -> smaller K; C_Lap only when every candidate fit
    has status OK) and compared row by row with analysis/r1b2_selection.csv.
  * RMSE(Z) is recomputed (scipy Procrustes) only for the K = K_TRUE fits; the CSV has no RMSE for K != K_TRUE.
  * K_TRUE = 1 is reported separately (no smaller candidate exists), as in the protocol.
  * every statement about a selected K is 'at 40 fixed iterations'.  No convergence claim (KI-024).  C_Q is a Q-based
    complete-data criterion, not Schwarz BIC (KI-010).
Unit of replication = dataset; the 2 initial values are never counted as independent samples.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa_formal_r1a as q1  # noqa: E402
import run_formal_r1b_v2 as rb2  # noqa: E402

an = q1.an
r3d, kd, rr3, v2 = an.r3d, q1.kd, an.rr3, rb2.v2
RUN = rb2.OUT / "run"
QA = rb2.OUT / "qa"
TIE = 1e-9
ARM_COL = {"P-COR": "#0072B2", "P-FG": "#E69F00", "M-COR": "#009E73"}
OUT_COL = {"under": "#7A9CC6", "correct": "#3B3B3B", "over": "#E0A458"}


def npz_checks(df: pd.DataFrame, man: dict, run: Path, pre: dict | None, n_iter: int = 40) -> tuple[pd.DataFrame, dict]:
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
        fn = np.linalg.norm(F, axis=1) if F.size else np.array([])
        same_k = int(j["k"]) == int(j["k_true"])
        rows.append({
            "fit_id": r.fit_id, "regime": j["regime"], "arm": j["arm"], "k_true": int(j["k_true"]), "rep": int(j["rep"]),
            "k": int(j["k"]), "dk": int(j["k"]) - int(j["k_true"]), "t": int(j["t"]), "q_len": int(len(qa_)),
            "rmse_csv": float(r.rmse_c_mean) if same_k else np.nan,
            "rmse_indep": q1.rmse_indep(zm, d["Z"]) if same_k else np.nan,
            "q_rise_last10": float(qa_[n_iter - 10:n_iter].mean() - qa_[n_iter - 20:n_iter - 10].mean()),
            "q_step_sd_last20": float(step[n_iter - 21:n_iter - 1].std(ddof=1)),
            "mstep_q_decreases": int(r.mstep_q_decreases), "f_rownorm_max": float(fn.max()) if fn.size else np.nan,
            "mu_abs_max": float(np.abs(np.asarray(z["mu"], float)).max()) if np.asarray(z["mu"]).size else np.nan,
            "w_hat": float(z["w"]), "max_eta_x": r.max_eta_x, "max_eta_y": float(r.max_eta_y),
            "znorm2_max_hat": float((zm ** 2).sum(1).max()), "runtime_s": float(r.runtime_s),
            "num_iter": int(r.num_iter)})
    q = pd.DataFrame(rows)
    q["rmse_abs_diff"] = (q.rmse_csv - q.rmse_indep).abs()
    q["q_rise_over_sd"] = q.q_rise_last10 / q.q_step_sd_last20
    rep = {"ok_fits": int((df.status == "OK").sum()), "npz_missing_or_hash_mismatch": bad_npz, "nonfinite_npz": nonfinite,
           "data_hash_mismatch_vs_csv": bad_data, "data_hash_mismatch_vs_preflight": bad_pre,
           "q_length_not_40": int((q.q_len != n_iter).sum()), "rmse_recomputed": int(q.rmse_indep.notna().sum()),
           "rmse_max_abs_diff": float(q.rmse_abs_diff.max()) if q.rmse_abs_diff.notna().any() else None}
    return q, rep


def selection_indep(df: pd.DataFrame, states=(10, 20, 40)) -> pd.DataFrame:
    """Second implementation of the selection rule (no call into the frozen analysis)."""
    out = []
    ok = df[df.status == "OK"]
    for (reg, arm, kt, rep_), g in ok.groupby(["regime", "arm", "k_true", "rep"]):
        cands = list(range(max(1, int(kt) - 3), int(kt) + 4))
        cnt = g.groupby("k").t.nunique()
        complete = sorted(cnt.index) == cands and bool((cnt == 2).all())
        for it in states:
            for crit in ("C_Q", "C_Lap"):
                sel = np.nan
                if complete and not (crit == "C_Lap" and (g[f"C_Lap_status_{it}"] != "OK").any()):
                    vals = [(k, g.loc[g.k == k, f"{crit}_{it}"].astype(float).mean()) for k in cands]
                    if all(np.isfinite(v) for _, v in vals):
                        best = min(v for _, v in vals)
                        sel = float(min(k for k, v in vals if v <= best + TIE))
                out.append({"regime": reg, "arm": arm, "k_true": int(kt), "dataset_id": f"KT{int(kt)}-r{int(rep_)}",
                            "iter": it, "criterion": crit, "k_selected_indep": sel})
    return pd.DataFrame(out)


def compare_selection(ind: pd.DataFrame, frozen: pd.DataFrame) -> dict:
    key = ["regime", "arm", "k_true", "dataset_id", "iter", "criterion"]
    m = ind.merge(frozen[key + ["k_selected"]], on=key, how="outer", indicator=True)
    a, b = m.k_selected_indep.to_numpy(float), m.k_selected.to_numpy(float)
    differ = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return {"selection_rows_indep": int(len(ind)), "selection_rows_frozen": int(len(frozen)),
            "selection_rows_unmatched": int((m._merge != "both").sum()), "selection_rows_differ": int(differ.sum())}


def tables(df: pd.DataFrame, q: pd.DataFrame, ind: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ind = ind.copy()
    ind["outcome"] = np.where(ind.k_selected_indep.isna(), "incomplete",
                              np.where(ind.k_selected_indep == ind.k_true, "correct",
                                       np.where(ind.k_selected_indep < ind.k_true, "under", "over")))
    ind["k_true_1"] = ind.k_true == 1
    tally = []
    for key, g in ind.groupby(["regime", "arm", "criterion", "iter", "k_true"]):
        n, c = int((g.outcome != "incomplete").sum()), int((g.outcome == "correct").sum())
        lo, hi = an.wilson(c, n)
        tally.append({**dict(zip(["regime", "arm", "criterion", "iter", "k_true"], key)), "n": n, "correct": c,
                      "under": int((g.outcome == "under").sum()), "over": int((g.outcome == "over").sum()),
                      "incomplete": int((g.outcome == "incomplete").sum()), "wilson_lo": lo, "wilson_hi": hi,
                      "mean_selected_minus_true": float((g.k_selected_indep - g.k_true).mean())})
    pooled = []
    for key, g in ind[~ind.k_true_1].groupby(["regime", "arm", "criterion", "iter"]):
        n, c = int((g.outcome != "incomplete").sum()), int((g.outcome == "correct").sum())
        lo, hi = an.wilson(c, n)
        pooled.append({**dict(zip(["regime", "arm", "criterion", "iter"], key)), "k_true_range": "2..9 present in the cell",
                       "n": n, "correct": c, "under": int((g.outcome == "under").sum()),
                       "over": int((g.outcome == "over").sum()), "wilson_lo": lo, "wilson_hi": hi})
    ok = df[df.status == "OK"].copy()
    ok["dk"] = ok.k - ok.k_true
    prof = []
    for crit in ("C_Q", "C_Lap"):
        col = f"{crit}_40"
        m = ok.groupby(["regime", "arm", "k_true", "rep", "k"])[col].mean().reset_index()
        ref = m[m.k == m.k_true].rename(columns={col: "ref"})[["regime", "arm", "k_true", "rep", "ref"]]
        m = m.merge(ref, on=["regime", "arm", "k_true", "rep"])
        m["rel"], m["dk"] = m[col] - m.ref, m.k - m.k_true
        for key, g in m.groupby(["regime", "arm", "k_true", "dk"]):
            prof.append({**dict(zip(["regime", "arm", "k_true", "dk"], key)), "criterion": crit, "n_datasets": len(g),
                         "mean_minus_at_true": g.rel.mean(), "min": g.rel.min(), "max": g.rel.max(),
                         "n_below_true": int((g.rel < 0).sum())})
    byk = q.groupby(["regime", "arm", "k_true", "dk"]).agg(
        n=("fit_id", "size"), q_rise_over_sd_mean=("q_rise_over_sd", "mean"), q_rise_over_sd_max=("q_rise_over_sd", "max"),
        mstep_q_decreases=("mstep_q_decreases", "sum"), f_rownorm_max=("f_rownorm_max", "max"),
        znorm2_max_hat=("znorm2_max_hat", "max"), max_eta_y=("max_eta_y", "max"), w_min=("w_hat", "min"),
        w_max=("w_hat", "max"), runtime_mean_s=("runtime_s", "mean")).reset_index()
    lap = (ok.melt(id_vars=["regime", "arm", "k_true", "k"], value_vars=[f"C_Lap_status_{s}" for s in (10, 20, 40)],
                   var_name="state", value_name="lap_status").groupby(["regime", "arm", "state", "lap_status"]).size()
           .reset_index(name="n_fits"))
    return {"qa_selection_indep.csv": ind, "qa_selection_tally.csv": pd.DataFrame(tally),
            "qa_selection_pooled.csv": pd.DataFrame(pooled), "qa_criterion_profile.csv": pd.DataFrame(prof),
            "qa_fit_diagnostics_by_candidate.csv": byk, "qa_clap_status.csv": lap}


def figures(tabs: dict[str, pd.DataFrame], out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
    tally, prof, ind = tabs["qa_selection_tally.csv"], tabs["qa_criterion_profile.csv"], tabs["qa_selection_indep.csv"]
    names = []

    def grid(ax):
        ax.grid(True, color="#E6E6E6", lw=0.6)
        ax.set_axisbelow(True)

    # 1. share of datasets with the correct K at iteration 40, by K_TRUE
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, crit in zip(axes, ("C_Q", "C_Lap")):
        s = tally[(tally.regime == "I") & (tally.criterion == crit) & (tally.iter == 40)]
        for i, (arm, g) in enumerate(s.groupby("arm")):
            g = g[g.n > 0].sort_values("k_true")
            y = g.correct / g.n
            ax.errorbar(g.k_true + (i - 1) * 0.12, y, yerr=[np.clip(y - g.wilson_lo, 0, None), np.clip(g.wilson_hi - y, 0, None)], marker="o", ms=4, lw=1.5,
                        capsize=2, color=ARM_COL.get(arm, "#555555"), label=arm)
        ax.axvspan(0.5, 1.5, color="#F2F2F2", zorder=0)
        ax.set_title(f"{crit}: correct K at 40 fixed iterations (regime I)")
        ax.set_xlabel("K_TRUE  (K_TRUE = 1 shaded: no smaller candidate)")
        ax.set_ylim(-0.03, 1.03)
        grid(ax)
        ax.legend(frameon=False)
    axes[0].set_ylabel("share of 10 datasets, Wilson 95% CI")
    fig.tight_layout()
    names.append("fig_r1b2_correct_by_ktrue.png")
    fig.savefig(out / names[-1])
    plt.close(fig)

    # 2. under / correct / over at iteration 40
    cells = [(r, a, c) for r, a in (("I", "P-COR"), ("I", "P-FG"), ("I", "M-COR"), ("T", "P-COR")) for c in ("C_Q", "C_Lap")]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4), sharey=True)
    for ax, (reg, arm, crit) in zip(axes.T.ravel(), cells):
        s = tally[(tally.regime == reg) & (tally.arm == arm) & (tally.criterion == crit) & (tally.iter == 40)].sort_values("k_true")
        bottom = np.zeros(len(s))
        for o in ("under", "correct", "over"):
            ax.bar(s.k_true.astype(str), s[o], bottom=bottom, color=OUT_COL[o], label=o, edgecolor="white", lw=1)
            bottom += s[o].to_numpy(float)
        ax.set_title(f"regime {reg}, {arm}, {crit}", fontsize=9)
        ax.set_xlabel("K_TRUE")
    axes[0, 0].set_ylabel("datasets")
    axes[1, 0].set_ylabel("datasets")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    names.append("fig_r1b2_under_correct_over.png")
    fig.savefig(out / names[-1])
    plt.close(fig)

    # 3. criterion profile around K_TRUE (C_Q, iteration 40, P-COR, regime I)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, crit in zip(axes, ("C_Q", "C_Lap")):
        s = prof[(prof.regime == "I") & (prof.arm == "P-COR") & (prof.criterion == crit)]
        kts = sorted(s.k_true.unique())
        cmap = plt.get_cmap("viridis")
        for i, kt in enumerate(kts):
            g = s[s.k_true == kt].sort_values("dk")
            ax.plot(g.dk, g.mean_minus_at_true, marker="o", ms=3, lw=1.3, color=cmap(i / max(1, len(kts) - 1)), label=f"K_TRUE={kt}")
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_title(f"{crit}(k) - {crit}(K_TRUE), P-COR, regime I, iteration 40")
        ax.set_xlabel("k - K_TRUE")
        grid(ax)
    axes[0].set_ylabel("mean over datasets (smaller is preferred)")
    axes[1].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    names.append("fig_r1b2_criterion_profile.png")
    fig.savefig(out / names[-1])
    plt.close(fig)

    # 4. truncation: correct share at iterations 10 / 20 / 40 (K_TRUE 2..9 pooled per K_TRUE)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, crit in zip(axes, ("C_Q", "C_Lap")):
        s = tally[(tally.regime == "I") & (tally.arm == "P-COR") & (tally.criterion == crit)]
        for it, ls in ((10, ":"), (20, "--"), (40, "-")):
            g = s[(s.iter == it) & (s.n > 0)].sort_values("k_true")
            ax.plot(g.k_true, g.correct / g.n, ls=ls, marker="o", ms=3, lw=1.5, color="#0072B2", label=f"iteration {it}")
        ax.set_title(f"{crit}, P-COR, regime I: effect of the number of iterations")
        ax.set_xlabel("K_TRUE")
        ax.set_ylim(-0.03, 1.03)
        grid(ax)
        ax.legend(frameon=False)
    axes[0].set_ylabel("share of datasets with the correct K")
    fig.tight_layout()
    names.append("fig_r1b2_truncation.png")
    fig.savefig(out / names[-1])
    plt.close(fig)

    # 5. distribution of selected K - K_TRUE (C_Q, iteration 40), per arm
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    s = ind[(ind.regime == "I") & (ind.criterion == "C_Q") & (ind.iter == 40) & (ind.k_true >= 2)].dropna(subset=["k_selected_indep"])
    arms = [a for a in ARM_COL if a in set(s.arm)]
    for i, arm in enumerate(arms):
        d = (s[s.arm == arm].k_selected_indep - s[s.arm == arm].k_true).value_counts().sort_index()
        ax.bar(d.index + (i - (len(arms) - 1) / 2) * 0.27, d.values, width=0.25, color=ARM_COL[arm], label=arm)
    ax.set_xlabel("selected K - K_TRUE  (C_Q, 40 fixed iterations, K_TRUE >= 2, regime I)")
    ax.set_ylabel("datasets")
    ax.legend(frameon=False)
    grid(ax)
    fig.tight_layout()
    names.append("fig_r1b2_selected_minus_true.png")
    fig.savefig(out / names[-1])
    plt.close(fig)
    return names


def main() -> None:
    frozen_path = an.AN / "r1b2_selection.csv"
    if not frozen_path.exists():
        raise SystemExit("run `python analyze_formal_r1r3_v2.py R1B2` first")
    QA.mkdir(parents=True, exist_ok=False)
    df = pd.read_csv(RUN / "per_fit.csv")
    man = {j["fit_id"]: j for j in v2.manifest()}
    pre = json.loads((rb2.OUT / "protocol" / "preflight.json").read_text())
    q, rep = npz_checks(df, man, RUN, pre)
    ind = selection_indep(df)
    rep.update(compare_selection(ind, pd.read_csv(frozen_path)))
    tabs = tables(df, q, ind)
    q.to_csv(QA / "qa_per_fit.csv", index=False, lineterminator="\n")
    for name, t in tabs.items():
        t.to_csv(QA / name, index=False, lineterminator="\n")
    r1a = pd.read_csv(an.OUT / "r1a" / "run" / "per_fit.csv").set_index("fit_id")
    tw = v2.r1a_twin_map()
    mine = df[df.fit_id.isin(tw)].set_index("fit_id")
    twin = pd.DataFrame({"r1b2": mine.rmse_c_mean_40.astype(float),
                         "r1a": r1a.rmse_c_mean.reindex([tw[i] for i in mine.index]).to_numpy(float),
                         "same_data": (mine.x_hash.to_numpy() == r1a.x_hash.reindex([tw[i] for i in mine.index]).to_numpy())
                         & (mine.y_hash.to_numpy() == r1a.y_hash.reindex([tw[i] for i in mine.index]).to_numpy())})
    twin["abs_diff"] = (twin.r1b2 - twin.r1a).abs()
    twin.to_csv(QA / "qa_r1a_twins.csv", lineterminator="\n")
    rep.update(figures=figures(tabs, QA), rows=len(df), planned=len(man), status=df.status.value_counts().to_dict(),
               missing=sorted(set(man) - set(df.fit_id)), duplicates=int(df.fit_id.duplicated().sum()),
               nonfinite_criteria_in_ok_rows=int((~np.isfinite(df.loc[df.status == "OK", ["C_Q_10", "C_Q_20", "C_Q_40"]].astype(float))).sum().sum()),
               per_fit_sha256=an.sha(RUN / "per_fit.csv"), protocol_sha256=an.sha(rb2.OUT / "protocol" / "protocol.json"),
               mstep_q_decreases_by_arm=df.groupby("arm").mstep_q_decreases.sum().astype(int).to_dict(),
               q_rise_over_sd_max=float(q.q_rise_over_sd.max()), f_rownorm_max=float(q.f_rownorm_max.max()),
               w_hat_range=[float(q.w_hat.min()), float(q.w_hat.max())],
               r1a_twins={"n": int(len(twin)), "same_data": int(twin.same_data.sum()),
                          "max_abs_diff_rmse": float(twin.abs_diff.max()), "n_identical": int((twin.abs_diff == 0).sum())},
               external_backup_of_npz="see the report; this script does not check any backup")
    (QA / "qa_summary.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rep, indent=1, default=str)[:3500])


if __name__ == "__main__":
    main()
