"""EXPLORATORY post-hoc analysis (2026-12-14, written AFTER the FORMAL DENS / BAL results were seen) of C_Q
under-selection, and of the M-step Q decreases of YO fits.  Saved results only: per_fit.csv files, the DENS / BAL
protocol information_pre_fit.csv and the NPZ arrays q_before / q_after.  No fit; no criterion is re-evaluated.

Definitions (FACT, code):
  C_Q(k)   = -2 Q_strict(k) + p_k ln n          (eval_utils.calc_bic_exp; Poisson X: p_k = k d - k (k - 1) / 2)
  C_Lap(k) = -2 ell_Lap(k) + p_k ln n           (run_formal_robust.eval_state -> laplace_k_criterion_v2.evaluate with
                                                 d_K = loading_parameter_count(k, d) = p_k and N = n)
  -> the penalty is the SAME in both; C_Q(k) - C_Lap(k) = -2 (Q_strict(k) - ell_Lap(k)) =: G(k).
  Q_strict = average over the L = 10 Z draws of the last E-step of log p(X, Y, Z | theta), including the N(0, I) prior of Z
  and every normalising constant (eval_utils.calc_Q_dual_strict_exp).  ell_Lap = Laplace approximation of
  log p(X, Y | theta) at the same fitted theta.  Selection: argmin over the candidates of the 2-init mean (ties within
  1e-9 -> smaller K), as the frozen analyses.
DERIVED: log p(X, Y | theta) = E_post[log p(X, Y, Z | theta)] + H[p(Z | X, Y, theta)], so G(k) ~ 2 H_k (differential
  entropy of the posterior of Z) up to the MC error of Q_strict and the error of the Laplace approximation.  The split of
  ell_Lap into Phi(Zhat), (nK/2) ln 2 pi and -1/2 ln|H| is NOT saved (only C_Lap); it is not recomputed here.

usage: python analyze_cq_underselection.py      -> expfam/results/formal_cq_underselection_20261214/ (write-once)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_formal_r1r3 as a1  # noqa: E402
import run_formal_dens_bal as run  # noqa: E402

DB, rk = run.DB, run.rk
OUT = run.ROOT / "expfam" / "results" / "formal_cq_underselection_20261214"
STATES = (10, 20, 40)
N, D = DB.N, DB.D
TIE = 1e-9
SOURCES = {"dens_bal_per_fit": run.OUT / "run" / "per_fit.csv",
           "r1b_v2_per_fit": run.R1 / "r1b_v2" / "run" / "per_fit.csv",
           "r1a_per_fit": run.R1 / "r1a" / "run" / "per_fit.csv",
           "dens_bal_information": run.PDIR / "information_pre_fit.csv",
           "dens_bal_k_selection": run.OUT / "analysis" / "k_selection.csv"}
R1A_STATES = [run.R1 / "r1a" / "run" / "states",
              run.ORIGINAL_RUN_ROOT / run.R1.relative_to(run.ROOT) / "r1a" / "run" / "states"]


def p_k(k) -> np.ndarray:
    k = np.asarray(k, int)
    return k * D - k * (k - 1) // 2


# ------------------------------------------------------------------------------------------------ K-selection table
def k_fits() -> pd.DataFrame:
    new = pd.read_csv(SOURCES["dens_bal_per_fit"])
    new = new[new.kind == "K"].copy()
    rb = DB.r1b2_map()
    r1b = pd.read_csv(SOURCES["r1b_v2_per_fit"]).set_index("fit_id")
    base = r1b.loc[list(rb.values())].reset_index()
    base["cell"], base["ycond"], base["lam"] = DB.cell_name("D020", 2.0), "D020", 2.0
    cols = ["fit_id", "cell", "ycond", "lam", "k_true", "rep", "k", "t", "status", "q_rel_change_last"] + [
        f"{c}_{s}" for s in STATES for c in ("Q_strict", "C_Q", "C_Lap", "C_Lap_status")]
    return pd.concat([new[cols], base[cols]], ignore_index=True)


def profile(kf: pd.DataFrame) -> pd.DataFrame:
    """Per dataset x candidate x state: 2-init means and the decomposition."""
    rows = []
    for s in STATES:
        g = (kf.groupby(["cell", "ycond", "lam", "k_true", "rep", "k"])
             .agg(Q=(f"Q_strict_{s}", "mean"), CQ=(f"C_Q_{s}", "mean"), CLap=(f"C_Lap_{s}", "mean"),
                  lap_ok=(f"C_Lap_status_{s}", lambda x: bool((x == "OK").all())), n_init=("t", "size"))
             .reset_index())
        g["state"] = s
        rows.append(g)
    pr = pd.concat(rows, ignore_index=True)
    pr["pen"] = p_k(pr.k) * np.log(N)
    pr["ell"] = -(pr.CLap - pr.pen) / 2
    pr["G"] = pr.CQ - pr.CLap
    pr["identity_resid"] = pr.CQ - (-2 * pr.Q + pr.pen)          # FACT check of C_Q = -2 Q + p ln n
    return pr


def _argmin(v: pd.Series) -> int:
    m = v.min()
    return int(v.index[(v - m).abs() <= TIE].min())


def selection(pr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in pr.groupby(["cell", "ycond", "lam", "k_true", "rep", "state"]):
        g = g.set_index("k")
        rows.append(dict(zip(["cell", "ycond", "lam", "k_true", "rep", "state"], key),
                         sel_CQ=_argmin(g.CQ), sel_CLap=_argmin(g.CLap) if g.lap_ok.all() else np.nan))
    return pd.DataFrame(rows)


def boundary(pr: pd.DataFrame, sel: pd.DataFrame) -> pd.DataFrame:
    """(K_TRUE vs K_TRUE - 1) and (K_TRUE vs the C_Q choice): differences of each term (positive = favours the lower K)."""
    idx = pr.set_index(["cell", "k_true", "rep", "state", "k"]).sort_index()
    rows = []
    for r in sel.itertuples():
        kt = int(r.k_true)
        for name, lo in (("kt_minus_1", kt - 1), ("cq_choice", int(r.sel_CQ))):
            if lo == kt or lo < 1:
                continue
            a, b = idx.loc[(r.cell, kt, r.rep, r.state, kt)], idx.loc[(r.cell, kt, r.rep, r.state, lo)]
            dq = a.Q - b.Q
            rows.append({"cell": r.cell, "ycond": r.ycond, "lam": r.lam, "k_true": kt, "rep": r.rep, "state": r.state,
                         "pair": name, "k_low": lo, "sel_CQ": r.sel_CQ, "sel_CLap": r.sel_CLap,
                         "Q_gain": dq, "minus2_dQ": -2 * dq, "d_pen": a.pen - b.pen, "d_CQ": a.CQ - b.CQ,
                         "ell_gain": a.ell - b.ell, "minus2_d_ell": -2 * (a.ell - b.ell), "d_CLap": a.CLap - b.CLap,
                         "d_G": a.G - b.G, "Q_gain_needed": (a.pen - b.pen) / 2,
                         "class": ("Q_not_higher_at_KT" if dq <= 0 else
                                   "Q_gain_below_half_penalty" if dq < (a.pen - b.pen) / 2 else
                                   "Q_gain_exceeds_half_penalty")})
    return pd.DataFrame(rows)


def boundary_summary(bd: pd.DataFrame) -> pd.DataFrame:
    g = bd[bd.pair == "kt_minus_1"].groupby(["cell", "k_true", "state"])
    out = g.agg(n=("rep", "size"), cq_prefers_lower=("d_CQ", lambda x: int((x > 0).sum())),
                clap_prefers_lower=("d_CLap", lambda x: int((x > 0).sum())),
                Q_gain_median=("Q_gain", "median"), Q_gain_needed=("Q_gain_needed", "first"),
                ell_gain_median=("ell_gain", "median"), d_G_median=("d_G", "median"),
                d_G_min=("d_G", "min"), d_G_max=("d_G", "max"),
                n_Q_not_higher=("class", lambda x: int((x == "Q_not_higher_at_KT").sum())),
                n_Q_below_half_pen=("class", lambda x: int((x == "Q_gain_below_half_penalty").sum())),
                n_Q_exceeds=("class", lambda x: int((x == "Q_gain_exceeds_half_penalty").sum())))
    return out.reset_index()


def info_relation(bd: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    inf = pd.read_csv(SOURCES["dens_bal_information"])
    inf = inf[inf.xset == "P"]
    b = bd[(bd.pair == "kt_minus_1") & (bd.state == 40)].merge(
        inf, on=["k_true", "rep", "ycond", "lam"], how="left", validate="many_to_one")
    b["Q_margin"] = b.Q_gain - b.Q_gain_needed                  # > 0 <=> C_Q prefers K_TRUE over K_TRUE - 1
    feats = ["density_obs", "iy_per_direction_pop", "lambda_x_pop", "jy_nodemean_eigmin", "jy_node_eigmin_median",
             "jy_node_eigmin_p10", "sample_jx_eigmin", "total_eigmin", "isolated"]
    rows = []
    for kt, g in b.groupby("k_true"):
        for f in feats:
            for y in ("Q_margin", "Q_gain", "d_G", "ell_gain"):
                rho, p = spearmanr(g[f], g[y])
                rows.append({"k_true": kt, "feature": f, "outcome": y, "n_datasets": len(g), "spearman": rho,
                             "p_descriptive": p})
    return b, pd.DataFrame(rows)


def iteration(pr: pd.DataFrame, sel: pd.DataFrame, bd: pd.DataFrame, kf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cell, kt), g in sel.groupby(["cell", "k_true"]):
        for s in STATES:
            h = g[g.state == s]
            b = bd[(bd.cell == cell) & (bd.k_true == kt) & (bd.state == s) & (bd.pair == "kt_minus_1")]
            rows.append({"cell": cell, "k_true": kt, "state": s, "cq_correct": int((h.sel_CQ == kt).sum()),
                         "cq_under": int((h.sel_CQ < kt).sum()), "clap_correct": int((h.sel_CLap == kt).sum()),
                         "Q_gain_median": b.Q_gain.median(), "Q_gain_needed": b.Q_gain_needed.iloc[0],
                         "d_G_median": b.d_G.median()})
    it = pd.DataFrame(rows)
    q = pr.pivot_table(index=["cell", "k_true", "rep", "k"], columns="state", values="Q").reset_index()
    q["dQ_20_40"] = q[40] - q[20]
    q["k_minus_kt"] = q.k - q.k_true
    gro = (q.groupby(["cell", "k_true", "k_minus_kt"]).dQ_20_40.median().rename("Q_increase_20_to_40_median")
           .reset_index())
    rel = (kf.assign(k_minus_kt=kf.k - kf.k_true).groupby(["cell", "k_true", "k_minus_kt"]).q_rel_change_last
           .median().rename("q_rel_change_last_median").reset_index())
    return it, gro.merge(rel, on=["cell", "k_true", "k_minus_kt"])


# ------------------------------------------------------------------------------------------------ YO Q decreases
def _npz(src: str, name: str) -> Path | None:
    dirs = [run.OUT / "run" / "states"] if src == "dens_bal" else R1A_STATES
    for d in dirs:
        if (d / name).exists():
            return d / name
    return None


def yo_decreases() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    new = pd.read_csv(SOURCES["dens_bal_per_fit"]).assign(src="dens_bal")
    r1a = pd.read_csv(SOURCES["r1a_per_fit"])
    r1a = r1a[(r1a.regime == "I") & r1a.k_true.isin(DB.K_LIST)].assign(src="r1a_base", cell="D020-X2")
    allf = pd.concat([new, r1a], ignore_index=True)
    by_arm = (allf.groupby(["src", "arm"]).agg(fits=("fit_id", "size"),
                                               fits_with_decrease=("mstep_q_decreases", lambda x: int((x > 0).sum())),
                                               decreases=("mstep_q_decreases", "sum")).reset_index())
    rows, problems = [], []
    for r in allf[(allf.mstep_q_decreases > 0)].itertuples():
        p = _npz(r.src, r.state_file)
        if p is None or a1.sha(p) != r.state_sha256:
            problems.append(r.fit_id)
            continue
        s = np.load(p)
        qa, qb = s["q_after"], s["q_before"]
        for i in np.where(qa < qb)[0]:
            rows.append({"fit_id": r.fit_id, "src": r.src, "cell": r.cell, "arm": r.arm, "k_true": r.k_true,
                         "rep": r.rep, "t": r.t, "iteration": int(i) + 1, "q_before": qb[i], "q_after": qa[i],
                         "diff": qa[i] - qb[i], "rel_diff": (qa[i] - qb[i]) / abs(qb[i]),
                         "q_increase_prev_iter": (qa[i - 1] - qb[i - 1]) if i > 0 else np.nan,
                         "fit_q_rel_change_last": r.q_rel_change_last})
    return by_arm, pd.DataFrame(rows), {"npz_missing_or_mismatch": problems}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    kf = k_fits()
    pr = profile(kf)
    sel = selection(pr)
    ref = pd.read_csv(SOURCES["dens_bal_k_selection"])
    chk = {}
    for crit, col in (("C_Q", "sel_CQ"), ("C_Lap", "sel_CLap")):
        r = ref[(ref.criterion == crit)][["mode", "k_true", "dataset_id", "iter", "k_selected"]].copy()
        r["rep"] = r.dataset_id.astype(str).str.extract(r"r(\d+)$")[0].astype(int)
        m = sel.merge(r, left_on=["cell", "k_true", "rep", "state"], right_on=["mode", "k_true", "rep", "iter"])
        chk[crit] = {"compared": len(m), "differ": int((m[col] != m.k_selected).sum())}
    bd = boundary(pr, sel)
    bs = boundary_summary(bd)
    bi, rel = info_relation(bd)
    it, gro = iteration(pr, sel, bd, kf)
    by_arm, yo, yo_info = yo_decreases()
    a1.write_new(OUT / "cq_profile.csv", pr)
    a1.write_new(OUT / "cq_selection_recomputed.csv", sel)
    a1.write_new(OUT / "cq_boundary.csv", bd)
    a1.write_new(OUT / "cq_boundary_summary.csv", bs)
    a1.write_new(OUT / "cq_boundary_with_information.csv", bi)
    a1.write_new(OUT / "cq_information_spearman.csv", rel)
    a1.write_new(OUT / "cq_iteration_selection.csv", it)
    a1.write_new(OUT / "cq_iteration_q_growth.csv", gro)
    a1.write_new(OUT / "mstep_q_decrease_by_arm.csv", by_arm)
    a1.write_new(OUT / "yo_q_decrease_events.csv", yo)
    summ = {"label": "EXPLORATORY post-hoc analysis (after results were seen); saved results only; no fit",
            "sources_sha256": {k: a1.sha(v) for k, v in SOURCES.items()},
            "identity_C_Q_eq_minus2Q_plus_pen_max_abs_resid": float(pr.identity_resid.abs().max()),
            "selection_recomputed_vs_frozen_analysis": chk, "clap_all_ok": bool(pr.lap_ok.all()),
            "yo": {**yo_info, "events": len(yo),
                   "abs_diff_max": float(yo["diff"].abs().max()) if len(yo) else None,
                   "rel_diff_max": float(yo.rel_diff.abs().max()) if len(yo) else None}}
    with open(OUT / "summary.json", "x") as f:
        json.dump(summ, f, indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
