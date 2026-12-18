"""Additional analyses of ML-FORMAL_20261218 (exploratory, no new fit; run after the evaluation results were seen).

Reads the 240 saved NPZ states (default: the verified backup; every file is checked against run/per_fit.csv).
Outputs (new folder, never overwritten): expfam/results/movielens_formal_20261218/extra_analysis_20261219/
  similarity.csv        per split: M0/M1/M2 latent similarity (same init t) and init-to-init similarity (same model)
  information.csv       per split x model x fraction: plug-in conditional Fisher information about z_i
  split_level.csv       per split: evaluation-vs-training group level, M2 bias, scale-corrected RMSE (diagnostic)
  bernoulli_columns.csv per split x column: positives, M2 / M1 estimates of the column
  summary.json          aggregates over splits

Definitions
- Zbar: mean over the L = 10 final samples.  G = w * mean_l Z_l Z_l^T (the model's inner-product term).
- Procrustes (centred): scipy.spatial.procrustes disparity (centred, unit Frobenius norm, orthogonal map incl.
  reflection), and the unscaled relative distance ||A_c R - B_c|| / ||B_c|| with R from orthogonal_procrustes.
- Gram similarity: Pearson correlation and relative Frobenius difference of the upper-triangle entries of G.
- Linear CKA of the centred Zbar.
- Information (same definition as formal_robust_design.predicted_rmse / sample_jx, the E-step precision A_i of
  RESEARCH_MASTER §6, here evaluated at the ESTIMATED parameters and the L samples, i.e. plug-in, not true values):
    J_X,i = sum_c A_c''(mu_c + f_c^T z_i) / phi_c f_c f_c^T        (phi_c = sigma_x,c^2 for Gaussian columns)
    J_Y,i = w^2 sum_{j observed} exp(w0 + w z_i^T z_j) z_j z_j^T   (Poisson Y, phi_Y = 1)
    J_i   = I + J_X,i + J_Y,i ;  "pred_sd" = sqrt(mean_i tr(J_i^-1) / K)  (Laplace-type posterior sd of z_i)
  J_Y is also evaluated on the nested 40 / 20 / 10 % training masks of run_movielens_obsfrac (a calculation at the
  80 % estimates, not a fit), and divided by the Pearson dispersion of the training pairs (quasi-likelihood view).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import procrustes
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_movielens_formal as amf  # noqa: E402
import movielens_formal_prep as mp  # noqa: E402
import run_movielens_formal as rmf  # noqa: E402
import run_movielens_obsfrac as rof  # noqa: E402

STATES = Path("D:/tento/research_backups/movielens_formal_20261218/run")
OUT = rmf.OUT / "extra_analysis_20261219"
UP = np.triu(np.ones((100, 100), bool), 1)
K = 3
FRACS = (0.8, 0.4, 0.2, 0.1)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def zbar(st):
    return st["Z_samples"].mean(axis=2)


def similarity(a: dict, b: dict) -> dict:
    A, B = zbar(a), zbar(b)
    _, _, disp = procrustes(B, A)
    Ac, Bc = A - A.mean(0), B - B.mean(0)
    R, _ = orthogonal_procrustes(Ac, Bc)
    ga, gb = amf.inner(a)[UP], amf.inner(b)[UP]
    hxy = np.linalg.norm(Ac.T @ Bc) ** 2
    cka = hxy / (np.linalg.norm(Ac.T @ Ac) * np.linalg.norm(Bc.T @ Bc))
    return {"procrustes_disparity": float(disp),
            "procrustes_rel_unscaled": float(np.linalg.norm(Ac @ R - Bc) / np.linalg.norm(Bc)),
            "gram_corr": float(np.corrcoef(ga, gb)[0, 1]),
            "gram_rel_frob": float(np.linalg.norm(ga - gb) / np.linalg.norm(gb)), "cka_linear": float(cka)}


def pred_diff(pa: np.ndarray, pb: np.ndarray, pairs: np.ndarray) -> dict:
    e = pa[pairs] - pb[pairs]
    return {"pred_rms_diff_hidden": float(np.sqrt(np.mean(e ** 2))),
            "pred_corr_hidden": float(np.corrcoef(pa[pairs], pb[pairs])[0, 1])}


def jx(st: dict, fams: list[str]) -> np.ndarray:
    """(n, K, K) plug-in X information, averaged over the L samples."""
    Zs, F, mu, s2 = st["Z_samples"], st["F"], st["mu"], st["sigma_x"]
    out = np.zeros((Zs.shape[0], K, K))
    for l in range(Zs.shape[2]):
        eta = mu[None, :] + Zs[:, :, l] @ F.T
        a = np.empty_like(eta)
        for c, fam in enumerate(fams):
            if fam == "bernoulli":
                p = expit(eta[:, c])
                a[:, c] = p * (1 - p)
            else:
                a[:, c] = 1.0 / s2[c]
        out += np.einsum("ic,ca,cb->iab", a, F, F)
    return out / Zs.shape[2]


def jy(st: dict, mask: np.ndarray) -> np.ndarray:
    Zs, w0, w = st["Z_samples"], float(st["w0"]), float(st["w"])
    m = mask & ~np.eye(100, dtype=bool)
    out = np.zeros((Zs.shape[0], K, K))
    for l in range(Zs.shape[2]):
        Z = Zs[:, :, l]
        A = np.exp(w0 + w * Z @ Z.T) * m
        out += w * w * np.einsum("ij,ja,jb->iab", A, Z, Z)
    return out / Zs.shape[2]


def pred_sd(J: np.ndarray) -> float:
    return float(np.sqrt(np.mean([np.trace(np.linalg.inv(J[i])) for i in range(J.shape[0])]) / K))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    rows = {(int(r["split"]), r["cond"], int(r["t"])): r for r in amf.read_rows(rmf.RUN / "per_fit.csv")}
    assert len(rows) == 240 and all(r["status"] == "OK" for r in rows.values())
    sim, info, lvl, bern = [], [], [], []
    fams_m2 = rmf.FAMS_PER_COLUMN
    fams_m1 = ["gaussian"] * 16
    for s in range(rmf.N_SPLITS):
        d = rmf.data(s)
        hid = UP & d["test"]
        st = {(c, t): amf.load_state(STATES, rows[(s, c, t)]) for c in ("M0", "M1", "M2") for t in (0, 1)}
        pr = {k: amf.prediction(v, "poisson") for k, v in st.items()}
        for t in (0, 1):
            for a, b in (("M0", "M1"), ("M0", "M2"), ("M1", "M2")):
                sim.append({"split": s, "kind": "between_models", "a": f"{a}-t{t}", "b": f"{b}-t{t}",
                            **similarity(st[(a, t)], st[(b, t)]), **pred_diff(pr[(a, t)], pr[(b, t)], hid)})
        for c in ("M0", "M1", "M2"):
            sim.append({"split": s, "kind": "between_inits", "a": f"{c}-t0", "b": f"{c}-t1",
                        **similarity(st[(c, 0)], st[(c, 1)]), **pred_diff(pr[(c, 0)], pr[(c, 1)], hid)})
        # information: the init with the larger Q_strict (the representative rule of the frozen analysis)
        trn = UP & d["train_mask"]
        for c in ("M0", "M1", "M2"):
            t = max((0, 1), key=lambda t: float(rows[(s, c, t)]["Q_strict"]))
            x = st[(c, t)]
            mu_hat = pr[(c, t)]
            disp = float(np.mean((d["Y_fit"][trn] - mu_hat[trn]) ** 2 / mu_hat[trn]))
            JX = np.zeros((100, K, K)) if c == "M0" else jx(x, fams_m2 if c == "M2" else fams_m1)
            for f in FRACS:
                JY = jy(x, rof.train_mask(s, f))
                tx, ty = np.einsum("iaa->i", JX), np.einsum("iaa->i", JY)
                info.append({
                    "split": s, "model": c, "t": t, "frac": f, "pearson_dispersion_train": disp,
                    "jx_trace_per_dir": float(tx.mean() / K), "jy_trace_per_dir": float(ty.mean() / K),
                    "x_over_y_trace": float(tx.mean() / ty.mean()),
                    "x_over_y_trace_dispersion_adj": float(tx.mean() / (ty.mean() / disp)),
                    "x_over_y_node_median": float(np.median(tx / ty)),
                    "jx_nodemean_eigmin": float(np.linalg.eigvalsh(JX.mean(0))[0]),
                    "jy_nodemean_eigmin": float(np.linalg.eigvalsh(JY.mean(0))[0]),
                    "jy_node_eigmin_min": float(np.linalg.eigvalsh(JY)[:, 0].min()),
                    "pred_sd_xy": pred_sd(np.eye(K) + JX + JY), "pred_sd_y_only": pred_sd(np.eye(K) + JY),
                    "pred_sd_xy_disp_adj": pred_sd(np.eye(K) + JX + JY / disp),
                    "pred_sd_y_only_disp_adj": pred_sd(np.eye(K) + JY / disp)})
        # split level (evaluation group values: aggregates only)
        tr = mp.split_train(s)
        y_ev = mp.eval_Y(s).astype(float)
        y_tr = tr["Y_train"].astype(float)
        p2 = np.mean([pr[("M2", 0)], pr[("M2", 1)]], axis=0)
        e = p2[hid] - y_ev[hid]
        cstar = float(y_ev[hid] @ p2[hid] / (p2[hid] @ p2[hid]))
        lvl.append({"split": s, "y_eval_hidden_mean": float(y_ev[hid].mean()),
                    "y_train_hidden_mean": float(y_tr[hid].mean()), "ratio_eval_over_train_hidden":
                    float(y_ev[hid].mean() / y_tr[hid].mean()),
                    "y_eval_trainpairs_mean": float(y_ev[trn].mean()), "y_train_trainpairs_mean": float(y_tr[trn].mean()),
                    "m2_rmse": float(np.sqrt(np.mean(e ** 2))), "m2_bias": float(e.mean()),
                    "m2_rmse_debiased": float(np.sqrt(np.mean((e - e.mean()) ** 2))), "oracle_scale": cstar,
                    "m2_rmse_oracle_scale": float(np.sqrt(np.mean((cstar * p2[hid] - y_ev[hid]) ** 2))),
                    "m2_rmse_vs_train_group_hidden": float(np.sqrt(np.mean((p2[hid] - y_tr[hid]) ** 2))),
                    "corr_pred_eval": float(np.corrcoef(p2[hid], y_ev[hid])[0, 1])})
        # sparse Bernoulli columns
        X = d["X"]
        for ci, name in enumerate(rmf.X_GENRES):
            r = {"split": s, "column": name, "positives": int(X[:, ci].sum())}
            for c in ("M2", "M1"):
                for t in (0, 1):
                    x = st[(c, t)]
                    eta = x["mu"][ci] + zbar(x) @ x["F"][ci]
                    r[f"{c}_t{t}_mu"] = float(x["mu"][ci])
                    r[f"{c}_t{t}_f_norm"] = float(np.linalg.norm(x["F"][ci]))
                    if c == "M2":
                        r[f"{c}_t{t}_max_abs_eta"] = float(np.abs(eta).max())
                        r[f"{c}_t{t}_mean_fitted_p"] = float(expit(eta).mean())
                        r[f"{c}_t{t}_min_fitted_p_on_positive"] = (float(expit(eta[X[:, ci] == 1]).min())
                                                                   if X[:, ci].sum() else float("nan"))
                    else:
                        r[f"{c}_t{t}_sigma2"] = float(x["sigma_x"][ci])
            bern.append(r)
        print("split", s, flush=True)
    write_csv(OUT / "similarity.csv", sim)
    write_csv(OUT / "information.csv", info)
    write_csv(OUT / "split_level.csv", lvl)
    write_csv(OUT / "bernoulli_columns.csv", bern)
    summ = summarise(sim, info, lvl, bern)
    summ["provenance"] = {"states": str(STATES), "git_head": rmf._rm()._git("rev-parse", "HEAD"),
                          "exploratory": "designed after the evaluation-group results were seen", "new_fits": 0}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=1, ensure_ascii=False))


def _q(v) -> dict:
    v = np.asarray(v, float)
    return {"median": round(float(np.median(v)), 5), "p10": round(float(np.quantile(v, .1)), 5),
            "p90": round(float(np.quantile(v, .9)), 5)}


def summarise(sim, info, lvl, bern) -> dict:
    out = {"similarity": {}, "information": {}, "split_level": {}, "bernoulli": {}}
    keys = ["procrustes_disparity", "procrustes_rel_unscaled", "gram_corr", "gram_rel_frob", "cka_linear",
            "pred_rms_diff_hidden", "pred_corr_hidden"]
    for lab, sel in (("M0_vs_M1", lambda r: r["a"][:2] == "M0" and r["b"][:2] == "M1"),
                     ("M0_vs_M2", lambda r: r["a"][:2] == "M0" and r["b"][:2] == "M2"),
                     ("M1_vs_M2", lambda r: r["a"][:2] == "M1" and r["b"][:2] == "M2"),
                     ("init_M0", lambda r: r["kind"] == "between_inits" and r["a"][:2] == "M0"),
                     ("init_M1", lambda r: r["kind"] == "between_inits" and r["a"][:2] == "M1"),
                     ("init_M2", lambda r: r["kind"] == "between_inits" and r["a"][:2] == "M2")):
        rs = [r for r in sim if sel(r)]
        out["similarity"][lab] = {"n": len(rs), **{k: _q([r[k] for r in rs]) for k in keys}}
    for c in ("M0", "M1", "M2"):
        for f in FRACS:
            rs = [r for r in info if r["model"] == c and r["frac"] == f]
            out["information"][f"{c}_{f}"] = {k: _q([r[k] for r in rs]) for k in (
                "jx_trace_per_dir", "jy_trace_per_dir", "x_over_y_trace", "x_over_y_trace_dispersion_adj",
                "pred_sd_xy", "pred_sd_y_only", "pred_sd_xy_disp_adj", "pred_sd_y_only_disp_adj",
                "pearson_dispersion_train")}
    out["split_level"] = {k: _q([r[k] for r in lvl]) for k in lvl[0] if k != "split"}
    out["split_level"]["split2"] = next(r for r in lvl if r["split"] == 2)
    rm = [r["m2_rmse"] for r in lvl]
    out["split_level"]["spearman_rmse_vs_ratio"] = amf._spearman(np.array(rm), np.array(
        [r["ratio_eval_over_train_hidden"] for r in lvl]))
    for name in rmf.X_GENRES:
        rs = [r for r in bern if r["column"] == name]
        out["bernoulli"][name] = {k: _q([r[k] for r in rs]) for k in (
            "positives", "M2_t0_mu", "M2_t0_f_norm", "M2_t0_max_abs_eta", "M2_t0_mean_fitted_p", "M1_t0_f_norm")}
        out["bernoulli"][name]["M2_mu_init_abs_diff_median"] = round(float(np.median(
            [abs(r["M2_t0_mu"] - r["M2_t1_mu"]) for r in rs])), 4)
        out["bernoulli"][name]["corr_positives_vs_M2_mu"] = None
    pos = np.array([r["positives"] for r in bern], float)
    out["bernoulli_overall_spearman_positives_vs_M2_t0_mu"] = amf._spearman(pos, np.array([r["M2_t0_mu"] for r in bern]))
    out["bernoulli_overall_spearman_positives_vs_M2_t0_f_norm"] = amf._spearman(
        pos, np.array([r["M2_t0_f_norm"] for r in bern]))
    return out


if __name__ == "__main__":
    main()
