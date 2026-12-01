"""K-selection completion audit (2026-12-01): read-only re-aggregation + deterministic
Laplace re-diagnosis of saved states. No MCEM, no new fit, no criterion change.

Everything below (classification thresholds, control rule, outputs) was written BEFORE
any part of this script was run. Official selections/verdicts are never replaced.

Part A (CSV only; inputs are committed primary CSVs):
  A1 status / INCOMPLETE counts per source (main10, conv40, mixB = mixed-X regime b,
     mixA = mixed-X regime a) -> re-check 52 NOT_STATIONARY / 5 HESSIAN_NOT_PD, 47/300,
     3/30, 4/30, 2/30.
  A2 per-failure table + class:
       SADDLE      : min eig of H at the returned point <= 0
       NEAR_TOL    : NOT_STATIONARY, min eig > 0, grad_inf <= 1e-7 (10 x grad_tol)
       NONCONV_PD  : NOT_STATIONARY, min eig > 0, grad_inf > 1e-7
     with the max_iter-400 outcome (expB / lap400 columns) when it exists.
  A3 penalty-count invariance: selection with C_Q re-penalised by alternative K-invariant
     counts (original-paper (K+1)d-K(K-1)/2; +2 for w0,w; F only) and C_Lap + const.
  A4 C_Q - C_Lap - 2H_Lap residual (2H_Lap = nK(1+ln 2pi) - ln|H|; constant penalty
     difference (p_K - d_K) ln n removed) and the selection by C_Lap + 2H_Lap.
  A5 residual mis-selections: A-b-9 (main10, conv40) and mixed-X regime-b K_TRUE=9,
     per-K criterion values (K-2..K_TRUE+1), per-init values, term differences between
     the selected K and K_TRUE, break-even penalty scale N* (C_Lap(K_TRUE) = C_Lap(K_sel)
     when d_K ln N is used with N*), theta-hat drift 10 -> 40 iterations (w0, w).

Part B (--reeval; deterministic, frozen evaluator, frozen settings Z0 = Z_last,
grad_tol 1e-8, max_iter 200):
  targets  = every non-OK Laplace evaluation in the four sources
  controls = for each target, the OK evaluation with the same (source, series, regime,
             k_true, k, t) and the smallest rep whose evaluation is OK (rep != target rep);
             if none exists, the same with the other t; otherwise no control.
  For each: reproduce status/grad_inf (must equal the official record), then at the
  returned Z: full spectrum of H (min, max, condition number, #negative, #eig < 1e-3),
  singular values of F-hat, the minimum-eigenvector structure (share of its leading
  singular value; |corr| of its node part with the leading eigenvector of the Y residual
  matrix R = (Y - mu) * mask), w * lambda_max(R) and the "unused direction" prediction
  1/var_z - w lambda_max(R), ||Z_hat - Z0||_rms and wall time.
  The re-diagnosis never changes a status, a criterion value or a selection.

Usage:
  python tools/research_audit/diag_k_completion_audit_20261201.py --out <dir>
         [--reeval --states-root <worktree root holding the gitignored NPZ> --workers 6]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BASE = ROOT / "expfam/results/k_selection/k_exp2_generalization_20261125"
N, D = 150, 15
LN_N = math.log(N)
C2H = N * (1.0 + math.log(2.0 * math.pi))      # per latent dimension, var_z = 1
GRAD_TOL = 1e-8
NEAR_TOL = 1e-7
TIE = 1e-9

SRC_FILES = {
    "main10": BASE / "clap_comparison/run/evaluations.csv",
    "conv40": BASE / "clap_comparison/run/evaluations.csv",
    "mixB": BASE / "mixedx_highk_20261126/run/per_fit.csv",
    "mixA": BASE / "mixedx_regime_a_20261201/run/per_fit.csv",
}
EXPB = BASE / "clap_followup_20261126/expB/run/per_evaluation.csv"
STATE_SUB = {"main10": "main/states", "conv40": "convergence_sensitivity/run/states",
             "mixB": "mixedx_highk_20261126/run/states",
             "mixA": "mixedx_regime_a_20261201/run/states"}
GAUSS_X_COUNT = {"O": D, "A": 0, "B": D, "MX": 5}   # K-invariant dispersion count in p_K


def fnum(x):
    try:
        x = str(x)
        if x.startswith("np.float64("):
            x = x[len("np.float64("):-1]
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def read(p):
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(p, rows, fields=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    fields = fields or list(rows[0].keys())
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_rows():
    """Unified evaluation rows: one per (source, fit)."""
    rows = []
    ev = read(SRC_FILES["main10"])
    for r in ev:
        rows.append(dict(source=r["source"], fit_id=r["fit_id"], dataset_id=r["dataset_id"],
                         series=r["series"], regime=r["regime"], k_true=int(r["k_true"]),
                         rep=int(r["rep"]), k=int(r["k"]), t=int(r["t"]), C_Q=fnum(r["C_Q"]),
                         p_K=int(r["num_params"]), d_K=int(r["d_K"]),
                         lap_status=r["lap_status"], C_Lap=fnum(r["C_Lap"]),
                         fit_mode=fnum(r["lap_fit_mode"]), zsq=fnum(r["lap_zhat_sq"]),
                         logdet=fnum(r["lap_logdet_H"]), min_eig=fnum(r["lap_min_eig_H"]),
                         grad_inf=fnum(r["lap_grad_inf"]), iters=r["lap_iterations"],
                         z_shift=fnum(r["z_shift_rms"]), secs=fnum(r["lap_seconds"]),
                         state_file=r["state_file"], l400_status="", l400_grad="",
                         l400_min_eig="", l400_iters=""))
    for src in ("mixB", "mixA"):
        for r in read(SRC_FILES[src]):
            if r.get("phase", "main") != "main":
                continue
            rows.append(dict(source=src, fit_id=r["fit_id"], dataset_id=r["dataset_id"],
                             series="MX", regime="b" if src == "mixB" else "a",
                             k_true=int(r["k_true"]), rep=int(r["rep"]), k=int(r["k"]),
                             t=int(r["t"]), C_Q=fnum(r["C_Q"]), p_K=int(r["num_params"]),
                             d_K=int(r["d_K"]), lap_status=r["lap_status"],
                             C_Lap=fnum(r["C_Lap"]), fit_mode=fnum(r["lap_fit_mode"]),
                             zsq=fnum(r["lap_zhat_sq"]), logdet=fnum(r["lap_logdet_H"]),
                             min_eig=fnum(r["lap_min_eig_H"]), grad_inf=fnum(r["lap_grad_inf"]),
                             iters=r["lap_iterations"], z_shift=fnum(r["z_shift_rms"]),
                             secs=fnum(r["lap_seconds"]), state_file=r["state_file"],
                             l400_status=r.get("lap400_status", ""),
                             l400_grad=r.get("lap400_grad_inf", ""),
                             l400_min_eig=r.get("lap400_min_eig_H", ""),
                             l400_iters=r.get("lap400_iterations", "")))
    b = {(r["source"], r["fit_id"]): r for r in read(EXPB)}
    for r in rows:
        e = b.get((r["source"], r["fit_id"]))
        if e is not None and e["it400_lap_status"]:
            r.update(l400_status=e["it400_lap_status"], l400_grad=e["it400_lap_grad_inf"],
                     l400_min_eig=e["it400_lap_min_eig_H"], l400_iters=e["it400_lap_iterations"])
    return rows


def classify(r):
    if r["lap_status"] == "OK":
        return "OK"
    if not (r["min_eig"] > 0):
        return "SADDLE"
    return "NEAR_TOL" if r["grad_inf"] <= NEAR_TOL else "NONCONV_PD"


def select(vals: dict):
    """vals: k -> mean criterion; argmin, ties within TIE -> smaller K."""
    best = min(vals.values())
    return min(k for k, v in vals.items() if v <= best + TIE)


def per_dataset(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["source"], r["dataset_id"])].append(r)
    return g


def mean_by_k(rs, key):
    by = defaultdict(list)
    for r in rs:
        by[r["k"]].append(r[key])
    return {k: sum(v) / len(v) for k, v in by.items()}


# ---------------------------------------------------------------- Part A
def part_a(rows, out: Path):
    res = {}
    # A1
    cnt = Counter((r["source"], r["lap_status"]) for r in rows)
    ds = per_dataset(rows)
    inc = Counter()
    tot = Counter()
    for (src, did), rs in ds.items():
        tot[src] += 1
        if any(r["lap_status"] != "OK" for r in rs):
            inc[src] += 1
    res["A1_status_counts"] = {f"{s}|{k}": v for (s, k), v in sorted(cnt.items())}
    res["A1_incomplete_datasets"] = {s: f"{inc[s]}/{tot[s]}" for s in sorted(tot)}
    # A2
    fails = []
    for r in rows:
        if r["lap_status"] == "OK":
            continue
        rel = "over" if r["k"] > r["k_true"] else ("at" if r["k"] == r["k_true"] else "under")
        l400 = r["l400_status"]
        if l400:
            if l400 == "OK":
                res400 = "RESOLVED_400"
            elif fnum(r["l400_grad"]) == r["grad_inf"]:
                res400 = "STALLED_IDENTICAL_GRAD"
            else:
                res400 = "PERSIST_400"
        else:
            res400 = "NOT_RERUN(HNPD)" if r["lap_status"] == "HESSIAN_NOT_PD" else "NOT_RERUN"
        fails.append(dict(source=r["source"], fit_id=r["fit_id"], series=r["series"],
                          regime=r["regime"], k_true=r["k_true"], rep=r["rep"], k=r["k"],
                          t=r["t"], k_minus_ktrue=r["k"] - r["k_true"], rel=rel,
                          status=r["lap_status"], cls=classify(r), iterations=r["iters"],
                          grad_inf=r["grad_inf"], grad_tol=GRAD_TOL, min_eig_H=r["min_eig"],
                          z_shift_rms=r["z_shift"], seconds=r["secs"],
                          it400_status=r["l400_status"], it400_grad=r["l400_grad"],
                          it400_min_eig=r["l400_min_eig"], it400_outcome=res400))
    write(out / "A2_failures.csv", fails)
    res["A2_n_failures"] = len(fails)
    for key in ("source", "cls", "rel", "it400_outcome", "series", "k", "t"):
        res[f"A2_by_{key}"] = dict(sorted(Counter(str(f[key]) for f in fails).items()))
    res["A2_cls_by_rel"] = dict(sorted(Counter(f"{f['cls']}|{f['rel']}" for f in fails).items()))
    # A3 penalty invariance (official selection = C_Q mean over inits; C_Lap on complete sets)
    changes = Counter()
    n_checked = Counter()
    for (src, did), rs in ds.items():
        ser = rs[0]["series"]
        base_q = select(mean_by_k(rs, "C_Q"))
        alts = {
            "paper_(K+1)d-K(K-1)/2": lambda r: (r["k"] + 1) * D - r["k"] * (r["k"] - 1) // 2,
            "p_K+2(w0,w)": lambda r: r["p_K"] + 2,
            "F_only": lambda r: r["k"] * D - r["k"] * (r["k"] - 1) // 2,
        }
        for name, f in alts.items():
            # sanity: the implemented p_K = F_only + dispersion count
            vals = mean_by_k([dict(r, C_alt=r["C_Q"] - r["p_K"] * LN_N + f(r) * LN_N)
                              for r in rs], "C_alt")
            n_checked[name] += 1
            if select(vals) != base_q:
                changes[name] += 1
        if all(r["lap_status"] == "OK" for r in rs):
            base_l = select(mean_by_k(rs, "C_Lap"))
            vals = mean_by_k([dict(r, C_alt=r["C_Lap"] + GAUSS_X_COUNT[ser] * LN_N + 2 * LN_N)
                              for r in rs], "C_alt")
            n_checked["C_Lap+const"] += 1
            if select(vals) != base_l:
                changes["C_Lap+const"] += 1
    bad = [r["fit_id"] for r in rows
           if r["p_K"] != r["k"] * D - r["k"] * (r["k"] - 1) // 2 + GAUSS_X_COUNT[r["series"]]]
    res["A3_implemented_pK_mismatch"] = len(bad)
    res["A3_dK_mismatch"] = sum(r["d_K"] != r["k"] * D - r["k"] * (r["k"] - 1) // 2 for r in rows)
    res["A3_selection_changes"] = {k: f"{changes[k]}/{n_checked[k]}" for k in n_checked}
    # A4 residual C_Q - C_Lap - 2H_Lap
    resid = []
    for r in rows:
        if r["lap_status"] != "OK":
            continue
        two_h = r["k"] * C2H - r["logdet"]
        const = (r["p_K"] - r["d_K"]) * LN_N
        resid.append(dict(source=r["source"], series=r["series"], regime=r["regime"],
                          k_true=r["k_true"], k=r["k"], fit_id=r["fit_id"],
                          two_H=two_h, residual=r["C_Q"] - r["C_Lap"] - two_h - const))
    agg = defaultdict(list)
    for x in resid:
        agg[(x["source"], x["series"], x["regime"], x["k_true"], x["k"])].append(x)
    a4 = []
    for key, xs in sorted(agg.items()):
        a4.append(dict(source=key[0], series=key[1], regime=key[2], k_true=key[3], k=key[4],
                       n=len(xs), median_two_H=st.median(x["two_H"] for x in xs),
                       median_residual=st.median(x["residual"] for x in xs),
                       min_residual=min(x["residual"] for x in xs),
                       max_residual=max(x["residual"] for x in xs)))
    write(out / "A4_residual_by_cell_k.csv", a4)
    # selection by C_Lap + 2H_Lap (+const) vs C_Q
    agree = Counter()
    for (src, did), rs in ds.items():
        if not all(r["lap_status"] == "OK" for r in rs):
            continue
        q = select(mean_by_k(rs, "C_Q"))
        alt = select(mean_by_k([dict(r, c=r["C_Lap"] + r["k"] * C2H - r["logdet"]) for r in rs],
                               "c"))
        agree[(src, q == alt)] += 1
    res["A4_CQ_vs_CLap_plus_2H_selection_agree"] = {f"{s}|{a}": v for (s, a), v in
                                                     sorted(agree.items())}
    # A5 residual mis-selections
    a5 = []
    focus = [("main10", "A-b-KT9"), ("conv40", "A-b-KT9"), ("mixB", "MX-KT9")]
    pf10 = {r["fit_id"]: r for r in read(BASE / "main/per_fit.csv")}
    for (src, did), rs in sorted(ds.items()):
        if not any(src == s and did.startswith(p) for s, p in focus):
            continue
        if not all(r["lap_status"] == "OK" for r in rs):
            continue
        kt = rs[0]["k_true"]
        lap = mean_by_k(rs, "C_Lap")
        ksel = select(lap)
        ranked = sorted(lap.items(), key=lambda kv: kv[1])
        row = dict(source=src, dataset_id=did, k_true=kt, k_sel_CLap=ksel,
                   k_sel_CQ=select(mean_by_k(rs, "C_Q")),
                   gap_1st_2nd=ranked[1][1] - ranked[0][1], second_k=ranked[1][0])
        for k in range(kt - 2, kt + 2):
            row[f"CLap_K{k}_minus_KTRUE"] = lap.get(k, float("nan")) - lap[kt]
            per = {r["t"]: r["C_Lap"] for r in rs if r["k"] == k}
            row[f"CLap_K{k}_init_diff"] = per.get(1, float("nan")) - per.get(0, float("nan"))
        if ksel != kt:
            terms = {}
            for key in ("fit_mode", "zsq", "logdet"):
                m = mean_by_k(rs, key)
                terms[key] = m[kt] - m[ksel]
            dpen = (rs_dk := {r["k"]: r["d_K"] for r in rs})[kt] - rs_dk[ksel]
            lik = terms["fit_mode"] + terms["zsq"] + terms["logdet"]
            row.update(d_fit_mode=terms["fit_mode"], d_zsq=terms["zsq"],
                       d_logdet=terms["logdet"], d_pen=dpen * LN_N, d_K_diff=dpen,
                       N_breakeven=(math.exp(-lik / dpen) if dpen > 0 else float("nan")))
        if src == "main10":
            for k in (kt - 1, kt):
                ws = [fnum(pf10[f"{did}-k{k:02d}-t{t}"]["w_hat"]) for t in (0, 1)]
                row[f"w_hat_K{k}_mean_it10"] = sum(ws) / 2
        a5.append(row)
    write(out / "A5_residual_misselection.csv", a5)
    # A6 (POST HOC sensitivity, added after Part A/B were seen; never replaces the official
    # INCOMPLETE verdict): datasets whose ONLY non-OK evaluations are positive-definite stops
    # (min eig > 0 and grad_inf <= 1e-6). Value at the returned point
    # C = fit_mode + zsq + logdet + d_K ln n, with the local quadratic bound on the value
    # error 2 * (1/2) nK grad_inf^2 / min_eig (in -2 log units).
    a6 = []
    for (src, did), rs in sorted(ds.items()):
        bad = [r for r in rs if r["lap_status"] != "OK"]
        if not bad:
            continue
        pd_only = all(r["min_eig"] > 0 and r["grad_inf"] <= 1e-6 for r in bad)
        row = dict(source=src, dataset_id=did, k_true=rs[0]["k_true"], n_bad=len(bad),
                   pd_only=pd_only, bad_k=";".join(str(r["k"]) for r in bad))
        if pd_only:
            vals = [dict(r, c=(r["C_Lap"] if r["lap_status"] == "OK" else
                               r["fit_mode"] + r["zsq"] + r["logdet"] + r["d_K"] * LN_N))
                    for r in rs]
            m = mean_by_k(vals, "c")
            ksel = select(m)
            ranked = sorted(m.values())
            row.update(k_sel_posthoc=ksel, correct=(ksel == row["k_true"]),
                       gap_1st_2nd=ranked[1] - ranked[0],
                       max_value_error_bound=max(N * r["k"] * r["grad_inf"] ** 2 / r["min_eig"]
                                                 for r in bad))
        a6.append(row)
    write(out / "A6_posthoc_pd_only_incomplete.csv", a6)
    res["A6_incomplete_datasets"] = len(a6)
    res["A6_pd_only"] = sum(bool(r["pd_only"]) for r in a6)
    res["A6_pd_only_correct"] = sum(bool(r.get("correct")) for r in a6)
    res["A6_pd_only_by_source"] = dict(Counter(r["source"] for r in a6 if r["pd_only"]))
    return res


# ---------------------------------------------------------------- Part B
def _restore_and_data(job, states_root: Path):
    sys.path.insert(0, str(HERE))
    import run_k_exp2_clap_comparison as rc
    if job["source"] in ("main10", "conv40"):
        pf = {r["fit_id"]: r for r in read(
            BASE / ("main/per_fit.csv" if job["source"] == "main10"
                    else "convergence_sensitivity/run/per_fit.csv"))}
        p = pf[job["fit_id"]]
        ds = rc.regenerate(p["series"], p["regime"], int(p["k_true"]), int(p["rep"]),
                           int(p["data_seed"]), rc.bern_table())
        need_hash = (p["x_hash"], p["y_hash"])
        stt = rc.load_state(states_root / STATE_SUB[job["source"]] / job["state_file"], job["k"])
        model = rc.restore_model(p["series"], job["k"], stt, stt["Z_last"])
        X, Y = ds.X, ds.Y
    else:
        import run_k_exp2_mixedx_highk as mx
        pf = {r["fit_id"]: r for r in read(SRC_FILES[job["source"]])}
        p = pf[job["fit_id"]]
        if job["source"] == "mixB":
            ds = mx.generate(int(p["k_true"]), int(p["data_seed"]))
        else:
            import run_k_exp2_mixedx_regime_a as ma
            ds = ma.generate_a(int(p["k_true"]), int(p["data_seed"]))
        X, Y = ds.X, ds.Y
        need_hash = (p["x_hash"], p["y_hash"])
        with np.load(states_root / STATE_SUB[job["source"]] / job["state_file"]) as z:
            stt = {k: np.array(z[k], float) for k in ("F", "sigma", "w0", "w", "var_z",
                                                       "Z_last")}
        model = mx.restore(job["k"], stt, stt["Z_last"])
    ok = (rc.kd.array_hash(X), rc.kd.array_hash(Y)) == need_hash
    return model, X, Y, stt, ok


def reeval(job):
    sys.path.insert(0, str(HERE))
    for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src"):
        sys.path.insert(0, str(ROOT / _p))
    import laplace_k_criterion as lk
    states_root = Path(job["states_root"])
    t0 = time.perf_counter()
    model, X, Y, stt, data_ok = _restore_and_data(job, states_root)
    Z0 = np.array(stt["Z_last"], float)
    res = lk.laplace_log_observed(model, X, Y, Z0, grad_tol=GRAD_TOL, max_iter=200)
    secs = time.perf_counter() - t0
    Z = res.Z_hat
    H = lk.negative_hessian(model, np.asarray(X, float), np.asarray(Y, float), Z)
    H = 0.5 * (H + H.T)
    ev, evec = np.linalg.eigh(H)
    n, k = Z.shape
    v = evec[:, 0].reshape(n, k)
    s = np.linalg.svd(v, compute_uv=True)
    share = float(s[1][0] ** 2 / np.sum(s[1] ** 2))
    node_part = s[0][:, 0]
    w0, w = float(stt["w0"]), float(stt["w"])
    eta = w0 + w * (Z @ Z.T)
    R = (np.asarray(Y, float) - model._mean_function(eta)) * model._mask_f
    rv, rvec = np.linalg.eigh(R)
    top = rvec[:, -1]
    corr = float(abs(np.corrcoef(node_part, top)[0, 1]))
    fsv = np.linalg.svd(np.asarray(stt["F"], float), compute_uv=False)
    return dict(source=job["source"], fit_id=job["fit_id"], role=job["role"],
                target_fit_id=job["target"], k=k, data_equal=data_ok,
                status_repro=res.status, status_official=job["official_status"],
                grad_repro=res.grad_inf, grad_official=job["official_grad"],
                grad_equal=(res.grad_inf == job["official_grad"]),
                iterations=res.iterations, min_eig=float(ev[0]), max_eig=float(ev[-1]),
                cond=(float(ev[-1] / ev[0]) if ev[0] > 0 else float("inf")),
                n_negative=int(np.sum(ev <= 0)), n_eig_below_1e3=int(np.sum(ev < 1e-3)),
                second_eig=float(ev[1]), F_sv_min=float(fsv[-1]), F_sv_max=float(fsv[0]),
                minvec_rank1_share=share, minvec_corr_topR=corr,
                w=w, w_lambda_max_R=w * float(rv[-1]),
                unused_dir_prediction=1.0 / float(stt["var_z"]) - w * float(rv[-1]),
                z_shift_rms=float(np.sqrt(np.mean((Z - Z0) ** 2))), seconds=secs)


def part_b(rows, out: Path, states_root: dict, workers: int):
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["source"], r["series"], r["regime"], r["k_true"], r["k"], r["t"])].append(r)
    jobs = []
    fail_ids = {(r["source"], r["fit_id"]) for r in rows if r["lap_status"] != "OK"}
    for r in rows:
        if r["lap_status"] == "OK":
            continue
        jobs.append(dict(r, role="target", target=r["fit_id"]))
        ctrl = None
        for tt in (r["t"], 1 - r["t"]):
            cands = sorted((c for c in by_cell[(r["source"], r["series"], r["regime"],
                                                r["k_true"], r["k"], tt)]
                            if c["lap_status"] == "OK" and c["rep"] != r["rep"]
                            and (c["source"], c["fit_id"]) not in fail_ids),
                           key=lambda c: c["rep"])
            if cands:
                ctrl = cands[0]
                break
        if ctrl is not None:
            jobs.append(dict(ctrl, role="control", target=r["fit_id"]))
    for j in jobs:
        root = states_root[j["source"]]
        j.update(states_root=str(root), official_status=j["lap_status"],
                 official_grad=j["grad_inf"])
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        outs = list(ex.map(reeval, jobs))
    write(out / "B_reeval_spectrum.csv", outs)
    return {"B_jobs": len(jobs), "B_targets": sum(j["role"] == "target" for j in jobs),
            "B_controls": sum(j["role"] == "control" for j in jobs),
            "B_data_equal_all": all(o["data_equal"] for o in outs),
            "B_status_reproduced": sum(o["status_repro"] == o["status_official"] for o in outs),
            "B_grad_bitwise_equal": sum(bool(o["grad_equal"]) for o in outs),
            "B_wall_seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reeval", action="store_true")
    ap.add_argument("--states-root", default=str(ROOT))
    ap.add_argument("--states-root-mixA", default=str(ROOT))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    summary = {"script": "tools/research_audit/diag_k_completion_audit_20261201.py",
               "n_rows": len(rows)}
    summary.update(part_a(rows, out))
    if a.reeval:
        rel = "expfam/results/k_selection/k_exp2_generalization_20261125"
        roots = {s: Path(a.states_root) / rel for s in ("main10", "conv40", "mixB")}
        roots["mixA"] = Path(a.states_root_mixA) / rel
        summary.update(part_b(rows, out, roots, a.workers))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False,
                                                 default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
