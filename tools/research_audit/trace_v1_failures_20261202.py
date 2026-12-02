"""Instrumented replay of the FROZEN v1 joint-mode search on the 54 unique failed states.

Purpose: determine the failure mechanism precisely. The replay copies
`laplace_k_criterion.find_joint_mode` (v1) operation by operation and only ADDS logging;
faithfulness is checked by requiring the final max|grad Phi| to equal the official record
bitwise. Nothing is changed in the evaluator, no status or criterion is replaced, no MCEM.

Logged per iteration: Phi, max|grad|, whether H is PD (Cholesky, does not affect the
path), branch (newton / grad_fallback(reason)), g.step, accepted alpha, number of halvings,
Phi increase, and the PD-model prediction 0.5 g'H^{-1}g. Per state: true iteration count
(v1 reports max_iter even after an early 'no ascent' break), exit reason, fraction of
fallback iterations, whether any iterate was PD, final predicted increase vs eps*|Phi|.

Rules fixed before running: states = every non-OK evaluation of the four sources, one per
unique state (sha256); same Z0 = Z_last, grad_tol 1e-8, max_iter 200 as v1.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_k_completion_audit_20261201 as dg  # noqa: E402

EPS = np.finfo(float).eps


def replay(job):
    for p in ("expfam/src", "expfam/src/experimental", "reproduction/src"):
        sys.path.insert(0, str(dg.ROOT / p))
    import laplace_k_criterion as lk
    model, X, Y, stt, data_ok = dg._restore_and_data(job, Path(job["states_root"]))
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    Z = np.array(stt["Z_last"], float, copy=True)
    n, k = Z.shape
    t0 = time.perf_counter()
    value = lk.complete_log_density(model, X, Y, Z)
    log = []
    exit_reason = "max_iter"
    it_done = 0
    for it in range(1, 201):
        g = lk.gradient(model, X, Y, Z)
        g_inf = float(np.max(np.abs(g)))
        if g_inf <= dg.GRAD_TOL:
            exit_reason = "converged"
            it_done = it - 1
            break
        H = lk.negative_hessian(model, X, Y, Z)
        try:
            np.linalg.cholesky(0.5 * (H + H.T))
            pd = True
        except np.linalg.LinAlgError:
            pd = False
        branch = "newton"
        pred = float("nan")
        try:
            step = np.linalg.solve(H, g.ravel())
            gs = float(step @ g.ravel())
            if gs <= 0.0:
                raise np.linalg.LinAlgError("not an ascent direction")
            pred = 0.5 * gs
        except np.linalg.LinAlgError as e:
            step = g.ravel().copy()
            gs = float(step @ g.ravel())
            branch = "grad_fallback(" + ("nonascent" if "ascent" in str(e) else "singular") + ")"
        step = step.reshape(n, k)
        alpha, halv, acc = 1.0, 0, False
        while alpha > 1e-12:
            trial = Z + alpha * step
            try:
                tv = lk.complete_log_density(model, X, Y, trial)
            except FloatingPointError:
                tv = -math.inf
            if tv >= value:
                dphi = tv - value
                Z, value = trial, tv
                acc = True
                break
            alpha *= 0.5
            halv += 1
        log.append(dict(it=it, phi=value, g_inf=g_inf, pd=pd, branch=branch, g_dot_step=gs,
                        pred_newton_increase=pred, alpha=alpha if acc else 0.0, halvings=halv,
                        dphi=dphi if acc else 0.0, accepted=acc))
        it_done = it
        if not acc:
            exit_reason = "no_ascent_break"
            break
    g = lk.gradient(model, X, Y, Z)
    g_final = float(np.max(np.abs(g)))
    secs = time.perf_counter() - t0
    ev = np.linalg.eigvalsh(0.5 * (lk.negative_hessian(model, X, Y, Z)
                                   + lk.negative_hessian(model, X, Y, Z).T))
    nb = [r for r in log if r["branch"] != "newton"]
    last = log[-1] if log else {}
    return dict(source=job["source"], fit_id=job["fit_id"], k=k, k_true=job["k_true"],
                data_equal=data_ok, official_grad=job["grad_inf"], replay_grad=g_final,
                grad_bitwise_equal=(g_final == job["grad_inf"]),
                official_status=job["lap_status"], true_iterations=it_done,
                exit_reason=exit_reason, n_fallback=len(nb),
                fallback_nonascent=sum("nonascent" in r["branch"] for r in nb),
                any_pd_iterate=any(r["pd"] for r in log), last_pd=last.get("pd"),
                last_branch=last.get("branch"), last_alpha=last.get("alpha"),
                last_halvings=last.get("halvings"),
                final_phi=value, eps_phi=EPS * abs(value),
                final_pred_increase=0.5 * float(g.ravel() @ np.linalg.solve(
                    lk.negative_hessian(model, X, Y, Z), g.ravel())) if ev[0] > 0 else float("nan"),
                min_eig_final=float(ev[0]), n_neg_final=int(np.sum(ev <= 0)),
                phi_gain_total=(log[-1]["phi"] - log[0]["phi"] + log[0]["dphi"]) if log else 0.0,
                g_inf_first=log[0]["g_inf"] if log else g_final,
                seconds=secs, trace=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--states-root", required=True)
    ap.add_argument("--states-root-mixA", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rel = "expfam/results/k_selection/k_exp2_generalization_20261125"
    roots = {s: Path(a.states_root) / rel for s in ("main10", "conv40", "mixB")}
    roots["mixA"] = Path(a.states_root_mixA) / rel
    sha = {}
    for src, p in (("main10", dg.BASE / "main/per_fit.csv"),
                   ("conv40", dg.BASE / "convergence_sensitivity/run/per_fit.csv")):
        for r in dg.read(p):
            sha[(src, r["fit_id"])] = r["state_sha256"]
    for src in ("mixB", "mixA"):
        for r in dg.read(dg.SRC_FILES[src]):
            sha[(src, r["fit_id"])] = r["state_sha256"]
    jobs, seen = [], set()
    for r in dg.load_rows():
        if r["lap_status"] == "OK":
            continue
        key = (r["source"], sha[(r["source"], r["fit_id"])])
        if key in seen:
            continue
        seen.add(key)
        jobs.append(dict(r, states_root=str(roots[r["source"]])))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(replay, jobs))
    traces = []
    for r in res:
        for t in r.pop("trace"):
            traces.append(dict(source=r["source"], fit_id=r["fit_id"], **t))
    dg.write(out / "per_state.csv", res)
    dg.write(out / "per_iteration.csv", traces)
    summ = {"n_states": len(res),
            "faithful_bitwise": sum(bool(r["grad_bitwise_equal"]) for r in res),
            "data_equal": sum(bool(r["data_equal"]) for r in res)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
