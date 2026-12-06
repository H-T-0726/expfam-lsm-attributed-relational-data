"""Independent integrity check, recomputation and combined analysis for MUX (P1), MUX-R2 (P2) and MUX-HET (P3).

Independent of the runners' own analysis: RMSE(Z) and the held-out log score are recomputed from the saved
NPZ states and regenerated data with separately written code (scipy orthogonal_procrustes / logsumexp),
and every paired summary is computed here again (dataset unit, inits averaged, percentile bootstrap over
datasets).  'Phase 4' optimisation diagnostics are post-hoc computations on the saved final states only
(no MCEM, no new fit): the gradient of Q_X in the free M-step parameters at the returned (mu, F) with the
returned Z samples, and the gap to a per-column BFGS optimum of the same Q_X.

usage: python analyze_mux_all.py RESULTS_DIR OUT_DIR      (RESULTS_DIR = expfam/results/mu_x_intercept_20261204)
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "expfam" / "src" / "experimental"))
import fair_x_design as fd  # noqa: E402
import k_exp2_design as kd  # noqa: E402
import mu_x_design as mx  # noqa: E402
import mu_x_design_r2 as mx2  # noqa: E402
import mu_x_hetero_design as hd  # noqa: E402

BOOT_B, BOOT_SEED = 10_000, 20_261_205
EXPS = {"P1": ("mux", mx), "P2": ("mux_r2", mx2), "P3": ("mux_het", hd)}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: list[dict]) -> None:
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(p, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------- data regeneration
_DATA: dict = {}


def data_of(exp: str, row: dict) -> dict:
    key = (exp, row["dataset_id"])
    if key not in _DATA:
        kt, rep = int(row["k_true"]), int(row["rep"])
        if exp == "P3":
            _DATA[key] = hd.generate(kt, rep, hd.calibration(kt))
        else:
            mod = EXPS[exp][1]
            _DATA[key] = mod.generate(row["series"], kt, rep, mod.calibration(kt))
    return _DATA[key]


def families_of(exp: str, row: dict) -> list[str]:
    if exp == "P3":
        return list(hd.FAMILIES) if row["arm"] in ("M1", "M2", "M4") else ["gaussian"] * hd.D
    return [row["fit_family_x"]] * mx.D


def x_used(exp: str, row: dict, d: dict) -> np.ndarray:
    return fd.preprocess(d["X"], row.get("preprocess") or "none")


# ----------------------------------------------------------------------------- independent metrics
def rmse_proc(A: np.ndarray, B: np.ndarray, center: bool) -> float:
    if center:
        A, B = A - A.mean(0), B - B.mean(0)
    R, _ = orthogonal_procrustes(A, B)
    return float(np.sqrt(np.mean((A @ R - B) ** 2)))


def logscore(Y, test, Zs, w0, w) -> float:
    i, j = np.where(np.triu(test, 1))
    y = Y[i, j]
    eta = w0 + w * np.einsum("ikl,ikl->li", Zs[i], Zs[j])               # (L, pairs)
    ll = np.where(y == 1, -np.logaddexp(0, -eta), -np.logaddexp(0, eta))
    return float(np.mean(logsumexp(ll, axis=0) - np.log(Zs.shape[2])))


# ----------------------------------------------------------------------------- integrity
def integrity(exp: str, res: Path) -> tuple[dict, list[dict], list[dict]]:
    sub, mod = EXPS[exp]
    base = res / sub
    out: dict = {"experiment": exp, "dir": sub}
    proto = base / "protocol" / "protocol.json"
    psha = sha(proto)
    pj = json.loads(proto.read_text())
    out["protocol_sha256"] = psha
    out["approval_names_protocol"] = psha in (base / "protocol" / "APPROVED_BY_RESEARCHER.txt").read_text(encoding="utf-8")
    out["code_hash_mismatch"] = [p for p, h in pj["code_sha256"].items() if sha(ROOT / p) != h]
    runinfo = json.loads((base / "run" / "runinfo.json").read_text())
    out["run_protocol_sha_matches"] = runinfo["protocol_sha256"] == psha
    out["run_git_dirty"] = runinfo.get("git_dirty", "")
    out["finished"] = (base / "run" / "finished.json").exists()
    pre = {d["dataset_id"]: d for d in json.loads((base / "protocol" / "preflight.json").read_text())["datasets"]}
    main_m = {j["fit_id"]: j for j in mod.build_main_manifest()}
    held_m = {j["fit_id"]: j for j in mod.build_heldout_manifest()}
    rows = read_csv(base / "run" / "per_fit.csv")
    held = read_csv(base / "run" / "heldout.csv")
    problems = []
    for name, rs, man, sdir in (("main", rows, main_m, "states"), ("heldout", held, held_m, "states_heldout")):
        ids = [r["fit_id"] for r in rs]
        out[f"{name}_rows"] = len(rs)
        out[f"{name}_missing"] = sorted(set(man) - set(ids))
        out[f"{name}_extra"] = sorted(set(ids) - set(man))
        out[f"{name}_duplicates"] = sorted({i for i in ids if ids.count(i) > 1})
        for r in rs:
            j = man.get(r["fit_id"])
            if j is None:
                continue
            for k in ("data_seed", "init_seed", "mc_seed", "mask_seed", "k", "arm", "t", "num_iter"):
                if str(j[k]) != str(r[k]):
                    problems.append(dict(exp=exp, fit_id=r["fit_id"], problem=f"{k} {r[k]} != manifest {j[k]}"))
            p = pre[r["dataset_id"]]
            if (r["x_hash"], r["y_hash"]) != (p["x_hash"], p["y_hash"]):
                problems.append(dict(exp=exp, fit_id=r["fit_id"], problem="data hash != preflight"))
            if r["status"] == "OK":
                sp = base / "run" / sdir / r["state_file"]
                if not sp.exists() or sha(sp) != r["state_sha256"]:
                    problems.append(dict(exp=exp, fit_id=r["fit_id"], problem="state file missing / sha mismatch"))
    # regenerated data must equal the preflight hashes
    for did, p in pre.items():
        r = next(x for x in rows if x["dataset_id"] == did)
        d = data_of(exp, r)
        if (kd.array_hash(d["X"]), kd.array_hash(d["Y"]), kd.array_hash(d["Z"])) != (p["x_hash"], p["y_hash"], p["z_hash"]):
            problems.append(dict(exp=exp, fit_id=did, problem="regenerated data != preflight"))
    masks = []
    for r in held:
        t = fd.test_mask(int(r["data_seed"]))
        masks.append(dict(exp=exp, fit_id=r["fit_id"], mask_seed=r["mask_seed"], test_mask_hash=kd.array_hash(t.astype(float)),
                          n_test_pairs=int(np.triu(t, 1).sum()), csv_n_test_pairs=r["n_test_pairs"],
                          test_train_disjoint=bool(not np.any(t & fd.train_mask_from_test(t)))))
    fails = [dict(exp=exp, fit_id=r["fit_id"], status=r["status"], failure_reason=r["failure_reason"])
             for r in rows + held if r["status"] != "OK"]
    out["failed"] = len(fails)
    out["problems"] = len(problems)
    return out, problems + [dict(exp=exp, fit_id=f["fit_id"], problem="FAILED: " + f["failure_reason"]) for f in fails], masks


# ----------------------------------------------------------------------------- recomputation + per-fit diagnostics
def qx_col(theta, x, Zs, fam, free_mu, mu_fixed):
    """-(1/L) sum_s sum_i [x eta - A(eta)] and gradient, theta = (mu, f) if free_mu else f."""
    L = Zs.shape[2]
    val, g = 0.0, np.zeros_like(theta)
    for s in range(L):
        Z = Zs[:, :, s]
        mu, f = (theta[0], theta[1:]) if free_mu else (mu_fixed, theta)
        eta = mu + Z @ f
        if fam == "bernoulli":
            A, m = np.logaddexp(0, eta), expit(eta)
        else:
            A, m = np.exp(eta), np.exp(eta)
        val += np.sum(x * eta - A)
        r = x - m
        gs = Z.T @ r
        g += np.concatenate([[r.sum()], gs]) if free_mu else gs
    return -val / L, -g / L


def recompute(exp: str, res: Path, rows: list[dict], held: list[dict]) -> tuple[list[dict], list[dict]]:
    base = res / EXPS[exp][0]
    out, diag = [], []
    for kind, rs, sdir in (("main", rows, "states"), ("heldout", held, "states_heldout")):
        for r in rs:
            if r["status"] != "OK":
                continue
            st = np.load(base / "run" / sdir / r["state_file"])
            d = data_of(exp, r)
            Zs = st["Z_samples"]
            zm = Zs.mean(axis=2)
            rc, ru = rmse_proc(zm, d["Z"], True), rmse_proc(zm, d["Z"], False)
            o = dict(exp=exp, fit_id=r["fit_id"], kind=kind, rmse_c_recomputed=rc, rmse_c_csv=float(r["rmse_c_mean"]),
                     rmse_u_recomputed=ru, rmse_u_csv=float(r["rmse_u_mean"]),
                     rmse_c_absdiff=abs(rc - float(r["rmse_c_mean"])), rmse_u_absdiff=abs(ru - float(r["rmse_u_mean"])))
            if kind == "heldout":
                ls = logscore(d["Y"], fd.test_mask(int(r["data_seed"])), Zs, float(st["w0"]), float(st["w"]))
                o.update(logscore_recomputed=ls, logscore_csv=float(r["heldout_logscore"]),
                         logscore_absdiff=abs(ls - float(r["heldout_logscore"])))
            out.append(o)
            if kind == "main":
                diag.append(mstep_diag(exp, r, st, d))
    return out, diag


def mstep_diag(exp, r, st, d) -> dict:
    """Post-hoc: stationarity of the last X M-step at the returned state (no fit)."""
    arm = r["arm"]
    fams = families_of(exp, r)
    X = x_used(exp, r, d)
    Zs, F, mu = st["Z_samples"], st["F"], np.asarray(st["mu"])
    free_mu = (exp == "P3" and arm in ("M1", "M3")) or (exp != "P3" and arm in ("B", "D"))
    out = dict(exp=exp, fit_id=r["fit_id"], series=r["series"], arm=arm, k_true=r["k_true"],
               free_mu=free_mu, w_hat=float(st["w"]), w0_hat=float(st["w0"]),
               F_fro=float(np.linalg.norm(F)), mu_min=float(mu.min()), mu_max=float(mu.max()))
    if exp == "P3" and arm == "M4":
        return out
    eta = mu[None, :, None] + np.einsum("ikl,ck->icl", Zs, F)
    out["max_eta"] = float(eta.max())
    gmax, gap_tot, gap_by = 0.0, 0.0, {}
    for c, fam in enumerate(fams):
        if fam == "gaussian":
            continue                                    # closed form (P1/P2 arms C, D, R; P3 M3) or not in Adam scope
        th = np.concatenate([[mu[c]], F[c]]) if free_mu else F[c].copy()
        v0, g0 = qx_col(th, X[:, c], Zs, fam, free_mu, mu[c])
        gmax = max(gmax, float(np.max(np.abs(g0))) / X.shape[0])
        rr = minimize(qx_col, th, args=(X[:, c], Zs, fam, free_mu, mu[c]), jac=True, method="BFGS",
                      options={"gtol": 1e-8, "maxiter": 1000})
        gap = max(0.0, v0 - rr.fun)
        gap_tot += gap
        gap_by[fam] = gap_by.get(fam, 0.0) + gap
    out.update(grad_max_per_node=gmax, qx_gap_total=gap_tot, **{f"qx_gap_{f}": v for f, v in gap_by.items()})
    return out


# ----------------------------------------------------------------------------- paired analysis
def boot_ci(x: np.ndarray) -> tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    m = x[rng.integers(0, len(x), size=(BOOT_B, len(x)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def label(metric, lo, hi, first, second) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    lower_better = metric.startswith("rmse")
    if lo > 0:
        return f"{second} better" if lower_better else f"{first} better"
    if hi < 0:
        return f"{first} better" if lower_better else f"{second} better"
    return "no clear difference"


def per_dataset(rows, arm, metric):
    """dataset_id -> {t: value} for OK fits."""
    out: dict = {}
    for r in rows:
        if r["arm"] == arm and r["status"] == "OK" and r[metric] != "":
            out.setdefault(r["dataset_id"], {})[str(r["t"])] = float(r[metric])
    return out


def contrast(rows, first, second, metric, select) -> tuple[list[dict], dict]:
    a, b = per_dataset(rows, first, metric), per_dataset(rows, second, metric)
    ids = sorted({r["dataset_id"] for r in rows if select(r)})
    per, D, va, vb, inc = [], [], [], [], 0
    for did in ids:
        ts = sorted(set(a.get(did, {})) & set(b.get(did, {})))
        if not ts:
            inc += 1
            per.append(dict(dataset_id=did, first=first, second=second, metric=metric, status="INCOMPLETE"))
            continue
        x, y = np.mean([a[did][t] for t in ts]), np.mean([b[did][t] for t in ts])
        D.append(x - y)
        va.append(x)
        vb.append(y)
        per.append(dict(dataset_id=did, first=first, second=second, metric=metric, status="OK", n_inits=len(ts),
                        v_first=x, v_second=y, D=x - y))
    D = np.array(D)
    lo, hi = boot_ci(D)
    lower_better = metric.startswith("rmse")
    s = dict(first=first, second=second, metric=metric, n=len(D), incomplete=inc,
             mean_first=float(np.mean(va)) if len(D) else np.nan, mean_second=float(np.mean(vb)) if len(D) else np.nan,
             mean_D=float(D.mean()) if len(D) else np.nan, median_D=float(np.median(D)) if len(D) else np.nan,
             ratio_first_over_second=float(np.mean(va) / np.mean(vb)) if len(D) else np.nan,
             n_second_better=int(np.sum(D > 0) if lower_better else np.sum(D < 0)),
             n_first_better=int(np.sum(D < 0) if lower_better else np.sum(D > 0)),
             ci_lo=lo, ci_hi=hi, reading=label(metric, lo, hi, first, second))
    return per, s


def init_spread(rows, arm, metric, select) -> dict:
    v = per_dataset([r for r in rows if select(r)], arm, metric)
    diffs = [abs(x["0"] - x["1"]) for x in v.values() if "0" in x and "1" in x]
    return dict(arm=arm, metric=metric, n=len(diffs), mean_abs_t0_t1=float(np.mean(diffs)) if diffs else np.nan,
                max_abs_t0_t1=float(np.max(diffs)) if diffs else np.nan)


SINGLE_CONTRASTS = [("D", "B"), ("A", "B"), ("C", "D"), ("R", "B"), ("R", "D"), ("C", "A")]
HET_CONTRASTS = [("M3", "M1"), ("M2", "M1"), ("M4", "M1"), ("M3", "M2")]


def single_analysis(tag_rows: dict[str, tuple[list, list]]):
    summ, per, spread = [], [], []
    for phase, (rows, held) in tag_rows.items():
        for series in ("PB", "BB"):
            for kt in (3, 7, None):
                sel = (lambda r, s=series, k=kt: r["series"] == s and (k is None or int(r["k_true"]) == k))
                rs = [r for r in rows if sel(r)]
                hs = [r for r in held if sel(r)]
                cell = dict(phase=phase, series=series, k_true=kt or "pooled")
                for first, second in SINGLE_CONTRASTS:
                    for metric in ("rmse_c_mean", "rmse_u_mean", "rmse_c_last"):
                        p, s = contrast(rs, first, second, metric, sel)
                        summ.append(cell | s)
                        if metric == "rmse_c_mean":
                            per += [cell | x for x in p]
                p, s = contrast([dict(r, t="0") for r in hs], "B", "D", "heldout_logscore", sel)
                summ.append(cell | s)
                per += [cell | x for x in p]
                for arm in "ABCDR":
                    spread.append(cell | init_spread(rs, arm, "rmse_c_mean", sel))
                bmu = [float(r["mu_rmse"]) for r in rs if r["arm"] == "B" and r["status"] == "OK"]
                corr = [float(r["mu_corr"]) for r in rs if r["arm"] == "B" and r["status"] == "OK" and r["mu_corr"]]
                fam = mx.SERIES[series][0]
                summ.append(cell | dict(first="B", second="(true mu)", metric="mu_rmse", n=len(bmu),
                                        mean_first=float(np.mean(bmu)) if bmu else np.nan,
                                        median_D=float(np.median(bmu)) if bmu else np.nan,
                                        mean_second=mx.mu_rmse(np.zeros(mx.D), mx.true_mu(fam)),
                                        reading=f"mean corr(mu_hat, mu) = {np.mean(corr):.3f}" if corr else ""))
    return summ, per, spread


def het_analysis(rows, held):
    summ, per, spread = [], [], []
    for kt in (3, 7, None):
        sel = (lambda r, k=kt: k is None or int(r["k_true"]) == k)
        rs, hs = [r for r in rows if sel(r)], [r for r in held if sel(r)]
        cell = dict(phase="P3", series="HX", k_true=kt or "pooled")
        for first, second in HET_CONTRASTS:
            for metric in ("rmse_c_mean", "rmse_u_mean", "rmse_c_last"):
                p, s = contrast(rs, first, second, metric, sel)
                summ.append(cell | s)
                if metric == "rmse_c_mean":
                    per += [cell | x for x in p]
        p, s = contrast([dict(r, t="0") for r in hs], "M1", "M3", "heldout_logscore", sel)
        summ.append(cell | s)
        per += [cell | x for x in p]
        for arm in hd.MODELS:
            spread.append(cell | init_spread(rs, arm, "rmse_c_mean", sel))
    return summ, per, spread


# ----------------------------------------------------------------------------- figures
def figures(out: Path, single_per: list[dict], het_per: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, sub, grid = "#1f2328", "#59636e", "#d0d7de"
    col = {"P1": "#2f6fb0", "P2": "#c4622d"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": sub, "axes.labelcolor": ink, "xtick.color": sub,
                         "ytick.color": sub, "axes.spines.top": False, "axes.spines.right": False})
    # 1. B vs D per dataset (inits averaged), one panel per series x K
    fig, axes = plt.subplots(2, 2, figsize=(8, 7.4))
    for ax, (series, kt) in zip(axes.ravel(), [("PB", 3), ("PB", 7), ("BB", 3), ("BB", 7)]):
        pts = [p for p in single_per if p["series"] == series and p["k_true"] == kt and p["first"] == "D"
               and p["second"] == "B" and p["metric"] == "rmse_c_mean" and p["status"] == "OK" and p["phase"] in col]
        for ph in ("P1", "P2"):
            q = [p for p in pts if p["phase"] == ph]
            ax.scatter([p["v_second"] for p in q], [p["v_first"] for p in q], s=36, color=col[ph],
                       edgecolor="white", linewidth=1.2, label=f"{'Phase 1' if ph == 'P1' else 'Phase 2'} (n={len(q)})",
                       marker="o" if ph == "P1" else "s", zorder=3)
        v = [p["v_first"] for p in pts] + [p["v_second"] for p in pts]
        if v:
            lo, hi = min(v) * 0.95, max(v) * 1.05
            ax.plot([lo, hi], [lo, hi], color=sub, lw=1, ls="--", zorder=1)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
        ax.grid(color=grid, lw=0.6)
        ax.set_title(f"{series}  K_TRUE={kt}", color=ink)
        ax.set_xlabel("RMSE(Z) B: correct family + mu")
        ax.set_ylabel("RMSE(Z) D: Gaussian + mu")
        ax.legend(frameon=False, loc="upper left")
    fig.suptitle("Per-dataset centred Procrustes RMSE(Z), inits averaged (above the line: B better)", color=ink)
    fig.tight_layout()
    fig.savefig(out / "fig_B_vs_D_scatter.png", dpi=150)
    plt.close(fig)
    # 2. per-dataset differences for every single-family contrast, phases pooled
    cons = SINGLE_CONTRASTS
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, series in zip(axes, ("PB", "BB")):
        for i, (a, b) in enumerate(cons):
            for kt, dx in ((3, -0.12), (7, 0.12)):
                q = [p for p in single_per if p["series"] == series and p["k_true"] == kt and p["first"] == a
                     and p["second"] == b and p["metric"] == "rmse_c_mean" and p["status"] == "OK"
                     and p["phase"] in col]
                ys = [p["D"] for p in q]
                ax.scatter(np.full(len(ys), i + dx), ys, s=18, color="#2f6fb0" if kt == 3 else "#7a4fb0",
                           alpha=0.85, edgecolor="white", linewidth=0.8, label=f"K_TRUE={kt}" if i == 0 else None)
                if ys:
                    ax.plot([i + dx - 0.08, i + dx + 0.08], [np.mean(ys)] * 2, color=ink, lw=2)
        ax.axhline(0, color=sub, lw=1)
        ax.set_xticks(range(len(cons)), [f"{a}-{b}" for a, b in cons])
        ax.grid(axis="y", color=grid, lw=0.6)
        ax.set_title(f"{series}: per-dataset difference in RMSE(Z) (P1+P2; bar = mean)", color=ink)
        ax.set_ylabel("RMSE(first) - RMSE(second)  (>0: second better)")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_single_contrasts.png", dpi=150)
    plt.close(fig)
    # 3. heterogeneous
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for i, (a, b) in enumerate(HET_CONTRASTS):
        for kt, dx in ((3, -0.12), (7, 0.12)):
            q = [p for p in het_per if p["k_true"] == kt and p["first"] == a and p["second"] == b
                 and p["metric"] == "rmse_c_mean" and p["status"] == "OK"]
            ys = [p["D"] for p in q]
            ax.scatter(np.full(len(ys), i + dx), ys, s=22, color="#2f6fb0" if kt == 3 else "#7a4fb0",
                       edgecolor="white", linewidth=0.8, label=f"K_TRUE={kt}" if i == 0 else None)
            if ys:
                ax.plot([i + dx - 0.08, i + dx + 0.08], [np.mean(ys)] * 2, color=ink, lw=2)
    ax.axhline(0, color=sub, lw=1)
    ax.set_xticks(range(len(HET_CONTRASTS)), [f"{a}-{b}" for a, b in HET_CONTRASTS])
    ax.grid(axis="y", color=grid, lw=0.6)
    ax.set_ylabel("RMSE(first) - RMSE(second)  (>0: second better)")
    ax.set_title("Heterogeneous B/P/G attributes: per-dataset RMSE(Z) difference", color=ink)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_het_contrasts.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(res: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    present = [e for e, (sub, _) in EXPS.items() if (res / sub / "run" / "finished.json").exists()]
    integ, probs, masks, recomp, diag, data = [], [], [], [], [], {}
    for e in present:
        i, p, m = integrity(e, res)
        integ.append(i)
        probs += p
        masks += m
        rows = read_csv(res / EXPS[e][0] / "run" / "per_fit.csv")
        held = read_csv(res / EXPS[e][0] / "run" / "heldout.csv")
        data[e] = (rows, held)
        rc, dg = recompute(e, res, rows, held)
        recomp += rc
        diag += dg
    with open(out / "integrity.json", "x") as f:
        json.dump(integ, f, indent=2)
    write_csv(out / "integrity_problems.csv", probs or [dict(exp="", fit_id="", problem="none")])
    write_csv(out / "heldout_masks.csv", masks)
    write_csv(out / "recomputed_metrics.csv", recomp)
    write_csv(out / "mstep_posthoc_diagnostics.csv", diag)
    single = {k: v for k, v in data.items() if k in ("P1", "P2")}
    if "P1" in single and "P2" in single:
        single["P1+P2"] = (single["P1"][0] + single["P2"][0], single["P1"][1] + single["P2"][1])
    s_summ, s_per, s_spread = single_analysis(single) if single else ([], [], [])
    h_summ, h_per, h_spread = het_analysis(*data["P3"]) if "P3" in data else ([], [], [])
    write_csv(out / "paired_summary.csv", s_summ + h_summ)
    write_csv(out / "paired_per_dataset.csv", s_per + h_per)
    write_csv(out / "init_spread.csv", s_spread + h_spread)
    # parameter / Q state by arm
    state = []
    for e, (rows, _) in data.items():
        for arm in sorted({r["arm"] for r in rows}):
            for series in sorted({r["series"] for r in rows}):
                for kt in (3, 7):
                    rs = [r for r in rows if r["arm"] == arm and r["series"] == series and int(r["k_true"]) == kt]
                    ok = [r for r in rs if r["status"] == "OK"]
                    dg = [d for d in diag if d["exp"] == e and d["arm"] == arm and d["series"] == series
                          and int(d["k_true"]) == kt]
                    f = lambda key, src=ok: [float(r[key]) for r in src if r.get(key) not in ("", None)]
                    q = f("q_rel_change_last")
                    state.append(dict(exp=e, series=series, k_true=kt, arm=arm, fits=len(rs), ok=len(ok),
                                      w_hat_mean=np.mean(f("w_hat")) if ok else np.nan,
                                      w0_hat_mean=np.mean(f("w0_hat")) if ok else np.nan,
                                      w0_true=fd.calibration(kt)["w0"], w_true=1.0,
                                      F_fro_mean=np.mean([d["F_fro"] for d in dg]) if dg else np.nan,
                                      mstep_q_decreases=sum(int(r["mstep_q_decreases"] or 0) for r in ok),
                                      q_rel_change_last_median=float(np.median(q)) if q else np.nan,
                                      q_rel_change_last_max=float(np.max(q)) if q else np.nan,
                                      grad_max_per_node_median=float(np.median([d["grad_max_per_node"] for d in dg
                                                                                 if "grad_max_per_node" in d]))
                                      if any("grad_max_per_node" in d for d in dg) else np.nan,
                                      qx_gap_median=float(np.median([d["qx_gap_total"] for d in dg if "qx_gap_total" in d]))
                                      if any("qx_gap_total" in d for d in dg) else np.nan,
                                      qx_gap_max=float(np.max([d["qx_gap_total"] for d in dg if "qx_gap_total" in d]))
                                      if any("qx_gap_total" in d for d in dg) else np.nan,
                                      max_eta=float(np.max([d.get("max_eta", -np.inf) for d in dg])) if dg else np.nan))
    write_csv(out / "state_by_arm.csv", state)
    figures(out, s_per, h_per)
    rc = [r["rmse_c_absdiff"] for r in recomp]
    ls = [r["logscore_absdiff"] for r in recomp if "logscore_absdiff" in r]
    summary = {"experiments": present, "integrity": integ, "n_problem_rows": len(probs),
               "recomputed_fits": len(recomp), "rmse_c_max_absdiff": max(rc) if rc else None,
               "rmse_u_max_absdiff": max(r["rmse_u_absdiff"] for r in recomp) if recomp else None,
               "logscore_max_absdiff": max(ls) if ls else None,
               "git_head": __import__("subprocess").run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                                         text=True).stdout.strip()}
    with open(out / "summary.json", "x") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
