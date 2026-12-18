"""Parameter-recovery accuracy of SAVED formal-model fits (no new fit; reads per_fit.csv + state NPZ).

usage: python tools/research_audit/param_accuracy_formal.py EXP [EXP ...] [--states-root DIR] [--workers N]
       EXP in A1 A2 R1A R3 YM XYD ; output expfam/results/param_accuracy_20261218/<EXP>/ (write-once)

For each OK fit with K = K_TRUE: the state NPZ is verified against the per_fit SHA-256, the generating data are
re-created from the frozen design (data_seed) and verified against the per_fit x_hash / y_hash, then:
  Z        rmse_c_mean recomputed (centred orthogonal Procrustes of the posterior mean = mean of the L final MC
           samples; must equal the stored value), the same for Z_est (estimator's own point estimate), and the
           relative Frobenius error of the (uncentred) Gram matrix Z Z^T (rotation invariant)
  F        F_hat R vs F (R = the orthogonal Procrustes rotation of the centred posterior-mean Z onto the centred
           true Z: z ~ R^T z_hat => F z ~ (F_hat R) z_hat), and the rotation-free F F^T relative error;
           ONLY on columns whose fitted family equals the generating family (otherwise the link scale differs)
  mu       raw RMSE (matched columns), and the RMSE of mu + F zbar (intercept at the sample mean of the own Z):
           mu and F zbar trade off when the sample mean of Z is not 0 (scale_Z rescales but does not centre)
  w, w0    hat - true (only if the fitted Y family is the generating one)
  E[x|z]   data-scale conditional mean g_fit^{-1}(mu_hat + F_hat z_hat) vs the TRUE conditional mean
           g_true^{-1}(mu + F z) (not the observation), per generating family; plug-in at the posterior mean and
           MC average over the L final samples; nrmse = rmse / SD of the true conditional mean (same family)
  E[y|z]   the same on the pairs i<j (all; and training / test pairs when a mask was used)
  variance Gaussian X: diag Sigma_X (variance) vs the generating sd^2; Gaussian Y: sigma_Y (stored as SD) vs the
           generating SD (only for matched families)
Dataset level: mean over the 2 inits (primary; inits are not independent data), the init with the smaller
Z RMSE (ORACLE: uses the truth, optimistic, the 'minimum RMSE' style) and the init with the larger Q_strict
(no truth; comparable only within one fitted model).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "expfam" / "src" / "experimental")]
import fair_x_design as fd  # noqa: E402
import formal_main_design as fm  # noqa: E402
import formal_r1r3_design as r3d  # noqa: E402
import k_exp2_design as kd  # noqa: E402

OUT = ROOT / "expfam" / "results" / "param_accuracy_20261218"
DEFAULT_STATES = {"A1": ROOT.parent / "kennkyu-fmain", "A2": ROOT.parent / "kennkyu-fmain",
                  "R1A": ROOT.parent / "kennkyu-r1r3", "R3": ROOT.parent / "kennkyu-r1r3",
                  "YM": ROOT.parent / "kennkyu-thesis-experiments", "XYD": ROOT}
RESULT_DIR = {"A1": "expfam/results/formal_main_20261207/a1/run", "A2": "expfam/results/formal_main_20261207/a2/run",
              "R1A": "expfam/results/formal_r1r3_20261207/r1a/run", "R3": "expfam/results/formal_r1r3_20261207/r3/run",
              "YM": "expfam/results/formal_y_misspec_20261216/run", "XYD": "expfam/results/formal_xy_misspec_20261218/run"}
FAMS = ("bernoulli", "poisson", "gaussian")


# ------------------------------------------------------------------------------------------------ helpers
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_lf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def inv_link(fam: str, eta: np.ndarray) -> np.ndarray:
    if fam == "bernoulli":
        return 1.0 / (1.0 + np.exp(-eta))
    if fam == "poisson":
        return np.exp(eta)
    return eta


def flag(v) -> bool:
    return v is True or str(v) == "True"


def rmse(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2))) if a.size else float("nan")


def rel_f(a, b) -> float:
    nb = np.linalg.norm(b)
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / nb) if nb > 0 else float("nan")


def procrustes(Zh, Zt):
    A = Zh - Zh.mean(axis=0, keepdims=True)
    B = Zt - Zt.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(A.T @ B)
    R = U @ Vt
    return R, float(np.sqrt(np.mean((A @ R - B) ** 2)))


def r(v) -> str:
    return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else repr(float(v))


# ------------------------------------------------------------------------------------------------ context
def _ctx_formal_main(job: dict, d: dict, fit_y: str | None = None) -> dict:
    import run_formal_main as rfm
    sp = rfm.fit_spec(job)
    cols = sp["cols"]
    fit_f = sp["family_x_list"] or [sp["family_x"]] * len(cols)
    true_f = rfm._true_fams(job, cols, d)
    kt = int(job["k_true"])
    if job["exp"] == "A1":
        true_y, sig_y = "bernoulli", None
        if job["series"] in ("PB", "BB"):
            cal = fd.calibration(kt)
            w, w0 = float(cal["w"]), float(cal["w0"])
            gsd = 0.0
        else:
            spec = kd.dataset_spec("O", "a", kt, int(job["rep"]), fm.bern_table())
            w, w0, gsd = float(spec.w), float(spec.w0), math.sqrt(fm.SIGMA_X_VAR_O)
    else:
        c = fm.A2_Y[job["series"].split("-")[0]]
        true_y, w, w0, sig_y, gsd = c["family_y"], float(c["w"]), float(d["w0"]), c["sigma_y"], fm.SIGMA_G
    test = fd.test_mask(int(job["data_seed"])) if flag(job.get("masked")) else None
    return {"cols": cols, "fit_f": fit_f, "true_f": true_f, "fit_y": fit_y or job["family_y"], "true_y": true_y,
            "w": w, "w0": w0, "sigma_y": sig_y, "gauss_sd": gsd, "test": test,
            "fix_x": flag(job.get("fix_x")), "estimate_mu": flag(job.get("estimate_mu"))}


def _ctx_r1r3(job: dict, d: dict, fit_y: str = "bernoulli") -> dict:
    import run_formal_r1r3 as rr3
    sp = rr3.fit_spec(job, d)
    dd = d["X"].shape[1]
    fit_f = sp["family_x_list"] or [sp["family_x"]] * dd
    return {"cols": list(range(dd)), "fit_f": fit_f, "true_f": list(d["fams"]), "fit_y": fit_y,
            "true_y": "bernoulli", "w": float(d["w"]), "w0": float(d["w0"]), "sigma_y": None,
            "gauss_sd": r3d.SIGMA_G, "test": None, "fix_x": sp["fix_x"], "estimate_mu": sp["estimate_mu"]}


def jobs_of(exp: str) -> dict:
    if exp in ("A1", "A2"):
        return {j["fit_id"]: j for j in fm.manifest(exp)}
    if exp in ("R1A", "R3"):
        return {j["fit_id"]: j for j in r3d.manifest(exp)}
    if exp == "YM":
        import formal_y_misspec_design as Y
        return {j["fit_id"]: j for j in Y.manifest()}
    import formal_xy_misspec_design as XY
    return {j["fit_id"]: j for j in XY.manifest()}


def data_ctx(exp: str, job: dict) -> tuple[dict, dict]:
    if exp in ("A1", "A2"):
        d = fm.data_for(job)
        return d, _ctx_formal_main(job, d)
    if exp in ("R1A", "R3"):
        d = r3d.job_data(job)
        return d, _ctx_r1r3(job, d)
    if job["sub"] == "YM-P":
        d = fm.data_for(job)
        return d, _ctx_formal_main(job, d, fit_y="gaussian")
    d = r3d.job_data(job)
    return d, _ctx_r1r3(job, d, fit_y="gaussian")


def condition(exp: str, job: dict) -> dict:
    if exp == "A1":
        return {"series": job["series"], "k_true": job["k_true"], "mu_on": job["mu_on"], "arm": job["arm"]}
    if exp == "A2":
        return {"series": job["series"], "k_true": job["k_true"], "arm": job["arm"]}
    if exp == "R1A":
        return {"regime": job["regime"], "k_true": job["k_true"], "arm": job["arm"]}
    if exp == "R3":
        return {"mode": job["mode"], "d": job["d"], "k_true": job["k_true"], "arm": job["arm"]}
    return {"sub": job["sub"], "k_true": job["k_true"], "arm": job.get("ym_arm", job["arm"])}


# ------------------------------------------------------------------------------------------------ metrics
def metrics(z, d: dict, c: dict) -> dict:
    out: dict = {}
    Zs = np.asarray(z["Z_samples"], float)
    Zm, Ze, Zt = Zs.mean(axis=2), np.asarray(z["Z_est"], float), np.asarray(d["Z"], float)
    R, rm_c = procrustes(Zm, Zt)
    out.update(z_rmse_c_mean=rm_c, z_rmse_c_last=procrustes(Ze, Zt)[1], z_gram_relF=rel_f(Zm @ Zm.T, Zt @ Zt.T),
               z_mean_norm_hat=float(np.linalg.norm(Zm.mean(axis=0))), z_mean_norm_true=float(np.linalg.norm(
                   Zt.mean(axis=0))), z_meansq_hat=float(np.mean(Zm ** 2)), z_meansq_true=float(np.mean(Zt ** 2)))
    cols = c["cols"]
    Ft, mut = np.asarray(d["F"], float)[cols], np.asarray(d["mu"], float)[cols]
    Fh, muh = np.asarray(z["F"], float), np.asarray(z["mu"], float).ravel()
    tf, ff = np.array(c["true_f"]), np.array(c["fit_f"])
    if not c["fix_x"]:
        match = tf == ff
        out["x_matched_columns"] = int(match.sum())
        Fa = Fh @ R
        if match.any():
            out.update(f_rmse=rmse(Fa[match], Ft[match]), f_relF=rel_f(Fa[match], Ft[match]),
                       f_norm_ratio=float(np.linalg.norm(Fh[match]) / np.linalg.norm(Ft[match])),
                       fft_relF=rel_f(Fh[match] @ Fh[match].T, Ft[match] @ Ft[match].T),
                       mu_rmse=rmse(muh[match], mut[match]),
                       mu_c_rmse=rmse(muh[match] + Fh[match] @ Zm.mean(axis=0), mut[match] + Ft[match] @ Zt.mean(0)))
        eta_t = mut[None, :] + Zt @ Ft.T
        eta_h = muh[None, :] + Zm @ Fh.T
        for fam in FAMS:
            idx = np.where(tf == fam)[0]
            if not len(idx):
                continue
            mt = inv_link(fam, eta_t[:, idx])
            mp = np.column_stack([inv_link(ff[i], eta_h[:, i]) for i in idx])
            mc = np.mean([np.column_stack([inv_link(ff[i], muh[i] + Zs[:, :, l] @ Fh[i]) for i in idx])
                          for l in range(Zs.shape[2])], axis=0)
            sd = float(np.std(mt))
            out.update({f"xmean_rmse_plugin_{fam}": rmse(mp, mt), f"xmean_rmse_mc_{fam}": rmse(mc, mt),
                        f"xmean_nrmse_mc_{fam}": rmse(mc, mt) / sd if sd > 0 else float("nan")})
            mi = [i for i in idx if ff[i] == fam]
            if mi:
                out[f"mu_rmse_{fam}"] = rmse(muh[mi], mut[mi])
                out[f"f_rmse_{fam}"] = rmse(Fa[mi], Ft[mi])
                out[f"f_relF_{fam}"] = rel_f(Fa[mi], Ft[mi])
                out[f"fft_relF_{fam}"] = rel_f(Fh[mi] @ Fh[mi].T, Ft[mi] @ Ft[mi].T)
                out[f"f_norm_ratio_{fam}"] = float(np.linalg.norm(Fh[mi]) / np.linalg.norm(Ft[mi]))
        gi = np.where((tf == "gaussian") & (ff == "gaussian"))[0]
        sig = np.asarray(z["sigma"], float)
        if len(gi) and sig.ndim == 2:
            v = np.diag(sig)[gi]
            out.update(sigx2_hat_mean=float(v.mean()), sigx2_true=c["gauss_sd"] ** 2,
                       sigx2_rmse=rmse(v, np.full(len(v), c["gauss_sd"] ** 2)))
    w0h, wh = float(np.asarray(z["w0"])), float(np.asarray(z["w"]))
    iu = np.triu_indices(Zt.shape[0], 1)
    mt = inv_link(c["true_y"], c["w0"] + c["w"] * (Zt @ Zt.T))[iu]
    mp = inv_link(c["fit_y"], w0h + wh * (Zm @ Zm.T))[iu]
    mc = np.mean([inv_link(c["fit_y"], w0h + wh * (Zs[:, :, l] @ Zs[:, :, l].T))[iu]
                  for l in range(Zs.shape[2])], axis=0)
    sd = float(np.std(mt))
    out.update(ymean_rmse_plugin=rmse(mp, mt), ymean_rmse_mc=rmse(mc, mt),
               ymean_nrmse_mc=rmse(mc, mt) / sd if sd > 0 else float("nan"), ymean_true_sd=sd)
    if c["test"] is not None:
        te = np.asarray(c["test"], bool)[iu]
        yobs = np.asarray(d["Y"], float)[iu]
        out.update(ymean_rmse_mc_train=rmse(mc[~te], mt[~te]), ymean_rmse_mc_test=rmse(mc[te], mt[te]),
                   y_test_rmse_obs=rmse(mc[te], yobs[te]),
                   y_test_rmse_obs_const=rmse(np.full(te.sum(), yobs[~te].mean()), yobs[te]),
                   y_test_rmse_obs_truemean=rmse(mt[te], yobs[te]))
    if c["fit_y"] == c["true_y"]:
        out.update(w_err=wh - c["w"], w0_err=w0h - c["w0"], w_relerr=(wh - c["w"]) / abs(c["w"]), w_true=c["w"],
                   w0_true=c["w0"])
        if c["true_y"] == "gaussian" and "sigma_y" in z.files:
            s = float(np.asarray(z["sigma_y"]))
            out.update(sigy_hat=s, sigy_true=c["sigma_y"], sigy_err=s - c["sigma_y"],
                       sigy2_err=s ** 2 - c["sigma_y"] ** 2)
    out["w_hat"], out["w0_hat"] = wh, w0h
    return out


def _work(args) -> list[dict]:
    exp, items, sdir = args
    rows_out = []
    for row, job in items:
        rec = {"fit_id": row["fit_id"], **condition(exp, job), "rep": job["rep"], "t": job["t"],
               "data_seed": job["data_seed"], "init_seed": row.get("init_seed"), "mc_seed": row.get("mc_seed"),
               "Q_strict": row.get("Q_strict", ""), "status": "", "reason": ""}
        try:
            p = Path(sdir) / row["state_file"]
            if not p.exists():
                rec.update(status="NO_NPZ", reason=str(p))
            elif sha256(p) != row["state_sha256"]:
                rec.update(status="NPZ_SHA_MISMATCH")
            else:
                d, c = data_ctx(exp, job)
                if (kd.array_hash(d["X"]), kd.array_hash(d["Y"])) != (row["x_hash"], row["y_hash"]):
                    rec.update(status="DATA_HASH_MISMATCH")
                else:
                    with np.load(p, allow_pickle=False) as z:
                        m = metrics(z, d, c)
                    stored = float(row["rmse_c_mean"])
                    m["z_rmse_matches_stored"] = abs(m["z_rmse_c_mean"] - stored) <= 1e-12 * max(1.0, stored)
                    rec.update(status="OK", fit_family_y=c["fit_y"], true_family_y=c["true_y"],
                               fit_family_x=";".join(sorted(set(c["fit_f"]))), true_family_x=";".join(
                                   sorted(set(c["true_f"]))), x_unused=c["fix_x"], estimate_mu=c["estimate_mu"],
                               masked=c["test"] is not None,
                               **{k: (r(v) if not isinstance(v, (bool, int, np.bool_)) or isinstance(v, float)
                                      else v) for k, v in m.items()})
        except Exception as exc:   # recorded, not hidden
            rec.update(status="ERROR", reason=f"{type(exc).__name__}: {exc}"[:300])
        rows_out.append(rec)
    return rows_out


# ------------------------------------------------------------------------------------------------ aggregation
KEY_METRICS = ("z_rmse_c_mean", "z_rmse_c_last", "z_gram_relF", "f_rmse", "f_relF", "fft_relF", "f_norm_ratio",
               "f_relF_bernoulli", "f_relF_poisson", "f_relF_gaussian", "fft_relF_bernoulli", "fft_relF_poisson",
               "fft_relF_gaussian", "f_norm_ratio_bernoulli", "f_norm_ratio_poisson", "f_norm_ratio_gaussian",
               "mu_rmse_bernoulli", "mu_rmse_poisson", "mu_rmse_gaussian", "ymean_rmse_plugin", "mu_rmse",
               "mu_c_rmse", "w_err", "w0_err", "w_relerr", "ymean_rmse_mc", "ymean_nrmse_mc", "ymean_rmse_mc_test",
               "y_test_rmse_obs", "y_test_rmse_obs_const", "y_test_rmse_obs_truemean",
               "xmean_rmse_mc_bernoulli", "xmean_rmse_mc_poisson", "xmean_rmse_mc_gaussian",
               "xmean_nrmse_mc_bernoulli", "xmean_nrmse_mc_poisson", "xmean_nrmse_mc_gaussian",
               "sigx2_hat_mean", "sigx2_rmse", "sigy_hat", "sigy_err")


def _fl(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def aggregate(exp: str, fits: list[dict]) -> tuple[list[dict], list[dict]]:
    cond_keys = [k for k in condition(exp, {"series": 0, "k_true": 0, "mu_on": 0, "arm": 0, "regime": 0, "mode": 0,
                                            "d": 0, "sub": 0})]
    by_ds = defaultdict(list)
    for f in fits:
        if f["status"] == "OK":
            by_ds[tuple(f[k] for k in cond_keys) + (f["rep"],)].append(f)
    per_ds = []
    for key, fs in sorted(by_ds.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        rec = dict(zip(cond_keys + ["rep"], key), n_inits=len(fs))
        zr = [_fl(f["z_rmse_c_mean"]) for f in fs]
        qs = [_fl(f["Q_strict"]) for f in fs]
        oracle = fs[int(np.nanargmin(zr))]
        qsel = fs[int(np.nanargmax(qs))] if np.isfinite(qs).any() else None
        for m in KEY_METRICS:
            v = [_fl(f.get(m)) for f in fs]
            if not np.isfinite(v).any():
                continue
            rec[f"{m}"] = float(np.nanmean(v))
            rec[f"{m}__oracle_min_init"] = _fl(oracle.get(m))
            rec[f"{m}__qsel_init"] = _fl(qsel.get(m)) if qsel else float("nan")
        rec["init_spread_z_rmse"] = float(max(zr) - min(zr))
        per_ds.append(rec)
    by_c = defaultdict(list)
    for p in per_ds:
        by_c[tuple(p[k] for k in cond_keys)].append(p)
    cond = []
    for key, ps in sorted(by_c.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        rec = dict(zip(cond_keys, key), n_datasets=len(ps))
        for m in [k for k in ps[0] if k not in cond_keys + ["rep", "n_inits"]]:
            v = np.array([_fl(p.get(m)) for p in ps])
            v = v[np.isfinite(v)]
            if len(v):
                rec[f"{m}__mean"] = float(v.mean())
                rec[f"{m}__sd"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
                rec[f"{m}__median"] = float(np.median(v))
        cond.append(rec)
    return per_ds, cond


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r_ in rows for k in r_))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def git(*a) -> str:
    try:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def run(exp: str, states_root: Path, workers: int) -> None:
    odir = OUT / exp
    odir.mkdir(parents=True, exist_ok=False)
    per_fit_path = ROOT / RESULT_DIR[exp] / "per_fit.csv"
    with open(per_fit_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    jobs = jobs_of(exp)
    sdir = states_root / RESULT_DIR[exp] / "states"
    skipped, groups = [], defaultdict(list)
    for row in rows:
        job = jobs.get(row["fit_id"])
        if job is None or row["status"] != "OK" or str(row["k"]) != str(row["k_true"]) or not row.get("state_file"):
            skipped.append({"fit_id": row["fit_id"], "status": row["status"], "k": row.get("k"),
                            "k_true": row.get("k_true"), "reason": "not in manifest" if job is None else
                            "not OK" if row["status"] != "OK" else "K != K_TRUE" if str(row["k"]) != str(
                                row["k_true"]) else "no state file"})
            continue
        groups[(job.get("regime"), job["k_true"], job.get("sub"))].append((row, job))
    t0 = time.time()
    fits = []
    tasks = []
    for key, items in groups.items():
        for i in range(0, len(items), 40):
            tasks.append((exp, items[i:i + 40], str(sdir)))
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(_work, tasks):
            fits.extend(res)
    fits.sort(key=lambda f: f["fit_id"])
    per_ds, cond = aggregate(exp, fits)
    write_csv(odir / "per_fit.csv", fits)
    write_csv(odir / "per_dataset.csv", per_ds)
    write_csv(odir / "by_condition.csv", cond)
    status = defaultdict(int)
    for f in fits:
        status[f["status"]] += 1
    info = {"exp": exp, "per_fit_source": RESULT_DIR[exp] + "/per_fit.csv", "per_fit_sha256_lf": sha_lf(per_fit_path),
            "states_dir": str(sdir), "rows_in_source": len(rows), "evaluated": len(fits), "status_counts": status,
            "not_evaluable": len(skipped), "not_evaluable_reasons": dict(sorted(
                {s["reason"]: sum(1 for x in skipped if x["reason"] == s["reason"]) for s in skipped}.items())),
            "z_rmse_matches_stored": sum(1 for f in fits if f.get("z_rmse_matches_stored") is True),
            "git_head": git("rev-parse", "HEAD"), "git_dirty_tool": git("status", "--porcelain", "--",
                                                                         "tools/research_audit/param_accuracy_formal.py"),
            "tool_sha256_lf": sha_lf(Path(__file__)), "python": sys.version, "numpy": np.__version__,
            "wall_s": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "command": " ".join(sys.argv), "no_new_fit": True}
    write_csv(odir / "not_evaluable.csv", skipped or [{"fit_id": "", "reason": "none"}])
    with open(odir / "runinfo.json", "x") as f:
        json.dump(info, f, indent=2, default=str)
    print(exp, json.dumps({k: info[k] for k in ("evaluated", "status_counts", "not_evaluable",
                                                "z_rmse_matches_stored", "wall_s")}, default=str), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+", choices=list(RESULT_DIR))
    ap.add_argument("--states-root", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    for e in a.exps:
        run(e, a.states_root or DEFAULT_STATES[e], a.workers)
