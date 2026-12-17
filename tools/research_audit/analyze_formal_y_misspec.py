"""Pre-specified analysis of FORMAL Y-MISSPEC (written and tested on fake fits BEFORE any Gaussian-Y fit).

usage: python run_formal_y_misspec.py analyze
Plan (run_formal_y_misspec.ANALYSIS_PLAN, frozen in the protocol):
  unit = dataset (2 inits averaged); primary per sub-experiment x K_TRUE: Delta = rmse_c_mean(Gaussian-Y) -
  rmse_c_mean(correct Y), mean, t 95% CI, sign counts; secondary pooled over K_TRUE, bootstrap CI (B 10000, seed
  20261216), arm means, ratio of means, init spread, sigma_Y-hat / w-hat, Q decreases.  No log-likelihood, C_Q, Q or
  log-score comparison between arms.  A dataset with a failed fit in either arm is excluded from that contrast only.
outputs: formal_y_misspec_20261216/analysis/{per_fit_paired.csv, per_dataset.csv, contrasts.csv, descriptive.csv,
         excluded.csv, integrity.json} (write-once)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_y_misspec as ym  # noqa: E402

Y = ym.Y
AN = ym.OUT / "analysis"
B, BOOT_SEED = 10000, 20261216


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def paired_rows(new: pd.DataFrame, correct: dict) -> pd.DataFrame:
    """One row per new fit with its correct-Y partner (same dataset, init, K)."""
    out = []
    for r in new.itertuples(index=False):
        c = correct[r.sub].get(r.correct_fit_id, {})
        out.append({"fit_id": r.fit_id, "correct_fit_id": r.correct_fit_id, "sub": r.sub, "k_true": int(r.k_true),
                    "rep": int(r.rep), "t": int(r.t), "data_seed": int(r.data_seed),
                    "status_wrong": r.status, "status_correct": c.get("status", "MISSING"),
                    "rmse_wrong": float(_num(pd.Series([r.rmse_c_mean]))[0]),
                    "rmse_correct": float(_num(pd.Series([c.get("rmse_c_mean", "")]))[0]),
                    "sigma_y_hat": float(_num(pd.Series([getattr(r, "sigma_y_hat", "")]))[0]),
                    "w_hat_wrong": float(_num(pd.Series([r.w_hat]))[0]),
                    "w_hat_correct": float(_num(pd.Series([c.get("w_hat", "")]))[0]),
                    "q_dec_wrong": float(_num(pd.Series([r.mstep_q_decreases]))[0]),
                    "q_dec_correct": float(_num(pd.Series([c.get("mstep_q_decreases", "")]))[0])})
    return pd.DataFrame(out)


def per_dataset(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, excl = [], []
    for (sub, kt, rep), g in p.groupby(["sub", "k_true", "rep"]):
        bad = g[(g.status_wrong != "OK") | (g.status_correct != "OK")
                | g.rmse_wrong.isna() | g.rmse_correct.isna()]
        if len(g) != len(Y.INITS) or len(bad):
            excl.append({"sub": sub, "k_true": kt, "rep": rep, "fits": len(g),
                         "reason": "; ".join(f"{r.fit_id}:{r.status_wrong}/{r.status_correct}"
                                             for r in bad.itertuples()) or "missing init"})
            continue
        rows.append({"sub": sub, "k_true": kt, "rep": rep, "rmse_wrong": g.rmse_wrong.mean(),
                     "rmse_correct": g.rmse_correct.mean(), "delta": g.rmse_wrong.mean() - g.rmse_correct.mean(),
                     "spread_wrong": abs(g.rmse_wrong.iloc[0] - g.rmse_wrong.iloc[-1]),
                     "spread_correct": abs(g.rmse_correct.iloc[0] - g.rmse_correct.iloc[-1])})
    return pd.DataFrame(rows), pd.DataFrame(excl, columns=["sub", "k_true", "rep", "fits", "reason"])


def _contrast(dlt: np.ndarray, label: dict, rng) -> dict:
    n = len(dlt)
    m = float(np.mean(dlt)) if n else np.nan
    sd = float(np.std(dlt, ddof=1)) if n > 1 else np.nan
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
    if n > 1:
        bs = rng.choice(dlt, size=(B, n), replace=True).mean(axis=1)
        blo, bhi = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    else:
        blo = bhi = np.nan
    return {**label, "n_datasets": n, "mean_delta": m, "sd_delta": sd, "t_ci_low": m - half, "t_ci_high": m + half,
            "boot_ci_low": blo, "boot_ci_high": bhi, "n_wrong_worse": int(np.sum(dlt > 0)),
            "n_wrong_better": int(np.sum(dlt < 0)), "n_tie": int(np.sum(dlt == 0))}


def contrasts(pdx: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(BOOT_SEED)
    out = []
    for sub in Y.SUBEXP:
        for kt in Y.K_LIST:
            g = pdx[(pdx["sub"] == sub) & (pdx.k_true == kt)] if len(pdx) else pdx
            out.append(_contrast(g.delta.to_numpy(float) if len(g) else np.array([]),
                                 {"level": "primary", "sub": sub, "k_true": kt}, rng))
        g = pdx[pdx["sub"] == sub] if len(pdx) else pdx
        out.append(_contrast(g.delta.to_numpy(float) if len(g) else np.array([]),
                             {"level": "secondary_pooled_k", "sub": sub, "k_true": "3+7"}, rng))
    return pd.DataFrame(out)


def descriptive(p: pd.DataFrame, pdx: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (sub, kt), g in pdx.groupby(["sub", "k_true"]):
        q = p[(p["sub"] == sub) & (p.k_true == kt)]
        out.append({"sub": sub, "k_true": kt, "mean_rmse_wrong": g.rmse_wrong.mean(),
                    "mean_rmse_correct": g.rmse_correct.mean(),
                    "ratio_of_means": g.rmse_wrong.mean() / g.rmse_correct.mean(),
                    "init_spread_wrong_mean": g.spread_wrong.mean(), "init_spread_correct_mean": g.spread_correct.mean(),
                    "sigma_y_hat_median": q.sigma_y_hat.median(), "w_hat_wrong_median": q.w_hat_wrong.median(),
                    "w_hat_correct_median": q.w_hat_correct.median(),
                    "q_decreases_wrong_total": q.q_dec_wrong.sum(), "q_decreases_correct_total": q.q_dec_correct.sum()})
    return pd.DataFrame(out)


def write_new(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", newline="", encoding="utf-8") as f:
        df.to_csv(f, index=False, lineterminator="\n")


def analyse(new: pd.DataFrame, correct: dict, out_dir: Path | None) -> dict:
    planned = {j["fit_id"] for j in Y.manifest()}
    ids = new.fit_id.tolist()
    p = paired_rows(new, correct)
    pdx, excl = per_dataset(p)
    con = contrasts(pdx)
    rep = {"rows": len(new), "planned": len(planned), "missing": sorted(planned - set(ids)),
           "extra": sorted(set(ids) - planned), "duplicates": sorted({i for i in ids if ids.count(i) > 1}),
           "status": new.status.value_counts().to_dict(), "excluded_datasets": len(excl),
           "planned_after_correct_results_known": True,
           "contrast_note": "family + link / mean structure + variance function; not a pure family effect"}
    if out_dir is not None:
        write_new(out_dir / "per_fit_paired.csv", p)
        write_new(out_dir / "per_dataset.csv", pdx)
        write_new(out_dir / "contrasts.csv", con)
        write_new(out_dir / "descriptive.csv", descriptive(p, pdx))
        write_new(out_dir / "excluded.csv", excl)
    rep["contrasts"] = con.to_dict("records")
    return rep


def main() -> None:
    proto_path = ym.PDIR / "protocol.json"
    proto = json.loads(proto_path.read_text())
    bad = ym.verify_frozen(proto)
    if bad:
        raise SystemExit(f"refused: differs from the frozen protocol {bad}")
    with open(ym.RUN / "per_fit.csv", newline="", encoding="utf-8") as f:
        new = pd.DataFrame(list(csv.DictReader(f)))
    correct = {s: ym.correct_rows(s) for s in Y.SUBEXP}
    rep = analyse(new, correct, AN)
    rep.update(protocol_sha256=ym.rm.sha256_file(proto_path), per_fit_sha256_lf=ym.sha_lf(ym.RUN / "per_fit.csv"),
               correct_per_fit_sha256_lf={s: ym.sha_lf(ym.ROOT / ym.CORRECT[s]["per_fit"]) for s in Y.SUBEXP})
    with open(AN / "integrity.json", "x") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != "contrasts"}, default=str)[:2000])


if __name__ == "__main__":
    main()
