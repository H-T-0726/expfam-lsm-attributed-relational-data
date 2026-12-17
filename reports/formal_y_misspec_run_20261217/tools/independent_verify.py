"""Independent re-computation of FORMAL Y-MISSPEC (attempt 02) from the primary CSV / NPZ files.

Does NOT import analyze_formal_y_misspec.  Uses its own pairing, aggregation, t CI, bootstrap and Procrustes RMSE.
Project design code is imported ONLY to regenerate the generating Z (data_for) for the NPZ-based RMSE re-computation.
usage (repository root):  python reports/formal_y_misspec_run_20261217/tools/independent_verify.py
outputs: reports/formal_y_misspec_run_20261217/verification/*.csv, verification.json  (write-once)
Supplementary tests (exact sign test, Wilcoxon signed-rank, paired t p-value) are NOT pre-specified in the protocol;
they are labelled as such.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "expfam/results/formal_y_misspec_20261216"
OUT = ROOT / "reports/formal_y_misspec_run_20261217/verification"
CORRECT = {"YM-P": ROOT / "expfam/results/formal_main_20261207/a2/run/per_fit.csv",
           "YM-B": ROOT / "expfam/results/formal_r1r3_20261207/r1a/run/per_fit.csv"}
B, SEED = 10000, 20261216


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def procrustes_centered(A, Bm) -> float:
    A = np.asarray(A, float) - np.mean(A, axis=0)
    Bm = np.asarray(Bm, float) - np.mean(Bm, axis=0)
    U, _, Vt = np.linalg.svd(A.T @ Bm)
    return float(np.sqrt(np.mean((A @ U @ Vt - Bm) ** 2)))


def summary(d: np.ndarray, rng) -> dict:
    n = len(d)
    m, sd = d.mean(), d.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    bs = rng.choice(d, size=(B, n), replace=True).mean(axis=1)
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    return {"n_datasets": n, "mean_delta": m, "sd_delta": sd, "median_delta": float(np.median(d)),
            "t_ci_low": m - h, "t_ci_high": m + h, "boot_ci_low": float(np.percentile(bs, 2.5)),
            "boot_ci_high": float(np.percentile(bs, 97.5)), "n_wrong_worse": pos, "n_wrong_better": neg,
            "n_tie": int((d == 0).sum()),
            "SUPP_paired_t_p": float(stats.ttest_1samp(d, 0.0).pvalue),
            "SUPP_sign_test_p_exact": float(stats.binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else np.nan,
            "SUPP_wilcoxon_p_exact": float(stats.wilcoxon(d).pvalue)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    new = pd.read_csv(RES / "run/per_fit.csv", dtype=str, keep_default_na=False)
    man = pd.read_csv(RES / "protocol/manifest.csv", dtype=str, keep_default_na=False)
    pmap = pd.read_csv(RES / "protocol/pair_map.csv", dtype=str)
    exp_h = json.loads((RES / "protocol/expected_hashes.json").read_text())
    cor = {s: pd.read_csv(p, dtype=str, keep_default_na=False).set_index("fit_id") for s, p in CORRECT.items()}
    chk: dict = {"rows": len(new), "unique": new.fit_id.nunique(), "status": new.status.value_counts().to_dict(),
                 "set_equals_manifest": set(new.fit_id) == set(man.fit_id)}
    # job fields vs manifest
    m = man.set_index("fit_id")
    fld = [c for c in ("sub", "family_y", "true_family_y", "k", "k_true", "rep", "t", "num_iter", "data_seed",
                       "init_seed", "mc_seed", "correct_fit_id") if c in new.columns and c in m.columns]
    mism = [(r.fit_id, c, r[c], m.loc[r.fit_id, c]) for _, r in new.iterrows() for c in fld
            if str(r[c]) != str(m.loc[r.fit_id, c])]
    chk["job_field_mismatch_vs_manifest"] = mism
    chk["pair_map_matches"] = bool((new.set_index("fit_id").correct_fit_id.loc[pmap.fit_id].values
                                    == pmap.correct_fit_id.values).all())
    # data hashes, seeds, mask vs the correct-arm partner
    bad_hash, bad_partner, bad_mask = [], [], []
    for _, r in new.iterrows():
        c = cor[r["sub"]].loc[r.correct_fit_id]
        if (r.x_hash, r.y_hash) != (exp_h[r.fit_id]["x_hash"], exp_h[r.fit_id]["y_hash"]):
            bad_hash.append(r.fit_id)
        if (r.x_hash, r.y_hash) != (c.x_hash, c.y_hash):
            bad_hash.append(r.fit_id + " vs correct")
        for col in ("data_seed", "init_seed", "mc_seed", "k", "k_true", "rep", "t", "num_iter"):
            if str(r[col]) != str(c[col]):
                bad_partner.append((r.fit_id, col))
        if r["sub"] == "YM-P" and str(r.n_test_pairs) != str(c.n_test_pairs):
            bad_mask.append(r.fit_id)
        if r["sub"] == "YM-P" and str(r.masked) != str(c.masked):
            bad_mask.append(r.fit_id + " masked flag")
    chk.update(data_hash_mismatch=bad_hash, partner_field_mismatch=bad_partner, mask_mismatch=bad_mask,
               correct_partner_family_y=sorted({cor[r["sub"]].loc[r.correct_fit_id].get("family_y", "(not a column)")
                                                for _, r in new.iterrows()}),
               new_family_y=sorted(set(new.family_y)))
    # NPZ state hashes and RMSE recomputed from Z_samples and the regenerated generating Z
    sys.path.insert(0, str(ROOT / "tools/research_audit"))
    sys.path.insert(0, str(ROOT / "expfam/src/experimental"))
    import formal_y_misspec_design as Yd  # data generation only
    jobs = {j["fit_id"]: j for j in Yd.manifest()}
    rec = []
    for _, r in new.sort_values("sub").iterrows():
        sp = RES / "run/states" / r.state_file
        ok_sha = sp.exists() and sha_file(sp) == r.state_sha256
        z = np.load(sp)
        zgen = Yd.data_for(jobs[r.fit_id])["Z"]
        rm_ = procrustes_centered(z["Z_samples"].mean(axis=2), zgen)
        finite = all(np.all(np.isfinite(z[k])) for k in z.files)
        rec.append({"fit_id": r.fit_id, "state_sha_ok": ok_sha, "all_finite": finite,
                    "rmse_csv": float(r.rmse_c_mean), "rmse_recomputed": rm_,
                    "abs_diff": abs(rm_ - float(r.rmse_c_mean))})
    rec = pd.DataFrame(rec)
    rec.to_csv(OUT / "rmse_recomputed_from_npz.csv", index=False, lineterminator="\n")
    chk.update(npz_sha_all_ok=bool(rec.state_sha_ok.all()), npz_all_finite=bool(rec.all_finite.all()),
               rmse_recompute_max_abs_diff=float(rec.abs_diff.max()))
    # numeric health from the CSV
    num = lambda c: pd.to_numeric(new[c], errors="coerce")  # noqa: E731
    chk.update(nonfinite_rmse=int((~np.isfinite(num("rmse_c_mean"))).sum()),
               nan_count_total=float(num("nan_count").fillna(0).sum()),
               retry_total=float(num("retry_count").fillna(0).sum()),
               mstep_q_decreases_total=float(num("mstep_q_decreases").fillna(0).sum()),
               runtime_s={"median": float(num("runtime_s").median()), "max": float(num("runtime_s").max()),
                          "sum": float(num("runtime_s").sum())})
    # paired per-fit and per-dataset (independent implementation)
    rows = []
    for _, r in new.iterrows():
        c = cor[r["sub"]].loc[r.correct_fit_id]
        rows.append({"sub": r["sub"], "k_true": int(r.k_true), "rep": int(r.rep), "t": int(r.t),
                     "ok": r.status == "OK" and c.status == "OK",
                     "rmse_wrong": float(r.rmse_c_mean) if r.rmse_c_mean else np.nan,
                     "rmse_correct": float(c.rmse_c_mean) if c.rmse_c_mean else np.nan})
    pf = pd.DataFrame(rows)
    good = pf.groupby(["sub", "k_true", "rep"]).filter(lambda g: len(g) == 2 and g.ok.all())
    ds = good.groupby(["sub", "k_true", "rep"], as_index=False).agg(rmse_wrong=("rmse_wrong", "mean"),
                                                                     rmse_correct=("rmse_correct", "mean"))
    ds["delta"] = ds.rmse_wrong - ds.rmse_correct
    ds["rel_change"] = ds.delta / ds.rmse_correct
    ds.to_csv(OUT / "per_dataset_independent.csv", index=False, lineterminator="\n")
    rng = np.random.default_rng(SEED)   # same consumption order as the frozen analysis
    con = []
    for sub in ("YM-P", "YM-B"):
        for kt in (3, 7):
            g = ds[(ds["sub"] == sub) & (ds.k_true == kt)]
            con.append({"level": "primary", "sub": sub, "k_true": str(kt), **summary(g.delta.to_numpy(), rng),
                        "mean_rmse_wrong": g.rmse_wrong.mean(), "sd_rmse_wrong": g.rmse_wrong.std(ddof=1),
                        "median_rmse_wrong": g.rmse_wrong.median(), "mean_rmse_correct": g.rmse_correct.mean(),
                        "sd_rmse_correct": g.rmse_correct.std(ddof=1), "median_rmse_correct": g.rmse_correct.median(),
                        "mean_rel_change": g.rel_change.mean()})
        g = ds[ds["sub"] == sub]
        con.append({"level": "secondary_pooled_k", "sub": sub, "k_true": "3+7", **summary(g.delta.to_numpy(), rng),
                    "mean_rmse_wrong": g.rmse_wrong.mean(), "sd_rmse_wrong": g.rmse_wrong.std(ddof=1),
                    "median_rmse_wrong": g.rmse_wrong.median(), "mean_rmse_correct": g.rmse_correct.mean(),
                    "sd_rmse_correct": g.rmse_correct.std(ddof=1), "median_rmse_correct": g.rmse_correct.median(),
                    "mean_rel_change": g.rel_change.mean()})
    con = pd.DataFrame(con)
    con.to_csv(OUT / "contrasts_independent.csv", index=False, lineterminator="\n")
    # comparison with the frozen analysis output
    fa = pd.read_csv(RES / "analysis/contrasts.csv")
    fa["k_true"] = fa.k_true.astype(str)
    mg = con.merge(fa, on=["level", "sub", "k_true"], suffixes=("_ind", "_frozen"))
    cmp_cols = ["n_datasets", "mean_delta", "sd_delta", "t_ci_low", "t_ci_high", "boot_ci_low", "boot_ci_high",
                "n_wrong_worse", "n_wrong_better", "n_tie"]
    diffs = {c: float(np.max(np.abs(mg[c + "_ind"].astype(float) - mg[c + "_frozen"].astype(float)))) for c in cmp_cols}
    mg.to_csv(OUT / "frozen_vs_independent.csv", index=False, lineterminator="\n")
    fd_ = pd.read_csv(RES / "analysis/per_dataset.csv")
    m2 = ds.merge(fd_, on=["sub", "k_true", "rep"], suffixes=("_ind", "_frozen"))
    chk.update(frozen_contrast_rows_matched=len(mg), frozen_vs_independent_max_abs_diff=diffs,
               per_dataset_rows_matched=len(m2),
               per_dataset_max_abs_diff=float(np.max(np.abs(m2.delta_ind - m2.delta_frozen))))
    # context: X-side misspecification (FG) and Y-only (YO) on the SAME datasets (existing arms, not re-run)
    ctx = []
    a2 = cor["YM-P"].reset_index()
    a2 = a2[(a2.series == "P-poisson") & a2.k_true.isin(["3", "7"])]
    r1 = cor["YM-B"].reset_index()
    r1 = r1[(r1.regime == "I") & (r1.xset == "P") & r1.k_true.isin(["3", "7"])]
    for sub, df, ref, others in (("YM-P", a2, "F1", ("FG", "YO")), ("YM-B", r1, "P-COR", ("P-FG", "YO"))):
        df = df.assign(rm=pd.to_numeric(df.rmse_c_mean, errors="coerce"))
        agg = df.groupby(["k_true", "rep", "arm"]).rm.mean().unstack("arm")
        for kt in ("3", "7"):
            a = agg.loc[kt]
            yrow = ds[(ds["sub"] == sub) & (ds.k_true == int(kt))].set_index("rep")
            for arm in others:
                d = (a[arm] - a[ref]).to_numpy()
                ctx.append({"sub": sub, "k_true": kt, "contrast": f"{arm} - {ref}", "n": len(d), "mean": d.mean(),
                            "t_ci_low": d.mean() - stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)),
                            "t_ci_high": d.mean() + stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)),
                            "n_pos": int((d > 0).sum()), "mean_rmse_ref": a[ref].mean()})
            d = yrow.delta.to_numpy()
            ctx.append({"sub": sub, "k_true": kt, "contrast": f"GY - {ref} (this experiment)", "n": len(d),
                        "mean": d.mean(),
                        "t_ci_low": d.mean() - stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)),
                        "t_ci_high": d.mean() + stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)),
                        "n_pos": int((d > 0).sum()), "mean_rmse_ref": yrow.rmse_correct.mean(),
                        "ref_matches_existing_arm": bool(np.allclose(yrow.rmse_correct.sort_index().to_numpy(),
                                                                     a[ref].sort_index().to_numpy(), rtol=0, atol=1e-15))})
    pd.DataFrame(ctx).to_csv(OUT / "context_x_misspec_and_y_only.csv", index=False, lineterminator="\n")
    chk["inputs_sha256"] = {str(p.relative_to(ROOT)): sha_file(p) for p in
                            [RES / "run/per_fit.csv", RES / "protocol/manifest.csv", RES / "protocol/pair_map.csv",
                             RES / "protocol/expected_hashes.json", RES / "analysis/contrasts.csv",
                             RES / "analysis/per_dataset.csv", *CORRECT.values()]}
    with open(OUT / "verification.json", "x") as f:
        json.dump(chk, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in chk.items() if k != "inputs_sha256"}, indent=1, default=str))


if __name__ == "__main__":
    main()
