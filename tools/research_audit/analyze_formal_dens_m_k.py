"""Pre-specified analysis of FORMAL DENS-M K selection (written and tested on fake fits BEFORE any research fit).

usage: python analyze_formal_dens_m_k.py
inputs : formal_dens_m_k_20261214/run/per_fit.csv (400 new fits), the DENS / BAL K cells Y8-X2, D005-X2, D002-X2
         (formal_dens_bal_20261212/run/per_fit.csv) and the R1B v2 baseline D020-X2 (via formal_dens_bal_design.r1b2_map);
         DENS / BAL M005 P-COR Z fits for the z_twins check.  All read only, hash-checked against the frozen protocol.
outputs: formal_dens_m_k_20261214/analysis/*.csv, integrity.json (write-once)
Plan: run_formal_dens_m_k.ANALYSIS_PLAN (frozen in protocol.json).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_cq_underselection as cq  # noqa: E402
import analyze_formal_r1r3 as a1  # noqa: E402
import analyze_formal_r2k_r3k as ak  # noqa: E402
import run_formal_dens_m_k as run  # noqa: E402

DB, DM, rk, dbal = run.DB, run.DM, run.rk, run.dbal
OUT = run.OUT
AN = OUT / "analysis"
TARGET = DB.cell_name("M005", 2.0)
TWIN_COLS = ["rmse_c_mean", "Q_strict", "C_Q", "w0_hat", "w_hat", "mu_hat", "f_rownorm_hat", "x_hash", "y_hash"]


def k_table(new: pd.DataFrame) -> pd.DataFrame:
    dn = pd.read_csv(dbal.OUT / "run" / "per_fit.csv")
    reused = dn[(dn.kind == "K") & dn.cell.isin(DM.REUSED_K_CELLS)]
    r1b = pd.read_csv(dbal.R1 / "r1b_v2" / "run" / "per_fit.csv").set_index("fit_id")
    rb = DB.r1b2_map()
    brow = []
    for j in DB.base_k_jobs():
        r = r1b.loc[rb[j["fit_id"]]].to_dict()
        r.update({k: j[k] for k in ("fit_id", "kind", "block", "cell", "ycond", "lam", "arm")})
        brow.append(r)
    k = pd.concat([new.assign(cell=TARGET) if "cell" not in new else new, reused, pd.DataFrame(brow)],
                  ignore_index=True)
    return k.assign(exp="DMK", mode=k.cell, n=DB.N, d=DB.D)


def comparisons(sel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    idx = sel.set_index(["mode", "k_true", "criterion", "iter", "dataset_id"]).sort_index()
    pairs = [("primary", a, b) for a, b in DM.COMPARE["primary"]] + [("secondary", a, b)
                                                                    for a, b in DM.COMPARE["secondary"]]
    for role, a, b in pairs:
        for kt in DM.K_LIST:
            for crit in ("C_Q", "C_Lap"):
                for it in DM.STATES:
                    A, B = idx.loc[(a, kt, crit, it)], idx.loc[(b, kt, crit, it)]
                    for scope in ("selectable", "planned"):
                        rows.append({"role": role, "comparison": f"{a} vs {b}", "k_true": kt, "criterion": crit,
                                     "iter": it, **ak._compare(A.outcome, B.outcome, "paired", scope)})
    t = sel[sel["mode"] == TARGET]
    for (kt, it), g in t.groupby(["k_true", "iter"]):
        q = g[g.criterion == "C_Q"].set_index("dataset_id").outcome
        lp = g[g.criterion == "C_Lap"].set_index("dataset_id").outcome
        for scope in ("selectable", "planned"):
            rows.append({"role": "within", "comparison": f"C_Lap vs C_Q @ {TARGET}", "k_true": kt, "criterion": "both",
                         "iter": it, **ak._compare(lp, q, "paired", scope)})
    return pd.DataFrame(rows)


def decomposition(k: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    kf = k[k.cell.isin([TARGET, "Y8-X2"])][["fit_id", "cell", "ycond", "lam", "k_true", "rep", "k", "t", "status",
                                             "q_rel_change_last"] + [f"{c}_{s}" for s in DM.STATES
                                                                     for c in ("Q_strict", "C_Q", "C_Lap",
                                                                               "C_Lap_status")]]
    pr = cq.profile(kf)
    bd = cq.boundary(pr, cq.selection(pr))
    return bd, cq.boundary_summary(bd)


def z_twins(new: pd.DataFrame) -> pd.DataFrame:
    dn = pd.read_csv(dbal.OUT / "run" / "per_fit.csv").set_index("fit_id")
    nn = new.set_index("fit_id")
    rows = []
    for a, b in DM.z_twin_map().items():
        if a not in nn.index or b not in dn.index:
            rows.append({"new_fit_id": a, "dens_bal_z_fit_id": b, "status": "missing"})
            continue
        ra, rb = nn.loc[a], dn.loc[b]
        diff = [c for c in TWIN_COLS if str(ra[c]) != str(rb[c])]
        rows.append({"new_fit_id": a, "dens_bal_z_fit_id": b, "status": "compared", "n_differing": len(diff),
                     "differing": ",".join(diff),
                     "max_abs_rmse_diff": abs(float(ra.rmse_c_mean) - float(rb.rmse_c_mean))})
    return pd.DataFrame(rows)


def integrity(new: pd.DataFrame) -> dict:
    man = {j["fit_id"] for j in DM.manifest()}
    ids = new.fit_id.tolist()
    ok = new[new.status == "OK"]
    sd = OUT / "run" / "states"
    return {"rows": len(new), "planned": len(man), "missing": sorted(man - set(ids)),
            "duplicates": sorted({i for i in ids if ids.count(i) > 1}), "extra": sorted(set(ids) - man),
            "status": new.status.value_counts().to_dict(),
            "npz_hash_mismatch": [r.fit_id for r in ok.itertuples() if not (sd / r.state_file).exists()
                                  or a1.sha(sd / r.state_file) != r.state_sha256] if sd.exists() else "no states dir",
            "clap_status_40": new.get("C_Lap_status_40", pd.Series(dtype=str)).value_counts().to_dict(),
            "mstep_q_decreases_total": int(pd.to_numeric(new.mstep_q_decreases, errors="coerce").fillna(0).sum()),
            "per_fit_sha256_lf": rk.sha_lf(OUT / "run" / "per_fit.csv"),
            "protocol_sha256": a1.sha(run.PDIR / "protocol.json")}


def main() -> None:
    proto = json.loads((run.PDIR / "protocol.json").read_text())
    bad = rk.verify_frozen(proto, run.PDIR)
    if bad:
        raise SystemExit(f"refused: differs from the frozen protocol {bad}")
    AN.mkdir(parents=True, exist_ok=True)
    new = pd.read_csv(OUT / "run" / "per_fit.csv")
    k = k_table(new)
    sel = ak.selection(k)
    a1.write_new(AN / "k_selection.csv", sel)
    a1.write_new(AN / "k_selection_tally.csv", ak.tally(sel))
    a1.write_new(AN / "k_comparisons.csv", comparisons(sel))
    a1.write_new(AN / "k_truncation.csv", ak.truncation(sel))
    bd, bs = decomposition(k)
    a1.write_new(AN / "cq_boundary.csv", bd)
    a1.write_new(AN / "cq_boundary_summary.csv", bs)
    tw = z_twins(new)
    a1.write_new(AN / "z_twins.csv", tw)
    rep = integrity(new)
    rep["z_twins"] = {"compared": int((tw.status == "compared").sum()),
                      "with_any_difference": int((tw.get("n_differing", pd.Series(dtype=float)) > 0).sum())}
    rep["verified_against_protocol"] = {"protocol_sha256": rep["protocol_sha256"], "problems": []}
    with open(AN / "integrity.json", "x") as f:
        json.dump(rep, f, indent=1, default=str)
    print(json.dumps(rep, default=str)[:3000])


if __name__ == "__main__":
    main()
