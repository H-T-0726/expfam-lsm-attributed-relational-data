"""Audit of the 200 R3 cells that are read from R1A (r3_reuse_map).  NO research fit.

usage: python audit_formal_r1r3_reuse.py [--yo-check]
output (write-once): expfam/results/formal_r1r3_20261207/audit_20261208/reuse_r1a_r3.csv (+ reuse_summary.json)
For every mapped pair: the R3 job is rebuilt the way the R3 manifest builds its other d = 15 mode-A rows (template =
the B-COR row of the same K_TRUE / rep / t) and compared with the R1A job: generated X and Y (bit level), families,
mu, F, w0, w, column target, K, d, seeds, iterations, fit specification.  The protocols' code hashes are compared.
--yo-check: two 2-iteration Y-only fits on a PILOT dataset (rep 100) with two different X, to check that the Y-only
fit does not depend on X (it must not, for the YO fit of R1A to serve every d).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_r1r3 as rr3  # noqa: E402

r3d, kd = rr3.r3d, rr3.kd
OUT = rr3.OUT / "audit_20261208"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    r1 = {j["fit_id"]: j for j in r3d.manifest("R1A")}
    r3 = {j["fit_id"]: j for j in r3d.manifest("R3")}
    rows = []
    for rid, sid in r3d.r3_reuse_map().items():
        a = r1[sid]
        k, rep, t, arm = a["k_true"], a["rep"], a["t"], a["arm"]
        tmpl = r3[f"R3-A-d15-KT{k}-r{rep}-B-COR-t{t}"]
        name, how = r3d._arm(arm)
        b = dict(tmpl, fit_id=rid, arm=arm, xset=name, how=how)
        da, db = r3d.job_data(a), r3d.job_data(b)
        sa, sb = rr3.fit_spec(a, da), rr3.fit_spec(b, db)
        rows.append({"r3_fit_id": rid, "r1a_fit_id": sid, "arm": arm,
                     "x_identical": bool(np.array_equal(da["X"], db["X"])),
                     "y_identical": bool(np.array_equal(da["Y"], db["Y"])),
                     "x_hash": kd.array_hash(da["X"]), "y_hash": kd.array_hash(da["Y"]),
                     "z_identical": bool(np.array_equal(da["Z"], db["Z"])),
                     "families_identical": list(da["fams"]) == list(db["fams"]),
                     "mu_identical": bool(np.array_equal(da["mu"], db["mu"])),
                     "F_identical": bool(np.array_equal(da["F"], db["F"])),
                     "w0_w_identical": (da["w0"], da["w"]) == (db["w0"], db["w"]),
                     "target_identical": r3d.job_target(a) == r3d.job_target(b),
                     "k_identical": (a["k"], a["k_true"], a["d"]) == (b["k"], b["k_true"], b["d"]),
                     "seeds_identical": (a["data_seed"], a["init_seed"], a["mc_seed"]) ==
                                        (b["data_seed"], b["init_seed"], b["mc_seed"]),
                     "num_iter_identical": a["num_iter"] == b["num_iter"],
                     "fit_spec_identical": sa == sb, "regime_identical": a["regime"] == b["regime"],
                     "in_r3_manifest": rid in r3})
    df = pd.DataFrame(rows)
    flags = [c for c in df.columns if c.endswith("_identical")]
    p1 = json.loads((rr3.OUT / "r1a" / "protocol" / "protocol.json").read_text())
    p3 = json.loads((rr3.OUT / "r3" / "protocol" / "protocol.json").read_text())
    summ = {"pairs": len(df), "all_identical": bool(df[flags].all().all()),
            "not_identical": {c: int((~df[c]).sum()) for c in flags},
            "mapped_ids_in_r3_manifest": int(df.in_r3_manifest.sum()),
            "protocol_code_sha256_identical": p1["code_sha256"] == p3["code_sha256"],
            "protocol_estimator_identical": (p1["model"], p1["estimator"]) == (p3["model"], p3["estimator"]),
            "protocol_num_iter": [p1["num_iter"], p3["num_iter"]],
            "analysis_code_identical": p1["analysis_code_sha256"] == p3["analysis_code_sha256"]}
    if "--yo-check" in sys.argv:
        ds = r3d.dataset_seed(7, 100)
        base = {"exp": "R3", "study": "R3A", "regime": "I", "mode": "A", "k_true": 7, "rep": 100, "k": 7,
                "how": "yonly", "t": 0}
        out = []
        for name, d in (("P", 15), ("B", 60)):
            j = dict(base, xset=name, d=d)
            dd = r3d.job_data(j)
            r, _ = rr3._fit(dd["X"], dd["Y"], 7, rr3.fit_spec(j, dd), 2, kd.init_seed(ds, 0), kd.mc_seed(ds, 0))
            out.append((r["Z_samples"], float(r["w0"]), float(r["w"])))
        summ["yo_fit_independent_of_x"] = bool(np.array_equal(out[0][0], out[1][0]) and out[0][1:] == out[1][1:])
        summ["yo_check"] = "2 two-iteration Y-only fits, pilot dataset KT7 rep 100, X = P d15 vs B d60"
    with open(OUT / "reuse_r1a_r3.csv", "x", newline="", encoding="utf-8") as f:
        df.to_csv(f, index=False, lineterminator="\n")
    with open(OUT / "reuse_summary.json", "x") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
