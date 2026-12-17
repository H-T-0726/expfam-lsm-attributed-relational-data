"""Runner and analysis of the R1B iteration pilot P80 (design and decision rule: formal_r1b_pilot_design.py).

modes   freeze     r1b_pilot_p80/protocol/{protocol.json, manifest.csv, preflight.json}
        execute [--resume]   requires protocol/AUTHORIZATION.txt naming the protocol SHA-256
        analyze    write-once outputs under r1b_pilot_p80/analysis/
Pilot seeds only.  Frozen v1 / v2 files are not modified; fits go through run_formal_r1r3.fit_one with the snapshot
schedule set to (10, 20, 40) inside each worker.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_r1r3 as rr3  # noqa: E402

rm, r3d, kd, fmod = rr3.rm, rr3.r3d, rr3.kd, rr3.fmod
import formal_r1b_pilot_design as pd_  # noqa: E402

ROOT = rr3.ROOT
OUT = rr3.OUT / "r1b_pilot_p80"
OWN_CODE = sorted(set(rr3.OWN_CODE) | {"expfam/src/experimental/formal_r1b_pilot_design.py",
                                       "tools/research_audit/run_formal_r1b_pilot.py"})
KEYS = ("Q_strict", "C_Q", "C_Q_with_mu", "C_Lap", "C_Lap_status", "w0", "w", "mu_mean", "rmse_c_mean",
        "q_decreases_upto")
FIELDS = rr3.FIELDS + [f"{key}_{s}" for s in pd_.STATES for key in KEYS]


def fit_pilot(job: dict, state_dir: str | None, expected: dict | None) -> dict:
    r3d.R1B_SNAPSHOTS = pd_.SNAPSHOTS          # per worker process; the v1 module file is unchanged
    return rr3.fit_one(job, state_dir, expected)


def preflight() -> dict:
    out = {}
    for j in pd_.manifest():
        key = rr3.pkey(j)
        if key not in out:
            d = r3d.job_data(j)
            out[key] = {"x_hash": kd.array_hash(d["X"]), "y_hash": kd.array_hash(d["Y"]),
                        "data_seed": int(j["data_seed"]), "x_max": float(d["X"].max()),
                        "const_cols": int(np.sum(d["X"].std(axis=0) == 0)),
                        "finite": bool(np.all(np.isfinite(d["X"])) and np.all(np.isfinite(d["Y"])))}
    return out


def cmd_freeze() -> None:
    pdir = OUT / "protocol"
    pdir.mkdir(parents=True, exist_ok=False)
    man = pd_.manifest()
    if len(man) != pd_.CAP:
        raise rm.Stop("pilot size")
    if {j["data_seed"] for j in man} & r3d.new_data_seeds():
        raise rm.Stop("pilot uses a research dataset")
    pre = preflight()
    if any(not v["finite"] or v["const_cols"] for v in pre.values()):
        raise rm.Stop("preflight")
    rm.write_csv_new(pdir / "manifest.csv", man, list(man[0]))
    with open(pdir / "preflight.json", "x") as f:
        json.dump(pre, f, indent=2)
    proto = {"experiment": "FORMAL R1B iteration pilot P80", "design_version": pd_.DESIGN_VERSION,
             "role": "pilot on pilot seeds (rep 100, 101); not a research result",
             "specified_in": "reports/formal_r1r3_design_20261207/04_pre_execution_audit.md section 2.4",
             "decision_rule": pd_.__doc__.split("DECISION RULE")[1].strip(),
             "model": fmod.FORMAL_MODEL_VERSION, "estimator": fmod.ESTIMATOR,
             "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
             "code_sha256": {p: rm.sha256_file(ROOT / p) for p in OWN_CODE},
             "k_true": pd_.K_TRUE, "reps": pd_.REPS, "arms": pd_.ARMS, "num_iter": pd_.ITER,
             "snapshots": pd_.SNAPSHOTS, "expected_fits": len(man), "cap": pd_.CAP,
             "manifest_sha256": rm.manifest_sha(man), "tie_tol": r3d.TIE_TOL, "workers": rr3.N_WORKERS,
             "failure_handling": "failed fits recorded, never retried or dropped",
             "descriptive_outputs": "selection / margin / gap per state; criterion change by k - K_TRUE; Q history "
                                    "window means from the NPZ; w and RMSE drift; runtime by K"}
    with open(pdir / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("P80 protocol sha256", rm.sha256_file(pdir / "protocol.json"), "fits", len(man))


def cmd_execute(resume: bool) -> None:
    proto = json.loads((OUT / "protocol" / "protocol.json").read_text())
    for p, h in proto["code_sha256"].items():
        if rm.sha256_file(ROOT / p) != h:
            raise rm.Stop(f"code changed since freeze: {p}")
    jobs = pd_.manifest()
    if rm.manifest_sha(jobs) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    sha = rm.sha256_file(OUT / "protocol" / "protocol.json")
    auth = OUT / "protocol" / "AUTHORIZATION.txt"
    if not auth.exists() or sha not in auth.read_text(encoding="utf-8"):
        raise rm.Stop("authorization record missing or does not name the protocol SHA-256")
    rdir = OUT / "run"
    rdir.mkdir(exist_ok=True)
    pre = json.loads((OUT / "protocol" / "preflight.json").read_text())
    csv_path = rdir / "per_fit.csv"
    done = set()
    if csv_path.exists():
        if not resume:
            raise rm.Stop(f"{csv_path} exists; use --resume")
        with open(csv_path, newline="") as f:
            done = {r["fit_id"] for r in csv.DictReader(f)}
    todo = sorted([j for j in jobs if j["fit_id"] not in done], key=lambda j: (-int(j["k"]), j["fit_id"]))
    if len(done) + len(todo) > pd_.CAP:
        raise rm.Stop("cap")
    if not (rdir / "runinfo.json").exists():
        with open(rdir / "runinfo.json", "x") as f:
            json.dump({"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"),
                       "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                       "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version,
                       "numpy": np.__version__, "workers": rr3.N_WORKERS}, f, indent=2)
    print(f"{len(done)} recorded, {len(todo)} to run", flush=True)
    (rdir / "states").mkdir(exist_ok=True)
    new = not csv_path.exists()
    n_fail = 0
    with open(csv_path, "a", newline="") as f, ProcessPoolExecutor(rr3.N_WORKERS) as ex:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
        if new:
            w.writeheader()
        futs = {ex.submit(fit_pilot, j, str(rdir / "states"), pre[rr3.pkey(j)]): j for j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            row = fu.result()
            w.writerow(row)
            f.flush()
            n_fail += row["status"] != "OK"
            print(f"[{i}/{len(todo)}] {row['fit_id']} {row['status']} {row['runtime_s']}s "
                  f"{row['failure_reason'][:80]}", flush=True)
            if row["status"] == "STOP_DATA_HASH":
                raise rm.Stop(row["fit_id"])
            if shutil.disk_usage(str(rdir)).free < 5e9:
                raise rm.Stop("disk < 5 GB")
    with open(rdir / "finished.json", "x") as f:
        json.dump({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "failed_fits": n_fail}, f)


# ------------------------------------------------------------------------------------------------ analysis
def analyze(df, q_hist: dict | None = None) -> dict:
    """df: per_fit table.  q_hist: fit_id -> q_after array (optional).  Returns tables and the decision."""
    import pandas as pd
    n_cand = {k: len(r3d.candidates(k)) for k in pd_.K_TRUE}
    sel, drift = [], []
    for (kt, rep, arm), g in df.groupby(["k_true", "rep", "arm"]):
        ok = g[g.status == "OK"]
        evaluable = len(ok) == 2 * n_cand[kt] == len(g)
        for crit in ("C_Q", "C_Lap"):
            means = {}
            for it in pd_.STATES:
                col = f"{crit}_{it}"
                ev = evaluable and (crit == "C_Q" or (ok[f"C_Lap_status_{it}"] == "OK").all())
                m = ok.groupby("k")[col].mean()
                means[it] = m
                row = {"k_true": kt, "rep": rep, "arm": arm, "criterion": crit, "iter": it, "evaluable": bool(ev)}
                if ev:
                    best = m.min()
                    ks = min(k for k, v in m.items() if v <= best + r3d.TIE_TOL)
                    per_init = [int(ok[ok.t == t].set_index("k")[col].idxmin()) for t in (0, 1)]
                    sp = ok.pivot(index="k", columns="t", values=col)
                    row.update(k_selected=int(ks), sel_t0=per_init[0], sel_t1=per_init[1],
                               margin=float(m.drop(kt).min() - m[kt]), gap_plus1=float(m[kt + 1] - m[kt]),
                               gap_minus1=float(m[kt - 1] - m[kt]),
                               init_absdiff_max=float((sp[0] - sp[1]).abs().max()))
                sel.append(row)
            if evaluable:
                for k in means[80].index:
                    drift.append({"k_true": kt, "rep": rep, "arm": arm, "criterion": crit, "k": int(k),
                                  "dk": int(k - kt), "change_10_to_20": means[20][k] - means[10][k],
                                  "change_20_to_40": means[40][k] - means[20][k],
                                  "change_40_to_80": means[80][k] - means[40][k]})
    sel = pd.DataFrame(sel)
    wide = sel[sel.evaluable].pivot_table(index=["k_true", "rep", "arm", "criterion"], columns="iter",
                                          values="k_selected")
    both = wide.dropna(subset=[40, 80]) if {40, 80} <= set(wide.columns) else wide.iloc[0:0]
    n_cq = int((both.index.get_level_values("criterion") == "C_Q").sum()) if len(both) else 0
    differ = both[both[40] != both[80]] if len(both) else both
    if n_cq < pd_.MIN_EVALUABLE_CQ:
        decision = "INCONCLUSIVE"
    elif len(differ):
        decision = "V3_80_ITERATIONS"
    else:
        decision = "V2_40_ITERATIONS"
    fits = []
    for r in df[df.status == "OK"].itertuples():
        row = {"fit_id": r.fit_id, "k_true": r.k_true, "rep": r.rep, "arm": r.arm, "k": r.k, "dk": r.k - r.k_true,
               "t": r.t, "runtime_s": r.runtime_s, "mstep_q_decreases": r.mstep_q_decreases,
               "w_rel_10_vs_80": r.w_10 / r.w_80 - 1, "w_rel_20_vs_80": r.w_20 / r.w_80 - 1,
               "w_rel_40_vs_80": r.w_40 / r.w_80 - 1}
        q = None if q_hist is None else q_hist.get(r.fit_id)
        if q is not None and len(q) >= 80:
            q = np.asarray(q, float)
            row.update(q_mean_06_10=q[5:10].mean(), q_mean_16_20=q[15:20].mean(), q_mean_31_40=q[30:40].mean(),
                       q_mean_71_80=q[70:80].mean(), q_step_sd_61_80=float(np.std(np.diff(q[60:80]))))
            row["q_rise_20_to_80"] = row["q_mean_71_80"] - row["q_mean_16_20"]
            row["q_rise_40_to_80"] = row["q_mean_71_80"] - row["q_mean_31_40"]
        fits.append(row)
    return {"selection": sel, "drift": pd.DataFrame(drift), "fits": pd.DataFrame(fits), "decision": decision,
            "evaluable_cq_cells": n_cq, "evaluable_pairs": int(len(both)),
            "pairs_differing_40_vs_80": [list(map(str, i)) for i in differ.index] if len(differ) else []}


def cmd_analyze() -> None:
    import pandas as pd
    an = OUT / "analysis"
    an.mkdir(exist_ok=False)
    rdir = OUT / "run"
    df = pd.read_csv(rdir / "per_fit.csv")
    man = {j["fit_id"] for j in pd_.manifest()}
    qh, bad = {}, []
    for r in df[df.status == "OK"].itertuples():
        p = rdir / "states" / r.state_file
        if rm.sha256_file(p) != r.state_sha256:
            bad.append(r.fit_id)
        qh[r.fit_id] = np.load(p)["q_after"]
    res = analyze(df, qh)
    for name in ("selection", "drift", "fits"):
        with open(an / f"p80_{name}.csv", "x", newline="", encoding="utf-8") as f:
            res[name].to_csv(f, index=False, lineterminator="\n")
    summ = {"decision": res["decision"], "evaluable_cq_cells": res["evaluable_cq_cells"],
            "evaluable_pairs": res["evaluable_pairs"], "pairs_differing_40_vs_80": res["pairs_differing_40_vs_80"],
            "rows": len(df), "planned": len(man), "missing": sorted(man - set(df.fit_id)),
            "status": df.status.value_counts().to_dict(), "npz_hash_mismatch": bad,
            "per_fit_sha256": rm.sha256_file(rdir / "per_fit.csv"),
            "protocol_sha256": rm.sha256_file(OUT / "protocol" / "protocol.json")}
    with open(an / "p80_summary.json", "x") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "freeze":
        cmd_freeze()
    elif mode == "execute":
        cmd_execute("--resume" in sys.argv)
    elif mode == "analyze":
        cmd_analyze()
    else:
        raise SystemExit(__doc__)
