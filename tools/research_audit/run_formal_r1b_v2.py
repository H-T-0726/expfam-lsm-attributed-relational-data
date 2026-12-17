"""Runner of R1B protocol v2 (40 iterations, state copies at 10 and 20).  Design: formal_r1b_v2_design.py.

modes   freeze                 r1b_v2/protocol/{protocol.json, manifest.csv, preflight.json}
        smoke                  ONE 40-iteration fit on a PILOT dataset (rep 100): checks the 10 / 20 / 40 columns
        execute [--resume]     REFUSES unless r1b_v2/protocol/APPROVAL.txt names the v2 protocol SHA-256 and contains
                               'APPROVED-BY-RESEARCHER' (written by the researcher, not by an agent)
The v1 files (formal_r1r3_design.py, run_formal_r1r3.py, r1b/protocol) are not modified: fits go through
run_formal_r1r3.fit_one with the snapshot schedule set to (10, 20) inside each worker.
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
import formal_r1b_v2_design as v2  # noqa: E402

ROOT = rr3.ROOT
OUT = rr3.OUT / "r1b_v2"
V1 = rr3.OUT / "r1b" / "protocol"
OWN_CODE = sorted(set(rr3.OWN_CODE) | {"expfam/src/experimental/formal_r1b_v2_design.py",
                                       "tools/research_audit/run_formal_r1b_v2.py"})
ANALYSIS_CODE = ["tools/research_audit/analyze_formal_r1r3.py", "tools/research_audit/analyze_formal_r1r3_v2.py"]
FIELDS = rr3.FIELDS + ["protocol_version"] + [
    f"{key}_{s}" for s in v2.STATES for key in ("Q_strict", "C_Q", "C_Q_with_mu", "C_Lap", "C_Lap_status", "w0", "w",
                                                "mu_mean", "rmse_c_mean", "q_decreases_upto")]
ANALYSIS_PLAN = (
    "As R1B v1 (unit = dataset, 2-init mean, candidates max(1, K_TRUE-3)..K_TRUE+3, ties within 1e-9 -> smaller K, "
    "C_Lap only if every candidate is OK, K_TRUE = 1 separate) with PRIMARY STATE = iteration 40.  Confirmatory "
    "comparisons (exact McNemar over the 80 datasets of K_TRUE 2..9, regime I, Holm over the two) at iteration 40: "
    "(i) C_Lap vs C_Q correct, P-COR; (ii) P-COR vs P-FG correct with C_Q.  Truncation analysis (pre-specified, "
    "descriptive): the same selection and the same two tests at iterations 10 and 20; per K_TRUE the number of "
    "datasets whose selected K differs between 20 and 40 and between 10 and 40 ('truncation-sensitive'); the change "
    "of each candidate's criterion from 20 to 40 by k - K_TRUE; the change of the margin.  Reading rule: every "
    "selection statement is made 'at 40 fixed iterations' (no convergence claim, KI-024); a confirmatory conclusion "
    "is reported as truncation-dependent, and not claimed, if its direction or its Holm decision at 0.05 differs "
    "between iterations 20 and 40.  The K = K_TRUE fits are compared with their R1A twins (max |difference| of "
    "rmse_c_mean, reported).")


def fit_v2(job: dict, state_dir: str | None, expected: dict | None, num_iter: int | None = None) -> dict:
    r3d.R1B_SNAPSHOTS = v2.SNAPSHOTS          # per worker process; the v1 module file is unchanged
    row = rr3.fit_one(job, state_dir, expected, num_iter)
    row["protocol_version"] = "v2"
    return row


def _v1_job(j: dict) -> dict:
    return dict(j, fit_id="R1B-" + j["fit_id"][len(v2.ID_PREFIX):])


def cmd_freeze() -> None:
    pdir = OUT / "protocol"
    pdir.mkdir(parents=True, exist_ok=False)
    man = v2.manifest()
    if len(man) > v2.CAP:
        raise rm.Stop("cap")
    v1_pre = json.loads((V1 / "preflight.json").read_text())
    pre = rr3.preflight("R1B")                # same data as v1: recomputed and required to be identical
    if pre != v1_pre:
        raise rm.Stop("v2 data differ from the frozen v1 preflight")
    v1_ids = [j["fit_id"] for j in r3d.manifest("R1B")]
    if [_v1_job(j)["fit_id"] for j in man] != v1_ids:
        raise rm.Stop("v2 manifest is not the v1 manifest")
    rm.write_csv_new(pdir / "manifest.csv", man, list(dict.fromkeys(k for j in man for k in j)))
    with open(pdir / "preflight.json", "x") as f:
        json.dump(pre, f, indent=2)
    proto = {"experiment": "FORMAL R1B", "protocol_version": "v2", "design_version": v2.DESIGN_VERSION,
             "supersedes": v2.SUPERSEDES,
             "v1_protocol_sha256": rm.sha256_file(V1 / "protocol.json"),
             "v1_information_pre_fit_sha256": rm.sha256_file(V1 / "information_pre_fit.csv"),
             "changes_from_v1": {"num_iter": [r3d.R1B_ITER, v2.ITER], "snapshots": [list(r3d.R1B_SNAPSHOTS),
                                                                                    list(v2.SNAPSHOTS)],
                                 "primary_state": [r3d.R1B_ITER, v2.PRIMARY], "fit_id_prefix": ["R1B-", v2.ID_PREFIX],
                                 "data_seeds_cells_candidates_arms_estimator": "unchanged"},
             "reason": "see formal_r1b_v2_design.py docstring and "
                       "reports/formal_r1r3_design_20261207/04_pre_execution_audit.md",
             "model": fmod.FORMAL_MODEL_VERSION, "estimator": fmod.ESTIMATOR,
             "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
             "code_sha256": {p: rm.sha256_file(ROOT / p) for p in OWN_CODE},
             "analysis_code_sha256": {p: rm.sha256_file(ROOT / p) for p in ANALYSIS_CODE},
             "n": r3d.N, "kappa": r3d.KAPPA, "density": r3d.DENSITY, "inits": r3d.INITS, "reps": r3d.REPS,
             "num_iter": v2.ITER, "snapshots": list(v2.SNAPSHOTS), "primary_state": v2.PRIMARY,
             "candidate_rule": "max(1, K_TRUE - 3) .. K_TRUE + 3", "expected_fits": len(man), "cap": v2.CAP,
             "manifest_sha256": rm.manifest_sha(man), "r1a_twins": len(v2.r1a_twin_map()),
             "analysis_plan": {"common": rr3.ANALYSIS_PLAN["common"], "R1B_v2": ANALYSIS_PLAN},
             "tie_tol": r3d.TIE_TOL, "workers": rr3.N_WORKERS,
             "failure_handling": "failed fits recorded with reason, never retried or dropped; STOP_DATA_HASH or an "
                                 "exception outside a fit stops the run",
             "stop_conditions": "data hash mismatch; code / protocol change; cap reached; disk < 5 GB; > 10% failed "
                                "fits in the first 80 (stopped for inspection); approval missing"}
    with open(pdir / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("R1B v2 protocol sha256", rm.sha256_file(pdir / "protocol.json"), "fits", len(man))


def cmd_smoke() -> None:
    path = rr3.OUT / "pilot" / "smoke_r1b_v2.csv"
    if path.exists():
        raise rm.Stop(f"{path} exists")
    ds = r3d.dataset_seed(2, 100)
    job = {"exp": "R1B", "fit_id": "SMOKE-R1B2-I-KT2-k03-P-correct-r100", "study": "R1", "regime": "I",
           "k_true": 2, "rep": 100, "k": 3, "d": 15, "xset": "P", "how": "correct", "arm": "P-COR", "t": 0,
           "num_iter": v2.ITER, "clap": True, "data_seed": ds, "init_seed": kd.init_seed(ds, 0),
           "mc_seed": kd.mc_seed(ds, 0)}
    row = fit_v2(job, None, None)
    rm.write_csv_new(path, [row], FIELDS)
    print(row["status"], row["runtime_s"], {s: (row.get(f"C_Q_{s}"), row.get(f"C_Lap_status_{s}")) for s in v2.STATES})


def cmd_execute(resume: bool) -> None:
    proto = json.loads((OUT / "protocol" / "protocol.json").read_text())
    for p, h in proto["code_sha256"].items():
        if rm.sha256_file(ROOT / p) != h:
            raise rm.Stop(f"code changed since freeze: {p}")
    jobs = v2.manifest()
    if rm.manifest_sha(jobs) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    sha = rm.sha256_file(OUT / "protocol" / "protocol.json")
    appr = OUT / "protocol" / "APPROVAL.txt"
    text = appr.read_text(encoding="utf-8") if appr.exists() else ""
    if sha not in text or rr3.APPROVAL_LINE not in text:
        raise rm.Stop("not approved: r1b_v2/protocol/APPROVAL.txt must name the protocol SHA-256 and contain "
                      f"'{rr3.APPROVAL_LINE}' (written by the researcher)")
    if (rr3.OUT / "r1b" / "run").exists():
        raise rm.Stop("R1B v1 has run output; v1 and v2 are not to be both executed")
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
    if len(done) + len(todo) > v2.CAP:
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
        futs = {ex.submit(fit_v2, j, str(rdir / "states"), pre[rr3.pkey(j)]): j for j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            row = fu.result()
            w.writerow(row)
            f.flush()
            n_fail += row["status"] != "OK"
            print(f"[{i}/{len(todo)}] {row['fit_id']} {row['status']} {row['runtime_s']}s "
                  f"{row['failure_reason'][:80]}", flush=True)
            if row["status"] == "STOP_DATA_HASH":
                raise rm.Stop(row["fit_id"])
            if i == 80 and n_fail > 8:
                raise rm.Stop(f"{n_fail}/80 failed fits: stopped for inspection")
            if i % 50 == 0 and shutil.disk_usage(str(rdir)).free < 5e9:
                raise rm.Stop("disk < 5 GB")
    with open(rdir / "finished.json", "x") as f:
        json.dump({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "failed_fits": n_fail}, f)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "freeze":
        cmd_freeze()
    elif mode == "smoke":
        cmd_smoke()
    elif mode == "execute":
        cmd_execute("--resume" in sys.argv)
    else:
        raise SystemExit(__doc__)
