"""MISSPEC-K technical pilot (protocol r2 section 2.15-3).  NOT part of the main run.

Separate-seed data (rep = 900; the main run uses rep 0-9): each arm W1-W4 at K = K_TRUE
(K_TRUE 3, 7, t = 0) plus each arm at K = 10 (K_TRUE 7) for the worst-case runtime;
then C_Lap v2 on the W1/W2/W4 states.  Checks: finiteness, status, record format, NPZ,
runtime.  Its numbers never enter the main statistics.
"""
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src", "tools/research_audit"):
    sys.path.insert(0, str(ROOT / _p))

import misspec_k_design as md  # noqa: E402
import run_misspec_k as rm  # noqa: E402
import secondary_misspec_k as sm  # noqa: E402

PILOT_REP = 900


def jobs():
    out = []
    for arm, a in md.ARMS.items():
        for kt, k in ((3, 3), (7, 7), (7, 10)):
            j = md._job(arm, a["data_series"], kt, PILOT_REP, k, 0, a["fit_family_x"], a["fit_family_y"],
                        a["preprocess"])
            j["fit_id"] = "PILOT-" + j["fit_id"]
            out.append(j)
    return out


def main(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    (out / "states").mkdir()
    table = sm._table()
    js = jobs()
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("spawn").Pool(8) as pool:
        rows = pool.starmap(rm.fit_one, [(j, table, str(out / "states")) for j in js])
    wall_fit = time.time() - t0
    sm.write_new_csv(out / "pilot_per_fit.csv", rows, md.FIT_FIELDS)
    ej = [dict(r, state_path=str(out / "states" / r["state_file"])) for r in rows
          if r["arm"] in sm.CLAP_ARMS and r["status"] == md.STATUS_OK]
    t1 = time.time()
    with mp.get_context("spawn").Pool(8) as pool:
        ev = pool.map(sm._eval_clap, ej)
    wall_clap = time.time() - t1
    sm.write_new_csv(out / "pilot_clap.csv", ev, sm.EVAL_FIELDS)
    summ = {"n_fits": len(rows), "status": {s: sum(r["status"] == s for r in rows) for s in {r["status"] for r in rows}},
            "fit_runtime_s": {r["fit_id"]: r["runtime_s"] for r in rows}, "wall_fit_s": round(wall_fit, 1),
            "clap_status": {s: sum(e["v2_status"] == s for e in ev) for s in {e["v2_status"] for e in ev}},
            "clap_seconds": {e["fit_id"]: e["seconds"] for e in ev}, "wall_clap_s": round(wall_clap, 1),
            "runinfo": rm.runinfo({"mode": "pilot", "pilot_rep": PILOT_REP})}
    sm.write_new_json(out / "pilot_summary.json", summ)
    print(json.dumps({k: v for k, v in summ.items() if k != "runinfo"}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
