"""MUX-R2 runner: the frozen MUX runner (run_mux_comparison) pointed at the MUX-R2 design (new data seeds).

run_mux_comparison.py is NOT modified (its hash is part of the frozen MUX protocol).  This script rebinds
its design module to mu_x_design_r2 at import time.  On Windows the worker processes re-import this script
as __mp_main__, so they see the same binding; the per-fit data-hash check against the R2 preflight would
stop the run (STOP_DATA_HASH) if a worker ever generated MUX (Phase 1) data instead.

usage: python run_mux_r2.py {freeze|execute|analyze} OUT [--resume]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mux_comparison as rm  # noqa: E402
import mu_x_design_r2 as mx2  # noqa: E402

rm.mx = mx2
rm.OWN_CODE = rm.OWN_CODE + ["expfam/src/experimental/mu_x_design_r2.py", "tools/research_audit/run_mux_r2.py"]


def cmd_freeze_r2(out: Path) -> None:
    """rm.cmd_freeze writes preflight dataset ids with a hard-coded 'MX-' prefix; R2 jobs use 'MR-'.  The ids
    are rewritten here, inside the freeze step and before protocol.json is hashed for approval, after checking
    that every preflight data seed is the R2 seed of that dataset (so the data themselves are R2 data)."""
    import json
    rm.cmd_freeze(out)
    pf = out / "protocol" / "preflight.json"
    pre = json.loads(pf.read_text())
    for d in pre["datasets"]:
        _, s, kt, r = d["dataset_id"].split("-")
        assert d["data_seed"] == mx2.data_seed(s, int(kt[2:]), int(r[1:])), d
        d["dataset_id"] = "MR-" + d["dataset_id"][3:]
    ids = {j["dataset_id"] for j in mx2.build_main_manifest() + mx2.build_heldout_manifest()}
    assert ids == {d["dataset_id"] for d in pre["datasets"]}
    pf.write_text(json.dumps(pre, indent=2))

if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    if mode == "freeze":
        cmd_freeze_r2(out)
    elif mode == "execute":
        rm.cmd_execute(out, "--resume" in sys.argv)
    elif mode == "analyze":
        rm.cmd_analyze(out)
    else:
        raise SystemExit(__doc__)
