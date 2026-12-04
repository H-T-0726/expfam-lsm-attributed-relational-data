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

if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    if mode == "freeze":
        rm.cmd_freeze(out)
    elif mode == "execute":
        rm.cmd_execute(out, "--resume" in sys.argv)
    elif mode == "analyze":
        rm.cmd_analyze(out)
    else:
        raise SystemExit(__doc__)
