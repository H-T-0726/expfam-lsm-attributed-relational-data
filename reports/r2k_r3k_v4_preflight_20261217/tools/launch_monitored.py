"""Start one experiment command as a child process (stdout / stderr to separate log files) and run the external
monitor / watcher on its PID until it exits.  Technical pilot tooling; changes no research file.
usage (repository root):
  python reports/r2k_r3k_v4_preflight_20261217/tools/launch_monitored.py --name P0 --per-fit <csv> -- <command...>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REP = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--per-fit", required=True)
    ap.add_argument("--interval", default="2")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    logs = REP / "logs"
    mon = REP / "monitor" / a.name
    if mon.exists():
        raise SystemExit(f"{mon} exists (write-once)")
    mon.mkdir(parents=True)
    out_log, err_log = logs / f"{a.name}_stdout.log", logs / f"{a.name}_stderr.log"
    t0 = time.time()
    with open(out_log, "x") as fo, open(err_log, "x") as fe:
        p = subprocess.Popen(cmd, stdout=fo, stderr=fe, cwd=str(REP.parents[1]))
        meta = {"name": a.name, "cmd": cmd, "pid": p.pid, "start": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (mon / "launch.json").write_text(json.dumps(meta, indent=1))
        print("LAUNCHED", json.dumps(meta), flush=True)
        m = subprocess.run([sys.executable, str(Path(__file__).with_name("monitor_and_watch.py")),
                            "--root-pid", str(p.pid), "--out", str(mon), "--per-fit", a.per_fit,
                            "--log", str(err_log), "--interval", a.interval])
        rc = p.wait()
    meta.update(end=time.strftime("%Y-%m-%dT%H:%M:%S%z"), wall_s=round(time.time() - t0, 1), returncode=rc,
                monitor_returncode=m.returncode)
    (mon / "launch.json").write_text(json.dumps(meta, indent=1))
    print("DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
