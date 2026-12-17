"""External resource monitor + technical-failure watcher (technical pilot tooling; changes no research file).

Samples every INTERVAL s until the watched root process exits:
  system.csv   : time, commit_total_mb, commit_limit_mb, commit_headroom_mb, phys_avail_mb, phys_total_mb,
                 cpu_percent (all CPUs), disk_free_gb (run drive), n_python_children
  procs.csv    : time, pid, ppid, role (parent / worker), private_mb (= commit charge, Private Bytes),
                 peak_private_mb (PeakPagefileUsage), ws_mb (working set), peak_ws_mb, cpu_percent
  paging.csv   : typeperf \\Memory\\Pages/sec, \\Memory\\Pages Input/sec, \\Paging File(_Total)\\% Usage (every 5 s)
  alerts.jsonl : technical-failure events
Watcher: scans the run's per_fit.csv (status, failure_reason, every C_Lap_status* column) and the stdout/stderr log for
'MemoryError'.  On a MemoryError anywhere, a worker vanishing while the root lives (crash), or commit headroom below
STOP_HEADROOM_MB, it records the event and stops the watched process tree (the experiment process this session
started).  Nothing is retried, excluded or imputed.  Working set and commit are recorded separately (never mixed).
usage: python monitor_and_watch.py --root-pid PID --out DIR --per-fit CSV --log LOG [--interval 2]
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import ctypes.wintypes as wt
import json
import shutil
import subprocess
import time
from pathlib import Path

import psutil

STOP_HEADROOM_MB = 500.0
WARN_HEADROOM_MB = 1500.0


class PERFINFO(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t),
                ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
                ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t),
                ("HandleCount", wt.DWORD), ("ProcessCount", wt.DWORD), ("ThreadCount", wt.DWORD)]


def perfinfo() -> dict:
    p = PERFINFO()
    p.cb = ctypes.sizeof(p)
    ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb)
    pg = p.PageSize / 2**20
    return {"commit_total_mb": p.CommitTotal * pg, "commit_limit_mb": p.CommitLimit * pg,
            "commit_headroom_mb": (p.CommitLimit - p.CommitTotal) * pg, "commit_peak_sys_mb": p.CommitPeak * pg,
            "phys_avail_mb": p.PhysicalAvailable * pg, "phys_total_mb": p.PhysicalTotal * pg}


def scan_failures(per_fit: Path, log: Path, seen: set) -> list[dict]:
    ev = []
    if per_fit.exists():
        with open(per_fit, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = r.get("fit_id", "")
                if key in seen:
                    continue
                if not r.get("status"):
                    continue            # partially written row: re-read next round
                seen.add(key)
                clap = {k: v for k, v in r.items() if k and k.startswith("C_Lap_status")}
                mem = "MemoryError" in (r.get("failure_reason") or "") or any("MemoryError" in (v or "")
                                                                               for v in clap.values())
                tech = [k for k, v in clap.items() if (v or "").startswith("ERROR")]
                ev.append({"kind": "row", "fit_id": key, "status": r.get("status"),
                           "failure_reason": r.get("failure_reason", ""), "clap": clap, "memory_error": mem,
                           "clap_error_columns": tech})
    if log.exists():
        txt = log.read_text(encoding="utf-8", errors="replace")
        if "MemoryError" in txt and "log_memory_error" not in seen:
            seen.add("log_memory_error")
            ev.append({"kind": "log", "memory_error": True, "where": str(log)})
        if "Traceback" in txt and "log_traceback" not in seen:
            seen.add("log_traceback")
            ev.append({"kind": "log", "traceback": True, "where": str(log)})
    return ev


def stop_tree(root: psutil.Process) -> list[int]:
    kids = root.children(recursive=True)
    for p in kids + [root]:
        try:
            p.terminate()
        except psutil.Error:
            pass
    psutil.wait_procs(kids + [root], timeout=15)
    for p in kids + [root]:
        try:
            if p.is_running():
                p.kill()
        except psutil.Error:
            pass
    return [p.pid for p in kids + [root]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-pid", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-fit", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--disk", default="D:\\")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = psutil.Process(a.root_pid)
    tp = subprocess.Popen(["typeperf", r"\Memory\Pages/sec", r"\Memory\Pages Input/sec",
                           r"\Paging File(_Total)\% Usage", "-si", "5", "-o", str(out / "paging.csv"), "-y"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sysf = open(out / "system.csv", "w", newline="")
    prf = open(out / "procs.csv", "w", newline="")
    alf = open(out / "alerts.jsonl", "a")
    sw = csv.writer(sysf)
    pw = csv.writer(prf)
    sw.writerow(["time", "t_s", "commit_total_mb", "commit_limit_mb", "commit_headroom_mb", "commit_peak_sys_mb",
                 "phys_avail_mb", "phys_total_mb", "cpu_percent", "disk_free_gb", "n_workers_alive",
                 "workers_private_mb_sum", "parent_private_mb"])
    pw.writerow(["time", "t_s", "pid", "ppid", "role", "private_mb", "peak_private_mb", "ws_mb", "peak_ws_mb",
                 "cpu_percent"])
    t0 = time.time()
    psutil.cpu_percent(None)
    seen: set = set()
    known_workers: set = set()
    cache: dict = {}
    stopped = None
    while root.is_running() and root.status() != psutil.STATUS_ZOMBIE:
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        ts = round(time.time() - t0, 1)
        try:
            kids = [p for p in root.children(recursive=True) if "python" in p.name().lower()]
        except psutil.Error:
            kids = []
        pyroot = [p for p in [root] + root.children(recursive=True)
                  if "python" in p.name().lower()] if root.is_running() else []
        rows, wsum, parent_priv = [], 0.0, 0.0
        # the experiment's Python main process = the python process whose children are python workers
        for p in pyroot:
            try:
                if p.pid not in cache:
                    cache[p.pid] = p
                    p.cpu_percent(None)
                mi = p.memory_info()
                role = "parent" if p.pid == root.pid else "worker"
                cpu = cache[p.pid].cpu_percent(None)
                rows.append([now, ts, p.pid, p.ppid(), role, round(mi.private / 2**20, 1),
                             round(mi.peak_pagefile / 2**20, 1), round(mi.rss / 2**20, 1),
                             round(mi.peak_wset / 2**20, 1), cpu])
                if role == "worker":
                    wsum += mi.private / 2**20
                    known_workers.add(p.pid)
                else:
                    parent_priv += mi.private / 2**20
            except psutil.Error:
                continue
        alive_workers = {r[2] for r in rows if r[4] == "worker"}
        pi = perfinfo()
        sw.writerow([now, ts, *(round(pi[k], 1) for k in ("commit_total_mb", "commit_limit_mb", "commit_headroom_mb",
                                                         "commit_peak_sys_mb", "phys_avail_mb", "phys_total_mb")),
                     psutil.cpu_percent(None), round(shutil.disk_usage(a.disk).free / 2**30, 2), len(alive_workers),
                     round(wsum, 1), round(parent_priv, 1)])
        pw.writerows(rows)
        sysf.flush()
        prf.flush()
        events = scan_failures(Path(a.per_fit), Path(a.log), seen)
        if pi["commit_headroom_mb"] < WARN_HEADROOM_MB:
            events.append({"kind": "low_headroom", "commit_headroom_mb": round(pi["commit_headroom_mb"], 1)})
        for e in events:
            e["time"] = now
            alf.write(json.dumps(e) + "\n")
            alf.flush()
            if e.get("memory_error") or e.get("clap_error_columns") or e.get("traceback") or \
                    (e.get("status") not in (None, "OK")) or e["kind"] == "low_headroom":
                print("ALERT", json.dumps(e)[:400], flush=True)
        must_stop = any(e.get("memory_error") for e in events) or pi["commit_headroom_mb"] < STOP_HEADROOM_MB
        if must_stop and stopped is None:
            stopped = {"time": now, "reason": "MemoryError" if any(e.get("memory_error") for e in events)
                       else f"commit headroom < {STOP_HEADROOM_MB} MB", "killed": stop_tree(root)}
            alf.write(json.dumps({"kind": "STOPPED", **stopped}) + "\n")
            alf.flush()
            print("STOPPED", json.dumps(stopped), flush=True)
            break
        time.sleep(a.interval)
    # final scan after exit
    for e in scan_failures(Path(a.per_fit), Path(a.log), seen):
        e["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        alf.write(json.dumps(e) + "\n")
        if e.get("memory_error") or e.get("clap_error_columns") or e.get("status") not in (None, "OK"):
            print("ALERT", json.dumps(e)[:400], flush=True)
    tp.terminate()
    for f in (sysf, prf, alf):
        f.close()
    with open(out / "monitor_summary.json", "w") as f:
        json.dump({"end": time.strftime("%Y-%m-%dT%H:%M:%S"), "duration_s": round(time.time() - t0, 1),
                   "workers_seen": sorted(known_workers), "stopped": stopped}, f, indent=1)
    print("MONITOR END", flush=True)


if __name__ == "__main__":
    main()
