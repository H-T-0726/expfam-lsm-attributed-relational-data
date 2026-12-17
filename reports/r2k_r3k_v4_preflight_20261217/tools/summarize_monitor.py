"""Summarize one monitored technical pilot (P0 / P1): memory (commit vs working set kept separate), CPU, paging, disk,
phase-wise per-worker peaks, Laplace-phase overlap; writes <name>_summary.json, <name>_worker_peaks.csv and figures.
Technical pilot tooling; reads only the monitor CSVs and the pilot result CSV.
usage (repository root): python reports/r2k_r3k_v4_preflight_20261217/tools/summarize_monitor.py P1 <result_csv>
Laplace-phase rule (descriptive, stated before P1 results were seen): a worker is 'in the Laplace phase' while its
private bytes exceed its own EM plateau (median private bytes over the middle half of its life) by more than 100 MB
(one dense nK x nK Hessian at n 300, K 12 is 104 MB).
POST-HOC rule (added after P1 was seen, because the pre-stated rule failed: in P1 the Laplace phase lasted as long as
the EM phase, so the 'middle half' median fell on the Laplace level): a worker is in the Laplace phase while t > 120 s
and its private bytes exceed 300 MB (EM level in P0 / P1: 102-111 MB; Laplace level: 400-706 MB).  Both are reported.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REP = Path(__file__).resolve().parents[1]
LAP_MARGIN_MB = 100.0
POSTHOC_T_S, POSTHOC_MB = 120.0, 300.0


def load_paging(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    p = pd.read_csv(path)
    p.columns = ["time", "pages_per_s", "pages_input_per_s", "pagefile_pct"][: len(p.columns)]
    for c in p.columns[1:]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    return p.dropna()


def main() -> None:
    name, result_csv = sys.argv[1], Path(sys.argv[2])
    mon = REP / "monitor" / name
    s = pd.read_csv(mon / "system.csv")
    pr = pd.read_csv(mon / "procs.csv")
    pg = load_paging(mon / "paging.csv")
    launch = json.loads((mon / "launch.json").read_text())
    res = pd.read_csv(result_csv)
    w = pr[pr.role == "worker"].copy()
    # per-worker EM plateau and Laplace phase
    lap_flags, rows = [], []
    for pid, g in w.groupby("pid"):
        g = g.sort_values("t_s")
        mid = g.iloc[len(g) // 4: max(len(g) // 4 + 1, 3 * len(g) // 4)]
        plateau = float(mid.private_mb.median())
        g = g.assign(lap=g.private_mb > plateau + LAP_MARGIN_MB)
        lap_flags.append(g[["t_s", "pid", "lap", "private_mb"]])
        first = g.head(max(1, int(0.05 * len(g))))
        rows.append({"pid": pid, "samples": len(g), "life_s": round(g.t_s.max() - g.t_s.min(), 1),
                     "peak_private_mb_os": float(g.peak_private_mb.max()),
                     "max_sampled_private_mb": float(g.private_mb.max()),
                     "em_plateau_private_mb": round(plateau, 1),
                     "startup_peak_private_mb_sampled": float(first.private_mb.max()),
                     "laplace_phase_max_private_mb": float(g.private_mb[g.lap].max()) if g.lap.any() else float("nan"),
                     "peak_ws_mb_os": float(g.peak_ws_mb.max()), "laplace_phase_s": float(2.0 * g.lap.sum())})
    wp = pd.DataFrame(rows)
    lf = pd.concat(lap_flags) if lap_flags else pd.DataFrame(columns=["t_s", "pid", "lap", "private_mb"])
    overlap = lf.groupby("t_s").lap.sum() if len(lf) else pd.Series(dtype=float)
    ww = w[w.t_s > POSTHOC_T_S]
    overlap_ph = (ww.private_mb > POSTHOC_MB).groupby(ww.t_s).sum() if len(ww) else pd.Series(dtype=float)
    em_level = w[(w.t_s > POSTHOC_T_S) & (w.private_mb <= POSTHOC_MB)].private_mb
    alive = s.n_workers_alive
    clap_cols = [c for c in res.columns if c.startswith("C_Lap_status")]
    clap = {c: res[c].fillna("").astype(str).value_counts().to_dict() for c in clap_cols}
    alerts = [json.loads(x) for x in (mon / "alerts.jsonl").read_text().splitlines() if x.strip()] \
        if (mon / "alerts.jsonl").exists() else []
    summ = {
        "name": name, "launch": launch, "n_fits": int(len(res)), "status": res.status.value_counts().to_dict(),
        "failure_reasons": res.failure_reason.dropna().astype(str).tolist() if "failure_reason" in res else [],
        "c_lap_status_counts": clap,
        "c_lap_error_cells": int(sum(res[c].fillna("").astype(str).str.startswith("ERROR").sum() for c in clap_cols)),
        "memory_error_anywhere": bool(any("MemoryError" in json.dumps(a) for a in alerts)
                                      or res.astype(str).apply(lambda col: col.str.contains("MemoryError")).any().any()),
        "alerts": [a for a in alerts if a.get("kind") != "row" or a.get("status") != "OK" or a.get("memory_error")
                   or a.get("clap_error_columns")],
        "runtime_s": res.runtime_s.describe().round(1).to_dict(),
        "nan_count_sum": float(pd.to_numeric(res.get("nan_count", 0), errors="coerce").sum()),
        "retry_count_sum": float(pd.to_numeric(res.get("retry_count", 0), errors="coerce").sum()),
        "mstep_q_decreases_sum": float(pd.to_numeric(res.get("mstep_q_decreases", 0), errors="coerce").sum()),
        "peak_mem_mb_row_ws": res.peak_mem_mb.describe().round(1).to_dict() if "peak_mem_mb" in res else {},
        "system": {
            "start_commit_headroom_mb": float(s.commit_headroom_mb.iloc[0]),
            "min_commit_headroom_mb": float(s.commit_headroom_mb.min()),
            "time_of_min_headroom_s": float(s.t_s[s.commit_headroom_mb.idxmin()]),
            "max_commit_total_mb": float(s.commit_total_mb.max()),
            "commit_limit_mb": float(s.commit_limit_mb.iloc[0]),
            "commit_rise_over_start_mb": float(s.commit_total_mb.max() - s.commit_total_mb.iloc[0]),
            "max_workers_private_sum_mb": float(s.workers_private_mb_sum.max()),
            "max_parent_private_mb": float(s.parent_private_mb.max()),
            "min_phys_avail_mb": float(s.phys_avail_mb.min()),
            "cpu_percent_mean_while_all_workers": float(s.cpu_percent[alive == alive.max()].mean()),
            "cpu_percent_max": float(s.cpu_percent.max()),
            "max_workers_alive": int(alive.max()),
            "seconds_with_max_workers_alive": float(2.0 * (alive == alive.max()).sum()),
            "disk_free_gb_start_end": [float(s.disk_free_gb.iloc[0]), float(s.disk_free_gb.iloc[-1])],
        },
        "workers": {
            "sum_of_per_worker_os_peak_private_mb": float(wp.peak_private_mb_os.sum()) if len(wp) else 0.0,
            "max_per_worker_os_peak_private_mb": float(wp.peak_private_mb_os.max()) if len(wp) else 0.0,
            "max_em_plateau_private_mb": float(wp.em_plateau_private_mb.max()) if len(wp) else 0.0,
            "max_laplace_phase_private_mb": float(wp.laplace_phase_max_private_mb.max()) if len(wp) else 0.0,
            "max_peak_ws_mb": float(wp.peak_ws_mb_os.max()) if len(wp) else 0.0,
            "max_simultaneous_laplace_workers": int(overlap.max()) if len(overlap) else 0,
            "seconds_with_ge_6_laplace": float(2.0 * (overlap >= 6).sum()) if len(overlap) else 0.0,
            "seconds_with_8_laplace": float(2.0 * (overlap >= 8).sum()) if len(overlap) else 0.0,
        },
        "workers_posthoc_rule": {
            "rule": f"t > {POSTHOC_T_S:.0f} s and private > {POSTHOC_MB:.0f} MB (post hoc)",
            "max_simultaneous_laplace_workers": int(overlap_ph.max()) if len(overlap_ph) else 0,
            "seconds_with_8_laplace": float(2.0 * (overlap_ph >= 8).sum()) if len(overlap_ph) else 0.0,
            "seconds_with_ge_6_laplace": float(2.0 * (overlap_ph >= 6).sum()) if len(overlap_ph) else 0.0,
            "em_level_private_mb_range": [float(em_level.min()), float(em_level.max())] if len(em_level) else [],
            "laplace_level_private_mb_max": float(ww.private_mb.max()) if len(ww) else 0.0,
        },
        "paging": {} if pg.empty else {
            "pages_input_per_s_mean": float(pg.pages_input_per_s.mean()),
            "pages_input_per_s_p95": float(pg.pages_input_per_s.quantile(0.95)),
            "pages_input_per_s_max": float(pg.pages_input_per_s.max()),
            "pages_per_s_mean": float(pg.pages_per_s.mean()), "pages_per_s_max": float(pg.pages_per_s.max()),
            "pagefile_pct_max": float(pg.pagefile_pct.max()), "samples": int(len(pg))},
        "laplace_rule": f"private > own EM plateau + {LAP_MARGIN_MB:.0f} MB",
    }
    (REP / "p1_results").mkdir(exist_ok=True)
    wp.to_csv(REP / "p1_results" / f"{name}_worker_peaks.csv", index=False)
    with open(REP / "p1_results" / f"{name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1, ensure_ascii=False, default=str)
    # ---- figures (static PNG; one y-scale per panel)
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
    t = s.t_s / 60
    ax[0].plot(t, s.commit_total_mb / 1024, color="#2a6fdb", lw=2, label="system commit total")
    ax[0].axhline(s.commit_limit_mb.iloc[0] / 1024, color="#444", lw=1.2, ls="--", label="commit limit")
    ax[0].plot(t, s.workers_private_mb_sum / 1024, color="#e07b00", lw=2, label="sum of worker private bytes")
    ax[0].set_ylabel("GB")
    ax[0].set_title(f"{name}: commit (private bytes; not working set)")
    ax[0].legend(loc="center left", frameon=False)
    for pid, g in w.groupby("pid"):
        ax[1].plot(g.t_s / 60, g.private_mb, lw=1.2, color="#2a6fdb", alpha=0.6)
    ax[1].set_ylabel("MB per worker")
    ax[1].set_title("private bytes of each worker (one line per worker)")
    if len(overlap):
        ax[2].step(overlap.index / 60, overlap.values, where="post", color="#bfa6d9", lw=1.2,
                   label="Laplace phase, pre-stated rule (failed in P1)")
    if len(overlap_ph):
        ax[2].step(overlap_ph.index / 60, overlap_ph.values, where="post", color="#7a3fb0", lw=2,
                   label="Laplace phase, post-hoc rule (>300 MB)")
    ax[2].step(t, alive, where="post", color="#888", lw=1.2, label="workers alive")
    ax[2].set_ylabel("workers")
    ax[2].set_xlabel("minutes since launch")
    ax[2].legend(loc="center left", frameon=False)
    for a in ax:
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(REP / "figures" / f"{name}_memory_timeline.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, constrained_layout=True)
    ax[0].plot(t, s.cpu_percent, color="#2a6fdb", lw=1.2)
    ax[0].set_ylabel("CPU % (all)")
    ax[0].set_title(f"{name}: CPU and paging")
    if not pg.empty:
        tp = (pd.to_datetime(pg.time) - pd.to_datetime(s.time.iloc[0])).dt.total_seconds() / 60
        ax[1].plot(tp, pg.pages_input_per_s, color="#e07b00", lw=1.2, label="Pages Input/sec (hard faults)")
        ax[1].legend(loc="upper left", frameon=False)
    ax[1].set_ylabel("pages / s")
    ax[1].set_xlabel("minutes since launch")
    for a in ax:
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(REP / "figures" / f"{name}_cpu_paging.png", dpi=130)
    plt.close(fig)
    print(json.dumps(summ, indent=1, ensure_ascii=False, default=str)[:6000])


if __name__ == "__main__":
    main()
