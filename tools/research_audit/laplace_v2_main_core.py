"""Core of the Laplace v2 MAIN evaluation runner (data-source agnostic, testable on fakes).

Nothing here knows about K-exp2 paths: the real adapter (run_laplace_v2_main.py) and the
fake-data tests (test_laplace_v2_main.py) both supply target rows, a state-path resolver
and an evaluate function. Rules implemented here (protocol r3 §4-§6):

- target rows: one per (source, fit_id); required fields TARGET_FIELDS.
- target checks: per-source counts, uniqueness, no Gaussian-Y series, 10 K x 2 inits per
  dataset, full 64-hex SHA-256, and duplicates only of the permitted kind
  (`allowed_duplicate(a, b)`); duplicate states are EVALUATED ONCE and mapped to all rows.
- NPZ check: existence + full SHA-256 against the target row (read-only open).
- execution: results appended to state_results.jsonl (one JSON line per unique state,
  flushed + fsynced); resume skips completed states; a truncated trailing line is ignored
  and recorded; partial runs are never assembled as complete.
- per-result stop gates (callable `gate_fn`): violation -> stop dispatching, record reason.
- memory: if available memory stays below mem_stop_mb for 2 consecutive checks, stop
  dispatching (resource stop, recorded; the run is PARTIAL).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Callable

TARGET_FIELDS = ["source", "fit_id", "dataset_id", "series", "regime", "k_true", "rep", "k",
                 "t", "state_rel", "state_sha256", "x_hash", "y_hash", "data_seed", "C_Q",
                 "v1_status", "v1_C_Lap", "v1_min_eig", "v1_grad_inf"]
EXCLUDED_SERIES = {"C"}            # Gaussian-Y (protocol: out of scope)


class PreflightError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:                       # read-only
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_targets(rows: list[dict], expected: dict[str, int], k_values=tuple(range(1, 11)),
                  allowed_duplicate: Callable[[dict, dict], bool] | None = None) -> dict:
    """Return a report; raise PreflightError on any violation."""
    problems = []
    keys = Counter((r["source"], r["fit_id"]) for r in rows)
    dup_keys = [k for k, v in keys.items() if v > 1]
    if dup_keys:
        problems.append(f"duplicate (source, fit_id): {dup_keys[:5]}")
    counts = Counter(r["source"] for r in rows)
    if dict(counts) != dict(expected):
        problems.append(f"per-source counts {dict(counts)} != expected {expected}")
    bad_series = [r["fit_id"] for r in rows if r["series"] in EXCLUDED_SERIES]
    if bad_series:
        problems.append(f"excluded series present: {bad_series[:5]}")
    for r in rows:
        missing = [f for f in TARGET_FIELDS if f not in r or r[f] in (None, "")
                   and f not in ("v1_C_Lap", "v1_min_eig", "v1_grad_inf")]
        if missing:
            problems.append(f"{r.get('fit_id')}: missing {missing}")
            break
        if len(r["state_sha256"]) != 64:
            problems.append(f"{r['fit_id']}: sha256 not 64 hex")
            break
    per_ds = defaultdict(list)
    for r in rows:
        per_ds[(r["source"], r["dataset_id"])].append((int(r["k"]), int(r["t"])))
    want = sorted((k, t) for k in k_values for t in (0, 1))
    bad_ds = [d for d, v in per_ds.items() if sorted(v) != want]
    if bad_ds:
        problems.append(f"datasets without exactly 10 K x 2 inits: {bad_ds[:5]}")
    by_sha = defaultdict(list)
    for r in rows:
        by_sha[r["state_sha256"]].append(r)
    dup_groups = [g for g in by_sha.values() if len(g) > 1]
    for g in dup_groups:
        ok = (len(g) == 2 and allowed_duplicate is not None and allowed_duplicate(g[0], g[1])
              and g[0]["x_hash"] == g[1]["x_hash"] and g[0]["y_hash"] == g[1]["y_hash"])
        if not ok:
            problems.append(f"unexpected duplicate state {[x['fit_id'] for x in g]}")
            break
    report = {"n_rows": len(rows), "per_source": dict(counts), "n_datasets": len(per_ds),
              "n_unique_states": len(by_sha), "n_duplicate_groups": len(dup_groups),
              "problems": problems}
    if problems:
        raise PreflightError(json.dumps(report, indent=1))
    return report


def duplicate_map(rows: list[dict]) -> list[dict]:
    by_sha = defaultdict(list)
    for r in rows:
        by_sha[r["state_sha256"]].append(r)
    out = []
    for sha, g in sorted(by_sha.items()):
        if len(g) > 1:
            g = sorted(g, key=lambda r: (r["source"], r["fit_id"]))
            for r in g[1:]:
                out.append({"canonical_source": g[0]["source"], "canonical_fit_id": g[0]["fit_id"],
                            "duplicate_source": r["source"], "duplicate_fit_id": r["fit_id"],
                            "state_sha256": sha})
    return out


def unique_jobs(rows: list[dict]) -> list[dict]:
    """One canonical row per state SHA-256 (smallest (source, fit_id)), deterministic order."""
    by_sha = {}
    for r in sorted(rows, key=lambda r: (r["source"], r["fit_id"])):
        by_sha.setdefault(r["state_sha256"], r)
    return sorted(by_sha.values(), key=lambda r: (r["source"], r["fit_id"]))


def verify_npz(rows: list[dict], resolve: Callable[[dict], Path]) -> list[str]:
    problems = []
    for r in unique_jobs(rows):
        p = resolve(r)
        if not p.is_file():
            problems.append(f"missing NPZ {p}")
        elif sha256_file(p) != r["state_sha256"]:
            problems.append(f"sha256 mismatch {p}")
    return problems


# ------------------------------------------------------------------ execution
def _read_done(path: Path) -> tuple[dict, list[str]]:
    done, notes = {}, []
    if not path.exists():
        return done, notes
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                notes.append(f"ignored truncated trailing line {i + 1}")
                continue
            raise RuntimeError(f"corrupt line {i + 1} in {path} (not trailing)")
        key = rec["state_sha256"]
        if key in done:
            raise RuntimeError(f"state evaluated twice in results: {rec['fit_id']}")
        done[key] = rec
    return done, notes


def _append(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def run(rows: list[dict], evaluate_fn: Callable[[dict], dict], out: Path, *,
        workers: int = 0, gate_fn: Callable[[dict], str | None] | None = None,
        mem_available_mb: Callable[[], float] | None = None, mem_stop_mb: float = 1500.0,
        max_new_jobs: int | None = None) -> dict:
    """Evaluate every unique state once. Returns a status dict; never raises on gates."""
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "state_results.jsonl"
    ev_path = out / "run_events.jsonl"
    done, notes = _read_done(res_path)
    jobs = [j for j in unique_jobs(rows) if j["state_sha256"] not in done]
    if notes:
        if res_path.exists():                      # drop the truncated trailing line
            good = [json.dumps(v, default=str) for v in done.values()]
            res_path.write_text("".join(x + "\n" for x in good), encoding="utf-8")
    _append(ev_path, {"event": "start_or_resume", "time": time.time(), "already_done": len(done),
                      "to_do": len(jobs), "notes": notes})
    stop_reason = None
    n_new = 0
    low_mem = 0

    def handle(rec):
        nonlocal stop_reason
        _append(res_path, rec)
        if gate_fn is not None and stop_reason is None:
            v = gate_fn(rec)
            if v:
                stop_reason = f"GATE: {v} ({rec.get('fit_id')})"

    if workers <= 0:
        for j in jobs:
            if stop_reason or (max_new_jobs is not None and n_new >= max_new_jobs):
                break
            handle(evaluate_fn(j))
            n_new += 1
    else:
        it = iter(jobs)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            running = set()
            while True:
                while (len(running) < 2 * workers and stop_reason is None
                       and (max_new_jobs is None or n_new + len(running) < max_new_jobs)):
                    if mem_available_mb is not None:
                        low_mem = low_mem + 1 if mem_available_mb() < mem_stop_mb else 0
                        if low_mem >= 2:
                            stop_reason = "RESOURCE: available memory below limit"
                            break
                    j = next(it, None)
                    if j is None:
                        break
                    running.add(ex.submit(evaluate_fn, j))
                if not running:
                    break
                fin, running = wait(running, return_when=FIRST_COMPLETED)
                for f in fin:
                    handle(f.result())
                    n_new += 1
    done, _ = _read_done(res_path)
    remaining = len(unique_jobs(rows)) - len(done)
    status = ("STOPPED" if stop_reason else "COMPLETE" if remaining == 0 else "PARTIAL")
    summ = {"status": status, "stop_reason": stop_reason, "n_unique": len(unique_jobs(rows)),
            "n_done": len(done), "remaining": remaining, "new_this_call": n_new}
    _append(ev_path, dict(summ, event="end", time=time.time()))
    return summ


def assemble(rows: list[dict], out: Path) -> list[dict]:
    """Expand per-unique-state results to every target row. Refuses partial runs."""
    done, notes = _read_done(out / "state_results.jsonl")
    missing = [r["fit_id"] for r in unique_jobs(rows) if r["state_sha256"] not in done]
    if missing or notes:
        raise RuntimeError(f"run not complete: {len(missing)} states missing; notes={notes}")
    canon = {j["state_sha256"]: j for j in unique_jobs(rows)}
    table = []
    for r in sorted(rows, key=lambda r: (r["source"], r["fit_id"])):
        rec = done[r["state_sha256"]]
        row = {f: r[f] for f in TARGET_FIELDS}
        row["evaluated_as"] = canon[r["state_sha256"]]["source"] + "|" + \
            canon[r["state_sha256"]]["fit_id"]
        for k, v in rec.items():
            if k not in row and k not in ("source", "fit_id"):
                row[k] = v
        table.append(row)
    return table


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
