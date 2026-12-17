"""Tests of the resume fix (formal_run_session_v3) with mock fits, and of R2-K / R3-K protocol v3.

python -m pytest tools/research_audit/test_formal_run_session_v3.py -q
"""
from __future__ import annotations

import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import formal_run_session_v3 as sv3  # noqa: E402
import run_formal_r2k_r3k as rk  # noqa: E402

FIELDS = ["fit_id", "status", "failure_reason", "state_file", "state_sha256", "runtime_s"]


def _worker(job, state_dir, expected):
    """Mock fit (no estimator): OK -> NPZ in state_dir at the end of the fit; 'crash' -> partial file, then raises."""
    if job["fake"] == "crash":
        (Path(state_dir) / "partial.npz").write_bytes(b"x")
        raise RuntimeError("worker died")
    p = Path(state_dir) / f"{job['fit_id']}.npz"
    np.savez_compressed(p, a=np.arange(3))
    return {"fit_id": job["fit_id"], "runtime_s": 0.0, "failure_reason": "", "status": "OK", "state_file": p.name,
            "state_sha256": rk.rm.sha256_file(p)}


def _jobs(n, crash=()):
    return [{"fit_id": f"J{i:03d}", "n": 150, "k": 3, "fake": "crash" if i in crash else "ok"} for i in range(n)]


def _run(session, jobs, rdir, resume):
    return session(jobs, rdir, _worker, lambda j: None, resume=resume, n_workers=4, fields=FIELDS, cap=len(jobs),
                   executor=ThreadPoolExecutor)


def _rows(rdir):
    return rk._read_rows(rdir / "per_fit.csv", FIELDS)


def _consistent(rdir, n):
    rows = _rows(rdir)
    ids = [r["fit_id"] for r in rows]
    assert len(ids) == len(set(ids)) == n
    assert {p.name for p in (rdir / "states").glob("*")} == {r["state_file"] for r in rows}
    assert all(rk.rm.sha256_file(rdir / "states" / r["state_file"]) == r["state_sha256"] for r in rows)
    assert not any((rdir / "tmp").rglob("*"))
    return rows


def _rebooted_run(tmp_path) -> tuple[Path, list[str]]:
    """A run stopped like the 2026-12-13 reboot: some fits recorded, the in-flight fits leave EMPTY tmp dirs."""
    rdir = tmp_path / "run"
    with pytest.raises(rk.rm.Stop, match="outside a fit"):
        _run(rk.run_session, _jobs(20, crash={12}), rdir, False)
    (rdir / "tmp" / "J012" / "partial.npz").unlink()          # J012 now an empty dir, as after a hard stop
    done = {r["fit_id"] for r in _rows(rdir)}
    inflight = [f"J{i:03d}" for i in range(20) if f"J{i:03d}" not in done][:4]
    for f in inflight:
        (rdir / "tmp" / f).mkdir(exist_ok=True)
    assert all(not any(p.iterdir()) for p in (rdir / "tmp").iterdir())
    return rdir, sorted({*inflight, "J012"})


def test_v2_session_fails_on_empty_tmp_dirs_v3_completes(tmp_path):
    rdir, empty = _rebooted_run(tmp_path)
    copy = tmp_path / "copy"
    shutil.copytree(rdir, copy)
    with pytest.raises(FileExistsError):                       # the defect, reproduced with the unchanged v2 code
        _run(rk.run_session, _jobs(20), rdir, True)
    _run(sv3.run_session, _jobs(20), copy, True)               # the fix
    _consistent(copy, 20)
    info = json.loads(next(copy.glob("runinfo_resume_*.json")).read_text())
    assert sorted(Path(p).name for p in info["removed_empty_tmp_dirs"]) == empty
    assert info["quarantined"] == [] and not list(copy.glob("quarantine_*"))
    assert json.loads((copy / "finished.json").read_text())["rows"] == 20


def test_v3_still_quarantines_files_and_removes_only_empty_dirs(tmp_path):
    rdir, empty = _rebooted_run(tmp_path)
    keep = rdir / "tmp" / empty[0]
    (keep / "partial.npz").write_bytes(b"y")                     # a leftover file: quarantined, not deleted
    (rdir / "tmp" / empty[1] / "nested").mkdir()                 # nested empty dirs: removed
    _run(sv3.run_session, _jobs(20), rdir, True)
    _consistent(rdir, 20)
    info = json.loads(next(rdir.glob("runinfo_resume_*.json")).read_text())
    assert f"tmp/{empty[0]}" not in info["removed_empty_tmp_dirs"]
    assert {f"tmp/{empty[1]}", f"tmp/{empty[1]}/nested"} <= set(info["removed_empty_tmp_dirs"])
    q = list(rdir.glob("quarantine_*"))
    assert len(q) == 1 and (q[0] / "tmp" / empty[0] / "partial.npz").read_bytes() == b"y"


def test_v3_is_v2_when_nothing_is_left_behind(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(rk.run_session, _jobs(10), a, False)
    _run(sv3.run_session, _jobs(10), b, False)
    assert [r["fit_id"] for r in _rows(a)] and sorted(r["fit_id"] for r in _rows(a)) == sorted(
        r["fit_id"] for r in _rows(b))
    assert json.loads(next(b.glob("runinfo.json")).read_text())["removed_empty_tmp_dirs"] == []
    with pytest.raises(rk.rm.Stop, match="use --resume"):     # unchanged refusal
        _run(sv3.run_session, _jobs(10), b, False)


V3 = Path(__file__).resolve().parents[2] / "expfam/results/formal_r2k_r3k_20261211/protocol_v3/protocol.json"


@pytest.mark.skipif(not V3.exists(), reason="protocol_v3 not frozen yet")
def test_frozen_protocol_v3_verifies_and_keeps_v2_conditions():
    import run_formal_r2k_r3k_v3 as v3
    p3 = json.loads(V3.read_text())
    p2 = json.loads((rk.PDIR / "protocol.json").read_text())
    assert rk.verify_frozen(p3, v3.PDIR) == [] and rk.verify_frozen(p2, rk.PDIR) == []
    same = ["manifest_sha256", "expected_new_fits", "num_iter", "snapshots", "criteria", "candidate_rule",
            "analysis_plan", "n_list", "d_list", "modes", "k_true", "reps", "inits", "y_calibration", "tie_tol",
            "analysis_code_sha256_lf", "support_files_sha256_lf", "limits"]
    assert {k: p3[k] for k in same} == {k: p2[k] for k in same}
    assert set(p2["code_sha256_lf"].items()) < set(p3["code_sha256_lf"].items())
    assert p3["supersedes"]["sha256"] == rk.rm.sha256_file(rk.PDIR / "protocol.json")
