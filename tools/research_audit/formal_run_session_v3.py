"""Run session with the resume fix of 2026-12-14 (FORMAL R2-K / R3-K protocol v3 and later experiments).

Defect (found 2026-12-13 in the FORMAL DENS / BAL main run): run_formal_r2k_r3k.run_session creates run/tmp/<fit_id>/
for every submitted fit with mkdir(exist_ok=False).  After a hard stop (here an automatic Windows Update reboot) the
directories of the fits that were running stay behind EMPTY, because the worker writes its NPZ only at the end of a
fit.  On --resume, audit_run lists tmp *files* only, so _quarantine has nothing to move, returns early and never
removes the empty directories; the first resubmission of such a fit raises FileExistsError and the session stops.

Fix (this module): on --resume, before delegating to the UNCHANGED run_formal_r2k_r3k.run_session, remove the
directories under run/tmp that contain no file at any depth (deepest first).  A directory that contains a file is left
to the unchanged audit / quarantine (files are moved to quarantine_<time>/, never deleted).  The removed directories
are listed in the session runinfo ("removed_empty_tmp_dirs").  Nothing else changes: audit rules, quarantine, bounded
submission, commit order NPZ -> CSV row, stop conditions, failure rule.

run_formal_r2k_r3k.py is NOT modified: it is frozen in R2-K / R3-K protocol v2 and in FORMAL DENS / BAL.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_r2k_r3k as rk  # noqa: E402

SESSION_VERSION = "run-session-v3 (resume fix 2026-12-14)"


def empty_tmp_dirs(rdir) -> list[Path]:
    """Directories under rdir/tmp without any file at any depth, deepest first."""
    tmp = Path(rdir) / "tmp"
    if not tmp.exists():
        return []
    dirs = sorted((p for p in tmp.rglob("*") if p.is_dir()), key=lambda p: (-len(p.parts), str(p)))
    return [p for p in dirs if not any(q.is_file() for q in p.rglob("*"))]


def remove_empty_tmp_dirs(rdir) -> list[str]:
    removed = []
    for p in empty_tmp_dirs(rdir):
        if p.exists() and not any(p.iterdir()):      # children were removed first (deepest first)
            p.rmdir()
            removed.append(p.relative_to(rdir).as_posix())
    return removed


def run_session(jobs: list[dict], rdir, worker, expected_of, *, resume: bool, runinfo: dict | None = None,
                **kw) -> dict:
    """run_formal_r2k_r3k.run_session, preceded on --resume by the removal of empty tmp directories."""
    rdir = Path(rdir)
    removed = remove_empty_tmp_dirs(rdir) if resume else []
    info = dict(runinfo or {}, session_version=SESSION_VERSION, removed_empty_tmp_dirs=removed)
    if removed:
        print(f"removed {len(removed)} empty tmp directories (no file inside): {removed[:10]}", flush=True)
    return rk.run_session(jobs, rdir, worker, expected_of, resume=resume, runinfo=info, **kw)
