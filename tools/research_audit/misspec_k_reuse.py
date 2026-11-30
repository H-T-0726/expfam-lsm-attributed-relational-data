"""P0-2 MISSPEC-K: pre-registered reuse procedure S1-S4 for the existing correct-arm fits.

Reference: PR #180 r2 (712b2fa), priority_experiment_protocols.md section 2.8.

This module only IMPLEMENTS the procedure.  Running it on the real repository (data
regeneration, refits) is a separate, explicitly authorised step (Human Gate).  All
heavy operations are injected (``read_current``, ``read_ref``, ``generate_fn``,
``fit_fn``) so that tests use mocks only.

Rules (frozen in RULE; its SHA-256 is written into protocol.json at freeze time and
re-checked before a decision is written, so the rule cannot be changed after seeing
any value):

  S1 code   the 13 files in the K-exp2 protocol_v2 ``code_sha256`` AND every repository
            module they import (transitive, discovered by AST): git blob content at the
            run HEAD equals the K-exp2 start head d4e5eb9, the working-tree file is
            unmodified, and a listed file's frozen hash equals sha256 of its working-tree
            bytes or blob bytes (K-exp2 hashed CRLF working-tree bytes; blobs are LF).
            PASS iff every file passes.
  S2 env    python / numpy / BLAS threads compared with K-exp2 runinfo; platform and
            scipy recorded.  scipy is NOT recorded in K-exp2 runinfo -> UNCHECKABLE.
            S2 is recorded; per r2 the decision uses S1, S3, S4 (see DECISION_REQUIRES).
  S3 data   all 60 datasets regenerated; x_hash / y_hash equal the hashes recorded in
            K-exp2 main/per_fit.csv.  Any mismatch -> STOP (no decision is written).
  S4 refit  the 6 pre-specified fits are re-run; Q_strict and C_Q must be BIT-IDENTICAL
            (float64 bit pattern, compared with float.hex).  A numerical-tolerance match
            is recorded as a diagnostic only and never makes S4 pass.

Outcome: REUSE_ELIGIBLE iff S1, S3, S4 all PASS; otherwise RERUN_REQUIRED (the correct
arm would need 1,200 fits).  The outcome is a RULE OUTCOME, not a decision: the file
carries human_gate H-P2 = PENDING and auto_start = false, and the runner refuses to use
it without a separate human approval file.
"""
from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Callable, Iterable

SCHEMA = "misspec-k-reuse-decision-v1"

RULE = {
    "rule_version": "misspec-k-reuse-rule-v1",
    "reference_plan": "PR #180 r2 (712b2fa) section 2.8",
    "reference_commit": "d4e5eb91c264ba8f52f9488d6b0d73897b88aef4",
    "kexp2_protocol": "expfam/results/k_selection/k_exp2_generalization_20261125/protocol_v2/protocol.json",
    "kexp2_per_fit": "expfam/results/k_selection/k_exp2_generalization_20261125/main/per_fit.csv",
    "kexp2_runinfo": "expfam/results/k_selection/k_exp2_generalization_20261125/main/runinfo.json",
    "import_search_dirs": ["expfam/src/experimental", "expfam/src", "reproduction/src", "tools/research_audit"],
    "s1": "for the 13 listed files plus their transitive repository imports: git blob content at run HEAD equals reference_commit, working-tree file unmodified, and (listed files) frozen sha256 equals sha256 of the working-tree bytes or of the blob bytes; line-ending independent (core.autocrlf)",
    "s2": "python version, numpy version, blas_threads compared with kexp2_runinfo; scipy and platform recorded; scipy UNCHECKABLE (not recorded in reference)",
    "s3": "x_hash and y_hash of all 60 regenerated datasets equal the unique values in kexp2_per_fit; any mismatch or ambiguity -> STOP",
    "s4": "6 pre-specified refits; float.hex(Q_strict) and float.hex(C_Q) bit-identical to kexp2_per_fit; tolerance agreement is diagnostic only",
    "decision_requires": ["S1", "S3", "S4"],
    "outcomes": {"all_pass": "REUSE_ELIGIBLE", "otherwise": "RERUN_REQUIRED"},
    "rerun_fit_count": 1200,
    "auto_start": False,
    "human_gate": "H-P2",
}
DECISION_REQUIRES = tuple(RULE["decision_requires"])
RULE_SHA256 = hashlib.sha256(json.dumps(RULE, sort_keys=True).encode()).hexdigest()

DECISION_KEYS = ("schema", "rule", "rule_sha256", "protocol_sha256", "git_head", "created_at",
                 "steps", "rule_outcome", "rerun_fit_count_if_rerun", "auto_start", "human_gate",
                 "notes")
STEP_STATUSES = {"PASS", "FAIL", "STOP", "RECORDED"}


class ReuseStop(RuntimeError):
    """Raised when the procedure must stop without writing a decision."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ----------------------------------------------------------------------------- S1

def _module_candidates(name: str, search_dirs: Iterable[str]) -> list[str]:
    parts = name.split(".")
    out = []
    for d in search_dirs:
        out.append(f"{d}/{'/'.join(parts)}.py")
        out.append(f"{d}/{'/'.join(parts)}/__init__.py")
    return out


def import_closure(entry_files: Iterable[str], read_text: Callable[[str], str | None],
                   search_dirs: Iterable[str]) -> list[str]:
    """Repository files reachable from ``entry_files`` through import statements.
    ``read_text(path)`` returns file text or None if absent.  Stdlib / third-party
    imports are ignored because they resolve to no repository file."""
    search_dirs = list(search_dirs)
    seen: set[str] = set()
    stack = list(entry_files)
    while stack:
        path = stack.pop()
        if path in seen:
            continue
        text = read_text(path)
        if text is None:
            seen.add(path)          # recorded; S1 will FAIL on a missing file
            continue
        seen.add(path)
        tree = ast.parse(text, filename=path)
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names.append(node.module)
        for nm in names:
            for cand in _module_candidates(nm, search_dirs):
                if read_text(cand) is not None:
                    stack.append(cand)
                    break
    return sorted(seen)


def s1_code(listed: dict[str, str], read_head: Callable[[str], bytes | None],
            read_ref: Callable[[str], bytes | None], search_dirs: Iterable[str],
            read_worktree: Callable[[str], bytes | None] | None = None,
            is_clean: Callable[[str], bool] | None = None) -> dict:
    """listed: {path: frozen sha256} from the K-exp2 protocol.

    Line-ending independent (core.autocrlf=true on the run machine: working-tree files
    are CRLF, git blobs are LF, and K-exp2 froze sha256 of the WORKING-TREE bytes):
      (a) git blob content at the run HEAD == blob content at the reference commit;
      (b) the working-tree file is unmodified (is_clean);
      (c) for listed files, the frozen sha256 equals sha256 of the working-tree bytes OR of
          the blob bytes (which one matched is recorded).
    A file passes iff (a), (b) and (if listed) (c) hold."""
    read_worktree = read_worktree or read_head
    is_clean = is_clean or (lambda p: True)

    def _txt(p):
        b = read_head(p)
        return None if b is None else b.decode("utf-8")
    files = import_closure(sorted(listed), _txt, search_dirs)
    rows, ok = [], True
    for f in files:
        head, ref, wt = read_head(f), read_ref(f), read_worktree(f)
        head_h = None if head is None else sha256_bytes(head)
        ref_h = None if ref is None else sha256_bytes(ref)
        wt_h = None if wt is None else sha256_bytes(wt)
        blob_equal = head_h is not None and head_h == ref_h
        clean = bool(is_clean(f))
        frozen = listed.get(f)
        if frozen is None:
            frozen_match = "NOT_LISTED"
        elif frozen == wt_h:
            frozen_match = "WORKTREE_BYTES"
        elif frozen == head_h:
            frozen_match = "BLOB_BYTES"
        else:
            frozen_match = "NO_MATCH"
        match = blob_equal and clean and frozen_match != "NO_MATCH"
        ok &= match
        rows.append({"file": f, "in_kexp2_code_sha256": f in listed, "sha256_head_blob": head_h,
                     "sha256_reference_blob": ref_h, "sha256_worktree": wt_h, "worktree_clean": clean,
                     "sha256_frozen": frozen, "frozen_matches": frozen_match, "blob_equal": blob_equal,
                     "match": match})
    return {"status": "PASS" if ok else "FAIL", "n_files": len(files),
            "n_not_in_kexp2_list": sum(not r["in_kexp2_code_sha256"] for r in rows), "files": rows}


# ----------------------------------------------------------------------------- S2

def current_env() -> dict:
    import os
    import numpy
    import scipy
    return {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(),
            "blas_threads_env": {v: os.environ.get(v) for v in
                                 ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}


def s2_env(env: dict, ref_runinfo: dict) -> dict:
    ref_py = str(ref_runinfo.get("python", "")).split()[0]
    blas_env = env.get("blas_threads_env", {})
    blas_ok = all(str(v) == str(ref_runinfo.get("blas_threads")) for v in blas_env.values())
    checks = {
        "python": {"current": env["python"], "reference": ref_py, "match": env["python"] == ref_py},
        "numpy": {"current": env["numpy"], "reference": ref_runinfo.get("numpy"),
                  "match": env["numpy"] == ref_runinfo.get("numpy")},
        "blas_threads": {"current": blas_env, "reference": ref_runinfo.get("blas_threads"), "match": blas_ok},
        "scipy": {"current": env["scipy"], "reference": None, "match": "UNCHECKABLE_NOT_RECORDED_IN_REFERENCE"},
        "platform": {"current": env["platform"], "reference": ref_runinfo.get("platform"), "match": "RECORDED_ONLY"},
    }
    all_match = all(c["match"] is True for k, c in checks.items() if k in ("python", "numpy", "blas_threads"))
    return {"status": "RECORDED", "recorded_items_match": all_match, "checks": checks,
            "note": "per r2 the decision uses S1, S3, S4; S2 is recorded (see RULE['s2'])"}


# ----------------------------------------------------------------------------- S3

def reference_hashes(ref_rows: Iterable[dict]) -> dict:
    """{dataset_id: (x_hash, y_hash)} from K-exp2 per_fit rows; ambiguity -> STOP."""
    seen: dict[str, set] = {}
    for r in ref_rows:
        seen.setdefault(r["dataset_id"], set()).add((r["x_hash"], r["y_hash"]))
    out = {}
    for ds, s in seen.items():
        if len(s) != 1:
            raise ReuseStop(f"S3 STOP: reference hashes not unique for {ds}: {sorted(s)}")
        out[ds] = next(iter(s))
    return out


def s3_data(datasets: Iterable[tuple[str, int, int]], dataset_id: Callable, generate_fn: Callable,
            array_hash: Callable, ref: dict) -> dict:
    rows, ok = [], True
    for s, kt, rep in datasets:
        did = dataset_id(s, kt, rep)
        d = generate_fn(s, kt, rep)
        xh, yh = array_hash(d.X), array_hash(d.Y)
        r = ref.get(did)
        match = r is not None and (xh, yh) == tuple(r)
        ok &= match
        rows.append({"dataset_id": did, "x_hash": xh, "y_hash": yh,
                     "ref_x_hash": None if r is None else r[0], "ref_y_hash": None if r is None else r[1],
                     "match": match})
    res = {"status": "PASS" if ok else "STOP", "n_datasets": len(rows), "datasets": rows}
    if not ok:
        bad = [r["dataset_id"] for r in rows if not r["match"]]
        raise ReuseStop(f"S3 STOP: data hash mismatch or missing reference for {bad}")
    return res


# ----------------------------------------------------------------------------- S4

def _hex(v) -> str | None:
    try:
        return float(v).hex()
    except (TypeError, ValueError):
        return None


def s4_refit(jobs: list[dict], fit_fn: Callable[[dict], dict], ref_by_kexp2_id: dict) -> dict:
    """fit_fn(job) -> {'status', 'Q_strict', 'C_Q'} for the correct family.  Bitwise rule."""
    rows, ok = [], True
    for j in jobs:
        ref = ref_by_kexp2_id.get(j["kexp2_fit_id"])
        res = fit_fn(j)
        q_new, c_new = _hex(res.get("Q_strict")), _hex(res.get("C_Q"))
        q_ref = None if ref is None else _hex(ref.get("Q_strict"))
        c_ref = None if ref is None else _hex(ref.get("C_Q"))
        bitwise = (ref is not None and res.get("status") == "OK" and ref.get("status") == "OK"
                   and q_new is not None and q_new == q_ref and c_new is not None and c_new == c_ref)
        ok &= bitwise
        diag = None
        if c_new is not None and c_ref is not None:
            a, b = float(res["C_Q"]), float(ref["C_Q"])
            diag = {"abs_diff_C_Q": abs(a - b), "rel_diff_C_Q": abs(a - b) / max(abs(b), 1e-300)}
        rows.append({"fit_id": j["fit_id"], "kexp2_fit_id": j["kexp2_fit_id"],
                     "status_new": res.get("status"), "status_ref": None if ref is None else ref.get("status"),
                     "Q_strict_hex_new": q_new, "Q_strict_hex_ref": q_ref,
                     "C_Q_hex_new": c_new, "C_Q_hex_ref": c_ref, "bitwise_equal": bitwise,
                     "tolerance_diagnostic_not_used_for_decision": diag})
    return {"status": "PASS" if ok else "FAIL", "n_fits": len(rows), "fits": rows,
            "rule": "bitwise only; tolerance agreement never makes S4 pass"}


# ----------------------------------------------------------------------------- decision

def rule_outcome(steps: dict) -> str:
    for s in DECISION_REQUIRES:
        if steps.get(s, {}).get("status") != "PASS":
            return RULE["outcomes"]["otherwise"]
    return RULE["outcomes"]["all_pass"]


def check_rule_frozen(protocol: dict) -> None:
    if protocol.get("reuse_rule_sha256") != RULE_SHA256:
        raise ReuseStop("STOP: reuse rule differs from the frozen protocol (rule_sha256 mismatch)")


def build_decision(steps: dict, protocol_sha256: str, git_head: str, now: str | None = None) -> dict:
    for name in ("S1", "S2", "S3", "S4"):
        if name not in steps or steps[name].get("status") not in STEP_STATUSES:
            raise ReuseStop(f"STOP: step {name} missing or invalid")
    d = {
        "schema": SCHEMA, "rule": RULE, "rule_sha256": RULE_SHA256,
        "protocol_sha256": protocol_sha256, "git_head": git_head,
        "created_at": now or _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "steps": steps, "rule_outcome": rule_outcome(steps),
        "rerun_fit_count_if_rerun": RULE["rerun_fit_count"], "auto_start": False,
        "human_gate": {"id": RULE["human_gate"], "status": "PENDING",
                       "required_action": "a human writes reuse_approval.json; nothing starts automatically"},
        "notes": ["rule outcome is not an approval", "no fit of W1-W4 may exist before this file is committed"],
    }
    validate_decision(d)
    return d


def validate_decision(d: dict) -> None:
    if tuple(sorted(d)) != tuple(sorted(DECISION_KEYS)):
        raise ReuseStop(f"STOP: decision keys differ from the fixed schema: {sorted(d)}")
    if d["schema"] != SCHEMA or d["rule_sha256"] != RULE_SHA256 or d["rule"] != RULE:
        raise ReuseStop("STOP: decision schema or rule mismatch")
    if d["rule_outcome"] != rule_outcome(d["steps"]):
        raise ReuseStop("STOP: rule_outcome inconsistent with steps")
    if d["auto_start"] is not False or d["human_gate"]["status"] != "PENDING":
        raise ReuseStop("STOP: decision must not authorise anything")


def write_decision(path: Path, d: dict) -> str:
    validate_decision(d)
    text = json.dumps(d, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with open(path, "x", encoding="utf-8", newline="\n") as f:     # never overwrite
        f.write(text)
    return sha256_bytes(text.encode("utf-8"))


APPROVAL_KEYS = ("decision_sha256", "approved_outcome", "approved_by", "approval_reference", "approved_at")


def check_approval(decision_path: Path, approval: dict) -> str:
    """Return 'REUSE' or 'RERUN' if a human approval is consistent with the decision."""
    raw = Path(decision_path).read_bytes()
    d = json.loads(raw)
    validate_decision(d)
    if sorted(approval) != sorted(APPROVAL_KEYS):
        raise ReuseStop(f"STOP: approval keys must be {APPROVAL_KEYS}")
    if approval["decision_sha256"] != sha256_bytes(raw):
        raise ReuseStop("STOP: approval refers to a different decision file")
    if not str(approval["approved_by"]).strip() or not str(approval["approval_reference"]).strip():
        raise ReuseStop("STOP: approval needs approved_by and approval_reference")
    out = approval["approved_outcome"]
    if out not in ("REUSE", "RERUN"):
        raise ReuseStop("STOP: approved_outcome must be REUSE or RERUN")
    if out == "REUSE" and d["rule_outcome"] != "REUSE_ELIGIBLE":
        raise ReuseStop("STOP: REUSE cannot be approved when the rule outcome is RERUN_REQUIRED")
    return out
