"""Restore, in a THROWAWAY worktree, the exact line-ending form in which frozen files were hashed.

Why: the frozen records of Laplace v2 r3, experiment G and experiment H hashed the raw bytes of the Windows working
tree (core.autocrlf=true), where some files were CRLF and some LF. Git stores LF. A fresh checkout (Linux: all LF;
Windows: all CRLF) therefore fails the runners' frozen-hash checks, and the runners refuse to start. This script
changes NO content and NO record: for each (path, recorded SHA-256) it tries the LF form and the CRLF form of the
file's current content and, if exactly one of them matches the recorded hash, writes that form to the working tree.

Hash sources (all read-only):
  - reports/*/FROZEN_SHA256*.txt              (raw bytes of protocol files)
  - code_sha256 of the r3, G and H protocols  (r3 / G: raw bytes; H: LF-normalised, so any form passes)
  - run_k_confirm_g.R3_SHA, run_laplace_v2_main.V1_SHA (raw bytes)

Default is a dry run. --apply writes, and is refused when the worktree is the primary repository checkout
(the directory containing the .git directory) or has staged changes. Changed files must never be committed.

Usage: python tools/research_audit/restore_frozen_eol_20261203.py [--apply] --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

PROTOCOLS = {  # protocol -> whether its code_sha256 is LF-normalised
    "reports/laplace_v2_design_20261202/protocol_v2_FROZEN.json": False,
    "reports/k_selection_confirmation_G_20261202/protocol_G_FROZEN.json": False,
    "reports/k_nd_sensitivity_H_20261203/protocol_H_FROZEN_r1.1.json": True,
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def lf(b: bytes) -> bytes:
    return b.replace(b"\r\n", b"\n")


def collect() -> list[tuple[str, str, str]]:
    """(path, recorded hash, source)"""
    out = []
    for f in sorted(Path("reports").glob("*/FROZEN_SHA256*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            m = re.match(r"([0-9a-f]{64})\s+(\S+)", line)
            if m:
                out.append(((f.parent / m.group(2)).as_posix(), m.group(1), f.as_posix()))
    for p, normalised in PROTOCOLS.items():
        if not Path(p).is_file():
            continue
        code = json.loads(lf(Path(p).read_bytes()).decode("utf-8")).get("code_sha256") or {}
        for f, h in code.items():
            out.append((f, h, p + (" (LF-normalised)" if normalised else "")))
    sys.path.insert(0, "tools/research_audit")
    try:
        import run_k_confirm_g as G
        out.append((G.R3_PROTOCOL, G.R3_SHA, "run_k_confirm_g.R3_SHA"))
    except Exception:  # noqa: BLE001 - older trees
        pass
    try:
        import run_laplace_v2_main as RV
        out += [(f, h, "run_laplace_v2_main.V1_SHA") for f, h in RV.V1_SHA.items()]
    except Exception:  # noqa: BLE001
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.apply:
        if Path(".git").is_dir():
            sys.exit("REFUSED: run --apply only in a throwaway `git worktree`, not in the primary checkout")
        if subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode != 0:
            sys.exit("REFUSED: staged changes present")
    rows, wanted = [], {}
    for path, h, src in collect():
        p = Path(path)
        if not p.is_file():
            rows.append({"path": path, "source": src, "status": "MISSING"})
            continue
        cur = p.read_bytes()
        base = lf(cur)
        forms = {"LF": base, "CRLF": base.replace(b"\n", b"\r\n")}
        if "(LF-normalised)" in src:
            st = "OK_ANY_FORM" if sha(base) == h else "NO_MATCH"
            rows.append({"path": path, "source": src, "status": st})
            continue
        match = [k for k, v in forms.items() if sha(v) == h]
        if not match:
            rows.append({"path": path, "source": src, "status": "NO_MATCH"})
            continue
        form = match[0]
        if wanted.get(path, form) != form:
            rows.append({"path": path, "source": src, "status": "CONFLICT", "form": form})
            continue
        wanted[path] = form
        rows.append({"path": path, "source": src, "status": "ALREADY_OK" if cur == forms[form] else f"NEEDS_{form}",
                     "form": form})
    changed = []
    if a.apply:
        for path, form in wanted.items():
            cur = Path(path).read_bytes()
            target = lf(cur) if form == "LF" else lf(cur).replace(b"\n", b"\r\n")
            if cur != target:
                Path(path).write_bytes(target)
                changed.append((path, form))
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    rep = {"apply": a.apply, "counts": counts, "changed": changed, "rows": rows,
           "head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({"head": rep["head"][:7], "apply": a.apply, "counts": counts, "changed": len(changed)}))
    bad = counts.get("NO_MATCH", 0) + counts.get("CONFLICT", 0) + counts.get("MISSING", 0)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
