"""Read-only verification of every SHA256SUMS / FROZEN_SHA256 manifest, from git objects (platform independent).

For each manifest entry (recorded hash h, path p) on each git ref, the committed blob B of p is classified:

  BLOB_EXACT       sha256(B) == h                       (the bytes stored in git are the hashed bytes)
  CRLF_FORM        B contains no b"\\r", and sha256(B.replace(b"\\n", b"\\r\\n")) == h
                   (h was computed on the Windows checkout of an auto-text file: git stores LF and
                   core.autocrlf=true writes CRLF; the conversion is a bijection when B has no b"\\r",
                   so B and the hashed bytes differ only in line endings)
  GZ_CONTENT       p is not in git, p + ".gz" is, and sha256(gunzip(blob(p + ".gz"))) == h
                   (the recorded file is preserved byte-for-byte inside the committed .gz)
  MISMATCH / MISSING   anything else -- never treated as identical

With --worktree, every file in the current working tree that is listed in a manifest is also compared with its blob at
HEAD: IDENTICAL, EOL_ONLY (worktree.replace(b"\\r\\n", b"\\n") == blob, blob has no b"\\r", worktree has no lone b"\\r"),
or DIFFERENT.

Usage: python tools/research_audit/verify_frozen_manifests_20261203.py --refs <ref> [<ref> ...] [--worktree] --out <json>
Exit status 1 if any entry is MISMATCH or MISSING.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import posixpath
import re
import subprocess
import sys
from pathlib import Path

MANIFEST_RE = re.compile(r"(^|/)(SHA256SUMS(\.txt)?|FROZEN_SHA256[^/]*\.txt)$")
LINE_RE = re.compile(r"^([0-9a-f]{64})\s+\*?(\S+)")


def sh(*a) -> bytes:
    return subprocess.run(["git", *a], capture_output=True, check=True).stdout


def blob(ref: str, path: str) -> bytes | None:
    r = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def classify(ref: str, path: str, h: str) -> tuple[str, dict]:
    b = blob(ref, path)
    if b is None:
        g = blob(ref, path + ".gz")
        if g is not None:
            try:
                u = gzip.decompress(g)
            except OSError:
                return "MISMATCH", {"reason": "gz unreadable"}
            if sha(u) == h:
                return "GZ_CONTENT", {"gz_sha256": sha(g), "uncompressed_bytes": len(u),
                                      "uncompressed_has_cr": b"\r" in u}
            return "MISMATCH", {"reason": "gz content hash differs"}
        return "MISSING", {}
    if sha(b) == h:
        return "BLOB_EXACT", {}
    if b"\r" not in b and sha(b.replace(b"\n", b"\r\n")) == h:
        return "CRLF_FORM", {"blob_sha256_lf": sha(b), "lines": b.count(b"\n")}
    return "MISMATCH", {"blob_sha256": sha(b)}


def attrs(path: str) -> str:
    return sh("check-attr", "text", "eol", "--", path).decode().strip().replace("\n", "; ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", nargs="+", required=True)
    ap.add_argument("--worktree", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = {"refs": {}, "worktree": None, "autocrlf": sh("config", "--get", "core.autocrlf").decode().strip()
           if subprocess.run(["git", "config", "--get", "core.autocrlf"], capture_output=True).returncode == 0 else None}
    bad = 0
    listed = set()
    for ref in a.refs:
        files = sh("ls-tree", "-r", "--name-only", ref).decode().splitlines()
        entries = []
        for m in [f for f in files if MANIFEST_RE.search(f)]:
            base = posixpath.dirname(m)
            for line in blob(ref, m).decode("utf-8").splitlines():
                mm = LINE_RE.match(line)
                if not mm:
                    continue
                p = posixpath.normpath(posixpath.join(base, mm.group(2)))
                cls, info = classify(ref, p, mm.group(1))
                if cls == "CRLF_FORM":
                    info["gitattributes"] = attrs(p)
                entries.append({"manifest": m, "path": p, "recorded": mm.group(1), "class": cls, **info})
                listed.add(p)
        counts = {}
        for e in entries:
            counts[e["class"]] = counts.get(e["class"], 0) + 1
        bad += counts.get("MISMATCH", 0) + counts.get("MISSING", 0)
        rep["refs"][ref] = {"commit": sh("rev-parse", ref).decode().strip(), "counts": counts, "entries": entries}
        print(ref, counts)
    if a.worktree:
        wt = []
        for p in sorted(listed):
            fp = Path(p)
            b = blob("HEAD", p)
            if not fp.is_file() or b is None:
                continue
            w = fp.read_bytes()
            if w == b:
                cls = "IDENTICAL"
            elif b"\r" not in b and w.replace(b"\r\n", b"\n") == b and b"\r" not in w.replace(b"\r\n", b""):
                cls = "EOL_ONLY"
            else:
                cls = "DIFFERENT"
                bad += 1
            wt.append({"path": p, "class": cls, "worktree_sha256": sha(w), "blob_sha256": sha(b)})
        c = {}
        for e in wt:
            c[e["class"]] = c.get(e["class"], 0) + 1
        rep["worktree"] = {"counts": c, "files": wt}
        print("worktree vs HEAD", c)
    rep["PASS"] = bad == 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("PASS" if bad == 0 else f"FAIL ({bad})")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
