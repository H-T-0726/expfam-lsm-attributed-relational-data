"""Obtain and verify MovieLens 100K from the official GroupLens distribution (the dataset is NOT kept in Git).

The GroupLens licence (README of ml-100k) does not allow redistribution without separate permission, so the zip
and files derived from it are not tracked.  Every researcher downloads the official file and checks its hash.

    python tools/data/fetch_movielens_100k.py            verify expfam/data/ml-100k.zip (no network)
    python tools/data/fetch_movielens_100k.py --download download from the official URL if absent, then verify

Pinned values (the file used by every experiment of this repository up to 2026-12-18):
    SHA-256 50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229
    MD5     0e33842e24a9c977be4e0107933c0723   (compare with OFFICIAL_MD5_URL by hand; not yet cross-checked
                                                 from this repository because of a local TLS problem)
A different hash means a different file: stop and do not run experiments on it.

The derived metadata file expfam/data/movielens_pilot/movielens_movies_metadata.csv (untracked as well) is rebuilt
from the zip by expfam/src/prepare_movielens_data.py; its pinned SHA-256 is checked with --check-metadata.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZIP = ROOT / "expfam" / "data" / "ml-100k.zip"
META = ROOT / "expfam" / "data" / "movielens_pilot" / "movielens_movies_metadata.csv"
OFFICIAL_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
OFFICIAL_MD5_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip.md5"
OFFICIAL_README_URL = "https://files.grouplens.org/datasets/movielens/ml-100k-README.txt"
SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
MD5 = "0e33842e24a9c977be4e0107933c0723"
META_SHA256 = "dab4b43a1aec5013cb3814d36a76190818a744cf6fd96bc3e99947b00b809efa"


def digest(p: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv: list[str]) -> int:
    if not ZIP.exists():
        if "--download" not in argv:
            print(f"missing: {ZIP}\n  download {OFFICIAL_URL} (read {OFFICIAL_README_URL} first), or rerun with --download")
            return 2
        ZIP.parent.mkdir(parents=True, exist_ok=True)
        tmp = ZIP.with_suffix(".zip.part")
        urllib.request.urlretrieve(OFFICIAL_URL, tmp)   # TLS verified by the default context
        tmp.replace(ZIP)
    sha, md5 = digest(ZIP, "sha256"), digest(ZIP, "md5")
    ok = sha == SHA256 and md5 == MD5
    print(f"{ZIP}\n  sha256 {sha} {'OK' if sha == SHA256 else 'DIFFERS'}\n  md5    {md5} {'OK' if md5 == MD5 else 'DIFFERS'}"
          f"\n  official md5: {OFFICIAL_MD5_URL}")
    if "--check-metadata" in argv:
        if META.exists():
            m = digest(META, "sha256")
            print(f"{META}\n  sha256 {m} {'OK' if m == META_SHA256 else 'DIFFERS'}")
            ok = ok and m == META_SHA256
        else:
            print(f"missing: {META} (rebuild: python expfam/src/prepare_movielens_data.py)")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
