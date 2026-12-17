"""Verify this backup (read-only).

Usage (from anywhere):
  python verify_backup.py <backup_root>              # re-hash every copy against SHA256SUMS.txt / MANIFEST.csv
  python verify_backup.py <backup_root> --sources    # also re-hash the original files in D:/tento/<worktree>/
On an external medium only the first form is meaningful. Exit status 0 = everything matched.
"""
import csv, hashlib, os, sys, collections

root = sys.argv[1]
check_src = '--sources' in sys.argv[2:]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


rows = list(csv.DictReader(open(os.path.join(root, 'MANIFEST.csv'), encoding='utf-8')))
sums = {}
for line in open(os.path.join(root, 'SHA256SUMS.txt'), encoding='utf-8'):
    h, p = line.rstrip('\n').split('  ', 1)
    sums[p] = h
bad, missing, src_bad = [], [], []
per = collections.Counter()
for r in rows:
    p = f"data/{r['worktree']}/{r['path']}"
    f = os.path.join(root, p)
    per[r['worktree']] += 1
    if not os.path.exists(f):
        missing.append(p)
        continue
    h = sha(f)
    if h != r['sha256_copy'] or h != sums.get(p) or r['sha256_copy'] != r['sha256_source'] or os.path.getsize(f) != int(r['bytes']):
        bad.append(p)
    if check_src:
        s = os.path.join('D:/tento', r['worktree'], r['path'])
        if not os.path.exists(s) or sha(s) != r['sha256_source']:
            src_bad.append(s)
extra = [p for p in sums if p not in {f"data/{r['worktree']}/{r['path']}" for r in rows}]
empties = list(csv.DictReader(open(os.path.join(root, 'EMPTY_DIRS.csv'), encoding='utf-8')))
empty_missing = [e for e in empties if not os.path.isdir(os.path.join(root, 'data', e['worktree'], e['path']))]
print('files', len(rows), 'bytes', sum(int(r['bytes']) for r in rows))
for k, v in sorted(per.items()):
    print(f'  {k}: {v}')
print('hash/size mismatch', len(bad), 'missing', len(missing), 'extra in SHA256SUMS', len(extra),
      'empty dirs', len(empties), 'empty dirs missing', len(empty_missing))
if check_src:
    print('source changed or missing', len(src_bad))
for x in (bad + missing + extra + src_bad)[:20]:
    print('  !', x)
sys.exit(1 if (bad or missing or extra or empty_missing or src_bad) else 0)
