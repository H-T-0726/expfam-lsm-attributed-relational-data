"""Copy non-Git research files (ignored/untracked) from formal-model worktrees to this backup.
Sources are only read. Usage: python backup_copy.py <list.tsv> <backup_root>
list.tsv: <worktree name>\t<path relative to that worktree>  (from git status --ignored --untracked-files=all)"""
import csv, hashlib, os, shutil, subprocess, sys
lst, root = sys.argv[1], sys.argv[2]
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
rows, heads = [], {}
for line in open(lst, encoding='utf-8').read().splitlines():
    wt, rel = line.split('\t', 1)
    src = os.path.join('D:/tento', wt, rel)
    if wt not in heads:
        g = lambda *a: subprocess.run(['git', '-C', os.path.join('D:/tento', wt), *a], capture_output=True, text=True).stdout.strip()
        heads[wt] = (g('branch', '--show-current'), g('rev-parse', 'HEAD'))
    dst = os.path.join(root, 'data', wt, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst): raise SystemExit(f'refusing to overwrite {dst}')
    s1 = sha(src); shutil.copy2(src, dst); s2 = sha(dst)
    rows.append([wt, heads[wt][0], heads[wt][1], rel.replace('\\', '/'), os.path.getsize(dst), s1, s2, 'MATCH' if s1 == s2 else 'DIFF'])
# empty directories (Git does not keep them; e.g. run/tmp/<fit_id>/ in the Y-MISSPEC deviation record)
empt = []
for wt in heads:
    for top in ('expfam/results', 'reports'):
        for d, sub, fs in os.walk(os.path.join('D:/tento', wt, top)):
            if not sub and not fs:
                rel = os.path.relpath(d, os.path.join('D:/tento', wt)).replace('\\', '/')
                os.makedirs(os.path.join(root, 'data', wt, rel), exist_ok=True); empt.append([wt, rel])
with open(os.path.join(root, 'MANIFEST.csv'), 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['worktree', 'branch', 'head_at_copy', 'path', 'bytes', 'sha256_source', 'sha256_copy', 'result']); w.writerows(rows)
with open(os.path.join(root, 'EMPTY_DIRS.csv'), 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, lineterminator='\n'); w.writerow(['worktree', 'path']); w.writerows(empt)
with open(os.path.join(root, 'SHA256SUMS.txt'), 'w', encoding='utf-8', newline='\n') as f:
    for r in rows: f.write(f"{r[6]}  data/{r[0]}/{r[3]}\n")
print('files', len(rows), 'match', sum(r[7] == 'MATCH' for r in rows), 'bytes', sum(r[4] for r in rows), 'empty_dirs', len(empt))
