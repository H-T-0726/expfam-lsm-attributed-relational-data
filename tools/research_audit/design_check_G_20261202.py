"""Design checks for confirmation experiment G (DRAFT protocol; read-only, no fit, no data).

1. seeds  : proposed data / init / MC seeds of every cell option (main + pilot) are internally
            disjoint and disjoint from every integer in any '*seed*' column of the existing
            result CSVs under the given trees.
2. table  : per-cell list of conditions, seeds and fit counts (conditions_G_DRAFT.csv).
3. power  : exact one-sided McNemar (sign test on discordant datasets) power, Clopper-Pearson
            interval widths and the one-sided 95 % upper bound for 0 events, for R in {10..40}.

usage: python design_check_G_20261202.py --protocol <protocol_G_DRAFT.json> --out-dir <dir>
           --roots <tree> [<tree> ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from scipy.stats import beta, binom

csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))


def cell_seeds(proto, cell, phase):
    s = proto["seeds"]
    reps = range(proto["design"]["replicates_per_cell"]) if phase == "main" else s["pilot_reps"]
    out = []
    for rep in reps:
        ds = (int(s["data_seed_base"]) + int(s["phase_offset"][phase])
              + 100_000 * int(s["series_index"][cell["series"]]) + 1_000 * int(cell["k_true"]) + int(rep))
        out.append((rep, ds, [10 * ds + t for t in range(proto["design"]["n_inits"])],
                    [10 * ds + 5 + t for t in range(proto["design"]["n_inits"])]))
    return out


# records of experiment G itself (design tables, manifests, runs) are not "existing" seeds
G_OWN_PATTERNS = ("k_confirmation_g", "k_confirm_g", "confirmation_g_")


def is_g_own(path: str) -> bool:
    low = path.replace("\\", "/").lower()
    return any(s in low for s in G_OWN_PATTERNS)


def existing_seeds(roots, exclude: Path):
    seen, files = set(), 0
    exclude = exclude.resolve()
    for root in roots:
        for p in Path(root).rglob("*.csv"):
            if any(part in (".git", "node_modules", ".venv") for part in p.parts):
                continue
            if exclude in p.resolve().parents or is_g_own(str(p)):   # G's own records
                continue
            try:
                with open(p, encoding="utf-8", errors="replace", newline="") as fh:
                    rd = csv.reader(fh)
                    head = next(rd, None)
                    idx = [i for i, h in enumerate(head or []) if "seed" in h.lower()]
                    if not idx:
                        continue
                    files += 1
                    for row in rd:
                        for i in idx:
                            v = row[i] if i < len(row) else ""
                            for tok in re.split(r"[|;, ]+", v.strip()):
                                if tok.lstrip("-").isdigit():
                                    seen.add(int(tok))
            except (OSError, csv.Error):
                continue
    return seen, files


JSON_SEED = re.compile(r'"([^"]*seed[^"]*)"\s*:\s*(-?\d+)', re.IGNORECASE)


def _seeds_from_csv_text(text: str, seen: set) -> bool:
    rd = csv.reader(text.splitlines())
    head = next(rd, None)
    idx = [i for i, h in enumerate(head or []) if "seed" in h.lower()]
    if not idx:
        return False
    for row in rd:
        for i in idx:
            v = row[i] if i < len(row) else ""
            for tok in re.split(r"[|;, ]+", v.strip()):
                if tok.lstrip("-").isdigit():
                    seen.add(int(tok))
    return True


def git_ref_seeds(repo: str):
    """Seeds in every *.csv / *.json blob reachable from any local or remote branch tip or tag
    (covers branches without a worktree). Returns ({n_refs, n_blobs, n_files_with_seeds}, set)."""
    import subprocess
    refs = subprocess.run(["git", "-C", repo, "for-each-ref", "--format=%(objectname)",
                           "refs/heads", "refs/remotes", "refs/tags"],
                          capture_output=True, text=True, check=True).stdout.split()
    blobs = {}
    for ref in sorted(set(refs)):
        ls = subprocess.run(["git", "-C", repo, "ls-tree", "-r", ref], capture_output=True,
                            text=True, encoding="utf-8", errors="replace").stdout
        for line in ls.splitlines():
            meta, _, path = line.partition(chr(9))
            parts = meta.split()
            if len(parts) == 3 and parts[1] == "blob" and path.lower().endswith((".csv", ".json"))                     and not is_g_own(path):
                blobs.setdefault(parts[2], path)
    seen, nfiles = set(), 0
    proc = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None
    for sha, path in blobs.items():
        proc.stdin.write((sha + chr(10)).encode())
        proc.stdin.flush()
        header = proc.stdout.readline().split()
        size = int(header[2])
        data = proc.stdout.read(size)
        proc.stdout.read(1)
        text = data.decode("utf-8", errors="replace")
        if path.lower().endswith(".csv"):
            nfiles += _seeds_from_csv_text(text, seen)
        else:
            found = JSON_SEED.findall(text)
            if found:
                nfiles += 1
                seen.update(int(v) for _, v in found)
    proc.stdin.close()
    proc.wait()
    return {"n_refs": len(set(refs)), "n_blobs": len(blobs), "n_files_with_seeds": nfiles}, seen


def mcnemar_power(n, p10, p01, alpha):
    pd = p10 + p01
    if pd <= 0:
        return 0.0
    q, tot = p10 / pd, 0.0
    for m in range(1, n + 1):
        c = next((c for c in range(m + 1) if float(binom.sf(c - 1, m, 0.5)) <= alpha), None)
        if c is not None:
            tot += float(binom.pmf(m, n, pd)) * float(binom.sf(c - 1, m, q))
    return float(tot)


def cp(x, n, conf=0.95):
    a = (1 - conf) / 2
    return (0.0 if x == 0 else float(beta.ppf(a, x, n - x + 1)),
            1.0 if x == n else float(beta.ppf(1 - a, x + 1, n - x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    a = ap.parse_args()
    proto = json.loads(Path(a.protocol).read_text(encoding="utf-8"))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1 + 2
    rows, sets = [], {"data": set(), "init": set(), "mc": set()}
    for cell in proto["design"].get("cells_all_options", proto["design"].get("cells")):
        for phase in ("main", "pilot"):
            for rep, ds, ini, mc in cell_seeds(proto, cell, phase):
                sets["data"].add(ds)
                sets["init"].update(ini)
                sets["mc"].update(mc)
                rows.append(dict(cell=cell["cell"], role=cell["role"], options="|".join(cell.get("options", ["core"])),
                                 series=cell["series"], regime=cell["regime"], k_true=cell["k_true"],
                                 family_x=cell["family_x"], family_y=cell["family_y"], phase=phase, rep=rep,
                                 data_seed=ds, init_seeds="|".join(map(str, ini)),
                                 mc_seeds="|".join(map(str, mc)),
                                 n_fits=proto["design"]["n_inits"] * len(
                                    proto["design"]["k_candidates"] if phase == "main"
                                    else proto["pilot"]["k_candidates"])))
    with open(out / "conditions_G_DRAFT.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ex, nfiles = existing_seeds(a.roots, out)
    allg = sets["data"] | sets["init"] | sets["mc"]
    inter = (sets["data"] & sets["init"]) | (sets["data"] & sets["mc"]) | (sets["init"] & sets["mc"])
    seed_rep = {
        "roots": a.roots, "n_csv_files_with_seed_columns": nfiles, "n_existing_seed_values": len(ex),
        "existing_range": [min(ex), max(ex)] if ex else None,
        "n_G_seeds": {k: len(v) for k, v in sets.items()},
        "G_data_range": [min(sets["data"]), max(sets["data"])],
        "G_init_mc_range": [min(sets["init"] | sets["mc"]), max(sets["init"] | sets["mc"])],
        "n_G_internal_collisions_between_roles": len(inter),
        "n_overlap_with_existing": len(allg & ex), "overlap_examples": sorted(allg & ex)[:20],
        "note": "A-a and A-b share data/init/mc seeds by design (paired regimes, as in K-exp2)"}
    seed_rep["PASS"] = seed_rep["n_G_internal_collisions_between_roles"] == 0 and seed_rep["n_overlap_with_existing"] == 0

    # 3
    alpha = proto["analysis"].get("alpha_per_test_worst_case") or proto["analysis"]["primary"]["alpha_per_test_worst_case"]
    scen = proto["analysis"]["power_scenarios"]
    power = {str(n): {s["name"]: round(mcnemar_power(n, s["p10"], s["p01"], alpha), 3) for s in scen}
             for n in (10, 20, 30, 40)}
    ci = {str(n): {"CP95_for_0.6": [round(v, 3) for v in cp(round(0.6 * n), n)],
                   "upper95_one_sided_for_0_events": round(1 - 0.05 ** (1 / n), 4)}
          for n in (10, 20, 30, 40)}
    rep = {"seeds": seed_rep, "power_one_sided_exact_mcnemar": power, "alpha_per_test": alpha,
           "scenarios": scen, "precision": ci, "PASS_seeds": seed_rep["PASS"]}
    (out / "design_check_G.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
