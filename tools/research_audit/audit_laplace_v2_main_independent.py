"""Independent audit of the Laplace v2 MAIN evaluation (standard library only for all
aggregation; does NOT import the runner, its core or the analysis script).

Re-derives from the ORIGINAL sources (clap manifest, evaluations.csv, mixed-X per_fit and
state manifests), the runner outputs (per_state.csv, state_results.jsonl) and the analysis
outputs (selection_by_dataset.csv, analysis.json):
  A1 completeness: 7,800 rows, unique keys, per-source counts, target set == original sources
  A2 SHA-256: per_state sha == manifests; each unique state evaluated exactly once;
     npz/data flags all True; optional --rehash re-hashes every NPZ (read-only)
  A3 duplicates: rows sharing a state have identical v2 results; unique state count
  A4 v2 score formula for every v2-OK row (own d_K)
  A5 selection argmin / 2-init mean / ties (1e-9 -> smaller K) / INCOMPLETE re-computed
     and compared with selection_by_dataset.csv for Q, v1 and v2
  A6 counts (all and unique) re-computed and compared with analysis.json
  A7 v1 correspondence: v1 status, v1 C_Lap and C_Q equal the original CSV values
  A8 (optional --repro N) re-executes the first N unique states with the runner's evaluation
     function and compares the recorded digests bitwise (the only import of runner code).
Exit code 0 iff every check passes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = ROOT / "expfam/results/k_selection/k_exp2_generalization_20261125"
TIE = 1e-9


def rd(p):
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(x):
    s = str(x)
    if s.startswith("np.float64("):
        s = s[11:-1]
    try:
        return float(s)
    except ValueError:
        return float("nan")


def same(a, b):
    return (math.isnan(a) and math.isnan(b)) or a == b


def original_targets(base=BASE):
    """(source, fit_id) -> dict(sha, v1_status, v1_C, C_Q, k_true, k, t, dataset_id)."""
    out = {}
    ev = {(r["source"], r["fit_id"]): r for r in rd(base / "clap_comparison/run/evaluations.csv")}
    for m in rd(base / "clap_comparison/protocol/manifest.csv"):
        e = ev[(m["source"], m["fit_id"])]
        out[(m["source"], m["fit_id"])] = dict(
            sha=m["state_sha256"], v1_status=e["lap_status"], v1_C=num(e["C_Lap"]),
            C_Q=num(e["C_Q"]), k_true=int(m["k_true"]), k=int(m["k"]), t=int(m["t"]),
            dataset_id=m["dataset_id"])
    for src, sub in (("mixB", "mixedx_highk_20261126"), ("mixA", "mixedx_regime_a_20261201")):
        man = {r["state_file"]: r["sha256"] for r in rd(base / sub / "states_sha256_manifest.csv")}
        for r in rd(base / sub / "run/per_fit.csv"):
            if r.get("phase", "main") != "main":
                continue
            out[(src, r["fit_id"])] = dict(
                sha=man[f"run/states/{r['state_file']}"], v1_status=r["lap_status"],
                v1_C=num(r["C_Lap"]), C_Q=num(r["C_Q"]), k_true=int(r["k_true"]),
                k=int(r["k"]), t=int(r["t"]), dataset_id=r["dataset_id"])
    return out


def own_select(rs, key, ok):
    if not all(ok(r) for r in rs):
        return None
    sums, cnt = defaultdict(float), Counter()
    for r in rs:
        sums[int(r["k"])] += num(r[key])
        cnt[int(r["k"])] += 1
    if any(c != 2 for c in cnt.values()) or len(cnt) != 10:
        raise ValueError("not 10 K x 2 inits")
    means = {k: sums[k] / 2.0 for k in sums}
    lo = min(means.values())
    return min(k for k in means if means[k] <= lo + TIE)


def own_outcome(kh, kt):
    if kh is None:
        return "INCOMPLETE"
    return "exact" if kh == kt else ("under" if kh < kt else "over")


def audit(run_dir: Path, ana_dir: Path, *, originals=None, expected=None, d=15,
          rehash_roots=None, repro=0) -> dict:
    chk = {}
    rows = rd(run_dir / "per_state.csv")
    orig = originals if originals is not None else original_targets()
    exp = expected or {"main10": 6000, "conv40": 600, "mixB": 600, "mixA": 600}
    keys = [(r["source"], r["fit_id"]) for r in rows]
    chk["A1_n_rows"] = len(rows) == sum(exp.values())
    chk["A1_unique_keys"] = len(set(keys)) == len(keys)
    chk["A1_per_source"] = dict(Counter(k[0] for k in keys)) == exp
    chk["A1_target_set_equals_original"] = set(keys) == set(orig)
    # A2
    chk["A2_sha_equals_manifest"] = all(r["state_sha256"] == orig[(r["source"], r["fit_id"])]["sha"]
                                        for r in rows)
    res = [json.loads(x) for x in (run_dir / "state_results.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip()]
    shas = Counter(x["state_sha256"] for x in res)
    chk["A2_each_unique_state_once"] = (max(shas.values()) == 1
                                        and set(shas) == {r["state_sha256"] for r in rows})
    chk["A2_flags_true"] = all(x.get("npz_sha256_ok") is True and x.get("data_equal") is True
                               for x in res)
    if rehash_roots is not None:
        bad = 0
        for r in {r["state_sha256"]: r for r in rows}.values():
            p = Path(rehash_roots[r["source"]]) / r["state_rel"]
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            bad += h != r["state_sha256"]
        chk["A2_rehash_all_npz"] = bad == 0
    # A3
    grp = defaultdict(list)
    for r in rows:
        grp[r["state_sha256"]].append(r)
    fields = [k for k in rows[0] if k.startswith(("v2_", "Z_last_", "Z_mean_", "mode_"))
              and k not in ("v2_seconds", "v2_peak_traced_MB")]
    chk["A3_duplicates_identical"] = all(
        all(g[0][f_] == x[f_] for x in g[1:] for f_ in fields) for g in grp.values())
    chk["A3_n_unique_states"] = len(grp)
    # A4
    worst = 0.0
    for r in rows:
        if r["v2_status"] != "OK":
            continue
        n, k = int(r["n"]), int(r["k"])
        dk = k * d - k * (k - 1) // 2
        c = -2.0 * (num(r["v2_phi"]) + 0.5 * n * k * math.log(2 * math.pi)
                    - 0.5 * num(r["v2_logdet"])) + dk * math.log(n)
        worst = max(worst, abs(c - num(r["v2_C_Lap"])) / max(1.0, abs(c)))
    chk["A4_formula_max_rel_err"] = worst
    chk["A4_formula_ok"] = worst <= 1e-12
    # A5 / A6
    by = defaultdict(list)
    for r in rows:
        by[(r["source"], r["dataset_id"])].append(r)
    mine = {}
    for key, rs in by.items():
        kt = int(rs[0]["k_true"])
        kq = own_select(rs, "C_Q", lambda r: True)
        k1 = own_select(rs, "v1_C_Lap", lambda r: r["v1_status"] == "OK")
        k2 = own_select(rs, "v2_C_Lap", lambda r: r["v2_status"] == "OK")
        mine[key] = (kt, kq, k1, k2)
    sel = {(r["source"], r["dataset_id"]): r for r in rd(ana_dir / "selection_by_dataset.csv")}

    def kh(x):
        return None if x in ("", "None") else int(x)
    mism = [k for k, (kt, kq, k1, k2) in mine.items()
            if (kh(sel[k]["K_hat_Q"]), kh(sel[k]["K_hat_Lap_v1"]), kh(sel[k]["K_hat_Lap_v2"]))
            != (kq, k1, k2)
            or (sel[k]["outcome_Q"], sel[k]["outcome_v1"], sel[k]["outcome_v2"])
            != (own_outcome(kq, kt), own_outcome(k1, kt), own_outcome(k2, kt))]
    chk["A5_selection_mismatches"] = mism[:10]
    chk["A5_selection_ok"] = not mism and set(sel) == set(mine)
    skey = {k: hashlib.sha256("".join(sorted(r["state_sha256"] for r in rs)).encode()).hexdigest()
            for k, rs in by.items()}
    seen, uniq = set(), []
    for k in sorted(by):
        if skey[k] not in seen:
            seen.add(skey[k])
            uniq.append(k)
    ana = json.loads((ana_dir / "analysis.json").read_text(encoding="utf-8"))

    def tally(ks, idx):
        c = Counter(own_outcome(mine[k][idx], mine[k][0]) for k in ks)
        return {o: c.get(o, 0) for o in ("exact", "under", "over", "INCOMPLETE")}
    ok6 = True
    for name, ks in (("all", sorted(mine)), ("unique", uniq)):
        for crit, idx in (("Q", 1), ("v1", 2), ("v2", 3)):
            ok6 &= ana["B_selection"][name][crit] == tally(ks, idx)
        ok6 &= ana["B_selection"][name]["n"] == len(ks)
    chk["A6_counts_all_and_unique_ok"] = bool(ok6)
    chk["A6_n_datasets_all_unique"] = [len(mine), len(uniq)]
    # A7
    chk["A7_v1_correspondence"] = all(
        r["v1_status"] == orig[(r["source"], r["fit_id"])]["v1_status"]
        and same(num(r["v1_C_Lap"]), orig[(r["source"], r["fit_id"])]["v1_C"])
        and same(num(r["C_Q"]), orig[(r["source"], r["fit_id"])]["C_Q"]) for r in rows)
    # A8
    if repro:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import run_laplace_v2_main as runner          # only for re-execution
        recs = {x["state_sha256"]: x for x in res}
        jobs = sorted({r["state_sha256"]: r for r in rows}.values(),
                      key=lambda r: (r["source"], r["fit_id"]))[:repro]
        ok8 = True
        for j in jobs:
            j = dict(j, k=int(j["k"]), t=int(j["t"]), k_true=int(j["k_true"]),
                     rep=int(j["rep"]), data_seed=int(j["data_seed"]),
                     v1_C_Lap=num(j["v1_C_Lap"]), _states_root=str(rehash_roots[j["source"]]))
            ok8 &= runner.evaluate_job(j)["digest"] == recs[j["state_sha256"]]["digest"]
        chk["A8_repro_bitwise"] = bool(ok8)
    passed = all(v for k, v in chk.items() if k.endswith(("_ok", "_n_rows", "_unique_keys",
                                                           "_per_source", "_original",
                                                           "_manifest", "_once", "_true",
                                                           "_identical", "_npz",
                                                           "_correspondence", "_bitwise")))
    chk["PASS"] = bool(passed)
    return chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--states-root")
    ap.add_argument("--states-root-mixA")
    ap.add_argument("--repro", type=int, default=0)
    a = ap.parse_args()
    roots = None
    if a.states_root:
        rel = "expfam/results/k_selection/k_exp2_generalization_20261125"
        roots = {s: Path(a.states_root) / rel for s in ("main10", "conv40", "mixB")}
        roots["mixA"] = Path(a.states_root_mixA) / rel
    chk = audit(Path(a.run), Path(a.analysis), rehash_roots=roots, repro=a.repro)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(chk, indent=1, default=str), encoding="utf-8")
    print(json.dumps(chk, indent=1, default=str))
    raise SystemExit(0 if chk["PASS"] else 1)


if __name__ == "__main__":
    main()
