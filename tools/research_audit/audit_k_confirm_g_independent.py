"""Independent audit of confirmation experiment G.

Standard library only for every recount: it does NOT import the runner, the analysis or the
statistics module. Only the optional re-execution (--repro N) calls the runner's job function.

Checks
  B1 manifest regenerated from the protocol formulas == fit set of per_fit.csv / fits.jsonl
  B2 seed roles disjoint; main / pilot disjoint; A-a / A-b pairing (same seeds) and nothing else
  B3 every fit recorded exactly once; status vocabulary; FAILED fits have no C_Lap
  B4 NPZ re-hash (optional --rehash) == recorded sha256
  B5 C_Q = -2 Q_strict + num_params ln n; C_Lap v2 = -2[phi + nK/2 ln 2pi - logdet/2] + d_K ln n
  B6 within a dataset all fits saw the same data (x_hash, y_hash)
  B7 selections recomputed == selection_by_dataset.csv
  B8 2x2 tables, exact one-sided McNemar, Holm, Newcombe-10 CI, Clopper-Pearson == analysis
  B9 git order: analysis and audit scripts committed before the run started (optional)
  B10 --repro N: N fits re-executed, C_Q / C_Lap digest / NPZ sha256 bitwise equal
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

LN2PI = math.log(2 * math.pi)
Z = 1.959963984540054


# ------------------------------------------------------------------ own statistics
def p_mcnemar(b, c):
    m = b + c
    if m == 0:
        return 1.0
    return float(Fraction(sum(math.comb(m, i) for i in range(b, m + 1)), 2 ** m))


def holm_own(p: dict, alpha=0.05):
    items = sorted(p.items(), key=lambda kv: (kv[1], kv[0]))
    rej, adj, mx = {}, {}, 0.0
    alive = True
    for i, (k, v) in enumerate(items):
        thr = alpha / (len(items) - i)
        alive = alive and v <= thr
        rej[k] = alive
        mx = max(mx, min(1.0, v * (len(items) - i)))
        adj[k] = mx
    return rej, adj


def wilson_own(x, n):
    p = x / n
    a = 2 * n * p + Z * Z
    b = Z * math.sqrt(Z * Z + 4 * n * p * (1 - p))
    den = 2 * (n + Z * Z)
    return max(0.0, (a - b) / den), min(1.0, (a + b) / den)


def newcombe_own(a, b, c, d):
    n = a + b + c + d
    x1, x2 = a + b, a + c
    p1, p2 = x1 / n, x2 / n
    l1, u1 = wilson_own(x1, n)
    l2, u2 = wilson_own(x2, n)
    prod = (a + b) * (c + d) * (a + c) * (b + d)
    r = 0.0 if prod == 0 else (a * d - b * c) / math.sqrt(prod)
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * r * (p1 - l1) * (u2 - p2)))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * r * (u1 - p1) * (p2 - l2)))
    return p1 - p2, max(-1.0, p1 - p2 - dl), min(1.0, p1 - p2 + du)


def wilson_cc_own(x, n):
    p = x / n
    z2 = Z * Z
    lo = 0.0 if x == 0 else (2 * n * p + z2 - 1 - Z * math.sqrt(z2 - 2 - 1 / n + 4 * p * (n * (1 - p) + 1))) / (2 * (n + z2))
    hi = 1.0 if x == n else (2 * n * p + z2 + 1 + Z * math.sqrt(z2 + 2 - 1 / n + 4 * p * (n * (1 - p) - 1))) / (2 * (n + z2))
    return max(0.0, lo), min(1.0, hi)


def newcombe_cc_own(a, b, c, d):
    n = a + b + c + d
    x1, x2 = a + b, a + c
    p1, p2 = x1 / n, x2 / n
    l1, u1 = wilson_cc_own(x1, n)
    l2, u2 = wilson_cc_own(x2, n)
    prod = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    if prod == 0:
        r = 0.0
    elif num > 0:
        r = max(num - n / 2, 0) / math.sqrt(prod)
    else:
        r = num / math.sqrt(prod)
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * r * (p1 - l1) * (u2 - p2)))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * r * (u1 - p1) * (p2 - l2)))
    return p1 - p2, max(-1.0, p1 - p2 - dl), min(1.0, p1 - p2 + du)


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def cp_own(x, n, conf=0.95):
    a = (1 - conf) / 2

    def bis(f, lo=0.0, hi=1.0):
        for _ in range(200):
            mid = (lo + hi) / 2
            if f(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2
    lo = 0.0 if x == 0 else bis(lambda q: 1 - binom_cdf(x - 1, n, q) >= a)
    hi = 1.0 if x == n else bis(lambda q: binom_cdf(x, n, q) <= a)
    return lo, hi


# ------------------------------------------------------------------ own manifest / selection
def own_manifest(proto, phase):
    s, des = proto["seeds"], proto["design"]
    reps = range(des["replicates_per_cell"]) if phase == "main" else proto["pilot"]["reps"]
    ks = des["k_candidates"] if phase == "main" else proto["pilot"]["k_candidates"]
    out = {}
    pre = "G" if phase == "main" else "GP"
    for c in des["cells"]:
        for rep in reps:
            ds = (int(s["data_seed_base"]) + int(s["phase_offset"][phase])
                  + 100000 * int(s["series_index"][c["series"]]) + 1000 * int(c["k_true"]) + int(rep))
            for k in ks:
                for t in range(des["n_inits"]):
                    fid = f"{pre}-{c['series']}-{c['regime']}-KT{c['k_true']}-r{rep}-k{k:02d}-t{t}"
                    out[fid] = (ds, 10 * ds + t, 10 * ds + 5 + t, c["cell"])
    return out


def own_select(rs, val, stat, ks, ni):
    by = defaultdict(dict)
    for r in rs:
        by[int(r["k"])][int(r["t"])] = r
    try:
        if any(len(by[k]) != ni for k in ks):
            return None
        vals = {k: [float(by[k][t][val]) for t in range(ni)] for k in ks}
        if any(by[k][t][stat] != "OK" for k in ks for t in range(ni)):
            return None
    except (KeyError, ValueError):
        return None
    if any(not math.isfinite(v) for vs in vals.values() for v in vs):
        return None
    mean = {k: sum(v) / ni for k, v in vals.items()}
    m = min(mean.values())
    return min(k for k in ks if mean[k] <= m + 1e-9)


def git_time(root, rel):
    out = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%ct", "--", rel],
                         capture_output=True, text=True).stdout.strip()
    return int(out) if out else None


def gate_own(r):
    """Independent re-statement of the technical stop gates (truth values, not identity)."""
    def false(v):
        return v is not None and str(v) not in ("True", "true", "1") and not (v is True)
    prog = ("ImportError", "ModuleNotFoundError", "NameError", "AttributeError", "TypeError",
            "KeyError", "SyntaxError", "IndentationError")
    if r.get("status") == "FAILED" and str(r.get("failure_reason", "")).split(":")[0] in prog:
        return "programming error"
    if str(r.get("error") or "").split(":")[0] in prog:
        return "programming error (evaluation)"
    if r.get("data_equal") not in (None, "") and false(r.get("data_equal")):
        return "data hash"
    if r.get("G1_pass") not in (None, "") and false(r.get("G1_pass")):
        return "G1"
    return None


def audit(run: Path, ana: Path | None, proto: dict, *, rehash=False, repro=0, repo_root: Path | None = None,
          phase: str = "main"):
    res = {"phase": phase}
    rows = list(csv.DictReader(open(run / "per_fit.csv", encoding="utf-8")))
    jl = [json.loads(x) for x in (run / "fits.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    main_man = own_manifest(proto, "main")
    pil = own_manifest(proto, "pilot")
    man = main_man if phase == "main" else pil
    # B1
    res["B1_fit_set_equals_manifest"] = sorted(r["fit_id"] for r in rows) == sorted(man)
    res["B1_seeds_match"] = all((int(r["data_seed"]), int(r["init_seed"]), int(r["mc_seed"]), r["cell"]) == man[r["fit_id"]]
                                for r in rows if r["fit_id"] in man)
    # B2
    d = {v[0] for v in man.values()}
    i = {v[1] for v in man.values()}
    m = {v[2] for v in man.values()}
    res["B2_roles_disjoint"] = not (d & i or d & m or i & m)
    d, i, m = ({v[0] for v in main_man.values()}, {v[1] for v in main_man.values()},
               {v[2] for v in main_man.values()})
    allp = {x for v in pil.values() for x in v[:3]}
    res["B2_main_pilot_disjoint"] = not ((d | i | m) & allp)
    res["B3_gate_violations"] = [(r["fit_id"], gate_own(r)) for r in jl if gate_own(r)]
    owners = defaultdict(set)
    for fid, v in man.items():
        owners[v[0]].add(v[3])
    shared = {frozenset(o) for o in owners.values() if len(o) > 1}
    res["B2_only_designed_pairing"] = shared <= {frozenset({"G-A-a-9", "G-A-b-9"})}
    # B3
    ids = [r["fit_id"] for r in jl]
    res["B3_each_fit_once"] = len(ids) == len(set(ids)) == len(rows)
    res["B3_failed_have_no_clap"] = all(r.get("v2_status") in ("NOT_RUN_FIT_FAILED",)
                                        for r in rows if r["status"] != "OK")
    # B4
    if rehash:
        bad = [r["fit_id"] for r in rows if r["status"] == "OK" and hashlib.sha256(
            (run / "states" / r["state_file"]).read_bytes()).hexdigest() != r["state_sha256"]]
        res["B4_npz_rehash_mismatch"] = bad
    # B5
    n = 150
    errq, errl = 0.0, 0.0
    for r in rows:
        if r["status"] != "OK":
            continue
        cq = -2 * float(r["Q_strict"]) + int(r["num_params"]) * math.log(n)
        errq = max(errq, abs(cq - float(r["C_Q"])) / abs(cq))
        if r.get("v2_status") == "OK":
            k = int(r["k"])
            dk = k * 15 - k * (k - 1) // 2
            cl = -2 * (float(r["v2_phi"]) + n * k / 2 * LN2PI - 0.5 * float(r["v2_logdet"])) + dk * math.log(n)
            errl = max(errl, abs(cl - float(r["v2_C_Lap"])) / abs(cl))
    res["B5_CQ_max_rel_err"], res["B5_CLap_max_rel_err"] = errq, errl
    res["B5_ok"] = errq <= 1e-9 and errl <= 1e-9
    # B6
    by = defaultdict(list)
    for r in rows:
        by[r["dataset_id"]].append(r)
    res["B6_same_data_within_dataset"] = all(
        len({(r["x_hash"], r["y_hash"]) for r in rs if r["status"] == "OK"}) <= 1 for rs in by.values())
    mism = []
    if phase == "pilot":                       # no selection, no statistics on pilot data
        res["B7_B8"] = "not computed (technical pilot)"
        res["B8_stats_ok"] = True
        return _finish(res, run, jl, proto, repro, repo_root, phase, mism)
    # B7
    ks, ni = proto["design"]["k_candidates"], proto["design"]["n_inits"]
    sel = {s["dataset_id"]: s for s in csv.DictReader(open(ana / "selection_by_dataset.csv", encoding="utf-8"))}
    crit = {"Q": ("C_Q", "status"), "v2": ("v2_C_Lap", "v2_status"), "v1": ("v1_C_Lap", "v1_status")}
    mism = []
    own = {}
    for did, rs in by.items():
        kt = int(rs[0]["k_true"])
        own[did] = {"cell": rs[0]["cell"], "rep": int(rs[0]["rep"])}
        for name, (v, s_) in crit.items():
            kh = own_select(rs, v, s_, ks, ni)
            oc = "INCOMPLETE" if kh is None else "exact" if kh == kt else "under" if kh < kt else "over"
            own[did][name] = oc
            if sel.get(did, {}).get(f"outcome_{name}") != oc or str(kh if kh is not None else "") != sel[did].get(f"K_hat_{name}", ""):
                mism.append((did, name))
    res["B7_selection_mismatches"] = mism
    res["B7_n_datasets"] = len(own)
    # B8
    an = json.loads((ana / "analysis.json").read_text(encoding="utf-8"))
    fam = proto["analysis"]["primary"]["family"]
    pv, b8 = {}, []
    for c in fam:
        t = {"a": 0, "b": 0, "c": 0, "d": 0}
        for o in own.values():
            if o["cell"] != c:
                continue
            v, q = o["v2"] == "exact", o["Q"] == "exact"
            t["a" if v and q else "b" if v else "c" if q else "d"] += 1
        pv[c] = p_mcnemar(t["b"], t["c"])
        P = an["primary"][c]
        delta, lo, hi = newcombe_own(t["a"], t["b"], t["c"], t["d"])
        ci = P["diff_ci95_newcombe10"]
        b8.append(P["table"] == t and abs(P["p_one_sided"] - pv[c]) <= 1e-12
                  and abs(ci["delta"] - delta) <= 1e-12 and abs(ci["lo"] - lo) <= 1e-9 and abs(ci["hi"] - hi) <= 1e-9)
        _, lo11, hi11 = newcombe_cc_own(t["a"], t["b"], t["c"], t["d"])
        c11 = P["diff_ci95_newcombe11_cc_sensitivity"]
        b8.append(abs(c11["lo"] - lo11) <= 1e-9 and abs(c11["hi"] - hi11) <= 1e-9)
    rej, adj = holm_own(pv)
    for c in fam:
        b8.append(an["primary"][c]["reject_holm"] == rej[c] and abs(an["primary"][c]["p_holm"] - adj[c]) <= 1e-12)
    for c, cell in an["secondary"].items():
        nn = cell["n_datasets"]
        for name in crit:
            cnt = sum(o[name] == "exact" for o in own.values() if o["cell"] == c)
            lo, hi = cp_own(cnt, nn)
            got = cell[name]["exact_rate_cp95"]
            b8.append(cell[name]["exact"] == cnt and abs(got[1] - lo) <= 1e-7 and abs(got[2] - hi) <= 1e-7)
            for oc in ("under", "over", "INCOMPLETE"):
                b8.append(cell[name][oc] == sum(o[name] == oc for o in own.values() if o["cell"] == c))
    res["B8_stats_ok"] = all(b8)
    return _finish(res, run, jl, proto, repro, repo_root, phase, mism)


def _finish(res, run, jl, proto, repro, repo_root, phase, mism):
    # B9
    if repo_root is not None and phase == "main":
        ev = json.loads((run / "run_events.jsonl").read_text(encoding="utf-8").splitlines()[0])
        tt = {f: git_time(repo_root, f) for f in ("tools/research_audit/analyze_k_confirm_g.py",
                                                  "tools/research_audit/audit_k_confirm_g_independent.py")}
        res["B9_committed_before_run"] = all(v is not None and v < ev["time"] for v in tt.values())
    # B10
    if repro:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import run_k_confirm_g as runner                       # re-execution only
        tmp = run / "audit_repro"
        tmp.mkdir(exist_ok=True)
        rec = {r["fit_id"]: r for r in jl}
        pick = random.Random(7).sample(sorted(rec), min(repro, len(rec)))
        mf = {r["fit_id"]: r for r in runner.build_manifest(proto, phase)}
        ok = []
        for fid in pick:
            new = runner.real_job(dict(mf[fid], _state_dir=str(tmp)))
            ok.append(new.get("C_Q") == rec[fid].get("C_Q") and new.get("digest") == rec[fid].get("digest")
                      and new.get("state_sha256") == rec[fid].get("state_sha256"))
        res["B10_repro_bitwise"] = all(ok)
        res["B10_n"] = len(ok)
    res["PASS"] = (res["B1_fit_set_equals_manifest"] and res["B1_seeds_match"] and res["B2_roles_disjoint"]
                   and res["B2_main_pilot_disjoint"] and res["B2_only_designed_pairing"]
                   and res["B3_each_fit_once"] and res["B3_failed_have_no_clap"]
                   and not res["B3_gate_violations"]
                   and not res.get("B4_npz_rehash_mismatch") and res["B5_ok"]
                   and res["B6_same_data_within_dataset"] and not mism and res["B8_stats_ok"]
                   and res.get("B9_committed_before_run", True) and res.get("B10_repro_bitwise", True))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--analysis")
    ap.add_argument("--phase", choices=("main", "pilot"), default="main")
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rehash", action="store_true")
    ap.add_argument("--repro", type=int, default=0)
    ap.add_argument("--repo-root")
    a = ap.parse_args()
    proto = json.loads(Path(a.protocol).read_text(encoding="utf-8"))
    if a.phase == "main" and not a.analysis:
        ap.error("--analysis is required for the main phase")
    res = audit(Path(a.run), Path(a.analysis) if a.analysis else None, proto, rehash=a.rehash,
                repro=a.repro, repo_root=Path(a.repo_root) if a.repo_root else None, phase=a.phase)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
