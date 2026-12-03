"""Independent audit of experiment H (written separately from run_k_nd_h.py / analyze_k_nd_h.py).

Selection, formulas and tallies use the standard library only. Data regeneration and the
optional re-execution need numpy and the repository generator (they cannot be done otherwise),
but the generation parameters are rebuilt here from the protocol text and the frozen K-exp2
calibration file, not taken from run_k_nd_h.gen_params.

Checks
  C1  completeness: every recorded fit is in the manifest (rebuilt here from the protocol seed
      formula), each once; conditions classified COMPLETE / PARTIAL / NOT EXECUTED
  C2  seeds and (n, d, K, t) of every record equal the rebuilt manifest; seed roles disjoint;
      base condition counted once (50 dataset ids for 5 conditions x 10)
  C3  data regeneration: x_hash / y_hash of every dataset reproduced from (n, d, seed)
  C4  NPZ SHA-256 of every OK fit (if --rehash)
  C5  C_Q = -2 Q_strict + p_K ln n with p_K = K d - K(K-1)/2; num_params equal
  C6  C_Lap v2 = -2 (phi + nK/2 ln 2 pi - 1/2 logdet) + d_K ln n
  C7  selection (2-init mean, argmin, tie -> smaller K, INCOMPLETE) recomputed and compared with
      the analysis selection.csv; outcomes and per-condition tallies compared with summary.csv
  C8  technical gates re-judged (G1, data_equal, programming exceptions)
  C9  re-execution of --repro fits: bitwise equal C_Q, C_Lap digest and NPZ SHA-256
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

# The main run executes every job with single-threaded BLAS (run_k_nd_h / run_k_confirm_g set these with
# setdefault at import). numpy is imported below (--regen) before run_k_nd_h, so the variables must be set
# here, before any numpy import; otherwise C9 re-executes with multithreaded BLAS and the C_Lap digest
# differs at the 1e-12 level (observed in the first audit, audit/audit.json, 2026-12-03).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
KEXP2_PROTOCOL = ROOT / "expfam/results/k_selection/k_exp2_generalization_20261125/protocol_v2/protocol.json"
PROG = ("ImportError", "ModuleNotFoundError", "NameError", "AttributeError", "TypeError", "KeyError",
        "SyntaxError", "IndentationError")


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def manifest(proto):
    des, s = proto["design"], proto["seeds"]
    out = {}
    for c in des["conditions"]:
        for rep in range(des["replicates_per_condition"]):
            ds = s["data_seed_base"] + s["phase_offset"]["main"] + 100000 * c["index"] + rep
            did = f"H-n{c['n']}-d{c['d']}-KT{des['k_true']}-r{rep}"
            for k in des["k_candidates"]:
                for t in range(des["n_inits"]):
                    out[f"{did}-k{k:02d}-t{t}"] = dict(cond=c["cond"], n=c["n"], d=c["d"], k=k, t=t, rep=rep,
                                                       k_true=des["k_true"], dataset_id=did, data_seed=ds,
                                                       init_seed=10 * ds + t, mc_seed=10 * ds + 5 + t)
    return out


def dk(k, d):
    return k * d - k * (k - 1) // 2


def val(r, crit):
    if r.get("status") != "OK":
        return None
    if crit == "Q":
        return fnum(r.get("C_Q"))
    st = r.get(f"{crit}_status")
    return fnum(r.get(f"{crit}_C_Lap")) if st == "OK" else None


def regen_hashes(n, d, k_true, seed):
    sys.path.insert(0, str(ROOT / "expfam/src/experimental"))
    import numpy as np
    from data_generator_canonical import generate_canonical_data
    cal = json.loads(KEXP2_PROTOCOL.read_text(encoding="utf-8"))["calibration"][f"b-K{k_true}"]
    ds = generate_canonical_data(n=n, d=d, k=k_true, seed=seed, family_x="poisson", family_y="bernoulli",
                                 f_scale=math.sqrt(0.5 * d / k_true), sigma_x_var=0.1, w0=float(cal["w0"]),
                                 w=math.sqrt(3.0 / k_true), sigma_y_sd=1.0)
    h = lambda a: hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()[:16]  # noqa: E731
    return h(ds.X), h(ds.Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--analysis")
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rehash", action="store_true")
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--repro", type=int, default=0)
    a = ap.parse_args()
    proto = json.loads(Path(a.protocol).read_text(encoding="utf-8"))
    run = Path(a.run)
    rep, fail = {}, []
    man = manifest(proto)
    recs, seen = {}, Counter()
    for ln in (run / "fits.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            seen[r["fit_id"]] += 1
            recs[r["fit_id"]] = r
    # C1
    dup = [f for f, c in seen.items() if c > 1]
    extra = [f for f in recs if f not in man]
    cond_status = {}
    for c in proto["design"]["conditions"]:
        need = [f for f, m in man.items() if m["cond"] == c["cond"]]
        have = sum(f in recs for f in need)
        cond_status[c["cond"]] = "COMPLETE" if have == len(need) else "NOT EXECUTED" if have == 0 else f"PARTIAL ({have}/{len(need)})"
    rep["C1"] = {"records": len(recs), "manifest": len(man), "duplicates": dup, "extra": extra, "condition_status": cond_status}
    if dup or extra:
        fail.append("C1")
    # C2
    bad = [f for f, r in recs.items() if f in man and any(int(r[k]) != int(man[f][k]) for k in
           ("n", "d", "k", "t", "rep", "k_true", "data_seed", "init_seed", "mc_seed"))]
    dsd = {m["data_seed"] for m in man.values()}
    ini = {m["init_seed"] for m in man.values()}
    mcs = {m["mc_seed"] for m in man.values()}
    rep["C2"] = {"seed_or_condition_mismatch": bad, "roles_disjoint": not (dsd & ini or dsd & mcs or ini & mcs),
                 "n_dataset_ids": len({m["dataset_id"] for m in man.values()})}
    if bad or not rep["C2"]["roles_disjoint"] or rep["C2"]["n_dataset_ids"] != 50:
        fail.append("C2")
    # C3
    if a.regen:
        dsets = {}
        for f, r in recs.items():
            dsets.setdefault(r["dataset_id"], r)
        mism = []
        for did, r in dsets.items():
            hx, hy = regen_hashes(int(r["n"]), int(r["d"]), int(r["k_true"]), int(r["data_seed"]))
            same = [x for x in recs.values() if x["dataset_id"] == did]
            if any(x.get("x_hash") != hx or x.get("y_hash") != hy for x in same):
                mism.append(did)
        rep["C3"] = {"datasets_checked": len(dsets), "mismatch": mism}
        if mism:
            fail.append("C3")
    # C4
    if a.rehash:
        mism = [f for f, r in recs.items() if r.get("status") == "OK" and
                hashlib.sha256((run / "states" / r["state_file"]).read_bytes()).hexdigest() != r.get("state_sha256")]
        rep["C4"] = {"checked": sum(r.get("status") == "OK" for r in recs.values()), "mismatch": mism}
        if mism:
            fail.append("C4")
    # C5 / C6
    e5, e6, np_bad = 0.0, 0.0, []
    for f, r in recs.items():
        if r.get("status") != "OK":
            continue
        n, d, k = int(r["n"]), int(r["d"]), int(r["k"])
        if int(r["num_params"]) != dk(k, d):
            np_bad.append(f)
        cq = -2 * float(r["Q_strict"]) + dk(k, d) * math.log(n)
        e5 = max(e5, abs(cq - float(r["C_Q"])) / abs(float(r["C_Q"])))
        if r.get("v2_status") == "OK":
            ell = float(r["v2_phi"]) + 0.5 * n * k * math.log(2 * math.pi) - 0.5 * float(r["v2_logdet"])
            c = -2 * ell + dk(k, d) * math.log(n)
            e6 = max(e6, abs(c - float(r["v2_C_Lap"])) / abs(float(r["v2_C_Lap"])))
    rep["C5"] = {"num_params_mismatch": np_bad, "CQ_max_rel_err": e5}
    rep["C6"] = {"CLap_v2_max_rel_err": e6}
    if np_bad or e5 > 1e-12:
        fail.append("C5")
    if e6 > 1e-10:
        fail.append("C6")
    # C7
    kt = int(proto["design"]["k_true"])
    ks = list(proto["design"]["k_candidates"])
    by = defaultdict(lambda: defaultdict(dict))
    for r in recs.values():
        by[r["dataset_id"]][int(r["k"])][int(r["t"])] = r
    mine = {}
    for did, kk in by.items():
        cond = next(iter(kk.values()))[0]["cond"]
        if cond_status[cond] != "COMPLETE":
            continue
        mine[did] = {"cond": cond}
        for crit in ("Q", "v1", "v2"):
            means = {}
            for k in ks:
                v = [val(kk[k].get(t, {}), crit) for t in (0, 1)]
                if None in v:
                    means = None
                    break
                means[k] = (v[0] + v[1]) / 2
            if means is None:
                kh = None
            else:
                b = min(means.values())
                kh = min(k for k in ks if means[k] <= b + 1e-9)
            mine[did][crit] = (kh, "INCOMPLETE" if kh is None else "exact" if kh == kt else "under" if kh < kt else "over")
    if a.analysis:
        an = Path(a.analysis)
        sel = {r["dataset_id"]: r for r in csv.DictReader(open(an / "selection.csv", encoding="utf-8"))}
        mism = []
        for did, m in mine.items():
            s = sel.get(did)
            for crit in ("Q", "v1", "v2"):
                kh = None if s is None or s[f"K_hat_{crit}"] in ("", "None") else int(s[f"K_hat_{crit}"])
                if s is None or kh != m[crit][0] or s[f"outcome_{crit}"] != m[crit][1]:
                    mism.append((did, crit))
        if set(sel) != set(mine):
            mism.append(("dataset sets differ", len(sel), len(mine)))
        summ = list(csv.DictReader(open(an / "summary.csv", encoding="utf-8")))
        lab = {"Q": "C_Q", "v1": "C_Lap v1", "v2": "C_Lap v2"}
        tmism = []
        for c, stt in cond_status.items():
            if stt != "COMPLETE":
                continue
            for crit in ("Q", "v1", "v2"):
                cnt = Counter(m[crit][1] for m in mine.values() if m["cond"] == c)
                row = next((x for x in summ if x["cond"] == c and x.get("criterion") == lab[crit]), None)
                if row is None or any(int(row[o]) != cnt.get(o, 0) for o in ("exact", "under", "over", "INCOMPLETE")):
                    tmism.append((c, crit))
        rep["C7"] = {"datasets": len(mine), "selection_mismatch": mism, "tally_mismatch": tmism,
                     "tallies": {c: {crit: dict(Counter(m[crit][1] for m in mine.values() if m["cond"] == c))
                                     for crit in ("Q", "v1", "v2")} for c in cond_status if cond_status[c] == "COMPLETE"}}
        if mism or tmism:
            fail.append("C7")
    # C8
    gates = []
    for f, r in recs.items():
        if str(r.get("failure_reason", "")).split(":")[0] in PROG or str(r.get("error", "")).split(":")[0] in PROG:
            gates.append((f, "programming exception"))
        if r.get("data_equal") is not None and not r["data_equal"]:
            gates.append((f, "data hash"))
        if r.get("G1_pass") is not None and not r["G1_pass"]:
            gates.append((f, "G1"))
    rep["C8"] = {"gate_violations": gates}
    if gates:
        fail.append("C8")
    # C9
    if a.repro:
        sys.path.insert(0, str(HERE))
        import run_k_nd_h as H
        rows = {r["fit_id"]: r for r in H.build_manifest(proto, "main")}
        pick = random.Random(20261203).sample(sorted(f for f, r in recs.items() if r.get("status") == "OK"),
                                              min(a.repro, len(recs)))
        tmp = run / "audit_repro"
        tmp.mkdir(exist_ok=True)
        res = []
        for f in pick:
            x = H.real_job(dict(rows[f], _state_dir=str(tmp)))
            res.append({"fit_id": f, "C_Q": x.get("C_Q") == recs[f].get("C_Q"),
                        "digest": x.get("digest") == recs[f].get("digest"),
                        "npz": x.get("state_sha256") == recs[f].get("state_sha256")})
        rep["C9"] = {"n": len(res), "all_bitwise": all(v["C_Q"] and v["digest"] and v["npz"] for v in res), "fits": res}
        if not rep["C9"]["all_bitwise"]:
            fail.append("C9")
    rep["failed"] = fail
    rep["PASS"] = not fail
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: (v if k != "C9" else {kk: vv for kk, vv in v.items() if kk != "fits"}) for k, v in rep.items()},
                     indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
