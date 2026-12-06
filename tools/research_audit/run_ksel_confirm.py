"""KSEL-C runner (pre-registered K-selection confirmation, mu vs no mu).  Design: mu_x_ksel_confirm_design.py.

modes  freeze OUT | pilot OUT | execute OUT [--resume] | analyze OUT
       OUT = expfam/results/mu_x_ksel_confirm_20261206
The fit itself is run_mux_ext.fit_one (unchanged code, KSEL path: fit + C_Q + C_Lap v2 on the same state); only the
data source is this experiment's generator.  Conventions as run_mux_ext: failed fits are results (never retried),
write-once outputs, code + manifest hashes checked at execute, approval file must name the protocol SHA-256,
fit cap 488 (480 + pilot) enforced.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.linalg import orthogonal_procrustes  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mux_ext as rx  # noqa: E402

rm, kd = rx.rm, rx.kd
import mu_x_ext_design as xd  # noqa: E402
import mu_x_ksel_confirm_design as cd  # noqa: E402

ROOT = rx.ROOT
N_WORKERS = 8
OWN_CODE = rx.OWN_CODE + ["expfam/src/experimental/mu_x_ksel_confirm_design.py", "tools/research_audit/run_ksel_confirm.py"]
OLD_KSEL = ROOT / "expfam" / "results" / "mu_x_extended_20261205" / "ksel"


def _dataset(job: dict) -> dict:
    key = ("KC", job["dataset_id"])
    if key not in rx._CACHE:
        rx._CACHE.clear()
        rx._CACHE[key] = cd.generate(job["series"], int(job["k_true"]), int(job["rep"]))
    return rx._CACHE[key]


rx.dataset = _dataset          # run_mux_ext.fit_one resolves `dataset` from its module globals


def fit_job(job, state_dir, expected, num_iter=None):
    rx.dataset = _dataset      # re-assert in the worker process
    return rx.fit_one(job, state_dir, expected, num_iter=num_iter)


# ------------------------------------------------------------------------------------------------ freeze
def cmd_freeze(out: Path) -> None:
    pdir = out / "protocol"
    pdir.mkdir(parents=True, exist_ok=False)
    man = cd.manifest()
    pre, exp_h = [], {}
    for s in cd.SERIES:
        for kt in cd.K_CAND:
            for r in cd.REPS:
                d = cd.generate(s, kt, r)
                again = cd.generate(s, kt, r)
                if not np.array_equal(d["X"], again["X"]) or not np.array_equal(d["Y"], again["Y"]):
                    raise rm.Stop("generator not deterministic")
                yu = d["Y"][np.triu_indices(cd.N, 1)]
                pre.append({"dataset_id": cd.dataset_id(s, kt, r), "data_seed": cd.data_seed(s, kt, r),
                            "x_hash": kd.array_hash(d["X"]), "y_hash": kd.array_hash(d["Y"]),
                            "z_hash": kd.array_hash(d["Z"]), "y_density": float(yu.mean()),
                            "x_col_mean": [float(v) for v in d["X"].mean(0)], "mu_true": [float(v) for v in d["mu"]],
                            "x_max": float(d["X"].max())})
    by = {p["dataset_id"]: p for p in pre}
    for j in man:
        p = by[j["dataset_id"]]
        exp_h[j["fit_id"]] = {"x_hash": p["x_hash"], "y_hash": p["y_hash"]}
    rm.write_csv_new(pdir / "manifest.csv", man, list(man[0]))
    with open(pdir / "preflight.json", "x") as f:
        json.dump({"datasets": pre, "expected_hashes": exp_h}, f, indent=2)
    proto = {"experiment": "KSEL-C (mu vs no-mu K-selection confirmation)", "design_version": cd.DESIGN_VERSION,
             "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_head": rm._git("rev-parse", "HEAD"),
             "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
             "code_sha256": {p: rm.sha256_file(ROOT / p) for p in OWN_CODE},
             "data": {"generator": "mu_x_design.generate (MUX series PB / BB, non-zero true mu)",
                      "seed_base": cd.SEED_BASE, "series": cd.SERIES, "k_true": list(cd.K_CAND), "reps": cd.REPS,
                      "n": cd.N, "d": 15},
             "fits": {"k_candidates": cd.K_CAND, "arms": cd.ARMS, "inits": cd.INITS, "num_iter": cd.BUDGET,
                      "L": xd.L_MC, "numerics": "consistent", "failure_policy": "fail_fast",
                      "init_seed": "data_seed*10 + t", "mc_seed": "data_seed*10 + 5 + t",
                      "fit_function": "run_mux_ext.fit_one (KSEL path)"},
             "rules": cd.RULES, "expected_fits": cd.EXPECTED_FITS, "fit_cap_including_pilot": cd.FIT_CAP,
             "manifest_sha256": rm.manifest_sha(man), "workers": N_WORKERS}
    with open(pdir / "protocol.json", "x") as f:
        json.dump(proto, f, indent=2, sort_keys=True, default=list)
    print("protocol sha256", rm.sha256_file(pdir / "protocol.json"))


def load_protocol(out: Path) -> dict:
    proto = json.loads((out / "protocol" / "protocol.json").read_text())
    for p, h in proto["code_sha256"].items():
        if rm.sha256_file(ROOT / p) != h:
            raise rm.Stop(f"code changed since freeze: {p}")
    if rm.manifest_sha(cd.manifest()) != proto["manifest_sha256"]:
        raise rm.Stop("manifest differs from the frozen protocol")
    return proto


def n_recorded(out: Path) -> int:
    n = 0
    for p in (out / "run" / "per_fit.csv", out / "pilot" / "pilot.csv"):
        if p.exists():
            with open(p, newline="") as f:
                n += sum(1 for _ in csv.DictReader(f))
    return n


# ------------------------------------------------------------------------------------------------ pilot
PILOT_IDS = ["KCM-PB-KT7-r0-K9-A-t0", "KCM-PB-KT7-r0-K9-B-t0", "KCM-BB-KT3-r0-K2-A-t1", "KCM-BB-KT3-r0-K4-B-t1"]


def cmd_pilot(out: Path) -> None:
    """4 fits x 3 iterations: technical check only (C_Lap path, both arms, both series, both inits)."""
    pdir = out / "pilot"
    pdir.mkdir(parents=True, exist_ok=False)
    man = {j["fit_id"]: j for j in cd.manifest()}
    if n_recorded(out) + len(PILOT_IDS) > cd.FIT_CAP:
        raise rm.Stop("cap")
    with ProcessPoolExecutor(4) as ex:
        rows = [f.result() for f in [ex.submit(fit_job, dict(man[i], fit_id=i + "-pilot"), None, None, 3)
                                     for i in PILOT_IDS]]
    rm.write_csv_new(pdir / "pilot.csv", rows, rx.FIELDS)
    for r in rows:
        print(r["fit_id"], r["status"], r["failure_reason"][:80], r["C_Lap_status"], r["C_Q"][:10], r["C_Lap"][:10],
              r["runtime_s"], r["C_Lap_seconds"])


# ------------------------------------------------------------------------------------------------ execute
def cmd_execute(out: Path, resume: bool) -> None:
    proto = load_protocol(out)
    sha = rm.sha256_file(out / "protocol" / "protocol.json")
    appr = out / "protocol" / "APPROVED_BY_RESEARCHER.txt"
    if not appr.exists() or sha not in appr.read_text(encoding="utf-8"):
        raise rm.Stop("Human Gate: protocol not approved")
    rdir = out / "run"
    rdir.mkdir(exist_ok=True)
    expected = json.loads((out / "protocol" / "preflight.json").read_text())["expected_hashes"]
    csv_path = rdir / "per_fit.csv"
    done = set()
    if csv_path.exists():
        if not resume:
            raise rm.Stop("per_fit.csv exists; use --resume")
        with open(csv_path, newline="") as f:
            done = {r["fit_id"] for r in csv.DictReader(f)}
    todo = sorted([j for j in cd.manifest() if j["fit_id"] not in done], key=lambda j: -int(j["k"]))
    if n_recorded(out) + len(todo) > cd.FIT_CAP:
        raise rm.Stop(f"fit cap {cd.FIT_CAP}")
    if not (rdir / "runinfo.json").exists():
        with open(rdir / "runinfo.json", "x") as f:
            json.dump({"protocol_sha256": sha, "git_head": rm._git("rev-parse", "HEAD"),
                       "git_dirty": rm._git("status", "--porcelain", "--", *OWN_CODE),
                       "code_sha256": proto["code_sha256"], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "python": sys.version, "numpy": np.__version__, "workers": N_WORKERS}, f, indent=2)
    print(f"{len(done)} recorded, {len(todo)} to run", flush=True)
    (rdir / "states").mkdir(exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f, ProcessPoolExecutor(N_WORKERS) as ex:
        w = csv.DictWriter(f, fieldnames=rx.FIELDS, lineterminator="\n", extrasaction="ignore")
        if new:
            w.writeheader()
        futs = {ex.submit(fit_job, j, str(rdir / "states"), expected[j["fit_id"]]): j for j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            row = fu.result()
            w.writerow(row)
            f.flush()
            print(f"[{i}/{len(todo)}] {row['fit_id']} {row['status']} {row['runtime_s']}s C_Lap={row['C_Lap_status']} "
                  f"{row['failure_reason'][:80]}", flush=True)
            if row["status"] == "STOP_DATA_HASH":
                raise rm.Stop(row["fit_id"])
    with open(rdir / "finished.json", "x") as f:
        json.dump({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f)


# ------------------------------------------------------------------------------------------------ analyze
def argmin_small(vals: dict) -> int:
    best = min(vals.values())
    return min(k for k, v in vals.items() if v <= best + cd.TIE_TOL)


def outcome(kh, kt):
    return "correct" if kh == kt else ("under" if kh < kt else "over")


def clopper(x, n):
    lo = 0.0 if x == 0 else float(stats.beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(stats.beta.ppf(0.975, x + 1, n - x))
    return lo, hi


def selections(rows):
    """(dataset, arm, crit) -> dict(primary K_hat / outcome, per-init K_hat, min-over-init K_hat, curves)."""
    g = defaultdict(dict)
    for r in rows:
        g[(r["dataset_id"], r["arm"])][(int(r["k"]), int(r["t"]))] = r
    out = {}
    for (did, arm), fits in g.items():
        kt = int(next(iter(fits.values()))["k_true"])
        cands = cd.K_CAND[kt]
        for crit in ("C_Q", "C_Lap"):
            def val(r):
                if r["status"] != "OK" or r.get(crit, "") == "":
                    return None
                if crit == "C_Lap" and r["C_Lap_status"] != "OK":
                    return None
                return float(r[crit])
            v = {(k, t): val(fits[(k, t)]) if (k, t) in fits else None for k in cands for t in cd.INITS}
            rec = {"dataset_id": did, "arm": arm, "criterion": crit, "k_true": kt,
                   "series": next(iter(fits.values()))["series"]}
            if any(x is None for x in v.values()):
                rec.update(K_hat="", outcome="INCOMPLETE")
            else:
                mean = {k: (v[(k, 0)] + v[(k, 1)]) / 2 for k in cands}
                mn = {k: min(v[(k, 0)], v[(k, 1)]) for k in cands}
                kh = argmin_small(mean)
                rec.update(K_hat=kh, outcome=outcome(kh, kt), K_hat_min_over_inits=argmin_small(mn),
                           K_hat_t0=argmin_small({k: v[(k, 0)] for k in cands}),
                           K_hat_t1=argmin_small({k: v[(k, 1)] for k in cands}),
                           **{f"mean_K{k}": mean[k] for k in cands},
                           **{f"init_gap_K{k}": abs(v[(k, 0)] - v[(k, 1)]) for k in cands})
            out[(did, arm, crit)] = rec
    return out


def mcnemar(sel, crit, dids):
    b = c = 0
    for did in dids:
        a_, b_ = sel[(did, "A", crit)]["outcome"], sel[(did, "B", crit)]["outcome"]
        if a_ == "over" and b_ != "over":
            b += 1
        elif b_ == "over" and a_ != "over":
            c += 1
    p = float(stats.binomtest(b, b + c, 0.5, alternative="greater").pvalue) if b + c else 1.0
    return b, c, p


def mechanism(rows, out_dir_states, truth):
    rec = []
    for r in rows:
        if r["status"] != "OK":
            continue
        s = np.load(out_dir_states / r["state_file"])
        Zm = s["Z_samples"].mean(axis=2)
        F, mu = np.asarray(s["F"]), np.asarray(s["mu"])
        zbar = Zm.mean(0)
        share = float(zbar @ zbar / np.mean(np.sum(Zm * Zm, 1)))
        mu_eff = F @ zbar + (mu if r["arm"] == "B" else 0.0)
        mt = truth[r["dataset_id"]]
        rec.append(dict(fit_id=r["fit_id"], dataset_id=r["dataset_id"], series=r["series"], k_true=r["k_true"],
                        k=r["k"], arm=r["arm"], t=r["t"], offset_share=share, zbar_norm=float(np.linalg.norm(zbar)),
                        Fzbar_rms=float(np.sqrt(np.mean((F @ zbar) ** 2))),
                        mu_eff_corr=float(np.corrcoef(mu_eff, mt)[0, 1]),
                        mu_eff_rmse=float(np.sqrt(np.mean((mu_eff - mt) ** 2))),
                        mu_true_rms=float(np.sqrt(np.mean(mt ** 2)))))
    return rec


def paired_ab(rows, metric, sel_fn):
    v = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if sel_fn(r) and r["status"] == "OK" and r.get(metric, "") != "":
            v[r["dataset_id"]][r["arm"]].append(float(r[metric]))
    D = np.array([np.mean(x["A"]) - np.mean(x["B"]) for x in v.values() if x["A"] and x["B"]])
    if len(D) < 2:
        return {"n": len(D)}
    bm = np.random.default_rng(20_261_206).choice(D, (10_000, len(D))).mean(1)
    h = stats.t.ppf(0.975, len(D) - 1) * D.std(ddof=1) / math.sqrt(len(D))
    return {"n": len(D), "mean_A_minus_B": float(D.mean()), "median": float(np.median(D)),
            "n_B_better": int((D > 0).sum()), "boot95": [float(np.quantile(bm, .025)), float(np.quantile(bm, .975))],
            "t95": [float(D.mean() - h), float(D.mean() + h)]}


def cmd_analyze(out: Path) -> None:
    load_protocol(out)
    adir = out / "analysis"
    adir.mkdir(exist_ok=False)
    rows = rx.read_csv(out / "run" / "per_fit.csv")
    nfail = sum(r["status"] != "OK" for r in rows)
    sel = selections(rows)
    srows = sorted(sel.values(), key=lambda x: (x["criterion"], x["dataset_id"], x["arm"]))
    rm.write_csv_new(adir / "selection.csv", srows, list(dict.fromkeys(k for x in srows for k in x)))
    dids = sorted({r["dataset_id"] for r in rows})
    # tallies
    tally = []
    for crit in ("C_Q", "C_Lap"):
        for arm in cd.ARMS:
            for s in list(cd.SERIES) + ["all"]:
                for kt in list(cd.K_CAND) + ["all"]:
                    xs = [x for x in sel.values() if x["criterion"] == crit and x["arm"] == arm
                          and (s == "all" or x["series"] == s) and (kt == "all" or x["k_true"] == kt)]
                    rec = dict(criterion=crit, arm=arm, series=s, k_true=kt, n=len(xs))
                    for o in ("correct", "under", "over", "INCOMPLETE"):
                        c = sum(x["outcome"] == o for x in xs)
                        rec[o] = c
                        if o != "INCOMPLETE":
                            rec[f"{o}_cp95"] = "[%.3f, %.3f]" % clopper(c, len(xs))
                    tally.append(rec)
    rm.write_csv_new(adir / "selection_tally.csv", tally, list(tally[0]))
    # confirmatory
    conf = {}
    for crit in ("C_Q", "C_Lap"):
        b, c, p = mcnemar(sel, crit, dids)
        conf[crit] = {"b_A_over_only": b, "c_B_over_only": c, "p_one_sided": p}
    ps = sorted(conf, key=lambda k: conf[k]["p_one_sided"])
    for i, k in enumerate(ps):
        conf[k]["p_holm"] = min(1.0, max(conf[kk]["p_one_sided"] * (len(ps) - j) for j, kk in enumerate(ps[:i + 1])))
        conf[k]["reject_H0_holm_0.05"] = conf[k]["p_holm"] < 0.05
    conf["interpretable"] = nfail <= 0.1 * len(rows)
    conf["failed_fits"] = nfail
    # paired change of K_hat, sensitivity
    change = []
    for crit in ("C_Q", "C_Lap"):
        for did in dids:
            a, b = sel[(did, "A", crit)], sel[(did, "B", crit)]
            change.append(dict(criterion=crit, dataset_id=did, k_true=a["k_true"], K_hat_A=a["K_hat"], K_hat_B=b["K_hat"],
                               changed=a["K_hat"] != b["K_hat"], A_min_rule=a.get("K_hat_min_over_inits", ""),
                               B_min_rule=b.get("K_hat_min_over_inits", ""), A_t0=a.get("K_hat_t0", ""),
                               A_t1=a.get("K_hat_t1", ""), B_t0=b.get("K_hat_t0", ""), B_t1=b.get("K_hat_t1", "")))
    rm.write_csv_new(adir / "k_hat_A_vs_B.csv", change, list(change[0]))
    sens = {}
    for crit in ("C_Q", "C_Lap"):
        for arm in cd.ARMS:
            xs = [x for x in sel.values() if x["criterion"] == crit and x["arm"] == arm and x["outcome"] != "INCOMPLETE"]
            sens[f"{crit} {arm}"] = {rule: {o: sum(outcome(x[key], x["k_true"]) == o for x in xs)
                                            for o in ("correct", "under", "over")}
                                     for rule, key in (("mean (primary)", "K_hat"), ("min over inits",
                                                       "K_hat_min_over_inits"), ("init 0", "K_hat_t0"),
                                                       ("init 1", "K_hat_t1"))}
    # RMSE at K_TRUE, mu_hat
    tk = [r for r in rows if r["k"] == r["k_true"]]
    rmse = {f"{s} K{kt}": paired_ab(tk, "rmse_c_mean", lambda r, s=s, kt=kt: r["series"] == s and int(r["k_true"]) == kt)
            for s in cd.SERIES for kt in cd.K_CAND}
    rmse.update({f"{s} pooled": paired_ab(tk, "rmse_c_mean", lambda r, s=s: r["series"] == s) for s in cd.SERIES})
    mu_rmse = {f"{s} K{kt}": float(np.mean([float(r["mu_rmse_all"]) for r in tk if r["arm"] == "B" and r["series"] == s
                                            and int(r["k_true"]) == kt and r["status"] == "OK"]))
               for s in cd.SERIES for kt in cd.K_CAND}
    # Q and numerics
    qd = rx.qdiag([dict(r, arm=f"{r['arm']}-K{r['k']}", family_y=r["series"]) for r in rows])
    rm.write_csv_new(adir / "q_and_numerics.csv", qd, list(qd[0]))
    # mechanism probe
    pre = json.loads((out / "protocol" / "preflight.json").read_text())["datasets"]
    truth = {p["dataset_id"]: np.array(p["mu_true"]) for p in pre}
    mech = mechanism(rows, out / "run" / "states", truth)
    rm.write_csv_new(adir / "mechanism_probe_per_fit.csv", mech, list(mech[0]))
    kh = {(x["dataset_id"], x["arm"]): x["K_hat"] for x in sel.values() if x["criterion"] == "C_Lap"}
    msum = []
    for at in ("K_TRUE", "selected (C_Lap)"):
        for arm in cd.ARMS:
            for s in cd.SERIES:
                xs = [m for m in mech if m["arm"] == arm and m["series"] == s and
                      ((at == "K_TRUE" and m["k"] == m["k_true"]) or
                       (at != "K_TRUE" and str(kh.get((m["dataset_id"], arm))) == m["k"]))]
                if xs:
                    msum.append(dict(at=at, arm=arm, series=s, n_fits=len(xs),
                                     offset_share_median=float(np.median([m["offset_share"] for m in xs])),
                                     Fzbar_rms_median=float(np.median([m["Fzbar_rms"] for m in xs])),
                                     mu_eff_corr_median=float(np.median([m["mu_eff_corr"] for m in xs])),
                                     mu_eff_rmse_median=float(np.median([m["mu_eff_rmse"] for m in xs])),
                                     mu_true_rms=float(np.median([m["mu_true_rms"] for m in xs]))))
    rm.write_csv_new(adir / "mechanism_probe_summary.csv", msum, list(msum[0]))
    # exploratory KSEL side by side
    old = {}
    if (OLD_KSEL / "analysis" / "selection_tally.csv").exists():
        for x in rx.read_csv(OLD_KSEL / "analysis" / "selection_tally.csv"):
            key = f"{x['criterion']} {x['arm']}"
            o = old.setdefault(key, {"n": 0, "correct": 0, "under": 0, "over": 0})
            for k in o:
                o[k] += int(x[k])
    summary = {"rows": len(rows), "expected": cd.EXPECTED_FITS, "failed": nfail, "confirmatory": conf,
               "start_rule_sensitivity": sens, "rmse_at_k_true_A_minus_B": rmse, "mu_hat_rmse_B_at_k_true": mu_rmse,
               "exploratory_ksel_8_datasets_1_init": old,
               "mstep_q_decreases_total": sum(int(r["mstep_q_decreases"] or 0) for r in rows if r["status"] == "OK"),
               "c_lap_not_ok": sum(r["C_Lap_status"] != "OK" for r in rows if r["status"] == "OK"),
               "git_head": rm._git("rev-parse", "HEAD")}
    with open(adir / "summary.json", "x") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps({k: summary[k] for k in ("rows", "failed", "confirmatory", "c_lap_not_ok",
                                              "mstep_q_decreases_total")}, indent=1, default=str))
    for t in tally:
        if t["series"] == "all" and t["k_true"] == "all":
            print(t["criterion"], t["arm"], {o: t[o] for o in ("correct", "under", "over", "INCOMPLETE")})


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    {"freeze": lambda: cmd_freeze(out), "pilot": lambda: cmd_pilot(out),
     "execute": lambda: cmd_execute(out, "--resume" in sys.argv), "analyze": lambda: cmd_analyze(out)}[mode]()
