"""Pre-specified analysis for P0-2 MISSPEC-K (written before any fit exists; fake-data tested).

Reference: PR #180 r2 (712b2fa) priority_experiment_protocols.md 2.5 / 2.9.

Unit        independent generated dataset (series x K_TRUE x rep); 10 per arm x K_TRUE.
            Inits are NOT independent replicates; per-init results are a separate,
            secondary table (selection_per_init.csv).
Selection   C_Q_bar(K) = unweighted mean of C_Q over the 2 inits; selected K =
            argmin over ALL candidates K = 1..10 (global argmin); ties within 1e-9 ->
            smallest K.  All 20 fits of a dataset are required.
Incomplete  any needed fit FAILED or missing -> INCOMPLETE, with the missing / failed
            (K, t) listed.  No imputation.  Denominators stay 10.
Estimand    Delta K = K_hat(arm) - K_hat(correct fit, same dataset).  Under
            misspecification there is no correct K; agreement with K_TRUE is reported
            as a DESCRIPTION only (column names say so).
Margins     G = C_Q_bar(K_TRUE-1) - C_Q_bar(K_TRUE), G+ = C_Q_bar(K_TRUE+1) - C_Q_bar(K_TRUE),
            M = min_{K != K_TRUE} C_Q_bar(K) - C_Q_bar(K_TRUE)  (selection is K_TRUE iff M > 0).
            For a misspecified fit these are descriptions of where C_Q puts K_TRUE, not
            success measures.
2 Delta l   exact identity of the implementation (13 ch. section 4.2):
            C_Q(K) - C_Q(K-1) = -2 Delta l + n (1 + ln 2 pi) + (d - K + 1) ln n
            => 2 Delta l(K) = cost(K) - [C_Q_bar(K) - C_Q_bar(K-1)].
CI          exact Clopper-Pearson 95% on counts / 10.

C_Q is the Q-based complete-data / ICL-type criterion, NOT Schwarz BIC.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import misspec_k_design as md  # noqa: E402

TIE_TOL = 1e-9
N_DATASETS_PER_CELL = len(md.REPS)          # 10


class AnalysisStop(RuntimeError):
    pass


def clopper_pearson(x: int, n: int, alpha: float = 0.05):
    lo = 0.0 if x == 0 else float(beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - alpha / 2, x + 1, n - x))
    return lo, hi


def argmin_tie_small(values: dict) -> int:
    best = min(values.values())
    return min(k for k, v in values.items() if v <= best + TIE_TOL)


def step_cost(k: int, n: int = md.N, d: int = md.D) -> float:
    """Fixed C_Q cost of going from K-1 to K (data independent)."""
    return n * (1.0 + math.log(2.0 * math.pi)) + (d - k + 1) * math.log(n)


# ----------------------------------------------------------------------------- loading

def _as_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x


def index_fits(rows: list[dict], expected_ids: set[str], id_field: str = "fit_id") -> dict:
    """{fit_id: row}; duplicated or unexpected fit_ids -> STOP."""
    out = {}
    for r in rows:
        fid = r[id_field]
        if fid in out:
            raise AnalysisStop(f"STOP: duplicated fit_id {fid}")
        if fid not in expected_ids:
            raise AnalysisStop(f"STOP: fit_id not in manifest: {fid}")
        out[fid] = r
    return out


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- per dataset

def _cell_values(manifest_rows: list[dict], fits: dict, id_key: str):
    """manifest rows of ONE dataset of ONE arm -> ({(k,t): C_Q or None}, missing, failed)."""
    vals, missing, failed = {}, [], []
    for m in manifest_rows:
        r = fits.get(m[id_key])
        kt = (int(m["k"]), int(m["t"]))
        if r is None:
            missing.append(kt)
            continue
        c = _as_float(r.get("C_Q"))
        if r.get("status") != "OK" or not math.isfinite(c):
            failed.append(kt)
            continue
        vals[kt] = c
    return vals, sorted(missing), sorted(failed)


def select_dataset(vals: dict, missing: list, failed: list, k_true: int) -> dict:
    out = {"n_ok": len(vals), "missing_kt": json.dumps(missing), "failed_kt": json.dumps(failed)}
    complete = not missing and not failed and len(vals) == len(md.K_CANDIDATES) * len(md.INITS)
    out["status"] = "COMPLETE" if complete else "INCOMPLETE"
    if not complete:
        out.update(selected_k="", G="", G_plus="", M="", margin_best_second="")
        return out
    bar = {k: sum(vals[(k, t)] for t in md.INITS) / len(md.INITS) for k in md.K_CANDIDATES}
    ks = argmin_tie_small(bar)
    srt = sorted(bar.values())
    out["selected_k"] = ks
    out["margin_best_second"] = srt[1] - srt[0]
    out["G"] = bar[k_true - 1] - bar[k_true] if k_true - 1 in bar else ""
    out["G_plus"] = bar[k_true + 1] - bar[k_true] if k_true + 1 in bar else ""
    out["M"] = min(v for k, v in bar.items() if k != k_true) - bar[k_true]
    out["_bar"] = bar
    return out


def select_init(vals: dict, t: int) -> int | str:
    ks = {k: vals.get((k, t)) for k in md.K_CANDIDATES}
    if any(v is None for v in ks.values()):
        return ""
    return argmin_tie_small(ks)


def analyse(wrong_manifest: list[dict], wrong_fits: dict, correct_fits: dict,
            correct_id_key: str = "kexp2_fit_id") -> dict:
    """wrong_fits: {MK fit_id: row}.  correct_fits: {id: row} keyed by ``correct_id_key``
    of the wrong-arm manifest rows ('kexp2_fit_id' for REUSE, or the COR fit_id built by
    md.fit_id('COR', ...) for RERUN)."""
    groups: dict[tuple, list] = {}
    for m in wrong_manifest:
        groups.setdefault((m["arm"], m["series"], int(m["k_true"]), int(m["rep"])), []).append(m)
    per_ds, per_init, steps = [], [], []
    for (arm, s, kt, rep), ms in sorted(groups.items()):
        wv, wmiss, wfail = _cell_values(ms, wrong_fits, "fit_id")
        if correct_id_key == "kexp2_fit_id":
            cms = ms
            cv, cmiss, cfail = _cell_values(cms, correct_fits, "kexp2_fit_id")
        else:
            cms = [dict(m, _cid=md.fit_id(md.CORRECT_ARM, s, kt, rep, int(m["k"]), int(m["t"]))) for m in ms]
            cv, cmiss, cfail = _cell_values(cms, correct_fits, "_cid")
        w = select_dataset(wv, wmiss, wfail, kt)
        c = select_dataset(cv, cmiss, cfail, kt)
        both = w["status"] == "COMPLETE" and c["status"] == "COMPLETE"
        dk = (w["selected_k"] - c["selected_k"]) if both else ""
        change = ("" if not both else "unchanged" if dk == 0 else "smaller" if dk < 0 else "larger")
        row = {"arm": arm, "series": s, "k_true": kt, "rep": rep, "dataset_id": md.dataset_id(s, kt, rep),
               "wrong_status": w["status"], "wrong_selected_k": w["selected_k"],
               "wrong_missing_kt": w["missing_kt"], "wrong_failed_kt": w["failed_kt"],
               "correct_status": c["status"], "correct_selected_k": c["selected_k"],
               "correct_missing_kt": c["missing_kt"], "correct_failed_kt": c["failed_kt"],
               "pair_status": "COMPLETE" if both else "INCOMPLETE",
               "delta_k": dk, "change": change,
               "wrong_equals_k_true_descriptive": (w["selected_k"] == kt) if w["status"] == "COMPLETE" else "",
               "wrong_G": w["G"], "wrong_G_plus": w["G_plus"], "wrong_M": w["M"],
               "wrong_margin_best_second": w["margin_best_second"],
               "correct_G": c["G"], "correct_G_plus": c["G_plus"], "correct_M": c["M"]}
        per_ds.append(row)
        for t in md.INITS:
            per_init.append({"arm": arm, "dataset_id": row["dataset_id"], "k_true": kt, "t": t,
                             "unit": "init within dataset (NOT an independent replicate)",
                             "wrong_selected_k_init": select_init(wv, t),
                             "correct_selected_k_init": select_init(cv, t)})
        for label, sel in (("wrong", w), ("correct", c)):
            bar = sel.get("_bar")
            if bar is None:
                continue
            for k in md.K_CANDIDATES[1:]:
                d_cq = bar[k] - bar[k - 1]
                steps.append({"arm": arm, "side": label, "dataset_id": row["dataset_id"], "k_true": kt,
                              "step": f"{k-1}->{k}", "delta_C_Q_bar": d_cq, "cost": step_cost(k),
                              "two_delta_ell": step_cost(k) - d_cq})
    return {"per_dataset": per_ds, "per_init": per_init, "steps": steps, "summary": summarise(per_ds)}


def summarise(per_ds: list[dict]) -> list[dict]:
    cells: dict[tuple, list] = {}
    for r in per_ds:
        cells.setdefault((r["arm"], r["k_true"]), []).append(r)
    out = []
    for (arm, kt), rs in sorted(cells.items()):
        if len(rs) != N_DATASETS_PER_CELL:
            raise AnalysisStop(f"STOP: cell {arm}/K_TRUE={kt} has {len(rs)} datasets, expected 10")
        n = N_DATASETS_PER_CELL                 # INCOMPLETE stays in the denominator
        cnt = {c: sum(r["change"] == c for r in rs) for c in ("unchanged", "smaller", "larger")}
        inc = sum(r["pair_status"] != "COMPLETE" for r in rs)

        def _n(side, kind):
            return sum(json.loads(r[f"{side}_{kind}_kt"]) != [] for r in rs)

        def _fits(side, kind):
            return sum(len(json.loads(r[f"{side}_{kind}_kt"])) for r in rs)
        row = {"arm": arm, "k_true": kt, "n_datasets": n, "n_incomplete": inc, **{f"n_{c}": v for c, v in cnt.items()},
               # why a dataset is INCOMPLETE (a dataset can appear in more than one column)
               "n_datasets_wrong_missing": _n("wrong", "missing"), "n_datasets_wrong_failed": _n("wrong", "failed"),
               "n_datasets_correct_missing": _n("correct", "missing"),
               "n_datasets_correct_failed": _n("correct", "failed"),
               "n_fits_wrong_missing": _fits("wrong", "missing"), "n_fits_wrong_failed": _fits("wrong", "failed"),
               "n_fits_correct_missing": _fits("correct", "missing"),
               "n_fits_correct_failed": _fits("correct", "failed")}
        for c, v in cnt.items():
            lo, hi = clopper_pearson(v, n)
            row[f"{c}_ci95_lo"], row[f"{c}_ci95_hi"] = lo, hi
        row["n_wrong_equals_k_true_descriptive"] = sum(r["wrong_equals_k_true_descriptive"] is True for r in rs)
        assert sum(cnt.values()) + inc == n
        out.append(row)
    return out


# ----------------------------------------------------------------------------- outputs

def write_outputs(res: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)                       # never overwrite
    for name, rows in (("selection_per_dataset.csv", res["per_dataset"]),
                       ("selection_per_init.csv", res["per_init"]),
                       ("criterion_steps.csv", res["steps"]),
                       ("summary_by_arm.csv", res["summary"])):
        if not rows:
            continue
        with open(out / name, "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def _validated(path: Path, manifest: list[dict]) -> list[dict]:
    try:
        return md.check_fit_records(Path(path).read_text(encoding="utf-8"), {m["fit_id"]: m for m in manifest})
    except md.RecordError as e:
        raise AnalysisStop(f"STOP: {path}: {e}")


def run_analysis(wrong_run: Path, decision_path: Path, approval_path: Path, correct_per_fit: Path,
                 out: Path, allow_partial: bool = False) -> dict:
    """The correct-arm source is fixed by the human approval of the reuse decision:
    REUSE -> K-exp2 main/per_fit.csv (its SHA-256 must equal the one the decision used);
    RERUN -> the 1,200-fit correct-arm rerun.  The K-exp2 fits are never used under RERUN."""
    import misspec_k_reuse as ru
    approved = ru.check_approval(decision_path, json.loads(Path(approval_path).read_text(encoding="utf-8")))
    decision = json.loads(Path(decision_path).read_text(encoding="utf-8"))
    manifest = md.build_wrong_manifest()
    wrong_rows = _validated(wrong_run / "per_fit.csv", manifest)
    if approved == "REUSE":
        sha = __import__("hashlib").sha256(Path(correct_per_fit).read_bytes()).hexdigest()
        if sha != decision["reference_files"]["kexp2_per_fit"]:
            raise AnalysisStop("STOP: K-exp2 per_fit.csv differs from the file the reuse decision examined")
        needed = {m["kexp2_fit_id"] for m in manifest}
        correct = index_fits([r for r in read_csv(correct_per_fit) if r["fit_id"] in needed], needed)
        key, cor_manifest = "kexp2_fit_id", None
    else:
        cor_manifest = md.build_correct_rerun_manifest()
        correct = {r["fit_id"]: r for r in _validated(correct_per_fit, cor_manifest)}
        key = "cor"
    stops = [r["fit_id"] for r in wrong_rows + list(correct.values()) if r.get("status") in md.STOP_STATUSES]
    if stops:
        raise AnalysisStop(f"STOP: run contains STOP rows (invalid run): {stops[:5]}")
    n_missing_wrong = len(manifest) - len(wrong_rows)
    n_correct_expected = (len({m["kexp2_fit_id"] for m in manifest}) if cor_manifest is None
                          else len(cor_manifest))                              # 1,200 either way
    n_missing_correct = n_correct_expected - len(correct)
    if (n_missing_wrong or n_missing_correct) and not allow_partial:
        raise AnalysisStop(f"STOP: {n_missing_wrong} wrong-arm and {n_missing_correct} correct-arm fits have "
                           "no record (run not finished?); use --allow-partial only for a diagnostic analysis")
    res = analyse(manifest, {r["fit_id"]: r for r in wrong_rows}, correct, key)
    write_outputs(res, out)
    status = {"analysis_status": "FINAL" if not (n_missing_wrong or n_missing_correct) else "PARTIAL_DIAGNOSTIC",
              "correct_source": "kexp2" if approved == "REUSE" else "rerun", "approved_outcome": approved,
              "n_fits_missing_wrong": n_missing_wrong, "n_fits_missing_correct": n_missing_correct,
              "n_fits_failed_wrong": sum(r["status"] == md.STATUS_FAILED for r in wrong_rows),
              "n_fits_failed_correct": sum(r.get("status") == md.STATUS_FAILED for r in correct.values())}
    with open(out / "analysis_status.json", "x", encoding="utf-8") as f:
        json.dump(status, f, indent=2, sort_keys=True)
    return status


def main():
    ap = argparse.ArgumentParser(description="P0-2 MISSPEC-K pre-specified analysis")
    ap.add_argument("--wrong-run", type=Path, required=True, help="dir with per_fit.csv of W1-W4")
    ap.add_argument("--decision", type=Path, required=True)
    ap.add_argument("--approval", type=Path, required=True)
    ap.add_argument("--correct-per-fit", type=Path, required=True,
                    help="K-exp2 main/per_fit.csv if the approval is REUSE, the rerun per_fit.csv if RERUN")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    print(json.dumps(run_analysis(a.wrong_run, a.decision, a.approval, a.correct_per_fit, a.out,
                                  a.allow_partial), indent=2))


if __name__ == "__main__":
    main()
