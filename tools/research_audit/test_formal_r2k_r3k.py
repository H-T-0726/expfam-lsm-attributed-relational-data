"""Minimal tests of the R2-K / R3-K design, runner glue and pre-specified analysis (no research fit).

python -m pytest tools/research_audit/test_formal_r2k_r3k.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_formal_r2k_r3k as run  # noqa: E402

D, r3d, kd = run.D, run.r3d, run.kd


def test_counts_and_ids():
    man = D.manifest()
    assert len(man) == 2400 <= D.CAP
    assert len({j["fit_id"] for j in man}) == len(man)
    assert len(D.reuse_map()) == 1200 and len(set(D.reuse_map().values())) == 400
    assert len(D.r3_twin_map()) == 160
    assert all(j["num_iter"] == 40 and j["clap"] and j["arm"] == "P-COR" for j in man)
    for kt in D.K_LIST:
        ks = {j["k"] for j in man if j["k_true"] == kt}
        assert ks == set(r3d.candidates(kt))


def test_n150_identical_to_r1r3_generator():
    for j in D.baseline_jobs()[::53] + [x for x in D.manifest() if x["exp"] == "R3K"][::211]:
        a = D.job_data(j)
        b = r3d.job_data(dict(j, study="R1" if j["exp"] == "R2K" else "R3" + j["mode"]))
        for key in ("X", "Y", "Z", "F", "mu"):
            assert np.array_equal(a[key], b[key])


def test_n_changes_only_n():
    a = D.job_data(D._job("R2K", "", 75, 15, 7, 0, 7, 0))
    b = D.job_data(D._job("R2K", "", 300, 15, 7, 0, 7, 0))
    assert a["X"].shape == (75, 15) and b["X"].shape == (300, 15) and b["Y"].shape == (300, 300)
    assert (a["w0"], a["w"]) == (b["w0"], b["w"])
    assert np.array_equal(a["mu"], b["mu"])
    assert np.allclose(np.linalg.norm(a["F"], axis=1), np.linalg.norm(b["F"], axis=1))


def test_runner_copy_with_exp_r1b_gets_same_data():
    """fit_job hands fit_one dict(job, exp='R1B'): the data must not change (smoke attempt 1 failure)."""
    for j in (D._job("R2K", "", 300, 15, 9, 100, 12, 0), D._job("R3K", "B", 150, 5, 9, 100, 12, 0)):
        a, b = D.job_data(j), D.job_data(dict(j, exp="R1B"))
        assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["Y"], b["Y"])
        assert D.col_target(j) == D.col_target(dict(j, exp="R1B"))


def test_seeds_disjoint_and_pilot_separate():
    s = D.new_data_seeds()
    assert len(s) == 60 and not (s & r3d.new_data_seeds())
    assert D.dataset_seed(300, 9, run.PILOT_REP) not in s


@pytest.mark.parametrize("mode,d,kt", [("A", 5, 9), ("B", 5, 9), ("A", 60, 9), ("B", 60, 3)])
def test_all_cells_matched(mode, d, kt):
    spec = r3d.set_spec("P", d, r3d.column_target("R3" + mode, kt, d))
    assert all(np.isfinite(s[2]) for s in spec)


# ---------------------------------------------------------------------------------------------- analysis
def _fake(rng, outcome_by_cell):
    """per_fit-like rows: C at candidate k = |k - k_sel|; k_sel chosen per dataset."""
    rows = []
    for (exp, mode, n, d), kt, rep, ksel in outcome_by_cell:
        for k in r3d.candidates(kt):
            for t in (0, 1):
                j = D._job(exp, mode, n, d, kt, rep, k, t)
                r = {**j, "status": "OK", "runtime_s": 1.0}
                for s in D.STATES:
                    r[f"C_Q_{s}"] = abs(k - ksel) + 0.01 * rng.random()
                    r[f"C_Lap_{s}"] = abs(k - kt) + 0.01 * rng.random()
                    r[f"C_Lap_status_{s}"] = "OK"
                rows.append(r)
    return pd.DataFrame(rows)


def test_analysis_selection_and_pairing():
    import analyze_formal_r2k_r3k as an
    rng = np.random.default_rng(0)
    cells = []
    for c in D.conditions():
        for kt in D.K_LIST:
            for rep in D.REPS:
                cells.append((c, kt, rep, kt - 1 if (kt == 9 and rep < 3 and c[2] == 75) else kt))
    df = _fake(rng, cells)
    sel = an.selection(df)
    t = sel[(sel.criterion == "C_Q") & (sel.iter == 40)]
    assert len(t) == len(D.conditions()) * 30
    u = t[(t.exp == "R2K") & (t.n == 75) & (t.k_true == 9)]
    assert (u.outcome == "under").sum() == 3
    assert (sel[sel.criterion == "C_Lap"].outcome == "correct").all()
    tab = an.tally(sel)
    row = tab[(tab.exp == "R2K") & (tab.n == 75) & (tab.k_true == 9) & (tab.criterion == "C_Q") & (tab.iter == 40)]
    assert int(row.under.iloc[0]) == 3 and int(row.correct.iloc[0]) == 7
    comp = an.comparisons(sel)
    r = comp[(comp.comparison == "n075 vs n150") & (comp.k_true == 9) & (comp.criterion == "C_Q") & (comp.iter == 40)]
    assert r.pairing.iloc[0] == "unpaired" and int(r.a_correct.iloc[0]) == 7
    r = comp[(comp.comparison == "A-d05 vs A-d15")]
    assert (r.pairing == "paired").all()


def test_incomplete_when_a_candidate_failed():
    import analyze_formal_r2k_r3k as an
    rng = np.random.default_rng(1)
    df = _fake(rng, [(("R2K", "", 300, 15), 3, 0, 3)])
    df.loc[df.index[0], "status"] = "FAILED"
    sel = an.selection(df)
    assert (sel.outcome == "incomplete").all()


# ---------------------------------------------------------------------------------------------- HIGH-02 denominators
def test_tally_separates_planned_selectable_incomplete():
    import analyze_formal_r2k_r3k as an
    rng = np.random.default_rng(2)
    df = _fake(rng, [(("R3K", "B", 150, 5), 9, rep, 9 if rep >= 2 else 8) for rep in D.REPS])
    bad = df.rep.isin([0, 1, 2]) & (df.k == 12)           # NO_OK_START for C_Lap on 3 datasets (fits OK)
    df.loc[bad, [f"C_Lap_status_{s}" for s in D.STATES]] = "NO_OK_START"
    tab = an.tally(an.selection(df))
    q = tab[(tab.criterion == "C_Q") & (tab.iter == 40)].iloc[0]
    assert (q.n_planned, q.n_selectable, q.n_incomplete, q.correct, q.under) == (10, 10, 0, 8, 2)
    lp = tab[(tab.criterion == "C_Lap") & (tab.iter == 40)].iloc[0]
    assert (lp.n_planned, lp.n_selectable, lp.incomplete_clap_not_ok, lp.correct) == (10, 7, 3, 7)
    assert lp.correct_rate == 1.0 and lp.correct_rate_den == 7
    assert lp.success_rate_planned == 0.7 and lp.success_rate_planned_den == 10
    assert lp.selectable_rate == 0.7 and lp.selectable_rate_lo < 0.7 < lp.selectable_rate_hi


def test_q1_under_decrease_with_more_incomplete_is_not_improvement():
    import analyze_formal_r2k_r3k as an
    rows = []
    for n, under, inc, cor in ((75, 3, 0, 7), (150, 3, 0, 7), (300, 0, 3, 7)):
        for crit in ("C_Q", "C_Lap"):
            for it in (20, 40):
                rows.append({"exp": "R2K", "k_true": 9, "criterion": crit, "iter": it, "n": n, "under": under,
                             "n_incomplete": inc, "correct": cor, "n_selectable": 10 - inc})
    res = an.q1(pd.DataFrame(rows))["C_Q"][40]
    assert res["decreases_150_to_300"] and res["incomplete_increased_150_to_300"]
    assert not res["improvement_150_to_300"] and res["under_decrease_not_interpretable"]


def test_paired_comparison_reports_excluded_and_planned_scope():
    import analyze_formal_r2k_r3k as an
    ids = [f"KT9-r{r}" for r in range(10)]
    oa = pd.Series(["correct"] * 7 + ["incomplete"] * 3, index=ids)
    ob = pd.Series(["under"] * 3 + ["correct"] * 7, index=ids)
    s = an._compare(oa, ob, "paired", "selectable")
    assert (s["n_pairs_planned"], s["excluded_pairs"], s["n_a"], s["excluded_incomplete_a"]) == (10, 3, 7, 3)
    p = an._compare(oa, ob, "paired", "planned")
    assert p["n_a"] == 10 and p["a_correct"] == 7 and p["a_incomplete"] == 3 and p["b_correct"] == 7
    u = an._compare(oa, ob, "unpaired", "selectable")
    assert (u["n_a"], u["n_b"], u["excluded_incomplete_a"]) == (7, 10, 3)


# ---------------------------------------------------------------------------------------------- MEDIUM-01 hashes
def test_csv_identity_ignores_line_endings_and_detects_a_changed_number(tmp_path):
    lf = b"fit_id,x,s\nA,1.5,OK\nB,nan,OK\n"
    assert run.csv_identity(lf, lf.replace(b"\n", b"\r\n"))["identical"]
    assert not run.csv_identity(lf, lf.replace(b"1.5", b"1.6"))["identical"]
    (tmp_path / "a").write_bytes(lf)
    (tmp_path / "b").write_bytes(lf.replace(b"\n", b"\r\n"))
    assert run.sha_lf(tmp_path / "a") == run.sha_lf(tmp_path / "b")


@pytest.mark.skipif(not (run.PDIR / "protocol.json").exists(), reason="protocol_v2 not frozen yet")
def test_frozen_protocol_v2_verifies():
    proto = json.loads((run.PDIR / "protocol.json").read_text())
    assert run.verify_frozen(proto) == []
    assert all(r["lf_equals_reported"] for r in proto["reused_primary"].values() if "reported_sha256" in r)


# ---------------------------------------------------------------------------------------------- HIGH-01 runner (mock)
import threading  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

FAKE_FIELDS = ["fit_id", "status", "failure_reason", "state_file", "state_sha256", "runtime_s"]
_STARTED: list = []
_LOCK = threading.Lock()


def _fake_worker(job, state_dir, expected):
    """Mock fit: no estimator.  OK -> writes an NPZ into state_dir (like fit_one); 'fail' -> FAILED row; 'crash' ->
    writes a partial file then raises (exception outside a fit); 'stop' -> STOP_DATA_HASH row."""
    with _LOCK:
        _STARTED.append(job["fit_id"])
    kind = job["fake"]
    row = {"fit_id": job["fit_id"], "runtime_s": 0.0, "failure_reason": ""}
    if kind == "crash":
        (Path(state_dir) / "partial.npz").write_bytes(b"x")
        raise RuntimeError("worker died")
    if kind == "fail":
        return dict(row, status="FAILED", failure_reason="mock")
    if kind == "stop":
        return dict(row, status="STOP_DATA_HASH")
    p = Path(state_dir) / f"{job['fit_id']}.npz"
    np.savez_compressed(p, a=np.arange(3))
    return dict(row, status="OK", state_file=p.name, state_sha256=run.rm.sha256_file(p))


def _jobs(n, kinds):
    return [{"fit_id": f"J{i:03d}", "n": 150, "k": 3, "fake": kinds.get(i, "ok")} for i in range(n)]


def _session(jobs, rdir, resume, **kw):
    return run.run_session(jobs, rdir, _fake_worker, lambda j: None, resume=resume, n_workers=4,
                           fields=FAKE_FIELDS, cap=len(jobs), executor=ThreadPoolExecutor, **kw)


def _consistent(rdir, jobs):
    rows = run._read_rows(rdir / "per_fit.csv", FAKE_FIELDS)
    ids = [r["fit_id"] for r in rows]
    assert len(ids) == len(set(ids))
    npz = {p.name for p in (rdir / "states").glob("*")}
    assert npz == {r["state_file"] for r in rows if r["status"] == "OK"}
    for r in rows:
        if r["status"] == "OK":
            assert run.rm.sha256_file(rdir / "states" / r["state_file"]) == r["state_sha256"]
    assert not any(p.is_file() for p in (rdir / "tmp").rglob("*"))
    return rows


def test_failure_stop_stops_submission_and_resume_completes(tmp_path):
    _STARTED.clear()
    jobs = _jobs(120, {i: "fail" for i in range(12)})
    with pytest.raises(run.rm.Stop, match="stopped for inspection"):
        _session(jobs, tmp_path, False)
    rows = _consistent(tmp_path, jobs)
    assert 80 <= len(rows) <= 83 and sorted(_STARTED) == sorted(r["fit_id"] for r in rows)  # running fits finished
    stop = json.loads(next(tmp_path.glob("stop_*.json")).read_text())
    assert stop["not_started"] == 120 - len(rows) and stop["recorded_total"] == len(rows)
    _session(jobs, tmp_path, True)                       # resume: rule evaluated once, not re-triggered
    rows = _consistent(tmp_path, jobs)
    assert len(rows) == 120 and sum(r["status"] != "OK" for r in rows) == 12
    assert json.loads((tmp_path / "finished.json").read_text())["failed_fits_total"] == 12


def test_failure_rule_is_cumulative_over_sessions(tmp_path):
    jobs = _jobs(120, {**{i: "fail" for i in range(5)}, 40: "crash"})
    with pytest.raises(run.rm.Stop, match="outside a fit"):
        _session(jobs, tmp_path, False)
    jobs2 = _jobs(120, {**{i: "fail" for i in range(5)}, **{i: "fail" for i in range(50, 54)}})
    with pytest.raises(run.rm.Stop, match="9/80"):
        _session(jobs2, tmp_path, True)                  # 5 earlier + 4 now > 8 among the first 80 rows
    info = json.loads(sorted(tmp_path.glob("runinfo_resume_*.json"))[0].read_text())
    assert info["failed_among_first_80_rows"] == 5 and info["quarantined"]   # crash leftovers quarantined


def test_resume_quarantines_orphans_and_reruns_them(tmp_path):
    jobs = _jobs(20, {})
    with pytest.raises(run.rm.Stop):
        _session([dict(j, fake="crash") if j["fit_id"] == "J012" else j for j in jobs], tmp_path, False)
    rows = run._read_rows(tmp_path / "per_fit.csv", FAKE_FIELDS)
    lost = sorted({j["fit_id"] for j in jobs} - {r["fit_id"] for r in rows})[-1]
    orphan = tmp_path / "states" / f"{lost}.npz"           # crash between NPZ move and CSV row
    np.savez_compressed(orphan, a=np.arange(2))
    _session(jobs, tmp_path, True)
    rows = _consistent(tmp_path, jobs)
    assert len(rows) == 20
    q = list(tmp_path.glob("quarantine_*"))
    assert q and (q[0] / "states" / f"{lost}.npz").exists() and (q[0] / "tmp" / "J012" / "partial.npz").exists()


def test_resume_refuses_partial_row_duplicates_and_stop_rows(tmp_path):
    jobs = _jobs(6, {})
    _session(jobs, tmp_path, False)
    csvp = tmp_path / "per_fit.csv"
    good = csvp.read_bytes()
    csvp.write_bytes(good + b"J000,OK")                   # partial last row
    with pytest.raises(run.rm.Stop, match="partial row"):
        _session(jobs, tmp_path, True)
    csvp.write_bytes(good + good.split(b"\n")[1] + b"\n")  # duplicate
    with pytest.raises(run.rm.Stop, match="duplicate"):
        _session(jobs, tmp_path, True)
    (tmp_path / "x").mkdir()
    with pytest.raises(run.rm.Stop, match="STOP_DATA_HASH"):
        _session(_jobs(6, {0: "stop"}), tmp_path / "x", False)
    with pytest.raises(run.rm.Stop, match="resume refused"):
        _session(_jobs(6, {}), tmp_path / "x", True)
    with pytest.raises(run.rm.Stop, match="use --resume"):
        _session(jobs, tmp_path / "x", False)
