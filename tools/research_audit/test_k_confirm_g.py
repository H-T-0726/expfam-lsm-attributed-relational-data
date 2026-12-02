"""Tests of the experiment-G runner, analysis, statistics and independent audit.

FAKE data only (k_confirm_g_fakes.py); no G data are generated and no MCEM is run, except:
  * test_real_job_wiring: em_runner.run_em_experimental is replaced by a stub that records its
    arguments and raises (one PILOT-seed dataset is generated, no fit is run);
  * test_evaluation_path_on_existing_smoke_state: the unchanged r3 evaluation on an existing
    K-exp2 technical-smoke state (skipped if absent).
"""
from __future__ import annotations

import copy
import csv
import json
import math
import os
import random
import sys
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src"):
    sys.path.insert(0, str(ROOT / _p))

import analyze_k_confirm_g as ana                     # noqa: E402
import audit_k_confirm_g_independent as aud           # noqa: E402
import k_confirm_g_fakes as fk                        # noqa: E402
import k_confirm_g_stats as gs                        # noqa: E402
import run_k_confirm_g as runner                      # noqa: E402

PROTO_PATH = ROOT / "reports/k_selection_confirmation_G_20261202/protocol_G_DRAFT.json"
REAL = json.loads(PROTO_PATH.read_text(encoding="utf-8"))


def fake_proto(reps=6):
    p = copy.deepcopy(REAL)
    p["design"]["k_candidates"] = [1, 2, 3, 4, 5]
    p["design"]["replicates_per_cell"] = reps
    for c in p["design"]["cells"]:
        c["k_true"] = 2 if c["cell"] == "G-A-b-3" else 3
    return p


def run_fake(out: Path, proto, scen, **kw):
    out.mkdir(parents=True, exist_ok=True)
    (out / "scenario.json").write_text(json.dumps(scen), encoding="utf-8")
    rows = runner.build_manifest(proto, "main")
    summ = runner.execute(rows, fk.fake_job, out, **kw)
    return rows, runner.finish(rows, out, summ)


def analysis_of(out: Path, proto):
    rows = list(csv.DictReader(open(out / "per_fit.csv", encoding="utf-8")))
    ana.check_complete(rows, out, proto)
    return rows, ana.analyze(rows, proto)


def write_analysis(res, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    res = copy.deepcopy(res)
    sel = res.pop("selection")
    with open(d / "selection_by_dataset.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sel[0]))
        w.writeheader()
        w.writerows(sel)
    (d / "analysis.json").write_text(json.dumps(res, default=str), encoding="utf-8")


# a scenario that contains every outcome type
SCEN = {
    "G-A-b-KT3-r0": {"q": 2, "v2": 3},            # v2 only correct (C_Q under)
    "G-A-b-KT3-r1": {"q": 2, "v2": 3},
    "G-A-b-KT3-r2": {"q": 3, "v2": 3},            # both
    "G-A-b-KT3-r3": {"q": 3, "v2": 4},            # C_Q only (v2 over)
    "G-A-b-KT3-r4": {"q": 3, "v2": 3, "v2_not_ok": [[5, 1]]},   # v2 INCOMPLETE -> C_Q only
    "G-A-b-KT3-r5": {"q": 3, "v2": 3, "fail_fit": [[2, 0]]},    # both INCOMPLETE -> neither
    "G-B-b-KT3-r0": {"q": 3, "v2": 3, "tie_v2": True},          # tie -> smaller K (exact)
    "G-B-b-KT3-r1": {"q": 3, "v2": 3, "init_split_q": True},    # inits differ, mean -> exact
    "G-B-b-KT3-r2": {"q": 1, "v2": 3},
    "G-A-b-KT2-r0": {"q": 2, "v2": 4},                          # v2 over while C_Q exact
}


# ------------------------------------------------------------------ manifest / seeds
def test_real_manifest_structure_and_pairing():
    rows = runner.build_manifest(REAL, "main")
    pil = runner.build_manifest(REAL, "pilot")
    assert len(rows) == 2400 and len({r["dataset_id"] for r in rows}) == 120 and len(pil) == 64
    assert runner.check_manifest(REAL, rows, "main") == [] and runner.check_manifest(REAL, pil, "pilot") == []
    a = {(r["rep"], r["k"], r["t"]): r for r in rows if r["cell"] == "G-A-a-9"}
    b = {(r["rep"], r["k"], r["t"]): r for r in rows if r["cell"] == "G-A-b-9"}
    assert all(a[x]["data_seed"] == b[x]["data_seed"] and a[x]["init_seed"] == b[x]["init_seed"]
               and a[x]["mc_seed"] == b[x]["mc_seed"] for x in a)
    other = [r for r in rows if r["cell"] in ("G-B-b-9", "G-A-b-3")]
    assert not ({r["data_seed"] for r in other} & {r["data_seed"] for r in a.values()})
    r = next(r for r in rows if r["fit_id"] == "G-B-b-KT9-r7-k03-t1")
    assert r["data_seed"] == 40261202000 + 200000 + 9000 + 7 and r["init_seed"] == 10 * r["data_seed"] + 1
    allm = {s for r in rows for s in (r["data_seed"], r["init_seed"], r["mc_seed"])}
    allp = {s for r in pil for s in (r["data_seed"], r["init_seed"], r["mc_seed"])}
    assert not (allm & allp)


def test_seed_overlap_detected(tmp_path):
    rows = runner.build_manifest(REAL, "main")
    d = tmp_path / "other_experiment"
    d.mkdir()
    with open(d / "per_fit.csv", "w", newline="", encoding="utf-8") as fh:
        fh.write("fit_id,init_seed\nX,%d\n" % rows[5]["init_seed"])
    rep = runner.seed_disjointness(REAL, [str(tmp_path)], None)
    assert rep["n_overlap_worktrees"] == 1 and rep["PASS"] is False
    own = tmp_path / "k_confirmation_G_x"
    own.mkdir()
    (d / "per_fit.csv").unlink()
    with open(own / "conditions.csv", "w", newline="", encoding="utf-8") as fh:
        fh.write("data_seed\n%d\n" % rows[0]["data_seed"])
    assert runner.seed_disjointness(REAL, [str(tmp_path)], None)["PASS"] is True   # G's own record
    bad = copy.deepcopy(REAL)
    bad["seeds"]["data_seed_base"] = 0           # data seeds collide with init seeds of others
    bad["seeds"]["series_index"] = {"A": 0, "B": 0}
    assert any("seed" in x or "duplicate" in x for x in
               runner.check_manifest(bad, runner.build_manifest(bad, "main"), "main"))


# ------------------------------------------------------------------ statistics
def test_mcnemar_holm_newcombe_units():
    assert gs.mcnemar_one_sided_exact(6, 0) == 1 / 64
    assert gs.mcnemar_one_sided_exact(5, 1) == 7 / 64
    assert gs.mcnemar_one_sided_exact(0, 0) == 1.0
    assert gs.mcnemar_one_sided_exact(0, 3) == 1.0
    h = gs.holm({"x": 0.01, "y": 0.04})
    assert h["x"]["reject"] and h["y"]["reject"] and h["x"]["p_holm"] == 0.02 and h["y"]["p_holm"] == 0.04
    h = gs.holm({"x": 0.03, "y": 0.04})
    assert not h["x"]["reject"] and not h["y"]["reject"] and h["y"]["p_holm"] == 0.06
    h = gs.holm({"x": 0.01, "y": 0.06})
    assert h["x"]["reject"] and not h["y"]["reject"]
    h = gs.holm({"x": 0.026, "y": 0.04})          # first step fails -> nothing rejected
    assert not h["x"]["reject"] and not h["y"]["reject"]
    rng = random.Random(1)
    for _ in range(300):
        cuts = sorted(rng.randint(0, 30) for _ in range(3))
        a, b, c, d = cuts[0], cuts[1] - cuts[0], cuts[2] - cuts[1], 30 - cuts[2]
        r = gs.newcombe_paired_diff(a, b, c, d)
        dl, lo, hi = aud.newcombe_own(a, b, c, d)
        assert abs(r["delta"] - dl) < 1e-12 and abs(r["lo"] - lo) < 1e-9 and abs(r["hi"] - hi) < 1e-9
        assert r["lo"] <= r["delta"] <= r["hi"]
        assert gs.mcnemar_one_sided_exact(b, c) == aud.p_mcnemar(b, c)
        r11 = gs.newcombe_paired_diff_cc(a, b, c, d)
        _, lo11, hi11 = aud.newcombe_cc_own(a, b, c, d)
        assert abs(r11["lo"] - lo11) < 1e-9 and abs(r11["hi"] - hi11) < 1e-9
        assert r11["lo"] <= r["lo"] + 1e-12 and r11["hi"] >= r["hi"] - 1e-12     # method 11 is wider
    for x in (0, 3, 15, 30):
        lo, hi = gs.clopper_pearson(x, 30)
        lo2, hi2 = aud.cp_own(x, 30)
        assert abs(lo - lo2) < 1e-7 and abs(hi - hi2) < 1e-7


def test_newcombe11_exact_coverage_small_grid():
    """Exact (enumeration) coverage of the method-11 sensitivity interval at planning points."""
    import stats_final_check_G_20261202 as sf
    ci11 = {t: gs.newcombe_paired_diff_cc(*t) for t in sf.TABLES}
    for p11, p10, p01 in ((0.0, 0.6, 0.0), (0.37, 0.25, 0.0), (0.35, 0.3, 0.0), (0.5, 0.5, 0.0)):
        assert sf.coverage(ci11, p11, p10, p01) >= 0.95


def test_newcombe_coverage_monte_carlo():
    rng = random.Random(2)
    for p11, p10, p01 in ((0.3, 0.3, 0.05), (0.5, 0.2, 0.1)):
        cover = 0
        reps = 3000
        for _ in range(reps):
            t = {"a": 0, "b": 0, "c": 0, "d": 0}
            for _ in range(30):
                u = rng.random()
                t["a" if u < p11 else "b" if u < p11 + p10 else "c" if u < p11 + p10 + p01 else "d"] += 1
            r = gs.newcombe_paired_diff(**t)
            cover += r["lo"] <= p10 - p01 <= r["hi"]
        assert cover / reps >= 0.92          # Monte Carlo floor only; exact coverage: stats_final_check_G


# ------------------------------------------------------------------ run + analysis
def test_complete_run_outcomes_and_primary_table(tmp_path):
    p = fake_proto()
    out = tmp_path / "run"
    _, summ = run_fake(out, p, SCEN)
    assert summ["status"] == "COMPLETE" and summ["n_fit_failed"] == 1
    rows, res = analysis_of(out, p)
    sel = {s["dataset_id"]: s for s in res["selection"]}
    assert sel["G-A-b-KT3-r0"]["outcome_Q"] == "under" and sel["G-A-b-KT3-r0"]["outcome_v2"] == "exact"
    assert sel["G-A-b-KT3-r3"]["outcome_v2"] == "over"
    assert sel["G-A-b-KT3-r4"]["outcome_v2"] == "INCOMPLETE" and sel["G-A-b-KT3-r4"]["outcome_Q"] == "exact"
    assert sel["G-A-b-KT3-r5"]["outcome_v2"] == "INCOMPLETE" and sel["G-A-b-KT3-r5"]["outcome_Q"] == "INCOMPLETE"
    assert sel["G-B-b-KT3-r0"]["K_hat_v2"] == 3                                      # tie -> smaller K
    s = sel["G-B-b-KT3-r1"]
    assert s["K_hat_Q_t0"] == 3 and s["K_hat_Q_t1"] == 4 and s["K_hat_Q"] == 3      # inits differ
    assert sel["G-B-b-KT3-r2"]["outcome_Q"] == "under"
    t = res["primary"]["G-A-b-9"]["table"]
    # r0,r1: b ; r2: a ; r3,r4: c ; r5: d ; default reps (q = v2 = K_TRUE) r... none beyond 6
    assert t == {"a": 1, "b": 2, "c": 2, "d": 1}
    assert res["primary"]["G-A-b-9"]["p_one_sided"] == gs.mcnemar_one_sided_exact(2, 2)
    tb = res["primary"]["G-B-b-9"]["table"]
    assert tb == {"a": 5, "b": 1, "c": 0, "d": 0}
    assert res["primary"]["G-A-b-9"]["complete_case"]["n"] == 4
    assert res["secondary"]["G-A-b-3"]["v2_over_while_Q_exact"] == ["G-A-b-KT2-r0"]
    assert res["regime_contrast"]["data_seed_shared"] is True
    for c in ("G-A-b-9", "G-B-b-9", "G-A-b-3", "G-A-a-9"):
        cell = res["secondary"][c]
        assert sum(cell["v2"][o] for o in ("exact", "under", "over", "INCOMPLETE")) == cell["n_datasets"]


def test_primary_mcnemar_and_holm_on_fake_data(tmp_path):
    p = fake_proto(reps=10)
    scen = {f"G-A-b-KT3-r{r}": {"q": 2, "v2": 3} for r in range(7)}        # b = 7, c = 0
    scen.update({f"G-B-b-KT3-r{r}": {"q": 2, "v2": 3} for r in range(4)})  # b = 4, c = 0
    out = tmp_path / "run"
    run_fake(out, p, scen)
    _, res = analysis_of(out, p)
    pa, pb = res["primary"]["G-A-b-9"], res["primary"]["G-B-b-9"]
    assert pa["table"]["b"] == 7 and pa["p_one_sided"] == 1 / 128 and pa["reject_holm"]
    assert pb["table"]["b"] == 4 and pb["p_one_sided"] == 1 / 16 and not pb["reject_holm"]
    assert pa["p_holm"] == 2 / 128 and pb["p_holm"] == 1 / 16
    assert pa["wording"] == "supported in G" and pb["wording"].startswith("not supported")


def test_gates_stop_run(tmp_path):
    p = fake_proto()
    for key, val in (("data_equal_false", [[1, 0]]), ("g1_false", [[2, 1]]), ("prog_error", [[3, 0]])):
        out = tmp_path / key
        _, summ = run_fake(out, p, {"G-A-b-KT3-r0": {key: val}})
        assert summ["status"] == "STOPPED" and not (out / "per_fit.csv").exists()


def test_interrupt_resume_equals_uninterrupted(tmp_path):
    p = fake_proto()
    a = tmp_path / "a"
    run_fake(a, p, SCEN)
    b = tmp_path / "b"
    rows, s1 = run_fake(b, p, SCEN, max_new_jobs=37)
    assert s1["status"] == "PARTIAL" and not (b / "per_fit.csv").exists()
    with open(b / "fits.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"fit_id": "trunc')                                # truncated trailing line
    s2 = runner.finish(rows, b, runner.execute(rows, fk.fake_job, b))
    assert s2["status"] == "COMPLETE"
    assert (a / "per_fit.csv").read_bytes() == (b / "per_fit.csv").read_bytes()


def test_parallel_equals_sequential(tmp_path):
    p = fake_proto(reps=3)
    a, b = tmp_path / "seq", tmp_path / "par"
    run_fake(a, p, SCEN)
    run_fake(b, p, SCEN, workers=2)
    assert (a / "per_fit.csv").read_bytes() == (b / "per_fit.csv").read_bytes()


def test_partial_results_refused(tmp_path):
    p = fake_proto()
    out = tmp_path / "run"
    rows, s = run_fake(out, p, SCEN, max_new_jobs=10)
    assert s["status"] == "PARTIAL"
    with pytest.raises(RuntimeError):
        runner.assemble(rows, out)
    runner.write_csv(out / "per_fit.csv", [json.loads(x) for x in
                                           (out / "fits.jsonl").read_text(encoding="utf-8").splitlines()])
    with pytest.raises(SystemExit):                                  # summary is not COMPLETE
        analysis_of(out, p)


# ------------------------------------------------------------------ protocol binding
def test_runner_refuses_unfrozen_protocol(tmp_path):
    assert any("not FROZEN" in x for x in runner.check_protocol(REAL))
    with pytest.raises(SystemExit) as e:
        runner.cmd_run(Namespace(protocol=str(PROTO_PATH), preflight=str(tmp_path / "x.json"),
                                 out=str(tmp_path / "o"), workers=0, resume=False))
    assert "REFUSED" in str(e.value)


def test_check_protocol_binds_code_and_settings():
    good = copy.deepcopy(REAL)
    good.update(status="FROZEN", settings=json.loads(json.dumps(runner.current_settings())),
                code_sha256={f_: runner.file_sha(f_) for f_ in runner.FROZEN_CODE_FILES})
    assert runner.check_protocol(good) == []
    bad = copy.deepcopy(good)
    bad["code_sha256"]["tools/research_audit/analyze_k_confirm_g.py"] = "0" * 64
    assert any("code differs" in x for x in runner.check_protocol(bad))
    bad = copy.deepcopy(good)
    bad["settings"]["generator"]["NUM_ITER"] = 40
    assert any("settings" in x for x in runner.check_protocol(bad))
    bad = copy.deepcopy(good)
    del bad["code_sha256"]["expfam/src/experimental/laplace_k_criterion_v2.py"]
    assert any("exactly" in x for x in runner.check_protocol(bad))
    assert runner.check_laplace_binding() == []
    assert all(runner.check_kexp2_binding().values())


# ------------------------------------------------------------------ independent audit
def test_audit_passes_and_detects_tampering(tmp_path):
    p = fake_proto()
    out = tmp_path / "run"
    run_fake(out, p, SCEN)
    _, res = analysis_of(out, p)
    an = tmp_path / "ana"
    write_analysis(res, an)
    r = aud.audit(out, an, p, rehash=True)
    assert r["PASS"], r
    # (1) selection CSV tampered
    sel = list(csv.DictReader(open(an / "selection_by_dataset.csv", encoding="utf-8")))
    sel[0]["outcome_v2"] = "exact" if sel[0]["outcome_v2"] != "exact" else "under"
    with open(an / "selection_by_dataset.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sel[0]))
        w.writeheader()
        w.writerows(sel)
    assert not aud.audit(out, an, p)["PASS"]
    write_analysis(res, an)
    # (2) p-value tampered
    j = json.loads((an / "analysis.json").read_text(encoding="utf-8"))
    j["primary"]["G-A-b-9"]["p_one_sided"] = 0.001
    (an / "analysis.json").write_text(json.dumps(j), encoding="utf-8")
    assert not aud.audit(out, an, p)["B8_stats_ok"]
    write_analysis(res, an)
    # (3) C_Q tampered in per_fit.csv
    pf = list(csv.DictReader(open(out / "per_fit.csv", encoding="utf-8")))
    pf[3]["C_Q"] = repr(float(pf[3]["C_Q"]) + 1.0)
    runner.write_csv(out / "per_fit.csv", pf)
    assert not aud.audit(out, an, p)["B5_ok"]
    # (4) NPZ changed after the run
    run_fake(tmp_path / "run2", p, SCEN)
    st = next((tmp_path / "run2" / "states").iterdir())
    st.write_bytes(b"changed")
    _, res2 = analysis_of(tmp_path / "run2", p)
    write_analysis(res2, tmp_path / "ana2")
    assert aud.audit(tmp_path / "run2", tmp_path / "ana2", p, rehash=True)["B4_npz_rehash_mismatch"]


# ------------------------------------------------------------------ real wiring (no MCEM)
def test_real_job_wiring(tmp_path, monkeypatch):
    import em_runner
    seen = {}

    def stub(X, Y, fx, fy, k, **kw):
        seen.update(fx=fx, fy=fy, k=k, n=X.shape[0], d=X.shape[1], **kw)
        raise FloatingPointError("stub: no MCEM in tests")
    monkeypatch.setattr(em_runner, "run_em_experimental", stub)
    job = runner.build_manifest(REAL, "pilot")[0]
    rec = runner.real_job(dict(job, _state_dir=str(tmp_path)))
    assert rec["status"] == "FAILED" and rec["v2_status"] == "NOT_RUN_FIT_FAILED"
    assert runner.gate(rec) is None                                  # model failure is an outcome
    assert seen["L"] == 10 and seen["num_iter"] == 10 and seen["numerics_mode"] == "consistent"
    assert seen["failure_policy"] == "fail_fast" and seen["compute_strict_Q"] is True
    assert seen["init_seed"] == job["init_seed"] and seen["mc_seed"] == job["mc_seed"]
    assert (seen["fx"], seen["fy"], seen["k"], seen["n"], seen["d"]) == ("poisson", "bernoulli", job["k"], 150, 15)
    assert job["phase"] == "pilot"


SMOKE = Path(os.environ.get("KEXP2_SMOKE_DIR", str(ROOT.parent / "kennkyu-kexp2/expfam/results/"
                                                   "k_selection/k_exp2_generalization_20261125/smoke")))


@pytest.mark.skipif(not (SMOKE / "per_fit.csv").exists(), reason="K-exp2 smoke states not available")
def test_evaluation_path_on_existing_smoke_state():
    """G's evaluation wrapper == the unchanged r3 evaluate_state on an existing smoke state."""
    import numpy as np
    import run_k_exp2_clap_comparison as rc
    import run_laplace_v2_main as rv
    r = next(r for r in csv.DictReader(open(SMOKE / "per_fit.csv", encoding="utf-8"))
             if r["series"] == "A" and int(r["k"]) >= 3)
    job = {k: r[k] for k in ("series", "regime", "k_true", "rep", "k", "data_seed", "x_hash", "y_hash")}
    g = runner.evaluate_saved_state(job, SMOKE / "smoke_states" / r["state_file"])
    k = int(r["k"])
    ds = rc.regenerate(r["series"], r["regime"], int(r["k_true"]), int(r["rep"]), int(r["data_seed"]), rc.bern_table())
    st = rc.load_state(SMOKE / "smoke_states" / r["state_file"], k)
    ref = rv.evaluate_state(rc.restore_model(r["series"], k, st, st["Z_last"]), np.asarray(ds.X, float),
                            np.asarray(ds.Y, float), st["Z_last"], st["Z_mean"], k, None, float("nan"))
    assert g["data_equal"] is True
    assert g["v2_C_Lap"] == ref["v2_C_Lap"] and g["digest"] == ref["digest"] and g["v1_C_Lap"] == ref["v1_C_Lap_repro"]
    c = -2 * (g["v2_phi"] + 0.5 * 150 * k * math.log(2 * math.pi) - 0.5 * g["v2_logdet"]) \
        + (k * 15 - k * (k - 1) // 2) * math.log(150)
    assert abs(c - g["v2_C_Lap"]) <= 1e-9 * abs(c)


def test_gates_with_numpy_booleans_and_pilot_audit_mode(tmp_path):
    import numpy as np
    assert runner.gate({"G1_pass": np.False_}) is not None
    assert runner.gate({"G1_pass": np.True_, "data_equal": True}) is None
    assert runner.gate({"data_equal": np.False_}) is not None
    assert aud.gate_own({"G1_pass": "False"}) == "G1" and aud.gate_own({"G1_pass": True}) is None
    p = fake_proto()
    out = tmp_path / "pilot"
    out.mkdir()
    (out / "scenario.json").write_text("{}", encoding="utf-8")
    rows = runner.build_manifest(p, "pilot")
    s = runner.finish(rows, out, runner.execute(rows, fk.fake_job, out))
    assert s["status"] == "COMPLETE"
    r = aud.audit(out, None, p, rehash=True, phase="pilot")
    assert r["PASS"] and r["B7_B8"].startswith("not computed")
