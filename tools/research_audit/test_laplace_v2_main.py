"""Tests of the Laplace v2 main runner core, analysis and independent audit on FAKE data
(laplace_v2_main_fakes.py), plus the runner's safety checks. No research result is used,
except the optional consistency check on technical smoke states (skipped if absent)."""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src"):
    sys.path.insert(0, str(ROOT / _p))

import analyze_laplace_v2_main as ana                  # noqa: E402
import audit_laplace_v2_main_independent as aud        # noqa: E402
import laplace_v2_main_core as core                    # noqa: E402
import laplace_v2_main_fakes as fk                     # noqa: E402

EXPECTED = {"S": 160}                                  # 8 datasets x 20 states


def allowed(a, b):
    return a["dataset_id"][:2] == b["dataset_id"][:2] == "D7" and a["k"] == b["k"] \
        and a["t"] == b["t"] and {a["regime"], b["regime"]} == {"a", "b"}


@pytest.fixture()
def world(tmp_path):
    rows = fk.make_world(tmp_path)
    for r in rows:
        r["_root"] = str(tmp_path)
    return tmp_path, rows


def run_all(tmp, rows, **kw):
    out = tmp / "run"
    s = core.run(rows, fk.fake_evaluate, out, gate_fn=_gate, **kw)
    return out, s


def _gate(rec):
    if not rec.get("npz_sha256_ok"):
        return "NPZ sha256"
    if rec.get("v1_repro_bitwise") is False:
        return "R"
    return None


def assemble_and_analyze(tmp, rows, out):
    table = core.assemble(rows, out)
    core.write_csv(out / "per_state.csv", table)
    res = ana.analyze(list(csv.DictReader(open(out / "per_state.csv", encoding="utf-8"))))
    ad = tmp / "ana"
    ad.mkdir(exist_ok=True)
    ana.write_csv(ad / "selection_by_dataset.csv", res.pop("_sel"))
    ana.write_csv(ad / "summary_by_cell.csv", res.pop("_cells"))
    (ad / "analysis.json").write_text(json.dumps(res, default=str), encoding="utf-8")
    return res, ad


def originals(rows):
    return {(r["source"], r["fit_id"]): dict(sha=r["state_sha256"], v1_status=r["v1_status"],
                                             v1_C=float(r["v1_C_Lap"]), C_Q=float(r["C_Q"]))
            for r in rows}


# -------------------------------------------------------------- target checks / preflight
def test_targets_ok_and_duplicates(world):
    tmp, rows = world
    rep = core.check_targets(rows, EXPECTED, allowed_duplicate=allowed)
    assert rep["n_unique_states"] == 140 and rep["n_duplicate_groups"] == 20
    assert len(core.duplicate_map(rows)) == 20
    assert not core.verify_npz(rows, lambda r: tmp / r["state_rel"])


def test_targets_reject_missing_row(world):
    _, rows = world
    with pytest.raises(core.PreflightError):
        core.check_targets(rows[:-1], EXPECTED, allowed_duplicate=allowed)


def test_targets_reject_unexpected_duplicate_and_excluded_series(world):
    _, rows = world
    with pytest.raises(core.PreflightError):
        core.check_targets(rows, EXPECTED, allowed_duplicate=None)
    bad = [dict(r) for r in rows]
    bad[0]["series"] = "C"
    with pytest.raises(core.PreflightError):
        core.check_targets(bad, EXPECTED, allowed_duplicate=allowed)


def test_sha_mismatch_detected_in_preflight_and_run(world):
    tmp, rows = world
    p = tmp / rows[0]["state_rel"]
    p.write_bytes(p.read_bytes() + b"x")
    assert core.verify_npz(rows, lambda r: tmp / r["state_rel"])
    out, s = run_all(tmp, rows)
    assert s["status"] == "STOPPED" and "NPZ" in s["stop_reason"]
    with pytest.raises(RuntimeError):
        core.assemble(rows, out)


# -------------------------------------------------------------- execution
def test_complete_run_duplicates_evaluated_once(world):
    tmp, rows = world
    out, s = run_all(tmp, rows)
    assert s["status"] == "COMPLETE" and s["n_done"] == 140
    lines = (out / "state_results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 140
    table = core.assemble(rows, out)
    assert len(table) == 160
    twins = [r for r in table if r["dataset_id"] == "D7-b"]
    assert all(r["evaluated_as"].startswith("S|D7-a") for r in twins)


def test_interrupt_and_resume_equals_uninterrupted(world, tmp_path_factory):
    tmp, rows = world
    out = tmp / "run"
    s1 = core.run(rows, fk.fake_evaluate, out, max_new_jobs=17)
    assert s1["status"] == "PARTIAL" and s1["n_done"] == 17
    with pytest.raises(RuntimeError):
        core.assemble(rows, out)                        # partial never assembled
    # simulate a crash mid-write: truncated trailing line
    with open(out / "state_results.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"state_sha256": "trunc')
    s2 = core.run(rows, fk.fake_evaluate, out)
    assert s2["status"] == "COMPLETE"
    events = (out / "run_events.jsonl").read_text(encoding="utf-8")
    assert "truncated" in events
    ref = tmp / "ref"
    core.run(rows, fk.fake_evaluate, ref)
    a = {r["fit_id"]: r for r in core.assemble(rows, out)}
    b = {r["fit_id"]: r for r in core.assemble(rows, ref)}
    assert all(a[k]["digest"] == b[k]["digest"] for k in a)


def test_gate_R_stops_run(world):
    tmp, rows = world
    rows[5]["_force_R"] = False
    out, s = run_all(tmp, rows)
    assert s["status"] == "STOPPED" and s["stop_reason"].startswith("GATE: R")


def test_parallel_equals_sequential(world):
    tmp, rows = world
    o1 = tmp / "seq"
    o2 = tmp / "par"
    core.run(rows, fk.fake_evaluate, o1)
    s = core.run(rows, fk.fake_evaluate, o2, workers=2, mem_available_mb=lambda: 1e9)
    assert s["status"] == "COMPLETE"
    a = {r["fit_id"]: r["digest"] for r in core.assemble(rows, o1)}
    b = {r["fit_id"]: r["digest"] for r in core.assemble(rows, o2)}
    assert a == b


def test_memory_stop_is_partial(world):
    tmp, rows = world
    s = core.run(rows, fk.fake_evaluate, tmp / "mem", workers=2, mem_available_mb=lambda: 10.0,
                 mem_stop_mb=1500.0)
    assert s["status"] == "STOPPED" and s["stop_reason"].startswith("RESOURCE")


# -------------------------------------------------------------- analysis
def test_analysis_outcomes(world):
    tmp, rows = world
    out, _ = run_all(tmp, rows)
    res, ad = assemble_and_analyze(tmp, rows, out)
    sel = {r["dataset_id"]: r for r in csv.DictReader(open(ad / "selection_by_dataset.csv",
                                                           encoding="utf-8"))}
    assert sel["D1-a"]["outcome_v2"] == "exact"
    assert sel["D2-a"]["K_hat_Lap_v2"] == "3"                         # tie -> smaller K
    assert sel["D3-a"]["outcome_v1"] == "INCOMPLETE" and sel["D3-a"]["outcome_v2"] == "exact"
    assert sel["D4-a"]["outcome_v1"] == "INCOMPLETE" and sel["D4-a"]["outcome_v2"] == "over"
    assert sel["D4-a"]["in_F35"] == "True" and sel["D3-a"]["in_F35"] == "False"
    assert sel["D5-a"]["outcome_v1"] == sel["D5-a"]["outcome_v2"] == "under"
    assert sel["D6-a"]["outcome_v2"] == "INCOMPLETE" and sel["D6-a"]["outcome_v1"] == "exact"
    A = res["A_numerical"]
    assert A["recovered_v1_fail_to_v2_ok"] == 2 and A["new_fail_v1_ok_to_v2_not_ok"] == 1
    assert A["mode_relation"]["DIFFERENT"] == 2                       # D7-a and D7-b rows
    B = res["B_selection"]
    assert B["all"]["n"] == 8 and B["unique"]["n"] == 7               # D7 twin counted once
    C = res["C_focus"]
    assert C["F56"]["all"]["n"] == 2 and C["F35"]["all"]["n"] == 1
    assert C["F35"]["new_over_selection_v2"] == ["D4-a|S"]
    assert C["primary_question_new_over_selection_anywhere"] == {"all": 1, "unique": 1}


def test_analysis_refuses_incomplete_dataset(world):
    tmp, rows = world
    out, _ = run_all(tmp, rows)
    table = core.assemble(rows, out)
    with pytest.raises(RuntimeError):
        ana.analyze([r for r in table if r["fit_id"] != "D1-a-k01-t0"])


# -------------------------------------------------------------- independent audit
def test_audit_passes_and_detects_tampering(world):
    tmp, rows = world
    out, _ = run_all(tmp, rows)
    _, ad = assemble_and_analyze(tmp, rows, out)
    kw = dict(originals=originals(rows), expected=EXPECTED, d=fk.D_FAKE)
    chk = aud.audit(out, ad, **kw)
    assert chk["PASS"], chk
    # tamper with the analysis selection
    p = ad / "selection_by_dataset.csv"
    sel = list(csv.DictReader(open(p, encoding="utf-8")))
    row = next(r for r in sel if r["dataset_id"] == "D4-a")
    assert row["K_hat_Lap_v2"] == "9"
    row["K_hat_Lap_v2"], row["outcome_v2"] = "4", "exact"
    core.write_csv(p, sel)
    chk2 = aud.audit(out, ad, **kw)
    assert not chk2["A5_selection_ok"] and not chk2["PASS"]


def test_audit_detects_formula_and_v1_mismatch(world):
    tmp, rows = world
    out, _ = run_all(tmp, rows)
    _, ad = assemble_and_analyze(tmp, rows, out)
    p = out / "per_state.csv"
    rs = list(csv.DictReader(open(p, encoding="utf-8")))
    rs[0]["v2_C_Lap"] = str(float(rs[0]["v2_C_Lap"]) + 1e-3)
    core.write_csv(p, rs)
    chk = aud.audit(out, ad, originals=originals(rows), expected=EXPECTED, d=fk.D_FAKE)
    assert not chk["A4_formula_ok"] and not chk["PASS"]
    org = originals(rows)
    org[("S", rows[0]["fit_id"])]["v1_status"] = "NOT_STATIONARY"
    assert not aud.audit(out, ad, originals=org, expected=EXPECTED, d=fk.D_FAKE)["A7_v1_correspondence"]


def test_audit_detects_double_evaluation(world):
    tmp, rows = world
    out, _ = run_all(tmp, rows)
    _, ad = assemble_and_analyze(tmp, rows, out)
    lines = (out / "state_results.jsonl").read_text(encoding="utf-8").splitlines()
    (out / "state_results.jsonl").write_text("\n".join(lines + lines[:1]) + "\n", encoding="utf-8")
    chk = aud.audit(out, ad, originals=originals(rows), expected=EXPECTED, d=fk.D_FAKE)
    assert not chk["A2_each_unique_state_once"] and not chk["PASS"]
    with pytest.raises(RuntimeError):
        core.assemble(rows, out)


# -------------------------------------------------------------- real runner safety
def test_runner_refuses_unfrozen_protocol(tmp_path):
    import run_laplace_v2_main as runner
    a = Namespace(protocol=str(ROOT / "reports/laplace_v2_design_20261202/protocol_v2_draft.json"),
                  preflight=str(tmp_path / "none.json"), out=str(tmp_path / "o"),
                  states_root="x", states_root_mixA="y", workers=1, mem_stop_mb=1.0,
                  resume=False)
    with pytest.raises(SystemExit) as e:
        runner.cmd_run(a)
    assert "not FROZEN" in str(e.value)
    assert not (tmp_path / "o").exists()


SMOKE = Path(os.environ.get("KEXP2_SMOKE_DIR", str(ROOT.parent / "kennkyu-kexp2/expfam/results/"
                                                   "k_selection/k_exp2_generalization_20261125/smoke")))


@pytest.mark.skipif(not (SMOKE / "smoke_states").is_dir(), reason="smoke NPZ not available")
def test_main_evaluate_state_matches_pilot_on_smoke():
    """The main runner's evaluate_state reproduces the pilot's evaluate_pair (shared fields)."""
    import numpy as np
    import laplace_k_criterion as lk
    import run_k_exp2_clap_comparison as rc
    import run_laplace_v2_main as runner
    import run_laplace_v2_pilot as pilot
    rows = [r for r in csv.DictReader(open(SMOKE / "per_fit.csv", encoding="utf-8"))
            if r["series"] != "C"][:3]
    for r in rows:
        k = int(r["k"])
        ds = rc.regenerate(r["series"], r["regime"], int(r["k_true"]), int(r["rep"]),
                           int(r["data_seed"]), rc.bern_table())
        st = rc.load_state(SMOKE / "smoke_states" / r["state_file"], k)
        X, Y = np.asarray(ds.X, float), np.asarray(ds.Y, float)
        r1 = lk.laplace_log_observed(rc.restore_model(r["series"], k, st, st["Z_last"]), X, Y,
                                     st["Z_last"])
        c1 = lk.calc_C_Lap(r1, d_K=lk.loading_parameter_count(k, 15), N=150)["C_Lap"]
        a = runner.evaluate_state(rc.restore_model(r["series"], k, st, st["Z_last"]), X, Y,
                                  st["Z_last"], st["Z_mean"], k, r1.status, c1)
        b = pilot.evaluate_pair(rc.restore_model(r["series"], k, st, st["Z_last"]), X, Y,
                                st["Z_last"], st["Z_mean"], k, r1.status, c1)
        assert a["v2_C_Lap"] == b["v2_C_Lap_primary"] and a["v2_status"] == b["v2_status"]
        assert a["G1_pass"] == b["G1_pass"] and a["v1_repro_bitwise"] and b["v1_repro_bitwise"]
        c = -2 * (a["v2_phi"] + 0.5 * 150 * k * math.log(2 * math.pi) - 0.5 * a["v2_logdet"]) \
            + lk.loading_parameter_count(k, 15) * math.log(150)
        assert abs(c - a["v2_C_Lap"]) <= 1e-9 * abs(c)


def test_check_protocol_binds_code_and_settings(tmp_path):
    import run_laplace_v2_main as runner
    good = {"status": "FROZEN", "settings": json.loads(json.dumps(runner.current_settings())),
            "code_sha256": {f_: runner.file_sha(f_) for f_ in runner.FROZEN_CODE_FILES}}
    assert runner.check_protocol(good) == []
    bad = json.loads(json.dumps(good))
    bad["code_sha256"]["tools/research_audit/analyze_laplace_v2_main.py"] = "0" * 64
    assert any("code differs" in x for x in runner.check_protocol(bad))
    bad = json.loads(json.dumps(good))
    bad["settings"]["v2_defaults"]["eps_decrement"] = 1e-10
    assert any("settings" in x for x in runner.check_protocol(bad))
    bad = json.loads(json.dumps(good))
    bad["status"] = "DRAFT"
    assert any("not FROZEN" in x for x in runner.check_protocol(bad))
    bad = json.loads(json.dumps(good))
    del bad["code_sha256"]["tools/research_audit/laplace_v2_main_core.py"]
    assert any("exactly" in x for x in runner.check_protocol(bad))
