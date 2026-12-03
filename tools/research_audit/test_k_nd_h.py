"""Tests for experiment H (n / d sensitivity). Fake data except the generator / parameter-count checks.

Run: python -m pytest -q tools/research_audit/test_k_nd_h.py
"""
from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_k_nd_h as H  # noqa: E402
import analyze_k_nd_h as A  # noqa: E402

PROTO = H.load_json(H.ROOT / "reports/k_nd_sensitivity_H_20261203/protocol_H_DRAFT.json")


# ---------------------------------------------------------------- design / generator
def test_manifest_structure_and_shared_base():
    rows = H.build_manifest(PROTO, "main")
    assert len(rows) == 1000 and not H.check_manifest(PROTO, rows, "main")
    assert len({r["dataset_id"] for r in rows}) == 50                  # base counted once
    assert [r["cond"] for r in rows][:1] == ["H-n150-d15"]              # execution order
    prow = H.build_manifest(PROTO, "pilot")
    assert len(prow) == 30 and not H.check_manifest(PROTO, prow, "pilot")
    s = lambda rr: {r["data_seed"] for r in rr} | {r["init_seed"] for r in rr} | {r["mc_seed"] for r in rr}  # noqa: E731
    assert not (s(rows) & s(prow))


def test_seed_duplicate_detected():
    rows = H.build_manifest(PROTO, "main")
    bad = copy.deepcopy(rows)
    bad[5]["data_seed"] = bad[500]["data_seed"]
    assert any("data_seed" in p for p in H.check_manifest(PROTO, bad, "main"))
    bad2 = copy.deepcopy(rows)
    bad2[3]["init_seed"] = bad2[3]["data_seed"]
    assert any("overlap" in p for p in H.check_manifest(PROTO, bad2, "main"))
    bad3 = copy.deepcopy(rows) + [copy.deepcopy(rows[0])]
    assert any("duplicate" in p or "expected" in p for p in H.check_manifest(PROTO, bad3, "main"))


def test_candidate_k_validity():
    rows = H.build_manifest(PROTO, "main")
    assert all(1 <= r["k"] <= min(r["d"], 10) and r["k"] < r["d"] + 2 for r in rows)
    bad = copy.deepcopy(rows)
    bad[0]["d"] = 9                                                     # K_TRUE = 9 > d? no: K=1 ok, but K_TRUE 9 > 9? equal
    bad[19]["d"] = 8                                                    # K = 10 > d
    assert any("candidate K" in p for p in H.check_manifest(PROTO, bad, "main"))


@pytest.mark.parametrize("n,d", [(75, 15), (150, 15), (300, 15), (150, 12), (150, 30)])
def test_generated_shapes_and_signal(n, d):
    ds = H.generate(n, d, 9, 777)
    assert ds.X.shape == (n, d) and ds.Y.shape == (n, n) and ds.Z.shape == (n, 9) and ds.F.shape == (d, 9)
    assert np.allclose(ds.Y, ds.Y.T)
    assert abs(float((ds.F ** 2).sum(1).mean()) - 0.5) < 1e-12           # per-attribute signal 0.5
    assert np.allclose((ds.F ** 2).sum(0), 0.5 * d / 9)                  # per-direction 0.5 d / K
    gp = H.gen_params(n, d, 9)
    assert gp["w"] == pytest.approx(math.sqrt(3 / 9)) and gp["f_scale"] == pytest.approx(math.sqrt(0.5 * d / 9))
    assert gp["w0"] == pytest.approx(-2.022924128527151, abs=1e-15)      # frozen K-exp2 b-K9 value


def test_generator_reproducible_and_equal_to_kexp2_at_base():
    import k_exp2_design as kd
    a, b = H.generate(150, 15, 9, 4242), H.generate(150, 15, 9, 4242)
    assert kd.array_hash(a.X) == kd.array_hash(b.X) and kd.array_hash(a.Y) == kd.array_hash(b.Y)
    c = H.generate(150, 15, 9, 4243)
    assert kd.array_hash(a.X) != kd.array_hash(c.X)
    spec = kd.DatasetSpec("A", "b", 9, 0, kd.w_of("A", "b", 9), kd.w0_of("A", "b", 9, H.bern_table()),
                          kd.f_scale_of("b", 9), 4242)
    k = kd.generate(spec)
    assert kd.array_hash(a.X) == kd.array_hash(k.X) and kd.array_hash(a.Y) == kd.array_hash(k.Y)
    g = H.generate(150, 15, 9, 40261311000)                              # recorded G dataset
    assert (kd.array_hash(g.X), kd.array_hash(g.Y)) == ("99dfa5931838295e", "1e9153230d1d7384")


@pytest.mark.parametrize("d", [12, 15, 30])
def test_parameter_counts(d):
    import laplace_k_criterion as lk
    for k in range(1, 11):
        assert lk.loading_parameter_count(k, d) == k * d - k * (k - 1) // 2 == A.H_dk(k, d)
    assert (A.H_dk(9, d) - A.H_dk(8, d)) == d - 8


# ---------------------------------------------------------------- fake runs for analysis / audit
def fake_record(m, cq, v2, status="OK", v2_status="OK", v1_status="OK"):
    n, d, k = m["n"], m["d"], m["k"]
    dk = k * d - k * (k - 1) // 2
    q = -(cq - dk * math.log(n)) / 2
    logdet = 100.0 + k
    ell = -(v2 - dk * math.log(n)) / 2
    phi = ell - 0.5 * n * k * math.log(2 * math.pi) + 0.5 * logdet
    return dict(m, status=status, C_Q=repr(cq), Q_strict=repr(q), num_params=dk, v1_status=v1_status,
                v1_C_Lap=v2 if v1_status == "OK" else None, v2_status=v2_status, v2_C_Lap=v2, v2_phi=phi,
                v2_logdet=logdet, v2_ell_Lap=ell, mode_relation="SAME", data_equal=True, G1_pass=True,
                runtime_s=1.0, v2_seconds=0.1, v1_seconds=0.01, job_seconds=1.2, v2_peak_traced_MB=1.0,
                x_hash="x", y_hash="y", state_file=f"{m['fit_id']}.npz", state_sha256="0" * 64, digest="dg",
                Z_last_certificate_abs_dC=0.0, flag_multimodal=False, flag_weak_curvature=False,
                flag_nonquadratic=False, flag_saddle_encountered=False, rank_disagree=False)


def write_fake_run(tmp: Path, skip_cond=None, khat_q=6, khat_v2=9, incomplete=None):
    rows = H.build_manifest(PROTO, "main")
    run = tmp / "run"
    run.mkdir()
    with open(run / "fits.jsonl", "w", encoding="utf-8") as fh:
        for m in rows:
            if m["cond"] == skip_cond:
                continue
            k = m["k"]
            cq = 1000 + (k - khat_q) ** 2 + 0.01 * m["t"]
            v2 = 2000 + (k - khat_v2) ** 2 + 0.01 * m["t"]
            vs = "STATIONARY_NOT_PD" if incomplete and m["fit_id"] == incomplete else "OK"
            fh.write(json.dumps(fake_record(m, cq, v2, v2_status=vs)) + "\n")
    proto = dict(PROTO, status="FROZEN")
    pp = tmp / "proto.json"
    pp.write_text(json.dumps(proto), encoding="utf-8")
    return run, pp, proto


def test_analysis_selection_and_incomplete(tmp_path):
    inc = "H-n75-d15-KT9-r3-k10-t1"                                       # abnormal Hessian status
    run, pp, proto = write_fake_run(tmp_path, incomplete=inc)
    res = A.analyse(run, proto)
    s = {r["dataset_id"]: r for r in res["selection"]}
    assert len(s) == 50
    assert s["H-n150-d15-KT9-r0"]["K_hat_Q"] == 6 and s["H-n150-d15-KT9-r0"]["outcome_Q"] == "under"
    assert s["H-n150-d15-KT9-r0"]["outcome_v2"] == "exact"
    assert s["H-n75-d15-KT9-r3"]["outcome_v2"] == "INCOMPLETE" and s["H-n75-d15-KT9-r3"]["K_hat_v2"] is None
    summ = [x for x in res["summary"] if x["cond"] == "H-n75-d15" and x.get("criterion") == "C_Lap v2"][0]
    assert summ["exact"] == 9 and summ["INCOMPLETE"] == 1
    pen = {p["cond"]: p for p in res["penalty"]}
    assert pen["H-n150-d30"]["step_8_to_9"] == pytest.approx(22 * math.log(150))


def test_tie_goes_to_smaller_k(tmp_path):
    rows = [m for m in H.build_manifest(PROTO, "main") if m["dataset_id"] == "H-n150-d15-KT9-r0"]
    by = {}
    for m in rows:
        v = 5.0 if m["k"] in (8, 9) else 9.0
        by.setdefault(m["k"], {})[m["t"]] = fake_record(m, v, v)
    kh, mg, _ = A.select(by, "v2", list(range(1, 11)))
    assert kh == 8


def test_not_executed_condition_is_reported_not_imputed(tmp_path):
    run, pp, proto = write_fake_run(tmp_path, skip_cond="H-n300-d15")
    res = A.analyse(run, proto)
    assert res["condition_status"]["H-n300-d15"] == "NOT EXECUTED"
    assert not any(r["cond"] == "H-n300-d15" for r in res["selection"])
    assert len(res["selection"]) == 40


def test_analysis_refuses_record_outside_manifest(tmp_path):
    run, pp, proto = write_fake_run(tmp_path)
    with open(run / "fits.jsonl", "a", encoding="utf-8") as fh:
        m = dict(H.build_manifest(PROTO, "main")[0], fit_id="H-bogus")
        fh.write(json.dumps(fake_record(m, 1.0, 1.0)) + "\n")
    with pytest.raises(SystemExit):
        A.analyse(run, proto)
    run2, _, proto2 = write_fake_run(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path)
    lines = (run2 / "fits.jsonl").read_text(encoding="utf-8").splitlines()
    r0 = json.loads(lines[0])
    r0["data_seed"] += 1
    (run2 / "fits.jsonl").write_text("\n".join([json.dumps(r0)] + lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        A.analyse(run2, proto2)


def _audit(run, pp, an, extra=()):
    return subprocess.run([sys.executable, str(HERE / "audit_k_nd_h_independent.py"), "--run", str(run),
                           "--protocol", str(pp), "--analysis", str(an), "--out", str(run / "audit.json"), *extra],
                          capture_output=True, text=True)


def test_audit_passes_and_detects_tampering(tmp_path):
    run, pp, proto = write_fake_run(tmp_path)
    an = tmp_path / "an"
    an.mkdir()
    res = A.analyse(run, proto)
    for name in ("selection", "summary"):
        H.write_csv(an / f"{name}.csv", res[name])
    _audit(run, pp, an)
    assert json.loads((run / "audit.json").read_text())["PASS"] is True
    # tamper 1: a C_Q value no longer matches -2Q + p_K ln n
    lines = (run / "fits.jsonl").read_text(encoding="utf-8").splitlines()
    r = json.loads(lines[10])
    r["C_Q"] = repr(float(r["C_Q"]) - 50.0)
    (run / "fits.jsonl").write_text("\n".join(lines[:10] + [json.dumps(r)] + lines[11:]) + "\n", encoding="utf-8")
    _audit(run, pp, an)
    rep = json.loads((run / "audit.json").read_text())
    assert rep["PASS"] is False and "C5" in rep["failed"]
    # tamper 2: the analysis selection table is edited
    run2, pp2, proto2 = write_fake_run(tmp_path / "x") if (tmp_path / "x").mkdir() is None else None
    an2 = tmp_path / "an2"
    an2.mkdir()
    res2 = A.analyse(run2, proto2)
    res2["selection"][0]["K_hat_Q"] = 9
    res2["selection"][0]["outcome_Q"] = "exact"
    for name in ("selection", "summary"):
        H.write_csv(an2 / f"{name}.csv", res2[name])
    _audit(run2, pp2, an2)
    rep2 = json.loads((run2 / "audit.json").read_text())
    assert rep2["PASS"] is False and "C7" in rep2["failed"]


# ---------------------------------------------------------------- execution machinery
def test_stop_and_resume_with_fake_job(tmp_path):
    rows = [m for m in H.build_manifest(PROTO, "pilot")][:8]
    job = lambda j: fake_record({k: v for k, v in j.items() if not k.startswith("_")}, 1.0, 1.0)  # noqa: E731
    s1 = H.G.execute(rows, job, tmp_path / "r", workers=0, gate_fn=H.gate, max_new_jobs=3)
    assert s1["status"] == "PARTIAL" and s1["n_done"] == 3
    s2 = H.G.execute(rows, job, tmp_path / "r", workers=0, gate_fn=H.gate)
    assert s2["status"] == "COMPLETE" and s2["new_this_call"] == 5
    done, _ = H.read_done(tmp_path / "r" / "fits.jsonl")
    assert len(done) == 8


def test_gate_stops_on_numpy_false_g1(tmp_path):
    rows = H.build_manifest(PROTO, "pilot")[:4]

    def job(j):
        r = fake_record({k: v for k, v in j.items() if not k.startswith("_")}, 1.0, 1.0)
        r["G1_pass"] = np.bool_(False)
        return r
    s = H.G.execute(rows, job, tmp_path / "r", workers=0, gate_fn=H.gate)
    assert s["status"] == "STOPPED" and "G1" in s["stop_reason"]


def test_protocol_mismatch_refused():
    p = copy.deepcopy(PROTO)
    assert "protocol is not FROZEN" in H.check_protocol(p)
    p["status"] = "FROZEN"
    p["code_sha256"] = {f: "0" * 64 for f in H.FROZEN_CODE_FILES}
    p["settings"] = H.current_settings()
    probs = H.check_protocol(p)
    assert any("code differs" in x for x in probs)
    p["code_sha256"] = {f: H.G.file_sha_lf(f) for f in H.FROZEN_CODE_FILES}
    assert not H.check_protocol(p)
    p["settings"] = json.loads(json.dumps(p["settings"]))
    p["settings"]["generator"]["NUM_ITER"] = 40
    assert any("settings" in x for x in H.check_protocol(p))
    p["settings"] = H.current_settings()
    p["manifest_sha256_main"] = "f" * 64
    assert any("manifest" in x for x in H.check_protocol(p))


def test_seed_scan_main_strict_pilot_own_only(tmp_path, monkeypatch):
    import design_check_G_20261202 as dc
    rows = H.build_manifest(PROTO, "main")
    prow = H.build_manifest(PROTO, "pilot")
    pil = {r["data_seed"] for r in prow} | {r["init_seed"] for r in prow} | {r["mc_seed"] for r in prow}
    monkeypatch.setattr(dc, "git_ref_seeds", lambda repo: ({"n_refs": 0, "n_blobs": 0}, set()))
    monkeypatch.setattr(H, "own_pilot_seeds", lambda: set(pil))
    monkeypatch.setattr(dc, "existing_seeds", lambda roots, ex: (set(pil), 1))
    assert H.seed_disjointness(PROTO, ["x"], "repo")["PASS"] is True          # own pilot record only
    monkeypatch.setattr(dc, "existing_seeds", lambda roots, ex: (set(pil) | {rows[0]["init_seed"]}, 1))
    assert H.seed_disjointness(PROTO, ["x"], "repo")["PASS"] is False         # a main seed exists elsewhere
    monkeypatch.setattr(H, "own_pilot_seeds", lambda: set())
    monkeypatch.setattr(dc, "existing_seeds", lambda roots, ex: (set(pil), 1))
    assert H.seed_disjointness(PROTO, ["x"], "repo")["PASS"] is False         # pilot seeds not from H's record
