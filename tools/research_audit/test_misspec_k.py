"""Tests for P0-2 MISSPEC-K (design, reuse procedure S1-S4, runner guards, analysis).

No real data are generated, no fit is run, no existing fit / CSV / NPZ is read.
Data generation, EM, git and file reads of the reference commit are replaced by mocks.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in ("expfam/src", "expfam/src/experimental", "reproduction/src", "tools/research_audit"):
    sys.path.insert(0, str(ROOT / _p))

import k_exp2_design as kd  # noqa: E402
import misspec_k_design as md  # noqa: E402
import misspec_k_reuse as ru  # noqa: E402
import run_misspec_k as rk  # noqa: E402
import analyze_misspec_k as an  # noqa: E402


# ============================================================================ design

def test_counts_and_combinations():
    wrong = md.build_wrong_manifest()
    assert len(wrong) == 1600 == md.EXPECTED_WRONG_FITS
    assert {a: sum(r["arm"] == a for r in wrong) for a in md.ARMS} == {"W1": 400, "W2": 400, "W3": 400, "W4": 400}
    combos = {(r["arm"], r["k_true"], r["rep"], r["k"], r["t"]) for r in wrong}
    assert len(combos) == 4 * 2 * 10 * 10 * 2
    assert len(md.build_correct_rerun_manifest()) == 1200 == md.EXPECTED_CORRECT_RERUN_FITS
    assert len(md.s4_refit_jobs()) == 6
    assert len(md.datasets()) == 60
    assert sorted({r["k"] for r in wrong}) == list(range(1, 11))
    assert {r["regime"] for r in wrong} == {"a"} and {r["k_true"] for r in wrong} == {3, 7}


def test_fit_ids_unique_and_disjoint_from_kexp2():
    wrong, cor, s4 = md.build_wrong_manifest(), md.build_correct_rerun_manifest(), md.s4_refit_jobs()
    ids = [r["fit_id"] for r in wrong + cor + s4]
    assert len(ids) == len(set(ids))
    kexp2_ids = {r["fit_id"] for r in kd.build_manifest()}          # pure manifest, no data
    assert not (set(ids) & kexp2_ids)
    assert {r["kexp2_fit_id"] for r in wrong} <= kexp2_ids


def test_arm_definitions():
    for arm, a in md.ARMS.items():
        true = kd.SERIES[a["data_series"]]
        assert (a["fit_family_x"], a["fit_family_y"]) != true, arm     # every arm is misspecified
    w1, w2 = md.ARMS["W1"], md.ARMS["W2"]
    assert {k: v for k, v in w1.items() if k not in ("preprocess", "changes")} == \
           {k: v for k, v in w2.items() if k not in ("preprocess", "changes")}
    assert (w1["preprocess"], w2["preprocess"]) == ("none", "center_columns")
    assert md.ARMS["W3"]["fit_family_y"] == kd.SERIES["C"][1]        # only X changes in W3
    assert md.ARMS["W4"]["fit_family_x"] == kd.SERIES["O"][0]        # only Y changes in W4
    for r in md.build_correct_rerun_manifest():
        assert (r["fit_family_x"], r["fit_family_y"]) == kd.SERIES[r["series"]]


def test_seed_rules_unique_and_paired():
    wrong = md.build_wrong_manifest()
    by_ds = {}
    for r in wrong:
        by_ds.setdefault(r["dataset_id"], set()).add(r["data_seed"])
    assert all(len(v) == 1 for v in by_ds.values())
    ds_seeds = [next(iter(v)) for v in by_ds.values()]
    assert len(ds_seeds) == len(set(ds_seeds))                        # one seed per dataset
    pairs = {}
    for r in wrong:
        pairs.setdefault((r["dataset_id"], r["t"]), set()).add((r["init_seed"], r["mc_seed"]))
    assert all(len(v) == 1 for v in pairs.values())                  # identical across arms and K
    flat = [s for v in pairs.values() for p in v for s in p]
    assert len(flat) == len(set(flat))                                # unique across (dataset, t)
    assert not (set(flat) & set(ds_seeds))
    kexp2 = {r["fit_id"]: r for r in kd.build_manifest()}
    for r in wrong:                                                   # same seeds as the K-exp2 fit
        k = kexp2[r["kexp2_fit_id"]]
        assert (k["data_seed"], k["init_seed"], k["mc_seed"]) == (r["data_seed"], r["init_seed"], r["mc_seed"])
    assert kd.data_seed("A", 3, 0) == 20261228000                     # F10 of the plan


def test_preprocess():
    X = np.arange(12.0).reshape(4, 3) ** 2
    same, rec = md.preprocess(X, "none")
    assert same is X and rec == {"preprocess": "none"}
    c, rec = md.preprocess(X, "center_columns")
    assert np.allclose(c.mean(axis=0), 0.0) and np.allclose(c - X, -X.mean(axis=0))
    assert len(rec["column_mean_hash"]) == 16
    with pytest.raises(ValueError):
        md.preprocess(X, "log")


# ============================================================================ reuse S1-S4

def _files(**kw):
    return {k: (v.encode() if isinstance(v, str) else v) for k, v in kw.items()}


def test_import_closure_finds_unlisted_modules():
    files = {"pkg/a.py": "import b\nfrom c import x\nimport numpy\n", "pkg/b.py": "", "pkg/c.py": "import b\n"}
    got = ru.import_closure(["pkg/a.py"], files.get, ["pkg"])
    assert got == ["pkg/a.py", "pkg/b.py", "pkg/c.py"]


def _s1(cur, ref, listed):
    return ru.s1_code(listed, lambda p: cur.get(p), lambda p: ref.get(p), ["pkg"])


def test_s1_pass_and_fail_cases():
    cur = _files(**{"pkg/a.py": "import b\n", "pkg/b.py": "x=1\n"})
    listed = {"pkg/a.py": ru.sha256_bytes(cur["pkg/a.py"])}
    ok = _s1(cur, dict(cur), listed)
    assert ok["status"] == "PASS" and ok["n_not_in_kexp2_list"] == 1
    changed_import = dict(cur, **{"pkg/b.py": b"x=2\n"})
    assert _s1(changed_import, cur, listed)["status"] == "FAIL"        # unlisted import changed
    assert _s1(cur, {"pkg/a.py": cur["pkg/a.py"]}, listed)["status"] == "FAIL"   # missing at reference
    assert _s1(cur, dict(cur), {"pkg/a.py": "0" * 64})["status"] == "FAIL"       # bad frozen code SHA


def test_s1_is_line_ending_independent_and_requires_clean_tree():
    blob = {"pkg/a.py": b"import b\nx = 1\n", "pkg/b.py": b"y = 2\n"}          # LF blobs (HEAD = reference)
    wt = {k: v.replace(b"\n", b"\r\n") for k, v in blob.items()}             # CRLF working tree
    frozen_crlf = {"pkg/a.py": ru.sha256_bytes(wt["pkg/a.py"])}              # K-exp2 hashed working-tree bytes
    r = ru.s1_code(frozen_crlf, blob.get, dict(blob).get, ["pkg"], read_worktree=wt.get, is_clean=lambda p: True)
    assert r["status"] == "PASS"
    assert {f["file"]: f["frozen_matches"] for f in r["files"]} == {"pkg/a.py": "WORKTREE_BYTES", "pkg/b.py": "NOT_LISTED"}
    frozen_lf = {"pkg/a.py": ru.sha256_bytes(blob["pkg/a.py"])}
    assert ru.s1_code(frozen_lf, blob.get, blob.get, ["pkg"], read_worktree=wt.get)["files"][0]["frozen_matches"] == "BLOB_BYTES"
    dirty = ru.s1_code(frozen_crlf, blob.get, blob.get, ["pkg"], read_worktree=wt.get,
                       is_clean=lambda p: p != "pkg/b.py")
    assert dirty["status"] == "FAIL"                                          # modified unlisted import
    old = dict(blob, **{"pkg/b.py": b"y = 3\n"})
    assert ru.s1_code(frozen_crlf, blob.get, old.get, ["pkg"], read_worktree=wt.get)["status"] == "FAIL"


def test_s2_records_and_marks_scipy_uncheckable():
    env = {"python": "3.13.14", "numpy": "2.3.5", "scipy": "1.16.3", "platform": "X",
           "blas_threads_env": {"OMP_NUM_THREADS": "1"}}
    r = ru.s2_env(env, {"python": "3.13.14 (tags...)", "numpy": "2.3.5", "blas_threads": 1, "platform": "Y"})
    assert r["status"] == "RECORDED" and r["recorded_items_match"] is True
    assert r["checks"]["scipy"]["match"] == "UNCHECKABLE_NOT_RECORDED_IN_REFERENCE"
    r2 = ru.s2_env(dict(env, numpy="2.4.0"), {"python": "3.13.14", "numpy": "2.3.5", "blas_threads": 1})
    assert r2["recorded_items_match"] is False


def _fake_data(series, kt, rep):
    rng = np.random.default_rng(abs(hash((series, kt, rep))) % 2**32)    # NOT K-exp2 data
    return SimpleNamespace(X=rng.normal(size=(5, 3)), Y=rng.normal(size=(5, 5)))


def test_s3_pass_and_stop_on_bad_hash():
    dss = [("A", 3, 0), ("C", 7, 1)]
    ref = {md.dataset_id(*x): (kd.array_hash(_fake_data(*x).X), kd.array_hash(_fake_data(*x).Y)) for x in dss}
    assert ru.s3_data(dss, md.dataset_id, _fake_data, kd.array_hash, ref)["status"] == "PASS"
    bad = dict(ref)
    bad[md.dataset_id("C", 7, 1)] = ("0" * 16, ref[md.dataset_id("C", 7, 1)][1])
    with pytest.raises(ru.ReuseStop):
        ru.s3_data(dss, md.dataset_id, _fake_data, kd.array_hash, bad)
    with pytest.raises(ru.ReuseStop):                                          # missing reference
        ru.s3_data(dss, md.dataset_id, _fake_data, kd.array_hash, {})
    with pytest.raises(ru.ReuseStop):                                          # ambiguous reference
        ru.reference_hashes([{"dataset_id": "d", "x_hash": "1", "y_hash": "2"},
                             {"dataset_id": "d", "x_hash": "1", "y_hash": "3"}])


def _ref_rows(values):
    return {j["kexp2_fit_id"]: {"status": "OK", "Q_strict": repr(q), "C_Q": repr(c)}
            for j, (q, c) in zip(md.s4_refit_jobs(), values)}


def test_s4_bitwise_vs_tolerance():
    vals = [(-1000.0 - i / 3, 2500.0 + i / 7) for i in range(6)]
    ref = _ref_rows(vals)
    by_job = {j["fit_id"]: v for j, v in zip(md.s4_refit_jobs(), vals)}
    exact = lambda j: {"status": "OK", "Q_strict": repr(by_job[j["fit_id"]][0]), "C_Q": repr(by_job[j["fit_id"]][1])}  # noqa: E731
    assert ru.s4_refit(md.s4_refit_jobs(), exact, ref)["status"] == "PASS"
    def near(j):                                   # agrees to ~1e-15 relative, not bitwise
        q, c = by_job[j["fit_id"]]
        return {"status": "OK", "Q_strict": repr(float(np.nextafter(q, 0.0))), "C_Q": repr(float(np.nextafter(c, 0.0)))}
    r = ru.s4_refit(md.s4_refit_jobs(), near, ref)
    assert r["status"] == "FAIL"
    assert all(f["tolerance_diagnostic_not_used_for_decision"]["rel_diff_C_Q"] < 1e-12 for f in r["fits"])
    failed = lambda j: {"status": "FAILED", "Q_strict": "", "C_Q": ""}  # noqa: E731
    assert ru.s4_refit(md.s4_refit_jobs(), failed, ref)["status"] == "FAIL"


def _steps(s1="PASS", s3="PASS", s4="PASS"):
    return {"S1": {"status": s1}, "S2": {"status": "RECORDED"}, "S3": {"status": s3}, "S4": {"status": s4}}


def test_rule_outcome_and_fixed_schema(tmp_path):
    d = ru.build_decision(_steps(), "p" * 64, "h" * 40, now="2026-11-30T00:00:00+09:00")
    assert d["rule_outcome"] == "REUSE_ELIGIBLE"
    assert d["auto_start"] is False and d["human_gate"] == {
        "id": "H-P2", "status": "PENDING",
        "required_action": "a human writes reuse_approval.json; nothing starts automatically"}
    assert tuple(sorted(d)) == tuple(sorted(ru.DECISION_KEYS))
    assert d["rerun_fit_count_if_rerun"] == 1200
    for bad in (_steps(s1="FAIL"), _steps(s4="FAIL")):
        assert ru.build_decision(bad, "p" * 64, "h" * 40)["rule_outcome"] == "RERUN_REQUIRED"
    with pytest.raises(ru.ReuseStop):
        ru.build_decision({"S1": {"status": "PASS"}}, "p", "h")
    p = tmp_path / "reuse_decision.json"
    sha = ru.write_decision(p, d)
    assert json.loads(p.read_text(encoding="utf-8")) == d and len(sha) == 64
    with pytest.raises(FileExistsError):                              # never overwritten
        ru.write_decision(p, d)
    tampered = dict(d, rule_outcome="REUSE_ELIGIBLE", steps=_steps(s4="FAIL"))
    with pytest.raises(ru.ReuseStop):
        ru.validate_decision(tampered)
    with pytest.raises(ru.ReuseStop):
        ru.validate_decision(dict(d, auto_start=True))
    with pytest.raises(ru.ReuseStop):
        ru.validate_decision({**d, "extra": 1})


def test_rule_sha_is_checked_against_protocol():
    ru.check_rule_frozen({"reuse_rule_sha256": ru.RULE_SHA256})
    with pytest.raises(ru.ReuseStop):
        ru.check_rule_frozen({"reuse_rule_sha256": "0" * 64})


def _approval(decision_path, outcome, **kw):
    a = {"decision_sha256": ru.sha256_bytes(Path(decision_path).read_bytes()), "approved_outcome": outcome,
         "approved_by": "researcher", "approval_reference": "issue comment", "approved_at": "2026-12-01"}
    a.update(kw)
    return a


def test_approval_rules(tmp_path):
    ok_p, rr_p = tmp_path / "ok.json", tmp_path / "rr.json"
    ru.write_decision(ok_p, ru.build_decision(_steps(), "p", "h"))
    ru.write_decision(rr_p, ru.build_decision(_steps(s4="FAIL"), "p", "h"))
    assert ru.check_approval(ok_p, _approval(ok_p, "REUSE")) == "REUSE"
    assert ru.check_approval(ok_p, _approval(ok_p, "RERUN")) == "RERUN"
    assert ru.check_approval(rr_p, _approval(rr_p, "RERUN")) == "RERUN"
    for bad in (_approval(rr_p, "REUSE"), _approval(rr_p, "RERUN", decision_sha256="0" * 64),
                _approval(rr_p, "RERUN", approved_by=" "), _approval(rr_p, "MAYBE")):
        with pytest.raises(ru.ReuseStop):
            ru.check_approval(rr_p, bad)


# ============================================================================ runner

def _fake_em(target_by_arm):
    """Mock of run_em_experimental: C_Q(K) = 50 (K - target)^2 + 3000; records its inputs."""
    calls = []

    def fit(X, Y, job):
        calls.append((job["fit_id"], job["fit_family_x"], job["fit_family_y"], X.mean(axis=0).copy()))
        tgt = target_by_arm[job["arm"]][(job["dataset_id"], job["t"])]
        cq = 50.0 * (job["k"] - tgt) ** 2 + 3000.0
        npar = job["k"] * md.D - job["k"] * (job["k"] - 1) // 2
        return {"Q_strict": -(cq - npar * math.log(md.N)) / 2, "bic": cq, "num_params": npar,
                "mstep_q_history": [{"q_after": -1.0, "decreased": False}, {"q_after": -0.9, "decreased": False}],
                "F": np.zeros((2, 2)), "sigma": np.ones(2), "w0": 0.0, "w": 1.0, "q_bic_failed": False,
                "retry_count": 0, "replacement_count": 0, "seed_rescue_count": 0, "nan_count": 0,
                "sigma_y_est": 1.0, "failure_reason": None}
    return fit, calls


def _fake_gen(series, kt, rep, table):
    rng = np.random.default_rng(1000 * kt + rep)
    return SimpleNamespace(X=rng.poisson(2.0, size=(6, 4)).astype(float), Y=rng.integers(0, 2, size=(6, 6)).astype(float))


def test_fit_one_passes_fit_family_and_centred_x():
    fit, calls = _fake_em({"W2": {(md.dataset_id("A", 3, 0), 0): 3}})
    job = next(j for j in md.build_wrong_manifest() if j["arm"] == "W2" and j["rep"] == 0 and j["t"] == 0 and j["k_true"] == 3)
    row = rk.fit_one(job, None, None, generate_fn=_fake_gen, fit_fn=fit, validate_fn=lambda *a: None)
    assert row["status"] == "OK" and row["fit_family_x"] == "gaussian" and row["true_family_x"] == "poisson"
    assert np.allclose(calls[0][3], 0.0)                               # W2 received centred X
    assert row["x_hash"] != row["x_used_hash"] and row["column_mean_hash"]
    assert float(row["C_Q_recomputed_absdiff"]) < 1e-9


def test_fit_one_records_failure_once():
    def boom(X, Y, job):
        raise FloatingPointError("non-finite")
    job = md.build_wrong_manifest()[0]
    row = rk.fit_one(job, None, None, generate_fn=_fake_gen, fit_fn=boom, validate_fn=lambda *a: None)
    assert row["status"] == "FAILED" and "FloatingPointError" in row["failure_reason"]


def test_plan_and_freeze_refuse_overwrite(tmp_path):
    c = rk.plan(tmp_path / "plan")
    assert c["wrong_arm_fits"] == 1600 and c["correct_rerun_fits"] == 1200 and c["s4_refits"] == 6
    with pytest.raises(FileExistsError):
        rk.plan(tmp_path / "plan")
    rk.freeze(tmp_path / "proto")
    with pytest.raises(FileExistsError):
        rk.freeze(tmp_path / "proto")
    proto = json.loads((tmp_path / "proto" / "protocol.json").read_text(encoding="utf-8"))
    assert proto["reuse_rule_sha256"] == ru.RULE_SHA256 and proto["n_wrong_arm_fits"] == 1600
    assert "NOT Schwarz BIC" in proto["criterion"]


def test_stop_on_code_or_rule_mismatch(tmp_path):
    rk.freeze(tmp_path / "proto")
    p = tmp_path / "proto" / "protocol.json"
    proto, _ = rk.load_protocol(p)
    rk.check_protocol_matches_code(proto)
    with pytest.raises(SystemExit):
        rk.check_protocol_matches_code({**proto, "own_code_sha256": {**proto["own_code_sha256"],
                                                                      rk.OWN_CODE_FILES[0]: "0" * 64}})
    with pytest.raises(ru.ReuseStop):
        rk.check_protocol_matches_code({**proto, "reuse_rule_sha256": "0" * 64})


def _reuse_mocks(s4_exact=True):
    dss = md.datasets()
    ref_rows = []
    for s, kt, rep in dss:
        d = _fake_data(s, kt, rep)
        ref_rows.append({"fit_id": "x-" + md.dataset_id(s, kt, rep), "dataset_id": md.dataset_id(s, kt, rep),
                         "x_hash": kd.array_hash(d.X), "y_hash": kd.array_hash(d.Y), "status": "OK",
                         "Q_strict": "-1.0", "C_Q": "2.0"})
    for j in md.s4_refit_jobs():
        ref_rows.append({"fit_id": j["kexp2_fit_id"], "dataset_id": j["dataset_id"],
                         "x_hash": kd.array_hash(_fake_data(j["series"], j["k_true"], j["rep"]).X),
                         "y_hash": kd.array_hash(_fake_data(j["series"], j["k_true"], j["rep"]).Y),
                         "status": "OK", "Q_strict": repr(-1234.5), "C_Q": repr(2469.125)})
    s4 = (lambda j: {"status": "OK", "Q_strict": repr(-1234.5), "C_Q": repr(2469.125 if s4_exact else 2469.1250001)})
    files = {"pkg/a.py": b"x=1\n"}
    return dict(generate_fn=_fake_data, s4_fit_fn=s4, ref_rows=ref_rows,
                kexp2_protocol={"code_sha256": {"pkg/a.py": ru.sha256_bytes(files["pkg/a.py"])}},
                ref_runinfo={"python": "3.13.14", "numpy": "2.3.5", "blas_threads": 1},
                read_current=files.get, read_ref=files.get)


def test_reuse_check_requires_authorisation_and_writes_pending_decision(tmp_path, monkeypatch):
    rk.freeze(tmp_path / "proto")
    p = tmp_path / "proto" / "protocol.json"
    with pytest.raises(SystemExit):
        rk.reuse_check(tmp_path / "rc0", p, tmp_path / "wrong", False, True, True, **_reuse_mocks())
    d = rk.reuse_check(tmp_path / "rc1", p, tmp_path / "wrong", True, True, True, **_reuse_mocks())
    assert d["rule_outcome"] == "REUSE_ELIGIBLE"
    assert [d["steps"][s]["status"] for s in ("S1", "S2", "S3", "S4")] == ["PASS", "RECORDED", "PASS", "PASS"]
    assert d["human_gate"]["status"] == "PENDING" and d["auto_start"] is False
    assert (tmp_path / "rc1" / "reuse_decision.json").exists() and (tmp_path / "rc1" / "runinfo.json").exists()
    d2 = rk.reuse_check(tmp_path / "rc2", p, tmp_path / "wrong", True, True, True, **_reuse_mocks(s4_exact=False))
    assert d2["steps"]["S4"]["status"] == "FAIL" and d2["rule_outcome"] == "RERUN_REQUIRED"
    with pytest.raises(FileExistsError):                              # output exists
        rk.reuse_check(tmp_path / "rc2", p, tmp_path / "wrong", True, True, True, **_reuse_mocks())
    (tmp_path / "wrong").mkdir()
    with pytest.raises(SystemExit):                                   # decision must precede W1-W4 fits
        rk.reuse_check(tmp_path / "rc3", p, tmp_path / "wrong", True, True, True, **_reuse_mocks())
    bad = _reuse_mocks()
    bad["ref_rows"] = [dict(r, x_hash="0" * 16) for r in bad["ref_rows"]]
    with pytest.raises(ru.ReuseStop):                                 # S3 STOP, no decision file
        rk.reuse_check(tmp_path / "rc4", p, tmp_path / "wrong2", True, True, True, **bad)
    assert not (tmp_path / "rc4" / "reuse_decision.json").exists()


def _setup_execute(tmp_path, monkeypatch, s4_exact):
    rk.freeze(tmp_path / "proto")
    p = tmp_path / "proto" / "protocol.json"
    rk.reuse_check(tmp_path / "rc", p, tmp_path / "wrong", True, True, True, **_reuse_mocks(s4_exact))
    dec = tmp_path / "rc" / "reuse_decision.json"
    monkeypatch.setattr(rk, "git_dirty", lambda: "")
    monkeypatch.setattr(rk, "git_tracked", lambda path: True)
    return p, dec


def test_execute_guards(tmp_path, monkeypatch):
    p, dec = _setup_execute(tmp_path, monkeypatch, s4_exact=False)        # RERUN_REQUIRED
    appr = tmp_path / "approval.json"
    appr.write_text(json.dumps(_approval(dec, "REUSE")), encoding="utf-8")
    with pytest.raises(SystemExit):
        rk.execute(tmp_path / "wrong", p, dec, appr, allow_em=True, confirm=False, resume=False)
    with pytest.raises(ru.ReuseStop):                                      # REUSE not allowed
        rk.execute(tmp_path / "wrong", p, dec, appr, allow_em=True, confirm=True, resume=False, table={})
    appr.write_text(json.dumps(_approval(dec, "RERUN")), encoding="utf-8")
    monkeypatch.setattr(rk, "git_tracked", lambda path: False)
    with pytest.raises(SystemExit):                                        # decision not committed
        rk.execute(tmp_path / "wrong", p, dec, appr, allow_em=True, confirm=True, resume=False, table={})
    monkeypatch.setattr(rk, "git_tracked", lambda path: True)
    monkeypatch.setattr(rk, "git_dirty", lambda: " M x.py")
    with pytest.raises(SystemExit):                                        # dirty tree
        rk.execute(tmp_path / "wrong", p, dec, appr, allow_em=True, confirm=True, resume=False, table={})


def test_correct_rerun_only_with_rerun_approval(tmp_path, monkeypatch):
    p, dec = _setup_execute(tmp_path, monkeypatch, s4_exact=True)         # REUSE_ELIGIBLE
    appr = tmp_path / "approval.json"
    appr.write_text(json.dumps(_approval(dec, "REUSE")), encoding="utf-8")
    with pytest.raises(SystemExit):
        rk.execute_correct_rerun(tmp_path / "cor", p, dec, appr, allow_em=True, confirm=True, resume=False, table={})
    with pytest.raises(SystemExit):                                        # confirm flag required
        rk.execute_correct_rerun(tmp_path / "cor", p, dec, appr, allow_em=True, confirm=False, resume=False)


def _targets(kind):
    """Planted selected K per (dataset, t) for fake fits."""
    out = {}
    for arm in list(md.ARMS) + [md.CORRECT_ARM]:
        out[arm] = {}
        for s, kt, rep in md.datasets():
            for t in md.INITS:
                if arm == md.CORRECT_ARM:
                    tgt = kt
                elif kind == "shift":
                    tgt = {"W1": kt + 1, "W2": kt, "W3": kt - 1, "W4": kt}[arm]
                else:
                    tgt = kt
                out[arm][(md.dataset_id(s, kt, rep), t)] = tgt
    return out


def test_execute_with_mocks_then_analysis_end_to_end(tmp_path, monkeypatch):
    p, dec = _setup_execute(tmp_path, monkeypatch, s4_exact=True)
    appr = tmp_path / "approval.json"
    appr.write_text(json.dumps(_approval(dec, "REUSE")), encoding="utf-8")
    fit, _ = _fake_em(_targets("shift"))
    mapper = lambda args: rk.fit_one(args[0], args[1], None, generate_fn=_fake_gen, fit_fn=fit,  # noqa: E731
                                     validate_fn=lambda *a: None)
    n = rk.execute(tmp_path / "wrong", p, dec, appr, allow_em=True, confirm=True, resume=False, table={}, mapper=mapper)
    assert n == 1600
    with pytest.raises(SystemExit):                                       # no overwrite without --resume
        rk.execute(tmp_path / "wrong", p, dec, appr, allow_em=True, confirm=True, resume=False, table={}, mapper=mapper)
    assert rk.execute(tmp_path / "wrong", p, dec, appr, allow_em=True, confirm=True, resume=True,
                      table={}, mapper=mapper) == 0                       # resume runs nothing new
    manifest = md.build_wrong_manifest()
    wrong = an.index_fits(an.read_csv(tmp_path / "wrong" / "per_fit.csv"), {m["fit_id"] for m in manifest})
    correct = {}
    tg = _targets("shift")[md.CORRECT_ARM]
    for m in manifest:
        tgt = tg[(m["dataset_id"], m["t"])]
        correct[m["kexp2_fit_id"]] = {"status": "OK", "C_Q": repr(50.0 * (m["k"] - tgt) ** 2 + 3000.0)}
    res = an.analyse(manifest, wrong, correct, "kexp2_fit_id")
    summ = {(r["arm"], r["k_true"]): r for r in res["summary"]}
    assert summ[("W1", 3)]["n_larger"] == 10 and summ[("W3", 7)]["n_smaller"] == 10
    assert summ[("W2", 3)]["n_unchanged"] == 10 and summ[("W4", 7)]["n_unchanged"] == 10
    assert all(r["delta_k"] == 1 for r in res["per_dataset"] if r["arm"] == "W1")
    an.write_outputs(res, tmp_path / "analysis")
    with pytest.raises(FileExistsError):
        an.write_outputs(res, tmp_path / "analysis")


# ============================================================================ analysis

def _manifest_one_cell(arm="W1", kt=3):
    return [m for m in md.build_wrong_manifest() if m["arm"] == arm and m["k_true"] == kt]


def _rows(ms, curve, id_key="fit_id"):
    return {m[id_key]: {"fit_id": m[id_key], "status": "OK", "C_Q": repr(curve(m))} for m in ms}


def test_selection_argmin_and_tie_rule():
    vals = {(k, t): (k - 4) ** 2 + (0.5 if t else 0.0) for k in md.K_CANDIDATES for t in md.INITS}
    assert an.select_dataset(vals, [], [], 3)["selected_k"] == 4
    tie = {(k, t): (0.0 if k in (5, 6) else 1.0) for k in md.K_CANDIDATES for t in md.INITS}
    assert an.select_dataset(tie, [], [], 3)["selected_k"] == 5
    s = an.select_dataset(vals, [], [], 3)
    assert math.isclose(s["G"], ((2 - 4) ** 2 + 0.25) - ((3 - 4) ** 2 + 0.25))
    assert s["M"] < 0                                                    # K_TRUE=3 not selected <=> M <= 0


def test_missing_candidate_k_and_failed_are_incomplete_and_kept_in_denominator():
    ms = _manifest_one_cell()
    wrong = _rows(ms, lambda m: (m["k"] - 3) ** 2)
    corr = _rows(ms, lambda m: (m["k"] - 3) ** 2, "kexp2_fit_id")
    drop = next(m for m in ms if m["rep"] == 0 and m["k"] == 7 and m["t"] == 1)
    del wrong[drop["fit_id"]]                                            # missing candidate K
    fail = next(m for m in ms if m["rep"] == 1 and m["k"] == 2 and m["t"] == 0)
    wrong[fail["fit_id"]]["status"] = "FAILED"
    nan = next(m for m in ms if m["rep"] == 2 and m["k"] == 9 and m["t"] == 0)
    wrong[nan["fit_id"]]["C_Q"] = "nan"
    res = an.analyse(ms, wrong, corr)
    per = {r["rep"]: r for r in res["per_dataset"]}
    assert per[0]["wrong_status"] == "INCOMPLETE" and json.loads(per[0]["wrong_missing_kt"]) == [[7, 1]]
    assert per[1]["wrong_status"] == "INCOMPLETE" and json.loads(per[1]["wrong_failed_kt"]) == [[2, 0]]
    assert per[2]["wrong_status"] == "INCOMPLETE"
    s = res["summary"][0]
    assert s["n_datasets"] == 10 and s["n_incomplete"] == 3 and s["n_unchanged"] == 7
    lo, hi = an.clopper_pearson(7, 10)
    assert math.isclose(s["unchanged_ci95_lo"], lo) and math.isclose(s["unchanged_ci95_hi"], hi)
    inits = [r for r in res["per_init"] if r["dataset_id"] == per[0]["dataset_id"]]
    assert {r["t"]: r["wrong_selected_k_init"] for r in inits} == {0: 3, 1: ""}   # init unit separate


def test_duplicate_and_unknown_fit_ids_stop():
    ms = _manifest_one_cell()
    rows = list(_rows(ms, lambda m: 1.0).values())
    ids = {m["fit_id"] for m in ms}
    with pytest.raises(an.AnalysisStop):
        an.index_fits(rows + [rows[0]], ids)
    with pytest.raises(an.AnalysisStop):
        an.index_fits(rows + [{"fit_id": "MK-W9-x", "status": "OK", "C_Q": "1"}], ids)


def test_delta_k_against_correct_and_descriptive_k_true():
    ms = _manifest_one_cell("W3", 7)
    wrong = _rows(ms, lambda m: (m["k"] - 5) ** 2)
    corr = _rows(ms, lambda m: (m["k"] - 6) ** 2, "kexp2_fit_id")      # correct fit picked 6 here
    res = an.analyse(ms, wrong, corr)
    r = res["per_dataset"][0]
    assert r["delta_k"] == -1 and r["change"] == "smaller"                # relative to the correct fit
    assert r["wrong_equals_k_true_descriptive"] is False
    assert res["summary"][0]["n_smaller"] == 10


def test_two_delta_ell_identity_recovers_planted_improvement():
    ms = _manifest_one_cell()
    planted = {k: 300.0 * k - 5.0 * k * k for k in md.K_CANDIDATES}      # ell(K)
    def cq(m):
        k = m["k"]
        p = k * md.D - k * (k - 1) // 2
        return -2 * planted[k] + md.N * k * (1 + math.log(2 * math.pi)) + p * math.log(md.N)
    res = an.analyse(ms, _rows(ms, cq), _rows(ms, cq, "kexp2_fit_id"))
    st = [s for s in res["steps"] if s["side"] == "wrong" and s["dataset_id"] == ms[0]["dataset_id"]]
    for s in st:
        k = int(s["step"].split("->")[1])
        assert math.isclose(s["two_delta_ell"], 2 * (planted[k] - planted[k - 1]), rel_tol=1e-12, abs_tol=1e-9)


def test_correct_rerun_source_keys():
    ms = _manifest_one_cell("W4", 3)
    wrong = _rows(ms, lambda m: (m["k"] - 3) ** 2)
    corr = {md.fit_id(md.CORRECT_ARM, m["series"], m["k_true"], m["rep"], m["k"], m["t"]):
            {"status": "OK", "C_Q": repr((m["k"] - 3) ** 2)} for m in ms}
    res = an.analyse(ms, wrong, corr, "cor")
    assert res["summary"][0]["n_unchanged"] == 10
