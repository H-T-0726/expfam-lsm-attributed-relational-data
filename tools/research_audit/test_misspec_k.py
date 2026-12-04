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

REF_FILES = {"kexp2_per_fit": "a" * 64, "kexp2_protocol": "b" * 64, "kexp2_runinfo": "c" * 64}


@pytest.fixture(autouse=True)
def _no_real_git(monkeypatch):
    """Tests never depend on the git state of the checkout."""
    monkeypatch.setattr(rk, "_own_blob", lambda f: (ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    monkeypatch.setattr(rk, "_own_clean", lambda f: True)
    monkeypatch.setattr(rk, "git_dirty", lambda: "")
    monkeypatch.setattr(rk, "git_head", lambda: "f" * 40)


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
    d = ru.build_decision(_steps(), "p" * 64, "h" * 40, now="2026-11-30T00:00:00+09:00", reference_files=REF_FILES)
    assert d["rule_outcome"] == "REUSE_ELIGIBLE"
    assert d["auto_start"] is False and d["human_gate"] == {
        "id": "H-P2", "status": "PENDING",
        "required_action": "a human writes reuse_approval.json; nothing starts automatically"}
    assert tuple(sorted(d)) == tuple(sorted(ru.DECISION_KEYS))
    assert d["rerun_fit_count_if_rerun"] == 1200
    for bad in (_steps(s1="FAIL"), _steps(s4="FAIL")):
        assert ru.build_decision(bad, "p" * 64, "h" * 40, reference_files=REF_FILES)["rule_outcome"] == "RERUN_REQUIRED"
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
    ru.write_decision(ok_p, ru.build_decision(_steps(), "p", "h", reference_files=REF_FILES))
    ru.write_decision(rr_p, ru.build_decision(_steps(s4="FAIL"), "p", "h", reference_files=REF_FILES))
    assert ru.check_approval(ok_p, _approval(ok_p, "REUSE")) == "REUSE"
    assert ru.check_approval(ok_p, _approval(ok_p, "RERUN")) == "RERUN"
    assert ru.check_approval(rr_p, _approval(rr_p, "RERUN")) == "RERUN"
    for bad in (_approval(rr_p, "REUSE"), _approval(rr_p, "RERUN", decision_sha256="0" * 64),
                _approval(rr_p, "RERUN", approved_by=" "), _approval(rr_p, "MAYBE")):
        with pytest.raises(ru.ReuseStop):
            ru.check_approval(rr_p, bad)


# ============================================================================ runner

def _fake_result(cq, npar, **over):
    r = {"Q_strict": -(cq - npar * math.log(md.N)) / 2, "bic": cq, "num_params": npar,
         "mstep_q_history": [{"q_after": -1.0, "decreased": False}, {"q_after": -0.9, "decreased": False}],
         "F": np.zeros((2, 2)), "sigma": np.ones(2), "w0": 0.0, "w": 1.0, "q_bic_failed": False,
         "retry_count": 0, "replacement_count": 0, "seed_rescue_count": 0, "nan_count": 0, "nan_occurred": False,
         "sigma_y_est": 1.0, "Z_est": np.zeros((3, 2)), "Z_samples": np.zeros((3, 2, 2)), "var_z": 1.0,
         "failure_reason": None}
    r.update(over)
    return r


def _fake_em(target_by_arm):
    """Mock of run_em_experimental: C_Q(K) = 50 (K - target)^2 + 3000; records its inputs."""
    calls = []

    def fit(X, Y, job):
        calls.append((job["fit_id"], job["fit_family_x"], job["fit_family_y"], X.mean(axis=0).copy()))
        tgt = target_by_arm[job["arm"]][(job["dataset_id"], job["t"])]
        cq = 50.0 * (job["k"] - tgt) ** 2 + 3000.0
        npar = md.expected_num_params(job["k"], job["fit_family_x"], job["fit_family_y"])
        return _fake_result(cq, npar)
    return fit, calls


def _gen_s3(series, kt, rep, table):
    return _fake_data(series, kt, rep)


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
                read_current=files.get, read_ref=files.get, read_worktree=files.get, is_clean=lambda p: True,
                reference_files=REF_FILES)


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
    monkeypatch.setattr(rk, "git_tracked", lambda path: True)
    monkeypatch.setattr(rk, "_head_blob_sha", lambda f: ru.sha256_bytes(b"x=1\n"))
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
    mapper = lambda args: rk.fit_one(args[0], args[1], args[2], generate_fn=_gen_s3, fit_fn=fit,  # noqa: E731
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


# ============================================================================ review (safety / completeness)

def _job_w1(k=3, t=0, rep=0, kt=3):
    return next(j for j in md.build_wrong_manifest()
                if j["arm"] == "W1" and j["k"] == k and j["t"] == t and j["rep"] == rep and j["k_true"] == kt)


def _run_one(result, job=None, state_dir=None):
    job = job or _job_w1()
    npar = md.expected_num_params(job["k"], job["fit_family_x"], job["fit_family_y"])
    r = result(npar) if callable(result) else result
    return rk.fit_one(job, None, state_dir, generate_fn=_fake_gen, fit_fn=lambda X, Y, j: r,
                      validate_fn=lambda *a: None)


@pytest.mark.parametrize("over,reason", [
    ({"seed_rescue_count": 1}, "seed_rescue_count"),
    ({"nan_count": 2}, "nan_count"),
    ({"nan_occurred": True}, "nan_occurred"),
    ({"retry_count": 1}, "retry_count"),
    ({"replacement_count": 1}, "replacement_count"),
    ({"q_bic_failed": True}, "q_bic_failed"),
    ({"Z_est": np.array([[np.nan, 0.0]])}, "non-finite Z_est"),
    ({"sigma_y_est": np.inf}, "non-finite sigma_y_est"),
    ({"F": np.array([[np.inf]])}, "non-finite F"),
])
def test_ok_requires_every_integrity_condition(over, reason):
    row = _run_one(lambda npar: _fake_result(3000.0, npar, **over))
    assert row["status"] == "FAILED" and reason in row["failure_reason"]


def test_c_q_recompute_and_parameter_count_must_match():
    row = _run_one(lambda npar: _fake_result(3000.0, npar, bic=3000.5))
    assert row["status"] == "FAILED" and "C_Q recompute" in row["failure_reason"]
    row = _run_one(lambda npar: _fake_result(3000.0, npar - 15, num_params=npar - 15))   # Gaussian variances missing
    assert row["status"] == "FAILED" and "num_params" in row["failure_reason"]
    assert _run_one(lambda npar: _fake_result(3000.0, npar))["status"] == "OK"
    row = _run_one(lambda npar: _fake_result(float("nan"), npar))
    assert row["status"] == "FAILED" and "non-finite Q_strict or C_Q" in row["failure_reason"]


def test_generator_error_and_data_hash_mismatch_are_recorded_as_stop():
    def bad_gen(*a):
        raise RuntimeError("GeneratorStop: Poisson rate too large")
    row = rk.fit_one(_job_w1(), None, None, generate_fn=bad_gen, fit_fn=None, validate_fn=None)
    assert row["status"] == "STOP_GENERATOR" and "GeneratorStop" in row["failure_reason"]
    assert set(row) == set(md.FIT_FIELDS)                                 # a complete audit row
    job = dict(_job_w1(), expected_x_hash="0" * 16, expected_y_hash="0" * 16)
    row = rk.fit_one(job, None, None, generate_fn=_fake_gen, fit_fn=None, validate_fn=None)
    assert row["status"] == "STOP_DATA_HASH" and row["x_hash"] and "differs from S3" in row["failure_reason"]


def test_run_jobs_writes_stop_row_then_stops(tmp_path):
    jobs = md.build_wrong_manifest()[:5]
    calls = []

    def mapper(args):
        calls.append(args[0]["fit_id"])
        if len(calls) == 3:
            return rk.fit_one(args[0], None, None, generate_fn=lambda *a: (_ for _ in ()).throw(ValueError("x")))
        return _run_one(lambda npar: _fake_result(1.0 + len(calls), npar), job=args[0])
    with pytest.raises(SystemExit, match="STOP_GENERATOR"):
        rk.run_jobs(jobs, None, tmp_path, None, mapper=mapper)
    rows = rk.load_records(tmp_path, md.build_wrong_manifest())
    assert [r["status"] for r in rows] == ["OK", "OK", "STOP_GENERATOR"] and len(calls) == 3   # 4th never started


def _write_per_fit(out, rows):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_fit.csv", "w", newline="", encoding="utf-8") as f:
        w = __import__("csv").DictWriter(f, fieldnames=md.FIT_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _ok_rows(n):
    return [_run_one(lambda npar: _fake_result(10.0, npar), job=j) for j in md.build_wrong_manifest()[:n]]


@pytest.mark.parametrize("damage", ["unknown_id", "duplicate", "truncated_line", "short_row", "long_row",
                                    "seed_changed", "bad_status", "ok_nan", "header"])
def test_resume_refuses_damaged_or_foreign_records(tmp_path, damage):
    rows = _ok_rows(3)
    out = tmp_path / "run"
    if damage == "unknown_id":
        rows[1] = dict(rows[1], fit_id="MK-W9-A-a-KT3-r0-k01-t0")
    elif damage == "duplicate":
        rows.append(dict(rows[0]))
    elif damage == "seed_changed":
        rows[1] = dict(rows[1], init_seed=1)
    elif damage == "bad_status":
        rows[1] = dict(rows[1], status="DONE")
    elif damage == "ok_nan":
        rows[1] = dict(rows[1], C_Q="nan")
    _write_per_fit(out, rows)
    p = out / "per_fit.csv"
    text = p.read_text(encoding="utf-8")
    if damage == "truncated_line":
        p.write_text(text[:-25], encoding="utf-8", newline="")          # interrupted append
    elif damage == "short_row":
        lines = text.splitlines()
        lines[2] = ",".join(lines[2].split(",")[:10])
        p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
    elif damage == "long_row":
        lines = text.splitlines()
        lines[2] = lines[2] + ",extra"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
    elif damage == "header":
        p.write_text(text.replace("fit_id,arm", "fit_id,ARM", 1), encoding="utf-8", newline="")
    with pytest.raises(SystemExit, match="per_fit.csv integrity"):
        rk.load_records(out, md.build_wrong_manifest())


def test_crash_and_resume_completes_without_duplicates(tmp_path, monkeypatch):
    p, dec = _setup_execute(tmp_path, monkeypatch, s4_exact=True)
    appr = tmp_path / "approval.json"
    appr.write_text(json.dumps(_approval(dec, "REUSE")), encoding="utf-8")
    fit, _ = _fake_em(_targets("same"))
    n_calls = {"n": 0}

    def crashing(args):
        n_calls["n"] += 1
        if n_calls["n"] == 101:
            raise KeyboardInterrupt                                       # abnormal termination
        return rk.fit_one(args[0], args[1], args[2], generate_fn=_gen_s3, fit_fn=fit, validate_fn=lambda *a: None)
    with pytest.raises(KeyboardInterrupt):
        rk.execute(tmp_path / "wrong", p, dec, appr, allow_em=True, confirm=True, resume=False, table={}, mapper=crashing)
    assert len(rk.load_records(tmp_path / "wrong", md.build_wrong_manifest())) == 100
    ok = lambda args: rk.fit_one(args[0], args[1], args[2], generate_fn=_gen_s3, fit_fn=fit,  # noqa: E731
                                 validate_fn=lambda *a: None)
    assert rk.execute(tmp_path / "wrong", p, dec, appr, allow_em=True, confirm=True, resume=True,
                      table={}, mapper=ok) == 1500
    rows = rk.load_records(tmp_path / "wrong", md.build_wrong_manifest())
    assert len(rows) == 1600 and len({r["fit_id"] for r in rows}) == 1600
    events = (tmp_path / "wrong" / "run_events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(e)["event"] for e in events] == ["start", "resume"]


def test_resume_refuses_stop_rows_and_other_protocol(tmp_path, monkeypatch):
    p, dec = _setup_execute(tmp_path, monkeypatch, s4_exact=True)
    appr = tmp_path / "approval.json"
    appr.write_text(json.dumps(_approval(dec, "REUSE")), encoding="utf-8")
    stop_row = rk.fit_one(md.build_wrong_manifest()[0], None, None,
                          generate_fn=lambda *a: (_ for _ in ()).throw(RuntimeError("DesignStop")))
    _write_per_fit(tmp_path / "wrong", [stop_row])
    with pytest.raises(SystemExit, match="STOP rows"):
        rk.execute(tmp_path / "wrong", p, dec, appr, allow_em=True, confirm=True, resume=True, table={})
    (tmp_path / "w2").mkdir()
    (tmp_path / "w2" / "runinfo.json").write_text(json.dumps({"protocol_sha256": "0" * 64, "mode": "wrong_arms"}))
    with pytest.raises(SystemExit, match="different protocol"):
        rk.execute(tmp_path / "w2", p, dec, appr, allow_em=True, confirm=True, resume=True, table={})


def test_execute_stops_if_fit_code_changed_since_decision(tmp_path, monkeypatch):
    p, dec = _setup_execute(tmp_path, monkeypatch, s4_exact=True)
    appr = tmp_path / "approval.json"
    appr.write_text(json.dumps(_approval(dec, "REUSE")), encoding="utf-8")
    monkeypatch.setattr(rk, "_head_blob_sha", lambda f: "0" * 64)
    with pytest.raises(SystemExit, match="fit code changed"):
        rk.execute(tmp_path / "wrong", p, dec, appr, allow_em=True, confirm=True, resume=False, table={})


def test_reuse_check_requires_clean_tree_and_records_s3_stop(tmp_path, monkeypatch):
    rk.freeze(tmp_path / "proto")
    p = tmp_path / "proto" / "protocol.json"
    monkeypatch.setattr(rk, "git_dirty", lambda: "?? expfam/src/experimental/new_helper.py")
    with pytest.raises(SystemExit, match="untracked"):
        rk.reuse_check(tmp_path / "rc", p, tmp_path / "wrong", True, True, True, **_reuse_mocks())
    monkeypatch.setattr(rk, "git_dirty", lambda: "")
    bad = _reuse_mocks()
    bad["ref_rows"] = [dict(r, y_hash="0" * 16) for r in bad["ref_rows"]]
    with pytest.raises(ru.ReuseStop):
        rk.reuse_check(tmp_path / "rc2", p, tmp_path / "wrong", True, True, True, **bad)
    stop = json.loads((tmp_path / "rc2" / "reuse_check_stop.json").read_text(encoding="utf-8"))
    assert "S3 STOP" in stop["stop"] and stop["steps_completed"]["S1"]["status"] == "PASS"
    assert not (tmp_path / "rc2" / "reuse_decision.json").exists()


# ---------------------------------------------------------------------------- NPZ

def _arrays():
    return {"F": np.ones((2, 2)), "Z_last": np.zeros((3, 2))}


def test_state_save_is_atomic_and_never_overwrites(tmp_path):
    p = tmp_path / "a.npz"
    sha = rk.save_state_atomic(p, _arrays())
    assert sha == rk.sha256_file(p) and not list(tmp_path.glob("*.tmp-*"))
    before = p.read_bytes()
    with pytest.raises(rk.StateExists):
        rk.save_state_atomic(p, {"F": np.zeros(1)})
    assert p.read_bytes() == before                                        # untouched
    np.load(p)                                                             # a valid NPZ


def test_fit_one_records_failed_when_state_file_exists(tmp_path):
    job = _job_w1()
    (tmp_path / f"{job['fit_id']}.npz").write_bytes(b"orphan")
    row = _run_one(lambda npar: _fake_result(3000.0, npar), job=job, state_dir=str(tmp_path))
    assert row["status"] == "FAILED" and "StateExists" in row["failure_reason"] and row["state_file"] == ""
    assert (tmp_path / f"{job['fit_id']}.npz").read_bytes() == b"orphan"


@pytest.mark.parametrize("damage", ["tmp_leftover", "orphan", "corrupt", "missing"])
def test_check_states_detects_interrupted_or_corrupt_npz(tmp_path, damage):
    sd = tmp_path / "states"
    sd.mkdir()
    rows = [_run_one(lambda npar: _fake_result(3000.0, npar), job=j, state_dir=str(sd))
            for j in md.build_wrong_manifest()[:3]]
    rk.check_states(sd, rows)                                              # intact: passes
    name = rows[1]["state_file"]
    if damage == "tmp_leftover":
        (sd / f"{name}.tmp-999").write_bytes(b"partial")
    elif damage == "orphan":
        (sd / "MK-W1-A-a-KT3-r9-k10-t1.npz").write_bytes(b"x")
    elif damage == "corrupt":
        b = (sd / name).read_bytes()
        (sd / name).write_bytes(b[:-10] + b"0123456789")
    else:
        (sd / name).unlink()
    with pytest.raises(SystemExit, match="STOP"):
        rk.check_states(sd, rows)


# ---------------------------------------------------------------------------- S1 closure

def test_closure_handles_relative_dynamic_ambiguous_and_untracked():
    head = {"p/a.py": "from .b import f\nimport c\n", "p/b.py": "", "p/c.py": "",
            "q/c.py": "", "p/d.py": "import importlib\nm = importlib.import_module('x')\n"}
    files, issues = ru.import_closure_detail(["p/a.py"], head.get, ["p", "q"])
    assert files == ["p/a.py", "p/b.py", "p/c.py", "q/c.py"]               # relative + both candidates
    kinds = {i["issue"] for i in issues}
    assert {"RELATIVE_IMPORT", "AMBIGUOUS_MODULE"} <= kinds
    _, issues = ru.import_closure_detail(["p/d.py"], head.get, ["p"])
    assert any(i["issue"] == "DYNAMIC_IMPORT" for i in issues)
    wt = dict(head, **{"p/e.py": ""})
    _, issues = ru.import_closure_detail(["p/f.py"], {**head, "p/f.py": "import e\n"}.get, ["p"],
                                         {**wt, "p/f.py": "import e\n"}.get)
    assert any(i["issue"] == "UNTRACKED_DEPENDENCY" and i["detail"] == "p/e.py" for i in issues)
    blob = {k: v.encode() for k, v in {"p/f.py": "import e\n"}.items()}
    wtb = {**blob, "p/e.py": b""}
    r = ru.s1_code({"p/f.py": ru.sha256_bytes(blob["p/f.py"])}, blob.get, blob.get, ["p"], read_worktree=wtb.get)
    assert r["status"] == "FAIL"                                           # untracked dependency fails S1


# ---------------------------------------------------------------------------- analysis source / partial

def _analysis_setup(tmp_path, outcome_s4_exact, approve):
    ok_p = tmp_path / "decision.json"
    steps = _steps() if outcome_s4_exact else _steps(s4="FAIL")
    kexp2 = tmp_path / "kexp2_per_fit.csv"
    manifest = md.build_wrong_manifest()
    with open(kexp2, "w", newline="", encoding="utf-8") as f:
        w = __import__("csv").DictWriter(f, fieldnames=["fit_id", "status", "C_Q"], lineterminator="\n")
        w.writeheader()
        for kid in sorted({m["kexp2_fit_id"] for m in manifest}):
            k = int(kid.split("-k")[1][:2])
            w.writerow({"fit_id": kid, "status": "OK", "C_Q": repr(float((k - 3) ** 2))})
    ref = dict(REF_FILES, kexp2_per_fit=rk.sha256_file(kexp2))
    d = ru.build_decision(steps, "p", "h", reference_files=ref)
    ru.write_decision(ok_p, d)
    appr = tmp_path / "approval.json"
    appr.write_text(json.dumps(_approval(ok_p, approve)), encoding="utf-8")
    wrong_dir = tmp_path / "wrong"
    _write_per_fit(wrong_dir, [_run_one(lambda npar: _fake_result(float((j["k"] - 3) ** 2), npar), job=j)
                               for j in manifest])
    return ok_p, appr, kexp2, wrong_dir


def test_analysis_source_fixed_by_approval(tmp_path):
    dec, appr, kexp2, wrong = _analysis_setup(tmp_path, True, "REUSE")
    st = an.run_analysis(wrong, dec, appr, kexp2, tmp_path / "out")
    assert st["analysis_status"] == "FINAL" and st["correct_source"] == "kexp2"
    kexp2.write_text(kexp2.read_text(encoding="utf-8") + "\n", encoding="utf-8")       # a different file
    with pytest.raises(an.AnalysisStop, match="differs from the file"):
        an.run_analysis(wrong, dec, appr, kexp2, tmp_path / "out2")


def test_analysis_refuses_kexp2_fits_under_rerun(tmp_path):
    dec, appr, kexp2, wrong = _analysis_setup(tmp_path, False, "RERUN")
    with pytest.raises(an.AnalysisStop):                                  # K-exp2 file is not a rerun record
        an.run_analysis(wrong, dec, appr, kexp2, tmp_path / "out")


def test_analysis_partial_and_stop_rows(tmp_path):
    dec, appr, kexp2, wrong = _analysis_setup(tmp_path, True, "REUSE")
    rows = rk.load_records(wrong, md.build_wrong_manifest())
    _write_per_fit(wrong, rows[:-5])                                      # 5 fits never recorded
    with pytest.raises(an.AnalysisStop, match="no record"):
        an.run_analysis(wrong, dec, appr, kexp2, tmp_path / "out")
    st = an.run_analysis(wrong, dec, appr, kexp2, tmp_path / "out_p", allow_partial=True)
    assert st["analysis_status"] == "PARTIAL_DIAGNOSTIC" and st["n_fits_missing_wrong"] == 5
    summ = list(__import__("csv").DictReader(open(tmp_path / "out_p" / "summary_by_arm.csv", encoding="utf-8")))
    w4 = [r for r in summ if r["arm"] == "W4" and r["k_true"] == "7"][0]
    assert w4["n_datasets"] == "10" and int(w4["n_incomplete"]) >= 1 and int(w4["n_fits_wrong_missing"]) == 5
    assert w4["n_fits_wrong_failed"] == "0" and w4["n_datasets_correct_missing"] == "0"
    rows[0] = dict(rows[0], status="STOP_GENERATOR")
    _write_per_fit(wrong, rows)
    with pytest.raises(an.AnalysisStop, match="STOP rows"):
        an.run_analysis(wrong, dec, appr, kexp2, tmp_path / "out3")


def test_summary_separates_missing_failed_and_side():
    ms = _manifest_one_cell("W3", 3)
    wrong = _rows(ms, lambda m: (m["k"] - 3) ** 2)
    corr = _rows(ms, lambda m: (m["k"] - 3) ** 2, "kexp2_fit_id")
    del wrong[ms[0]["fit_id"]]                                            # wrong side missing (rep 0)
    corr[ms[25]["kexp2_fit_id"]]["status"] = "FAILED"                     # correct side failed (rep 1)
    s = an.analyse(ms, wrong, corr)["summary"][0]
    assert (s["n_incomplete"], s["n_datasets_wrong_missing"], s["n_datasets_correct_failed"]) == (2, 1, 1)
    assert (s["n_datasets_wrong_failed"], s["n_datasets_correct_missing"]) == (0, 0)
    assert s["n_unchanged"] + s["n_smaller"] + s["n_larger"] + s["n_incomplete"] == s["n_datasets"] == 10


def test_resume_tolerates_only_untracked_files_of_its_own_output(tmp_path, monkeypatch):
    out = rk.ROOT / "expfam" / "results" / "misspec_k_test_out_never_created"
    monkeypatch.setattr(rk, "git_dirty", lambda: "?? expfam/results/misspec_k_test_out_never_created/per_fit.csv\n"
                                                 "?? expfam/results/misspec_k_test_out_never_created/states/")
    assert rk._dirty_outside(out) == []
    assert rk._dirty_outside(None) != []                                  # a fresh start still needs a clean tree
    monkeypatch.setattr(rk, "git_dirty", lambda: " M expfam/src/experimental/em_runner.py\n"
                                                 "?? expfam/results/misspec_k_test_out_never_created/per_fit.csv")
    assert rk._dirty_outside(out) == [" M expfam/src/experimental/em_runner.py"]
    monkeypatch.setattr(rk, "git_dirty", lambda: "?? expfam/results/misspec_k_test_out_never_created_other/x.csv")
    assert rk._dirty_outside(out) != []                                   # a sibling directory is not the output
    assert not out.exists()
