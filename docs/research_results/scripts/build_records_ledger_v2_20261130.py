"""14 章の記録不足台帳の訂正版（v2）と、記録品質 A/B/C の最新版を作る（読み取り専用、2026-11-30）。

DOCUMENTATION / PROVENANCE。新しい fit・データ生成・最適化は行わない。既存の CSV は読むだけで変更しない。

入力（すべて Git 管理下、変更しない）:
  - docs/research_results/data/experiment_record_gaps.csv        14 章の不足台帳（v1、307 行）
  - docs/research_results/data/experiment_conditions_audit.csv   14 章の項目ごとの状態
  - docs/research_results/data/experiment_provenance_map.csv     14 章の記録品質（92 記録）
  - docs/research_results/data/experiment_inventory.csv / addendum_20261127_inventory.csv（completeness）
  - docs/research_results/data/ch14_missing_reevaluation_20261129.csv（14b 章の再判定 44 項目）
  - 下の CANDIDATES（14b 章で「候補あり・未確認」とした 23 項目を、この版で runner・CSV・protocol と照合した判定）
  - 固定 SHA の git オブジェクト（git show。作業ツリーは読まない）
出力（docs/research_results/data/）:
  - ch14_candidate_verification_20261130.csv   23 項目の照合結果
  - experiment_record_gaps_v2_20261130.csv     v1 の全 307 行 + 訂正後の状態・根拠
  - experiment_record_gaps_v1_v2_diff_20261130.csv  v1 から状態が変わった行だけ
  - experiment_quality_grade_v2_20261130.csv   92 記録の A/B/C（14 章の規則をそのまま再適用）

方針:
  - 列名の読み替えは全体に一括適用しない。(実験 ID, 項目) ごとに、その実験の runner がその列に何を書くかを
    コードの行で確かめたものだけを訂正する（例: E-AF8 の列 D は次元ではなく手法 D のスコア、
    F-9M-9O の列 k は生成 K ではなく当てはめた候補 K なので訂正しない）。
  - 判定の根拠のうち機械的に確かめられる部分（列の存在・値・コード行の文字列）は、実行のたびに git show で再確認する。
    確認に失敗したら止まる。
  - 記録品質の規則は build_experiment_records_audit.py（L.1131-1168）をそのまま使う。v1 の状態で 92 記録の
    14 章の等級が再現できることを最初に確かめる。

使い方（repository root で）:
  python docs/research_results/scripts/build_records_ledger_v2_20261130.py
"""
from __future__ import annotations

import collections
import csv
import importlib.util
import io
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "docs" / "research_results" / "data"
SCRIPTS = ROOT / "docs" / "research_results" / "scripts"

spec = importlib.util.spec_from_file_location("ch14", SCRIPTS / "build_experiment_records_audit.py")
assert spec is not None and spec.loader is not None
ch14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ch14)
GRADE_FIELDS = ch14.GRADE_FIELDS


def read(name):
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with open(DATA / name, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def git_show(sha, path):
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"{sha}:{path}"], capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"git show failed: {sha}:{path}")
    return r.stdout.decode("utf-8", "replace")


def col_values(sha, path, col):
    """列が存在することを確かめ、値の種類（出現順）を返す。"""
    rows = list(csv.DictReader(io.StringIO(git_show(sha, path))))
    if not rows or col not in rows[0]:
        raise SystemExit(f"column {col} not in {sha}:{path}")
    return len(rows), list(dict.fromkeys(r[col] for r in rows))


def code_has(sha, path, lines, text):
    """コードの指定行（1 始まり、両端含む）に文字列があることを確かめる。"""
    src = git_show(sha, path).splitlines()
    a, b = lines
    if not any(text in s for s in src[a - 1:b]):
        raise SystemExit(f"'{text}' not found in {sha}:{path} L.{a}-{b}")
    return f"L.{a}" if a == b else f"L.{a}-{b}"


S, SB, SA = "1b5030b", "bada1d2", "8a66894"
RT, CR = "RUNTIME_OUTPUT", "CODE_AT_RESULT_COMMIT"


def cv(sha, files, col):
    """ランタイム出力の列の値をまとめた文字列。"""
    out = []
    for p in files:
        n, vals = col_values(sha, p, col)
        out.append(f"{p.rsplit('/', 1)[-1]}（{n} 行）の列 {col}: {'/'.join(vals[:8])}{' …' if len(vals) > 8 else ''}")
    return "; ".join(out)


# ---- 23 項目の判定 --------------------------------------------------------------------------------------------
# 各関数は (new_status, evidence_class, value, source_sha, source_path, source_location, reason) を返す。
HF = "expfam/results/half_factor_check/"
HF_FILES = [HF + "full/half_factor_minimal_summary.csv", HF + "scenario_c_extra/half_factor_scenario_c_30trial_summary.csv"]
HF_RUN = "expfam/src/run_half_factor_minimal_check.py"
MF = "expfam/results/distribution_mismatch_fixed/mismatch_fixed_all_trials.csv"
MF_RUN = "expfam/src/run_mismatch_fixed.py"
E1, E2 = "expfam/src/run_exp1_full_metrics.py", "expfam/src/run_exp2_bic_v2.py"
OD = "expfam/results/overdispersion/"
OD_RUN = "tools/overdispersion/diagnose_movielens_overdispersion.py"
NB_RUN = "tools/overdispersion/run_poisson_misspecification_check.py"
RC_CSV = "expfam/results/real_data/common_reconstruction_eval/common_reconstruction_summary.csv"
RC_RUN = "expfam/src/run_common_realdata_reconstruction_eval.py"
F158 = "reports/k_selection_theory/historical_code_lineage_audit_20261106/"
F159 = "expfam/results/k_selection/qz_criterion_existing_states_20261106/"
F164 = "expfam/results/k_selection/criterion_impact_validation_20261108/"


def a_half(field):
    col = "true_x" if field == "family_x" else "true_y"
    loc = code_has(S, HF_RUN, (259, 259), f'"{col}": cond["{col}"]') + "（出力列）, " + \
        code_has(S, HF_RUN, (266, 268), f'family_{col[-1]}=cond["{col}"]') + "（generate_dual_data に渡す）"
    return ("VERIFIED", RT, cv(S, HF_FILES, col), S, "; ".join(HF_FILES + [HF_RUN]), f"列 {col}; runner {loc}",
            f"列 {col} は runner が generate_dual_data の family_{col[-1]} に渡した値をそのまま書いた列（コードで確認）。"
            "14 章の抽出は列名 true_x/true_y を拾わなかった。dry_run と *_agg.csv は根拠にしない")


def b_fixed_grid(field):
    col = "true_x_dist" if field == "family_x" else "true_y_dist"
    gen = "family_x=true_fx" if field == "family_x" else "family_y=true_fy"
    loc = code_has(S, MF_RUN, (227, 232), gen) + "（generate_dual_data）, " + \
        code_has(S, MF_RUN, (256, 257), f'"{col}"') + "（fit ごとの出力列）"
    return ("VERIFIED", RT, cv(S, [MF], col), S, f"{MF}; {MF_RUN}", f"列 {col}; runner {loc}",
            f"14b の候補（mismatch_fixed_summary.csv の列 true_{field[-1]}）と同じ runner が、fit ごとの CSV に列 {col} として"
            "生成側の分布族を書いている。comparison_quick.csv は別 runner（run_comparison_quick.py）の出力なので根拠にしない")


def old05_aux(field):
    rej = "14b の候補（archive/exp2_n_*・exp3_d_*、phase9 の cq_by_k.csv・execution_ledger.csv）は別の実験の出力で、この記録の runner " \
          "（run_exp1_full_metrics.py・run_exp2_bic_v2.py）は書かない。"
    if field in ("n", "d"):
        loc1 = code_has(S, E1, (24, 24), "N, D, K_TRUE = 150, 15, 3")
        loc2 = code_has(S, E2, (26, 26), "N, D       = 150, 15")
        return ("DOCUMENTED", CR, "n=150" if field == "n" else "d=15", S, f"{E1}; {E2}", f"{E1} {loc1}; {E2} {loc2}",
                rej + "値は runner の定数からだけ読める。結果 CSV に列は無く、実行時の記録も無いので VERIFIED ではない")
    if field == "init_seed":
        l1 = code_has(S, E1, (43, 44), "mseed = dseed + 50")
        l2 = code_has(S, E2, (47, 48), "mseed = dseed + 50")
        return ("DOCUMENTED", CR, "モデル seed = データ seed + 50（Exp1: データ seed 7000+100·trial、Exp2: 8000+1000·k_true+100·trial）",
                S, f"{E1}; {E2}", f"{E1} {l1}; {E2} {l2}",
                rej + "seed 規則は runner のコードからだけ読める。NaN 時の再試行（seed+1000·retry）の有無は記録されていない")
    # runinfo
    log = git_show(S, "expfam/results/archive/log_dual_1_k.txt")
    if "Scen=" in log:
        raise SystemExit("log_dual_1_k.txt unexpectedly matches run_exp1_full_metrics print format")
    code_has(S, E1, (71, 71), 'f"  Scen={scenario_tag} k={k_est} t={trial:2d}"')
    return ("MISSING", "NOT_FOUND", "", S, "expfam/results/archive/log_*.txt", "",
            "archive の 15 本のログは、出力の書式（例: log_dual_1_k.txt は「k_est=… trial=…」、run_exp1_full_metrics.py L.71 は"
            "「Scen=… k=… t=…」）や条件（L=10・num_iter=10 など）がこの記録の runner と合わない。別実験のログと判断し、状態は変えない")


def cora_bfs(field):
    p = "expfam/results/real_data/cora_subset_pilot/cora_subset_k_metrics.csv"
    run = "expfam/src/run_fixed_real_cora_subset_pilot.py"
    loc = code_has(S, run, (571, 571), "seed = SEED_BASE + k_val * 10") + ", " + code_has(S, run, (612, 612), '"seed":') + \
        ", " + code_has(S, run, (278, 278), "seed=seed + retry * 1000")
    _, nan = col_values(S, p, "nan_occurred")
    return ("VERIFIED", RT, cv(S, [p], "seed") + f"; 列 nan_occurred: {'/'.join(nan)}", S, f"{p}; {run}", f"列 seed; runner {loc}",
            "列 seed は runner が run_em_fixed_cora に渡した初期値 seed（コードで確認）。NaN で再試行した場合は seed+1000·retry が使われるが、"
            "3 行とも nan_occurred=False")


def cora_old(field):
    loc = code_has(S, "expfam/src/summarize_cora_for_figures.py", (55, 106), "def build_file_inventory")
    return ("MISSING", "NOT_FOUND", "", S, "expfam/results/real_data/cora_clean/cora_file_inventory.csv; expfam/src/summarize_cora_for_figures.py",
            f"summarize_cora_for_figures.py {loc}",
            "cora_file_inventory.csv の列 d は、要約スクリプトに手で書かれた他ディレクトリの run の説明（d=50 など）で、"
            "この記録の fit の実行時出力ではない。元の run（cora_balanced_k_sweep 等）はこの記録の runner に含まれないので、状態は変えない")


def ml_mixed(field):
    l1 = code_has(S, "tools/research_audit/run_per_column_family_demo.py", (135, 135), "per_column_demo_runinfo.csv")
    l2 = code_has(S, "tools/research_audit/run_per_column_single_vs_joint.py", (247, 247), "single_vs_joint_runinfo.csv")
    return ("MISSING", "NOT_FOUND", "", S, "expfam/results/per_column_family/", f"run_per_column_family_demo.py {l1}; run_per_column_single_vs_joint.py {l2}",
            "候補の 2 ファイルは別の runner（人工データ、d=9）の runinfo で、同じディレクトリにあるだけ。この記録の "
            "movielens_mixed_x_runinfo.csv に d の列は無い。条件ごとの列数は transform_note の文章にしか無いので、状態は変えない")


def od_diag(field):
    p = OD + "movielens_overdispersion_runinfo.csv"
    if field in ("n", "d"):
        loc = code_has(S, OD_RUN, (331, 331), '"n": n, "d": d') + ", " + code_has(S, OD_RUN, (337, 337), "movielens_overdispersion_runinfo.csv")
        return ("VERIFIED", RT, cv(S, [p], field), S, f"{p}; {OD_RUN}", f"列 {field}; runner {loc}",
                "この記録の runner 自身が書いた runinfo の列（コードで確認）。runinfo の git_head 02311e7 にはこの runner が無く"
                "（追加は 2223b77）、実行時のコードは commit されていなかった")
    loc = code_has(S, OD_RUN, (280, 281), 'family_y="poisson"')
    return ("DOCUMENTED", CR, "Poisson（当てはめ側。Y は共評価カウント）", S, OD_RUN, loc,
            "14b の候補（movielens_strict_heldout_summary.csv の列 family_y）は別 runner の出力なので根拠にしない。"
            "この runner は family_y を定数で渡しており、出力 CSV に列は無い。runinfo の git_head 02311e7 にはこの runner が無いので、"
            "実行時のコードとは照合できない")


def od_syn(field):
    loc = code_has(S, NB_RUN, (130, 135), "generate_dual_data_nb_y(") + "（生成）, " + code_has(S, NB_RUN, (108, 108), '"family_y_fit": family_y')
    p = OD + "poisson_misspecification_summary.csv"
    return ("DOCUMENTED", CR, "生成: NB2-Y（generate_dual_data_nb_y、r_true ごと。r_true=inf は nb_r=None）; " + cv(S, [p], "r_true") + "; "
            + cv(S, [p], "family_y_fit"), S, f"{NB_RUN}; {p}", f"runner {loc}",
            "14b の候補（movielens_strict_heldout_summary.csv）は別 runner の出力なので根拠にしない。生成側の分布族はコードからだけ読める"
            "（r_true と当てはめ側の family_y_fit は fit ごとの出力にある）。runinfo の git_head 02311e7 にこの runner は無い")


def recon(field):
    loc = code_has(S, RC_RUN, (542, 544), "n=n, d=d")
    _, ds = col_values(S, RC_CSV, "dataset")
    rows = list(csv.DictReader(io.StringIO(git_show(S, RC_CSV))))
    val = "; ".join(f"{d}: {field}={'/'.join(dict.fromkeys(r[field] for r in rows if r['dataset'] == d))}" for d in ds)
    return ("VERIFIED", RT, f"{len(rows)} 行。{val}", S, f"{RC_CSV}; {RC_RUN}", f"列 {field}; runner {loc}",
            "この記録の runner が trial ごとにデータの n・d を書いた列（コードで確認）。14 章の抽出はこのファイルを読んでいなかった")


def af8(field):
    p = "expfam/results/auto_family_z_recovery/af8_integrated_loading_20261115/"
    proto = json.loads(git_show(SA, p + "protocol.json"))
    if "D_prior_map" not in proto["methods"]:
        raise SystemExit("AF8 protocol has no method D_prior_map")
    return ("MISSING", "NOT_FOUND", "", SA, p + "pilot/candidate_scores.csv; " + p + "protocol.json", "protocol.json methods.D_prior_map",
            "列 D は次元 d ではなく、protocol の手法 D（prior MAP）のスコア。列名が同じだけなので状態は変えない")


def f158(field):
    loc = code_has(SB, "tools/research_audit/historical_code_lineage_audit.py", (69, 69), "n=n")
    files = [F158 + "historical_k_selection_recomputed.csv", F158 + "signal_strength_comparison.csv"]
    return ("VERIFIED", RT, cv(SB, files, "n"), SB, "; ".join(files) + "; " + F158 + "runinfo.json",
            f"列 n; historical_code_lineage_audit.py {loc}",
            "既存結果の再解析で、n は解析した系列ごとの値（単一の n ではない）。この記録の解析スクリプトの出力列で、入力の SHA-256 は runinfo.json にある。"
            "各系列の n が元の結果と合うかは照合していない")


def f159(field):
    run = "tools/research_audit/qz_criterion_existing_states.py"
    loc = code_has(SB, run, (130, 130), "n=n, d=15") + ", " + code_has(SB, run, (201, 201), "n=n, d=d")
    files = [F159 + "criterion_scores.csv", F159 + "full_k_selection.csv"]
    return ("VERIFIED", RT, cv(SB, files, field), SB, "; ".join(files) + "; " + run, f"列 {field}; {run} {loc}",
            "既存の保存状態の再評価で、n・d は状態ごとの値（単一ではない）。available_saved_states.csv は手で書いた一覧なので根拠にしない")


def f164(field):
    run = "tools/research_audit/run_criterion_impact.py"
    loc = code_has(SB, run, (357, 359), "code tree dirty: commit before fitting") + ", " + code_has(SB, run, (366, 366), "head={head} protocol=")
    first = git_show(SB, F164 + "confirm_run_log.txt").splitlines()[0]
    return ("VERIFIED", RT, f"確認 phase の実行ログ。先頭行「{first.strip()}」", SB, F164 + "confirm_run_log.txt; " + run, f"{run} {loc}",
            "この記録の runner が、作業ツリーが clean であることを確かめてから git head と protocol hash を書いた実行ログ。"
            "確認 phase（448 fit）だけで、Python・package の版は無い")


def f9m(field):
    out = []
    for p in ["expfam/results/theta_stationarity/phase9m_20260928/protocol.json"]:
        ks = json.loads(git_show(S, p))["k_scope"]
        out.append(f"{p}: k_scope={ks}")
    return ("MISSING", "NOT_FOUND", "", S, "expfam/results/theta_stationarity/phase9m_20260928/protocol.json", "; ".join(out),
            "列 k は当てはめた候補 K（protocol の k_scope）で、生成側の K ではない。列名が似ているだけなので状態は変えない")


CANDIDATES = {
    ("A-HALF", "family_x"): a_half, ("A-HALF", "family_y"): a_half,
    ("B-FIXED-GRID", "family_x"): b_fixed_grid, ("B-FIXED-GRID", "family_y"): b_fixed_grid,
    ("B-OLD05-AUX", "d"): old05_aux, ("B-OLD05-AUX", "init_seed"): old05_aux, ("B-OLD05-AUX", "n"): old05_aux,
    ("B-OLD05-AUX", "runinfo"): old05_aux,
    ("C-CORA-BFS", "init_seed"): cora_bfs, ("C-CORA-OLD", "d"): cora_old, ("C-ML-MIXED", "d"): ml_mixed,
    ("C-OD-DIAG", "d"): od_diag, ("C-OD-DIAG", "family_y"): od_diag, ("C-OD-DIAG", "n"): od_diag,
    ("C-OD-SYN", "family_y"): od_syn, ("C-RECON", "d"): recon, ("C-RECON", "n"): recon, ("E-AF8", "d"): af8,
    ("F-158", "n"): f158, ("F-159", "d"): f159, ("F-159", "n"): f159, ("F-164", "runinfo"): f164, ("F-9M-9O", "k_true"): f9m,
}


def grade_all(st, prov, comp_of, blocking):
    out = {}
    for pr in prov:
        e = pr["experiment_id"]
        miss = [f for f in GRADE_FIELDS if st.get((e, f)) == "MISSING"]
        main_v = st.get((e, "main_result")) == "VERIFIED"
        comp = comp_of.get(e, "")
        if pr["record_kind"] == "archive" or comp in ("STOPPED", "OLD_NOT_ADOPTED") or e == "G-LOCAL-ONLY" \
                or pr["primary_evidence_found"] != "yes":
            g, why = "C", f"completeness={comp or '—'}・record_kind={pr['record_kind']}（主要な根拠に使わない記録）"
        elif len(miss) >= 4 and not main_v:
            g, why = "C", f"主要数値が未照合で、主要条件の欠落 {len(miss)} 項目"
        elif main_v and not miss and not blocking.get(e) and comp != "NEEDS_LOCAL_NPZ":
            g, why = "A", "主要数値が照合済みで、主要 14 項目に MISSING なし"
        else:
            parts = []
            if not main_v:
                parts.append("主要数値は未照合")
            if miss:
                parts.append(f"主要条件の欠落 {len(miss)} 項目")
            if blocking.get(e):
                parts.append("訂正・食い違いあり")
            if comp == "NEEDS_LOCAL_NPZ":
                parts.append("再評価に repository 外の NPZ が必要")
            g, why = "B", "、".join(parts) or "一部が DOCUMENTED"
        out[e] = (g, why, miss)
    return out


def main():
    gaps = read("experiment_record_gaps.csv")
    cond = read("experiment_conditions_audit.csv")
    prov = read("experiment_provenance_map.csv")
    comp_of = {r["experiment_id"]: r.get("completeness", "") for r in read("experiment_inventory.csv") + read("addendum_20261127_inventory.csv")}
    re14b = read("ch14_missing_reevaluation_20261129.csv")
    st = {(c["experiment_id"], c["field"]): c["status"] for c in cond if c["condition_label"] == "ALL"}
    blocking = {}
    for g_ in ch14.MANUAL_GAPS:
        if g_[3] == "CONFLICT" and g_[4] == "INTERPRETATION" and not str(g_[6]).startswith("no"):
            for e in g_[0].split(";"):
                blocking.setdefault(e, []).append(g_[1])

    # 0. 規則の再現確認: v1 の状態で 14 章の 92 記録の等級が再現できること
    g1 = grade_all(st, prov, comp_of, blocking)
    bad = [(pr["experiment_id"], pr["record_quality_grade"], g1[pr["experiment_id"]][0]) for pr in prov
           if g1[pr["experiment_id"]][0] != pr["record_quality_grade"]]
    if bad:
        raise SystemExit(f"rule does not reproduce ch14 grades: {bad}")

    # 1. 23 項目の照合
    gid = {(g["experiment_id"], g["field"]): g["gap_id"] for g in gaps if g["issue_type"] == "MISSING"}
    cand14b = {(r["experiment_id"], r["field"]) for r in re14b if r["row_type"] == "OTHER_CANDIDATE"}
    if set(CANDIDATES) != cand14b:
        raise SystemExit(f"candidate set differs from 14b: {set(CANDIDATES) ^ cand14b}")
    cand_rows = []
    for (e, f), fn in sorted(CANDIDATES.items()):
        if st.get((e, f)) != "MISSING":
            raise SystemExit(f"{e} {f} is not MISSING in ch14")
        r = fn(f)
        cand_rows.append(dict(experiment_id=e, field=f, ch14_gap_id=gid[(e, f)], status_14b="MISSING（候補あり・未確認）",
                              status_v2=r[0], evidence_class=r[1], value=r[2], source_sha=r[3], source_path=r[4],
                              source_location=r[5], reason=r[6]))
    write("ch14_candidate_verification_20261130.csv", cand_rows)

    # 2. 訂正の集約（14b の 44 項目 + この版の 23 項目）
    corr = {}
    for r in re14b:
        if r["row_type"] == "TARGET_REJUDGED":
            corr[(r["experiment_id"], r["field"])] = dict(status=r["new_status"], ev=r["evidence_class"], value=r["value"],
                                                         sha=r["source_sha"], path=r["source_path"], loc=r["source_location"],
                                                         reason=r["reason"], by="14b（2026-11-29）")
    for r in cand_rows:
        corr[(r["experiment_id"], r["field"])] = dict(status=r["status_v2"], ev=r["evidence_class"], value=r["value"],
                                                     sha=r["source_sha"], path=r["source_path"], loc=r["source_location"],
                                                     reason=r["reason"], by="14c（2026-11-30）")

    # 3. 不足台帳 v2（v1 の全行を残し、列を足す）
    v2, diff = [], []
    for g in gaps:
        k = (g["experiment_id"], g["field"])
        c = corr.get(k) if g["issue_type"] == "MISSING" else None
        row = dict(g)
        if c and c["status"] != "MISSING":
            row.update(status_v2=c["status"], changed_in=c["by"], evidence_class_v2=c["ev"], value_v2=c["value"],
                       source_sha_v2=c["sha"], source_path_v2=c["path"], source_location_v2=c["loc"], reason_v2=c["reason"])
            diff.append(dict(gap_id=g["gap_id"], experiment_id=k[0], field=k[1], status_v1=g["issue_type"], status_v2=c["status"],
                             changed_in=c["by"], evidence_class=c["ev"], source_sha=c["sha"], source_path=c["path"],
                             source_location=c["loc"], reason=c["reason"]))
        else:
            row.update(status_v2=g["issue_type"], changed_in="" if not c else f"{c['by']}で再確認、変更なし",
                       evidence_class_v2="" if not c else c["ev"], value_v2="", source_sha_v2="" if not c else c["sha"],
                       source_path_v2="" if not c else c["path"], source_location_v2="" if not c else c["loc"],
                       reason_v2="" if not c else c["reason"])
        v2.append(row)
    write("experiment_record_gaps_v2_20261130.csv", v2)
    write("experiment_record_gaps_v1_v2_diff_20261130.csv", diff)

    # 4. 記録品質 v2（全 92 記録）
    st2 = dict(st)
    for k, c in corr.items():
        st2[k] = c["status"]
    g2 = grade_all(st2, prov, comp_of, blocking)
    grows = []
    for pr in prov:
        e = pr["experiment_id"]
        n_fix = sum(1 for d in diff if d["experiment_id"] == e)
        grows.append(dict(experiment_id=e, grade_ch14=pr["record_quality_grade"], grade_v2=g2[e][0],
                          changed="yes" if g2[e][0] != pr["record_quality_grade"] else "no",
                          missing_key_fields_ch14=pr["missing_key_fields"], missing_key_fields_v2=";".join(g2[e][2]),
                          gap_rows_resolved=n_fix, reason_v2=g2[e][1]))
    write("experiment_quality_grade_v2_20261130.csv", grows)

    # 要約
    print("23 candidates:", collections.Counter(r["status_v2"] for r in cand_rows))
    print("gap rows v1:", len(gaps), collections.Counter(g["issue_type"] for g in gaps))
    print("gap rows v2:", collections.Counter(r["status_v2"] for r in v2))
    print("changed rows:", len(diff), collections.Counter(d["changed_in"] for d in diff))
    print("grades ch14:", collections.Counter(r["grade_ch14"] for r in grows), "v2:", collections.Counter(r["grade_v2"] for r in grows))
    for r in grows:
        if r["changed"] == "yes":
            print("  ", r["experiment_id"], r["grade_ch14"], "->", r["grade_v2"], "|", r["missing_key_fields_ch14"], "->", r["missing_key_fields_v2"])


if __name__ == "__main__":
    main()
