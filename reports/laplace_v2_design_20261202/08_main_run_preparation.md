# 08 本評価の準備：runner・解析・独立監査の実装と検証（2026-12-02）

- **7,800 状態の本評価・新しい MCEM・既存結果の変更・protocol の凍結・v2 の正式採用・main へのマージは、いずれも行っていない。**
- 行ったこと：pilot の最終確認、protocol 案 r3（未凍結）、本評価の runner・解析・独立監査の実装、偽データのテスト、実データでの preflight（評価なし）、計算資源の見積もり。

## 1. pilot の確定（`tools/research_audit/verify_pilot_final_20261202.py` → `laplace_v2_pilot_20261202/pilot_final_check.json`）

| 確認 | 結果（一次 CSV から再計算） |
|---|---|
| 件数 | 100 状態・200 開始点、OK 200/200 |
| 証明書の最大 | **8.3×10⁻⁸**（2 開始点を含む。8.3055×10⁻⁸）。Z_last だけでは 6.57×10⁻⁸。報告書 `07` の表記は 8.3×10⁻⁸ に統一済み |
| v1 と別の峰 | B-a-KT3-r3-k10-t1、O-a-KT1-r4-k09-t1、O-b-KT1-r4-k08-t0 |
| v1 の失敗から回復 | B-b-KT5-r5-k09-t1（NOT_STATIONARY → OK） |
| 抽出 | pilot の manifest = dry-run のリスト（SHA-256 `3bda6117…`）、結果の集合 = manifest |
| ゲート・設定 | 7 ゲートすべて通過、実行時の head `8ada8e0`、v2 の設定は r2 のまま |
| 履歴 | 試行 1（中断）`laplace_v2_pilot_20261202_aborted_attempt1/` と試行 2（完了）を両方保存 |

一次結果（`pilot_results.csv`・`pilot_summary.json`）は変更していない。

## 2. protocol 案 r3 の変更点（`03`・`protocol_v2_draft.json`、未凍結）

1. **峰を単位とした比較**：同じ峰の数値規則（‖ΔẐ‖_RMS ≤ 10⁻⁴ かつ |ΔΦ| ≤ 10⁻⁶）。数値的な分類であって証明ではないことを明記。状態ごとに SAME / DIFFERENT / ONE_OK / NONE_OK に分け、RANK_DISAGREE は DIFFERENT でだけ定義。同じ峰の中の丸め誤差を多峰性・順位の逆転として集計しない。
2. **評価対象の限界**（§3.1）：2 開始点で見つかった Φ 最大の局所最大点のまわりの単峰 Laplace 近似で、大域最大の保証でも、多峰の場合の周辺尤度全体の正確な近似でもない。
3. **一意な状態 7,200**：main10 の K_TRUE = 3 の a/b の 600 組は同じ NPZ。1 回だけ評価して両方の行に対応づける。
4. **SHA-256 の照合元**：`main/per_fit.csv` の 16 桁を使わず、完全な manifest を使う。
5. **選択・重点集合・主要な問い・重複の集計**の定義（§8）。
6. **本評価の実装と停止ゲート**（§9.1）、**計算資源**（§4.1）、**凍結の手順**（§12）。
7. 科学的な評価基準・最適化アルゴリズム・閾値・開始点・峰の選択規則は r2 から**変えていない**。

## 3. 実装

| ファイル | 内容 |
|---|---|
| `tools/research_audit/laplace_v2_main_core.py` | データ源に依存しない中核：対象の検査（件数・一意性・系列 C の排除・10 K × 2 初期値・64 桁 SHA-256・許可された重複）、重複の対応表、NPZ の照合（読み取りのみ）、実行（一意な状態ごとに 1 回、jsonl への逐次記録と fsync、再開、末尾の書きかけ行の検出、停止ゲート、メモリによる停止）、部分的な実行の組み立て拒否 |
| `tools/research_audit/run_laplace_v2_main.py` | 実データの adapter。`preflight`（評価なし）と `run`（FROZEN の protocol、同じ head で PASS した preflight、clean な作業ツリー、v1 のコード不変を要求）。評価は pilot と同じ v1 再計算 + v2（Z_last・Z_mean）、ゲート R・G1、終了時の T・G3 |
| `tools/research_audit/analyze_laplace_v2_main.py` | 事前に決めた解析：A 数値（status・回復・新しい失敗・PRECISION_FLOOR・反復・固有値・条件数・証明書・時間・メモリ・峰の関係）、B 選択（K̂_Q・K̂_Lap_v1・K̂_Lap_v2、結果、変化、余裕、基準値の差、セル別）、C 重点（F56・F35、v2 による新しい過大選択）、D 全数と一意の両方 |
| `tools/research_audit/audit_laplace_v2_main_independent.py` | 独立監査（集計は標準ライブラリだけ。runner・中核・解析を import しない。再実行 A8 だけ runner の評価関数を呼ぶ） |
| `tools/research_audit/laplace_v2_main_fakes.py`・`test_laplace_v2_main.py` | 偽データとテスト |
| `tools/research_audit/verify_pilot_final_20261202.py` | pilot の最終確認と資源の見積もり |

## 4. 偽データのテスト（16 件、すべて合格）

偽データは 8 データ（20 状態ずつ、うち 1 組は a/b の重複）で、小さな NPZ と scenario を毎回生成する。実データの結果は使っていない（本評価はまだ存在しない）。

| 依頼の項目 | テスト |
|---|---|
| 正常完了・重複状態（1 回だけ評価） | `test_complete_run_duplicates_evaluated_once`、`test_targets_ok_and_duplicates` |
| NOT_STATIONARY・HESSIAN_NOT_PD（v1）、v1 → v2 の回復、v2 による新しい過大選択、v2 でも残る過小選択、一部の候補 K だけの失敗（v2 の ERROR → INCOMPLETE）、同点、同じ峰・異なる峰 | `test_analysis_outcomes` |
| ERROR（記録されて停止しない、新しい失敗として数える） | `test_analysis_outcomes`（D6） |
| SHA-256 の不一致 | `test_sha_mismatch_detected_in_preflight_and_run` |
| データ数の不足・想定外の重複・系列 C | `test_targets_reject_missing_row`、`test_targets_reject_unexpected_duplicate_and_excluded_series`、`test_analysis_refuses_incomplete_dataset` |
| 中断と再開（書きかけの行を含む）、再開後の結果が中断なしと同一、部分的な実行の組み立て拒否 | `test_interrupt_and_resume_equals_uninterrupted` |
| 停止ゲート R、メモリによる停止 | `test_gate_R_stops_run`、`test_memory_stop_is_partial` |
| 並列と逐次の一致 | `test_parallel_equals_sequential` |
| 独立監査が合格し、選択の改ざん・式の不一致・v1 の不一致・二重評価を検出 | `test_audit_passes_and_detects_tampering`、`test_audit_detects_formula_and_v1_mismatch`、`test_audit_detects_double_evaluation` |
| FROZEN でない protocol で runner が起動しない | `test_runner_refuses_unfrozen_protocol` |
| 本評価の評価関数が pilot の評価関数と一致（技術 smoke 状態 3 件） | `test_main_evaluate_state_matches_pilot_on_smoke` |

既存のテストと合わせて **50/50 合格**（本評価用 16 + v2 23 + 既存 11）。

## 5. 実データでの preflight（評価なし、`expfam/results/k_selection/laplace_v2_main_preflight_20261202/`）

| 確認 | 結果 |
|---|---|
| 対象 | 7,800 行（main10 6,000、conv40 600、混合 X b 600、a 600）、390 データ |
| 一意な状態 | **7,200**（許可された重複 600 組。想定外の重複 0） |
| NPZ | 7,200 ファイルの完全な SHA-256 がすべて一致（101 s） |
| データの再生成 | 390/390 データで hash 一致 |
| 重点集合 | F56 = 56（一意 48）、F35 = 35（一意 29） |
| v1 のコード | 3 ファイルとも不変 |
| 状態 | **PASS** |

- **この preflight は準備の記録である**（実行時の head `0a92a9d`、未 commit のコードがあった）。`run` は同じ head で PASS した preflight を要求するので、凍結 commit で preflight を再実行する必要がある。
- 対象（`targets.csv`）と重複の対応表（`duplicates.csv`）も保存した。

## 6. 計算資源の見積もり（pilot の実測）

- 一意な 7,200 状態 × 1 状態平均（v1 の再計算 1.34 s + v2 10.1 s）≈ **22.9 CPU 時間 → 6 worker で約 3.8 時間**。
- 1 状態の最大 88 s、1 開始点の最大 62 s（時間上限 600 s）。メモリはトレースで 104 MB/worker。計算機の空きメモリは約 7 GB（12 CPU）で、6 worker でも十分。メモリによる停止の閾値は 1,500 MB。

## 7. 既存結果の保全

- 本作業の変更はすべて新しいファイル（コード・preflight の記録・pilot の最終確認 JSON・本書）と、草案（`03`・`protocol_v2_draft.json`・`00_README.md`）の更新だけ。
- v1 のコード 3 ファイルの SHA-256 は不変。既存の CSV・NPZ・protocol・registry は変更していない（`git status` で確認）。NPZ は読み取りだけ。

## 8. 凍結できる状態か・残る研究者の判断

- **技術的には凍結できる状態**：runner・解析・独立監査が実装され、偽データで 16 項目を検証し、実データの preflight も PASS した。
- **protocol は凍結していない。** 本評価の前に研究者が判断すること：
  1. protocol r3 の内容（特に §3.1 の限界、§6 の峰の数値規則、§8 の主要な問い「v2 による新しい過大選択」）を承認して凍結するか。
  2. 開始点 2 つのままで進めるか（増やすなら protocol の変更で、別バージョンとして扱う）。
  3. 凍結 commit での preflight の再実行と、本評価（6 worker、約 3.8 時間）の実行承認。
  4. 本評価の後の報告での v1・v2 の位置づけ（v1 を公式記録として維持する方針の確認）。
