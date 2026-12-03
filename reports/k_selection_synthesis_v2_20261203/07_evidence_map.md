# 数式・図表と一次成果物の対応表（2026-12-03）

`05_thesis_materials.md`・`06_advisor_talk_and_QA.md` の各数式・数値・図表が、どの一次資料（コード・一次結果・凍結 protocol）に対応するかを示す。パスは repository root から。commit は記録の commit（main 未マージの branch 上）。

## 1. 数式

| 数式 | 導出の記録 | 実装（lineage E） |
|---|---|---|
| モデル（z_i・x_il・y_ij） | `AGENTS.md` §1、`RESEARCH_MASTER.md` §6 | `expfam/src/experimental/model_dual_expfam_consistent.py` |
| g(K) = Kd − K(K−1)/2、分布別の p_K・d_K | `reports/k_selection_completion_audit_20261201/02_math_audit.md` §1、`01_K_selection_synthesis_v2.md` §3 | `expfam/src/experimental/eval_utils.py` `calc_bic_exp`（p_K）、`expfam/src/experimental/laplace_k_criterion.py` `loading_parameter_count`（d_K） |
| K によらない定数で選択が変わらない（0/390） | completion audit Part A、`01` §3.4 | — |
| C_Q = −2Q̄ + p_K ln n | `01` §4.1 | `eval_utils.py` `calc_Q_dual_strict_exp`・`calc_bic_exp` |
| C_Q* = C_marg + 2H(π) | `01` §4.3（導出）、completion audit §3.4 | —（理論） |
| ℓ_Lap・C_Lap | `01` §5.2、`reports/laplace_v2_design_20261202/05_math_and_implementation.md` | `laplace_k_criterion.py` `laplace_log_observed`・`calc_C_Lap`、`laplace_k_criterion_v2.py` `_c_lap` |
| Hessian H | `01` §5.3 | `laplace_k_criterion.py` `negative_hessian` |
| C_Q − C_Lap = 2H_Lap + … | `01` §5.4、`RESEARCH_MASTER.md` §20 | — |
| 信頼領域 Newton・証明書 | `01` §7、`reports/laplace_v2_design_20261202/05_math_and_implementation.md` | `expfam/src/experimental/trust_region_mode.py` `maximize`・`solve_subproblem`、`laplace_k_criterion_v2.py` `evaluate` |
| 生成規則 F = s·Q、s² = 0.5d/K | `reports/k_nd_sensitivity_H_20261203/01_design_and_math.md` §2、`01` 付録 C.3 | `tools/research_audit/run_k_nd_h.py` `gen_params`、`expfam/src/experimental/data_generator_canonical.py` `build_full_rank_loadings` |
| Var(‖f_l‖²) = (d − K)/(2K(d + 2)) | `01` §13.6 | 確認：`tools/research_audit/k_nd_h_signal_check_20261203.py` |

## 2. 数値と図表

| 資料の数値・図表 | 一次成果物 | 生成スクリプト | 記録の commit |
|---|---|---|---|
| v1 の失敗 63 / 7,800、v2 7,800 / 7,800 | `expfam/results/k_selection/laplace_v2_main_20261202/`（`SHA256SUMS.txt`） | `tools/research_audit/run_laplace_v2_main.py` | #185（`177731c`） |
| K-exp2 の選択（探索的） | `expfam/results/k_selection/k_exp2_generalization_20261125/analysis/summary_by_cell.csv` | `tools/research_audit/run_k_exp2_generalization.py` ほか | #184（`9d12dc4`） |
| G の 4 条件（0/30・26/30、22/30・30/30、対照 30/30） | `expfam/results/k_selection/k_confirmation_G_main_20261202/analysis/summary_by_cell.csv`、`selection_by_dataset.csv` | `tools/research_audit/analyze_k_confirm_g.py`（凍結） | #186（`4fc4480`） |
| G の McNemar・Holm・Newcombe | 同 `analysis/primary.json` | 同上 | #186 |
| G の protocol | `reports/k_selection_confirmation_G_20261202/protocol_G_FROZEN.json`（`48004e8c…`、CRLF 形式の値） | — | `44aed7d` |
| H の 5 条件の結果 | `expfam/results/k_selection/k_nd_sensitivity_H_main_20261203/analysis/summary.csv`、`selection.csv`、`paired.csv` | `tools/research_audit/analyze_k_nd_h.py`（凍結） | #189（`c1a3c94`） |
| H の K = 8 と 9（−2Δℓ・罰則の増分） | 同 `analysis/k8_k9.csv`、`penalty.csv` | 同上 | #189 |
| H の監査 | 同 `audit/audit.json`（1 回目 FAIL C9）、`audit_r2/audit.json`（PASS） | `tools/research_audit/audit_k_nd_h_independent.py` | #189 |
| H の protocol | `reports/k_nd_sensitivity_H_20261203/protocol_H_FROZEN_r1.1.json`（`f2f45b1c…`、CRLF 形式の値） | — | `86bdcdc` |
| 図 S1〜S8・表 S1〜S8 | `expfam/results/k_selection/k_selection_synthesis_v2_20261203/g_h_figures/`（`csv/`・`fig/`・`SHA256SUMS`・`inputs_sha256.json`・`recheck_selection.json`） | `tools/research_audit/k_selection_synthesis_v2_figs_20261203.py`（入力：G・H の `per_fit.csv`、`selection*.csv`、`primary.json`、H の `summary.csv`） | #190 |
| 事後の分解（λ・2ΔH_Lap・−2Δℓ） | `…/k_selection_synthesis_v2_20261203/posthoc/logdet_k8_k9.csv`・`_summary.csv` | `tools/research_audit/k_selection_posthoc_logdet_20261203.py`（入力：G・H の `per_fit.csv` の `v2_logdet`・`C_Q`・`v2_C_Lap`） | #190 |
| 信号の規格化（平均 0.5、SD 0.11・0.14・0.19） | `…/k_selection_synthesis_v2_20261203/signal_check/h_signal_by_dataset.csv`・`h_signal_summary.json` | `tools/research_audit/k_nd_h_signal_check_20261203.py`（H の 50 データを凍結設定で再生成） | #190 |
| 初版の表 T1〜T10・図 F1〜F7 | `expfam/results/k_selection/k_selection_synthesis_20261203/` | `tools/research_audit/k_selection_synthesis_tables_20261203.py` | #187（`2e51b68`） |
| 凍結ファイルの照合 | `…/k_selection_synthesis_v2_20261203/integration_audit/frozen_manifest_verification.json` | `tools/research_audit/verify_frozen_manifests_20261203.py` | #190 |
| registry-links の監査 | `…/k_selection_synthesis_v2_20261203/integration_audit/registry_links_audit.json` | `tools/research_audit/audit_registry_links_fix_20261203.py` | #190 |

## 3. 説明原稿の数値の出典

| 原稿の数値 | 出典 |
|---|---|
| C_Q 0/30（潜在次元 9・方向ごとの信号が弱い条件） | G `summary_by_cell.csv`（G-A-b-9） |
| 63 件の数値失敗、1 万 1 千件余りの評価がすべて収束 | v1 63 / 7,800（`laplace_v2_main_20261202`）、v2：7,800 + 2,400（G `per_fit.csv`）+ 1,000（H `per_fit.csv`） |
| 26/30・22/30・30/30、Holm 後の棄却 | G `primary.json` |
| H の 0・7・10 / 10、8・7・6 / 10 | H `summary.csv` |
| n = 300 の追加の罰則 約 200、尤度の利得 約 450 | `posthoc/logdet_k8_k9_summary.csv`、H `k8_k9.csv` |
| 過大選択 0（170 データ） | G `selection_by_dataset.csv`、H `selection.csv` |
