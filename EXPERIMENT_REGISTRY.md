# EXPERIMENT_REGISTRY.md

実験結果ファイル（CSV・図・スクリプト）の対応表。
数値主張を行う際は、必ずこの表で「状態」と「原稿採用」列を確認すること。

## 状態の分類

- `current_main`：本文（原稿）採用実験
- `current_support`：本文を支える補助実験（直接引用はしないが整合性確認に使用）
- `fixed_support`：fixed版（0.5除去）による補助実験。本文未採用
- `old`：提出前の旧バージョン（提出用図と異なる）
- `archive`：初期実装・古いシナリオ構成の結果。参照のみ
- `ai_generated`：AIによる生成レポート。未検証
- `unverified`：実装は存在するが結果の検証が未完了

---

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| Scen.A Exp1 | k変化（k探索によるBIC選択） | `exp_run_scenario_A.py`, `exp_scenario_lib.py` | `expfam/results/exp_scenario_A_exp1_k.csv` | `expfam/results/fig_scenario_A_exp1_k.*` | current_main | ✓ | k*=3が選択される（claims_and_evidence.md参照） |
| Scen.A Exp2 | n変化（n=50→300のRMSE(Z)変化） | 同上 | `expfam/results/exp_scenario_A_exp2_n.csv` | `expfam/results/fig_scenario_A_exp2_n.*`（旧）／`figures/fig1a_n_sweep_color.*`（提出用、3シナリオ統合） | current_main | ✓ | 49%（48.8%）削減（claims_and_evidence.md L.10） |
| Scen.A Exp3 | d変化（属性次元数の影響） | 同上 | `expfam/results/exp_scenario_A_exp3_d.csv` | `expfam/results/fig_scenario_A_exp3_d.*` | current_support | △ | 原稿本文での直接引用は未確認（claims_and_evidence.md L.17） |
| Scen.A Exp4 | 誤指定実験（X/Y分布族の組み合わせ） | 同上 | `expfam/results/exp_scenario_A_exp4_mismatch.csv` | `expfam/results/fig_scenario_A_exp4_heatmap.*`, `fig_scenario_A_exp5_barchart.*`（旧）／`figures/fig1b_misspecification_color.*`（提出用、3シナリオ統合） | current_main | ✓ | 最大3.41倍（Bern-Bern条件） |
| Scen.B Exp1 | k変化 | `exp_run_scenario_B.py` | `expfam/results/exp_scenario_B_exp1_k.csv` | `expfam/results/fig_scenario_B_exp1_k.*` | current_main | ✓ | k*=3が選択される |
| Scen.B Exp2 | n変化 | 同上 | `expfam/results/exp_scenario_B_exp2_n.csv` | `expfam/results/fig_scenario_B_exp2_n.*`（旧）／`figures/fig1a_n_sweep_color.*`（提出用） | current_main | ✓ | 31%削減 |
| Scen.B Exp3 | d変化 | 同上 | `expfam/results/exp_scenario_B_exp3_d.csv` | `expfam/results/fig_scenario_B_exp3_d.*` | current_support | △ | 原稿本文での直接引用は未確認 |
| Scen.B Exp4 | 誤指定実験 | 同上 | `expfam/results/exp_scenario_B_exp4_mismatch.csv` | `expfam/results/fig_scenario_B_exp4_heatmap.*`, `fig_scenario_B_exp5_barchart.*`（旧）／`figures/fig1b_misspecification_color.*`（提出用） | current_main | ✓ | 最大7.35倍（claims_and_evidence.md L.13、CSVでの条件特定は要確認） |
| Scen.C Exp1 | k変化 | `exp_run_scenario_C.py` | `expfam/results/exp_scenario_C_exp1_k.csv` | `expfam/results/fig_scenario_C_exp1_k.*` | current_main | ✓ | k*=3が選択される |
| Scen.C Exp2 | n変化 | 同上 | `expfam/results/exp_scenario_C_exp2_n.csv` | `expfam/results/fig_scenario_C_exp2_n.*`（旧）／`figures/fig1a_n_sweep_color.*`（提出用） | current_main | ✓ | 62%削減 |
| Scen.C Exp3 | d変化 | 同上 | `expfam/results/exp_scenario_C_exp3_d.csv` | `expfam/results/fig_scenario_C_exp3_d.*` | current_support | △ | Scen.Cはdに対して平坦（CLAUDE.md/claims_and_evidence.md記載、解釈の検証は要） |
| Scen.C Exp4 | 誤指定実験 | 同上 | `expfam/results/exp_scenario_C_exp4_mismatch.csv` | `expfam/results/fig_scenario_C_exp4_heatmap.*`, `fig_scenario_C_exp5_barchart.*`（旧）／`figures/fig1b_misspecification_color.*`（提出用） | current_main | ✓ | 23.6倍（図1b灰色バー）・41.5倍（本文記載、図に対応バーなし）。KI-003参照 |
| exp1_full A/B/C | BIC付き全メトリクス詳細 | `run_exp1_full_metrics.py` | `expfam/results/exp1_full_{A,B,C}.csv` | なし | current_support | △ | Exp1-4の補足。直接引用箇所は未確認 |
| exp2_bic A/B/C | BIC次元選択詳細 | `run_exp2_bic_v2.py` | `expfam/results/exp2_bic_{A,B,C}.csv`, `exp2_bic_log.txt` | なし | current_support | △ | KI-010（BICパラメータ数定義）の検証対象 |
| Control比較 | 先行研究（NOLTA2024再現）との同条件比較 | `reproduction/src/experiment_compare_with_dual.py`, `run_comparison_all.py` | `reproduction/results/comparison/comparison_main_table.csv`, `comparison_aux_table.csv`, `comparison_control_exp1.csv`, `comparison_scen_a_exp1.csv`, `comparison_not_applicable_table.csv` | なし | current_main | ✓ | RMSE(Z)差 < 0.001（claims_and_evidence.md L.11、5試行のみ） |
| fixed版 mismatch grid | fixed版（0.5除去）単独の誤指定3×3×3グリッド | `run_mismatch_fixed.py`, `model_dual_expfam_fixed.py` | `expfam/results/distribution_mismatch_fixed/mismatch_fixed_summary.csv`, `mismatch_fixed_all_trials.csv` | `expfam/figures/distribution_mismatch_fixed/heatmap_*_fixed.*` 等 | fixed_support | ✗ | Scen.C最悪38.97倍（true=bern/gauss, est=poisson/bernoulli）。旧版との比較は含まない |
| fixed版 old-vs-fixed比較 | 旧版とfixed版の対比較（oracle/conv/worst×3シナリオ） | `run_comparison_quick.py`, `model_dual_expfam_fixed.py` | `expfam/results/distribution_mismatch_fixed/comparison_quick.csv` | `expfam/figures/distribution_mismatch_fixed/comparison_old_vs_fixed.*`（生成元未確認、KI-004） | fixed_support | ✗ | ratio_fix_old = 0.27〜1.23倍、条件依存。5試行のみ |
| Wine実験 | Wine実データへの適用 | `run_wine_dual.py` | `expfam/results/wine_dual_results.csv`, `wine_F.npy`、（参考）`reproduction/results/results_real_wine.csv` | なし | unverified | ✗ | 結果の検証・解釈が未完了（KI-006） |
| 旧版図（results内） | 提出前の旧バージョン図（シナリオ別・統合） | `make_figures_existing.py` 等 | — | `expfam/results/fig_scenario_{A,B,C}_*.pdf/png`、`expfam/results/fig1_rmse_vs_n.*`、`expfam/results/fig2_*.*` | old | ✗ | `expfam/README.md`に「提出直前の旧版」と明記。提出用は`figures/`配下 |
| 提出用図 fig1a | n-RMSE（3シナリオ統合、提出用） | （生成元スクリプト未特定。`make_figures_existing.py`等の系譜の可能性） | Scen.A/B/C Exp2 CSV由来 | `figures/fig1a_n_sweep_color.pdf/png` | current_main | ✓ | CLAUDE.mdに提出用図として明記 |
| 提出用図 fig1b | 誤指定（3シナリオ統合、提出用） | 同上 | Scen.A/B/C Exp4 CSV由来 | `figures/fig1b_misspecification_color.pdf/png` | current_main | ✓ | 灰色バー＝23.6倍（Scen.C, Fixed Gauss-X/Bern-Y）。CLAUDE.md「図1(b)と誤指定倍率の扱い」参照 |
| GEMINI_REPORT系 | AI生成の実験レポート（フェーズ別・ステップ別） | — | — | `expfam/results/GEMINI_REPORT_MULTI_SCENARIO.md`, `GEMINI_REPORT_PHASE2_FINAL.md`, `expfam/results/archive/GEMINI_REPORT_*.md`（STEP2〜STEP4_5, EXP1〜EXP5, BIC, ULTIMATE） | ai_generated | ✗ | KI-007。研究者による検証未完了。一次CSVで再確認が必要 |
| archive（初期実装） | 初期シングルシナリオ実装の実験群 | `expfam/src/archive/experiment_*.py` | `expfam/results/archive/*.csv` | `expfam/results/archive/*.png` | archive | ✗ | 現行のシナリオA/B/C構成とは異なる。参照のみ |

---

## fixed版 official再実験（人工データ、2026-06中旬）

0.5係数を除去した `DualExpFamLSMFixed` で、シナリオA/B/CのExp1-4を正式に再実行したもの。本文（原稿）は0.5あり版
（`model_dual_expfam.py`）の結果で書かれているため、以下はいずれも「原稿未採用・KI-001の検証材料」の位置づけ。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| fixed official Exp1 (BIC, k1-9) | fixed版でのBIC k選択（k=1〜9に拡張） | `run_fixed_official_exp1_bic_full.py`, `run_fixed_official_exp1_bic_k9_extension.py`, `run_fixed_official_exp1_bic_quick.py` | `expfam/results/fixed_official/{exp1,exp1_k9,quick}/*.csv` | `expfam/figures/fixed_official/*` | current_support | ✗ | k=9まで拡張しても3シナリオとも過大次元に誤らないことを確認 |
| fixed official Exp2 (n-sweep) | fixed版でのn=50→300 RMSE(Z)推移 | `run_fixed_official_exp2_n_sweep.py` | `expfam/results/fixed_official/exp2/*.csv` | 同上 | current_support | ✗ | A:-40%, B:-17%, C:-62%（`reports/real_data_experiment_plan.md` §2） |
| fixed official Exp3 (d-sweep) | fixed版でのd変化 | `run_fixed_official_exp3_d_sweep.py` | `expfam/results/fixed_official/exp3/*.csv` | 同上 | current_support | ✗ | A:-22.5%、CはflatでBは中央値改善もoutlierあり |
| fixed official Exp4 (mismatch) | fixed版での誤指定3×3grid | `run_fixed_official_exp4_scen_ab.py`, `run_fixed_official_exp4_scen_c.py` | `expfam/results/fixed_official/exp4/*.csv` | 同上 | current_support | ✗ | A最大4.34×, B最大9.04×, C最大40.37×（0.5あり旧版の23.6/41.5倍とは別条件、混同注意） |
| half-factor check | 0.5係数問題の追加検証（dry_run/full/scenario_c_extra） | `run_half_factor_minimal_check.py`, `run_half_factor_scenario_c_extra.py` | `expfam/results/half_factor_check/{dry_run,full,scenario_c_extra}/*.csv` | なし | current_support | ✗ | KI-001関連の補助検証。原稿数値との対応整理は未実施 |

---

## 実データ実験フェーズ（Wine / Cora / MovieLens、2026-06-17〜2026-07-07、fixed版使用）

`reports/real_data_experiment_plan.md`（計画）、`reports/movielens_pilot_design.md`（MovieLens設計）、
`reports/real_data_experiment_summary.md`（総括）を参照。いずれも `DualExpFamLSMFixed` を使用し、
「pilot（試行）→ audit（既存CSV突合、Wineのみ）→ clean/final_clean（本文・スライド用整形）」という系譜を持つ。
整形系スクリプト（`summarize_*.py`, `audit_*.py`）はいずれも**既存CSVの読み込みのみでモデルの再学習は行わない**
（docstringに明記）。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| Wine fixed pilot | Wine実データ、BIC k=1-9、ablation（X+Y/X_only/Y_only） | `run_fixed_real_wine_pilot.py` | `expfam/results/real_data/wine_fixed_pilot/*.csv` | `expfam/figures/real_data/wine_fixed_pilot/*` | current_support | ✗ | KI-006（Wine未評価）はこの実験で実質解消。BIC最小k=3が真のクラス数（3）と一致 |
| Wine old05 audit | 旧0.5版・fixed版・論文再現の3者突合（読取専用） | `audit_wine_old05_vs_fixed.py` | `expfam/results/real_data/wine_old05_audit/*.csv` | なし | current_support | ✗ | 既存CSVの再集計のみ、モデル再実行なし |
| Wine clean | Wine 最終整形（figures/スライド用） | `summarize_wine_for_figures.py` | `expfam/results/real_data/wine_clean/*.csv` | `expfam/figures/real_data/wine_clean/*` | current_support | △ | 発表資料への転記候補 |
| Cora subset pilot (BFS, 不採用) | Cora BFSサブセット | `run_fixed_real_cora_subset_pilot.py` | `expfam/results/real_data/cora_subset_pilot/*.csv` | `expfam/figures/real_data/cora_subset_pilot/*` | archive | ✗ | max-degreeノードからのBFSで1クラスが78%を占め不適切と判断。balanced_degree版に置き換え済み |
| Cora balanced subset / k-sweep / held-out / scaling | balanced_degreeサブセット（採用）での一連の検証（n=280→700） | `run_fixed_real_cora_balanced_subset_pilot.py`, `run_fixed_real_cora_balanced_k_sweep.py`, `run_fixed_real_cora_heldout_link_prediction.py`, `run_fixed_real_cora_scaling_heldout.py` | `expfam/results/real_data/cora_balanced_subset_pilot/`, `cora_balanced_k_sweep/`, `cora_heldout_link_prediction/`, `cora_scaling_heldout/` | 対応図一式 | current_support | △ | held-out test_AP≈2.6〜2.8×random（n=280）。自然ネットワークでの汎化性能を確認。BICは疎密度でk=1を選択する限界あり |
| Cora clean | Cora 最終整形 | `summarize_cora_for_figures.py`, `summarize_cora_factor_interpretation_for_text.py` | `expfam/results/real_data/cora_clean/*.csv` | `expfam/figures/real_data/cora_clean/*` | current_support | △ | 発表資料への転記候補 |
| MovieLens data prep | movie-nodeプロジェクション、genre-stratified subset作成 | `prepare_movielens_data.py` | `expfam/results/real_data/movielens_data_prep/*.csv` | `expfam/figures/real_data/movielens_data_prep/*` | current_support | — | 前処理のみ。出力: `expfam/data/movielens_pilot/*.npy` |
| MovieLens Poisson / heldout count / Bernoulli t80 / colike interpretation | Bernoulli-X / Poisson-Y の新規組み合わせの主実験一式 | `run_fixed_real_movielens_poisson_pilot.py`, `run_fixed_real_movielens_heldout_count.py`, `run_fixed_real_movielens_bernoulli_t80_pilot.py`, `run_fixed_real_movielens_colike_interpretation.py` | `expfam/results/real_data/movielens_{poisson_pilot,heldout_count,bernoulli_t80_pilot,colike_interpretation}/*.csv` | 対応図一式 | current_support | △ | in-sample評価でありstrict held-outではない（pair mask未対応）。Poisson overdispersion（var/mean≈10）あり。t80は補助でCora比較用 |
| MovieLens colike clean / final clean | 本文/Notion用3指標に縮約した版（clean）と、監査用フル指標版（final_clean、cleanを上書きしない） | `summarize_movielens_colike_for_notion.py`, `summarize_movielens_final_for_figures.py` | `expfam/results/real_data/movielens_colike_clean/*.csv`, `movielens_final_clean/*.csv` | `expfam/figures/real_data/movielens_colike_clean/*` | current_support | △ | 両者は役割が異なる（縮約版／フル版）。名前が紛らわしいため参照時は用途を明記すること |
| 3データセット横断再構成比較 | Wine/Cora/MovieLensのF行列再構成の統一評価 | `run_common_realdata_reconstruction_eval.py`, `summarize_common_realdata_reconstruction_eval.py` | `expfam/results/real_data/common_reconstruction_eval/*.csv` | `expfam/figures/real_data/common_reconstruction_eval/*` | current_support | △ | 3データセットの横並び比較。発表・スライド向き |

**原稿採用の凡例：** ✓=既に採用済み／△=採用候補（未確定、本文・スライドへの転記は今後の判断）／✗=未採用（補助・監査用途のみ）。

---

## 過分散・共有Z・per-column family フェーズ（2026-07-08〜、branch: research/overdispersion-z-ablation、fixed系列 experimental 使用）

`reports/research_direction/phase0_current_state_20260708.md`（開始時監査）、
`reports/overdispersion/`（診断・NB設計・pair mask設計）、
`reports/mismatch_audit/mismatch_audit_report_20260708.md`（既存ミスマッチ監査）を参照。
すべて `DualExpFamLSMFixed` を継承する experimental モデル
（`expfam/src/experimental/`: masked / NB / per-column）を使用。旧0.5版は不使用。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| MovieLens 過分散診断 | 周辺 vs 条件付き過分散の分離診断 + plug-in PPC | `tools/overdispersion/diagnose_movielens_overdispersion.py` | `expfam/results/overdispersion/movielens_overdispersion_diagnostics.csv`, `movielens_ppc_summary.csv` | `figures/overdispersion/movielens_y_distribution.*`, `movielens_mean_variance.*` | current_support | ✗ | 周辺 var/mean=9.89 だが条件付き Pearson 過分散は k=3:1.14 / k=5:0.76。KI-012 の再解釈 |
| MovieLens strict held-out | pair mask による strict held-out で Poisson/NB/full(リーク参照) 比較 | `tools/overdispersion/run_movielens_strict_heldout.py` | `expfam/results/overdispersion/movielens_strict_heldout_{summary,agg}.csv` | `figures/overdispersion/movielens_strict_heldout_comparison_k{3,5}.*` | current_support | ✗ | k=5 poisson_strict に発散1fitあり（平均汚染、summary参照）。従来 masked evaluation の楽観を定量化 |
| Poisson誤指定（人工NB-Y） | r_true∈{2,5,20,∞} で Poisson/NB oracle/NB moment 比較（strict held-out + RMSE(Z)） | `tools/overdispersion/run_poisson_misspecification_check.py` | `expfam/results/overdispersion/poisson_misspecification_{summary,agg}.csv` | `figures/overdispersion/poisson_misspec_{rmse_z,heldout_ll}.*` | current_support | ✗ | 生成は gamma-Poisson 混合（正確な NB2） |
| MovieLens 共有Z ablation | Proposed/fix_x(Y-only)/fix_w(X-only) の strict held-out 比較 | `tools/shared_z_ablation/run_movielens_shared_z_ablation.py` | `expfam/results/shared_z_ablation/movielens_shared_z_ablation_{summary,agg}.csv` | `figures/shared_z_ablation/movielens_shared_z_ablation.*` | current_support | ✗ | NMI はフルZ KMeans（既存 pilot の PCA→2D と手続きが異なるため絶対値比較不可） |
| 既存 ablation 棚卸し | 旧/fixed Exp4 + Wine の ablation を tidy CSV に集約（読取専用） | `tools/shared_z_ablation/audit_existing_ablation_results.py` | `expfam/results/shared_z_ablation/existing_ablation_audit.csv` | なし | current_support | ✗ | モデル再実行なし |
| ミスマッチ監査 | 41.5×/23.6×/3.41×/7.35× の根拠CSV・条件特定（KI-003解消）、fixed版対応表 | `tools/research_audit/audit_mismatch_experiments.py` | `expfam/results/mismatch_audit/mismatch_audit_{summary,old05_conditions}.csv` | なし | current_support | ✗ | 読取専用。41.5×=exp_scenario_C_exp4_mismatch.csv の XGauss/YPois 条件（41.45×）と特定 |
| per-column family デモ | 混在X（gauss/bern/pois 各3列）で per-column 正指定 vs 全列共通強制の比較 | `tools/research_audit/run_per_column_family_demo.py`, `expfam/src/experimental/model_dual_expfam_percolumn.py` | `expfam/results/per_column_family/per_column_demo_{summary,agg}.csv` | なし | current_support | ✗ | プロトタイプ。設計書 `reports/research_direction/per_column_family_design_20260708.md` |

---

## per-column family 検証フェーズ（2026-07-11、branch: research/per-column-validation、experimental 使用）

「別々に属性を回せばよいのでは？」（ゼミの問い）に答える検証フェーズ。
per-column は **prototype** の位置づけを維持。総括は
`reports/per_column_family/per_column_final_summary_20260711.md` を参照。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| per-column 数式監査 | 勾配/precision の数値微分照合（Y 3family × mask 有無）、列和構造、全列同一family≡既存モデル、scipy照合、ブロック重み診断 | `tools/research_audit/audit_per_column_math.py` | `expfam/results/per_column_family/per_column_math_audit_summary.csv` | なし | current_support | ✗ | 31/31 PASS。M-step Adam 収束性は未監査 |
| 単独 vs 同時統合 | 人工mixed-X（gauss/bern/pois各3列+Poisson-Y、strict held-out）で single_{g,b,p}/per_column_all/all_{g,b,p}/binarized/y_only の9条件×3seed | `tools/research_audit/run_per_column_single_vs_joint.py` | `expfam/results/per_column_family/single_vs_joint_{summary,agg,runinfo}.csv` | `figures/per_column_family/single_vs_joint_{rmse_z,heldout_ll}.*` | current_support | ✗ | all_* は比較用の誤指定モデル（変換は runinfo 明記）。joint 0.235 vs all_gaussian 0.234 は誤差内、all_bernoulli は1/3 trialで崩壊 |
| 属性追加 ablation | Y-only→+Bern→+Gauss→+Pois→+noise3 の5条件×3seed | `tools/research_audit/run_per_column_attribute_ablation.py` | `expfam/results/per_column_family/attribute_ablation_{summary,agg,runinfo}.csv` | `figures/per_column_family/attribute_ablation_lines.*` | current_support | ✗ | 改善は情報の濃い属性（+Gauss −22%）のみ。+Bern 無効果、+noise 無効果〜微悪化 |
| ノイズ属性チェック | informative9列+ノイズ（gauss3/6/12, bern3, pois3、全て正指定）の6条件×3seed | `tools/research_audit/run_per_column_noise_check.py` | `expfam/results/per_column_family/noise_check_{summary,agg,runinfo}.csv` | `figures/per_column_family/noise_check_lines.*` | current_support | ✗ | 改善なし。悪化は seed 依存（trial1 で +13%）。用量反応は3seedでは確定できず |
| MovieLens mixed-X pilot | genre19(Bern)+平均評価/公開年(z-score Gauss)+評価件数(Pois) の6条件×4fit、strict held-out | `tools/research_audit/run_movielens_mixed_x_percolumn.py` | `expfam/results/per_column_family/movielens_mixed_x_{summary,agg,runinfo}.csv` | `figures/per_column_family/movielens_mixed_x_test_y_ll.*`（`plot_per_column_figures.py` の `fig_movielens_mixed_x()`、2026-07-14 追加） | current_support | ✗ | **ネガティブ結果**: mixed_percolumn −3.815 < genre_only −3.423。X切片なしのため評価件数（平均154）のPoisson列がZ推定を強く支配した可能性がある。評価件数はYと同源（リーク懸念も記録）。切片/スケーリングが実用化の前提と特定 |

---

## story diagnostics フェーズ（2026-07-13、branch: research/story-diagnostics、experimental 使用）

per-column family 検証フェーズで残った2つの未検証仮説
（「人工データで改善幅が小さかったのは Y 側の情報が濃い設定だったからではないか」
「MovieLens で mixed_percolumn が悪化したのはどの属性・どの処理が原因か」）を、
仮説そのものを検証する追加診断実験として実施したフェーズ。
統括は `reports/story_diagnostics/story_diagnostics_summary_20260713.md` を参照。
per-column は引き続き **prototype**。complementary blocks 実験は未着手
（設計メモのみ `story_diagnostics_next_plan_20260713.md` に保持）。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| Y sparsity stress（smoke） | Y の学習観測率 y_obs_rate∈{1.0,0.5,0.2,0.1} × 4条件（y_only/single_gaussian/per_column_all/all_gaussian）、trials 少数の軽量確認 | `tools/research_audit/run_y_sparsity_stress.py` | `expfam/results/story_diagnostics/y_sparsity_stress_20260713_{,agg,runinfo}.csv` | `figures/story_diagnostics/y_sparsity_{rmse_z,test_y_ll}.png` | archive | ✗ | 動作確認用の予備実行。結論の根拠には trials10 版を使うこと |
| Y sparsity stress（trials=10） | 同上を trials=10（160 fits、NaN・発散なし）で再実行 | 同上（`TRIALS` 定数を変更） | `expfam/results/story_diagnostics/y_sparsity_stress_20260713_trials10{,_agg,_runinfo}.csv` | `figures/story_diagnostics/y_sparsity_{rmse_z,test_y_ll}_trials10.png` | current_support | ✗ | **ポジティブ結果**: y_obs_rate=0.1 で RMSE_Z per_column_all 0.343±0.026 < all_gaussian 0.769±0.133 < y_only 1.176±0.086。y_obs_rate=1.0 では差は小さい（0.221〜0.235）。**生成設定は1つのみ**（n=80, d=9, k*=2, gauss3+bern3+pois3, Poisson-Y）であり他設定への一般化は未確認 |
| MovieLens attribute diagnosis（smoke） | genre に属性を1つずつ足す11条件、count 処理3通り（raw Poisson / log-Gaussian / zscore-Gaussian）、1 fit/条件の軽量版 | `tools/research_audit/run_movielens_attribute_diagnosis.py` | `expfam/results/story_diagnostics/movielens_attribute_diagnosis_20260713_smoke{,_agg,_runinfo}.csv` | `figures/story_diagnostics/movielens_{attribute_test_y_ll,count_treatment_comparison}_smoke.png` | archive | ✗ | 動作確認用の予備実行。結論の根拠には trials4 版を使うこと |
| MovieLens attribute diagnosis（trials=4） | 同上を 4 fits/条件（44 fits、NaN・発散なし）で再実行 | 同上 | `expfam/results/story_diagnostics/movielens_attribute_diagnosis_20260713_trials4{,_agg,_runinfo}.csv` | `figures/story_diagnostics/movielens_{attribute_test_y_ll,count_treatment_comparison}_trials4.png` | current_support | ✗ | **診断結果**: test_y_ll は genre_only −3.417±0.017 に対し genre+count(raw,Poisson) −3.792±0.057、count を log/z-score で Gaussian 化すると −3.415/−3.416（差 +0.002、std 内）。mixed_percolumn の悪化はほぼ count 列1つの扱いで説明できる。⚠ **リーク注意**: mean_rating・ratings_count は pair split 前に全 u.data から計算され Y と同源。厳密な汎化性能の証拠ではなく**悪化要因の切り分け診断**として扱う。「log count 版が genre_only を上回った」とは言わない（差 +0.003 < std 0.014） |

**このフェーズの結論（`story_diagnostics_summary_20260713.md` §6）:** 属性ごとに分布を変えるだけでは不十分。
ただし Y が疎な人工条件では有効性が見えた。MovieLens の悪化要因は count 属性の扱いと特定。
次フェーズの実装優先項目は **X側切片・スケーリング・属性ブロック重み** の3点。

---

## 理論監査フェーズ（2026-07-18〜19、read-only）

実験ではなくリポジトリ内のコード・CSV・文書に対する読み取り専用の理論監査。
モデル変更・再学習は一切行っていない。

| 成果物 | 内容 | 参照 |
|---|---|---|
| `reports/theory_audit/theory_audit_report_20260718.md` | 本体。同時分布の確定、1/2 不要の導出、旧0.5系列の tempering 解釈、MATLAB `calcGrad`/`calcAi` の不整合、現行 BIC が Schwarz BIC ではなく ICL 型（完全データ型）基準であること、識別可能性が O(k) に一致すること、修論スコープ推奨 | KI-010 |
| `reports/theory_audit/math_code_correspondence_20260718.md` | 数式とコードの対応表 | 同上 |
| `reports/theory_audit/fix_and_experiment_plan_20260718.md` | 修正・実験計画 | `diagnostic_designs_20260719.md` の実験計画2 が参照 |
| `docs/theory_audit/CLAUDE_FABLE_5_THEORY_AUDIT_MASTER_PROMPT.md` | 上記監査の実施に用いたマスタープロンプト（来歴記録）。2026-08-17 に root から移動 | 報告書冒頭 |
| `reports/theory_audit/diagnostic_designs_20260719.md` | 上記監査の再検証と診断設計（すでに main 収録済み） | — |
| `docs/math_notes/half_factor_primary_source_confirmation_20260818.md` | **primary-source confirmation evidence（2026-08-18）。** 先行研究 `paper/A_study_on_latent_structural_models_for_binary_rel.pdf` の印刷式に 1/2 が存在すること（Eq.19/20/22/23、Appendix A-1/A-3/A-5）を研究者本人が直接確認した記録。1/2 の所在を5系統に整理。2026-07-18 の理論監査で `[UNRESOLVED]` としていた点を後から解消したものであり、当時の監査記録の本文は historical record として不変のまま保持する | KI-001 |

---

## クリーンアップ監査（2026-07-07、read-only、dry-run）

削除・移動・リネームを一切行わない dry-run の棚卸し。実行結果ではなく**候補一覧**である点に注意。

| 成果物 | 内容 | 注意 |
|---|---|---|
| `tools/cleanup_audit.py` | ツリーを走査し cleanup 候補を CSV 出力する dry-run スクリプト | 削除・移動・編集は行わない（docstring に明記） |
| `reports/cleanup_audit/cleanup_candidates_20260707.csv` | 753行。KEEP 597 / ARCHIVE_CANDIDATE 131 / DELETE_CANDIDATE 13 / REVIEW_REQUIRED 12 | 自動分類であり**実行判断ではない** |
| `reports/cleanup_audit/cleanup_review_20260707.md` | 上記CSVの人間レビュー用サマリ | DELETE_CANDIDATE 13件は主に `__pycache__` 系 |

---

## パス表記の forward correction（2026-08-21、Phase 5a.1 / issue #19、append-only）

上の各表の **historical row は一切書き換えていない**（rewrite 0 件・delete 0 件）。
Phase 5a のパス参照検査（`tools/validate_registry_paths.py`）で検出された表記の誤り・不整合は、
KI-009 および `docs/math_notes/half_factor_primary_source_confirmation_20260818.md` の行と同じ扱いとする。
すなわち **原文はそのまま historical record として残し、この節に日付入りの forward correction を追記する**。
当時の記録は当時のまま読み、**現行の正しい参照はこの節を正とする**。
実験の数値・結論・状態・原稿採用列はいずれも変更していない（表記のみの訂正である）。

| # | 対象の historical row | 原文（historical record。変更しない） | 現行の正しい参照 | 訂正理由 | validator 分類（原文 → 訂正後） |
|---|---|---|---|---|---|
| A | story diagnostics フェーズの「Y sparsity stress（smoke）」行（状態 `archive` / 原稿採用 ✗） | `expfam/results/story_diagnostics/y_sparsity_stress_20260713_{,agg,runinfo}.csv` | `expfam/results/story_diagnostics/y_sparsity_stress_20260713{,_agg,_runinfo}.csv` | brace 記法の誤り。アンダースコアが brace 群の外側に置かれているため、空 alternative が実在しない `y_sparsity_stress_20260713_.csv` に展開される。同フェーズの trials=10 行はすでに正しい記法で書かれている | KNOWN_NOTATION_DEFECT → PATTERN_RESOLVED |
| C | 「Control比較」行（状態 `current_main` / 原稿採用 ✓） | 実装/スクリプト cell の bare basename `run_comparison_all.py`（同 cell の先行参照は `reproduction/src/experiment_compare_with_dual.py`） | `reproduction/scripts/run_comparison_all.py` | 同 cell の先行参照から reproduction/src/ 配下と読めてしまうが、実ファイルは reproduction/scripts/ 配下にある（同名ファイルはリポジトリ内に1件のみ、2026-08-21 確認）。historical row の bare basename は残し、validator も同名ファイルをリポジトリ全体から検索して推測することはしない（bare basename は UNRESOLVED のまま） | UNRESOLVED → EXISTS_LITERAL |

**A が指す実 artifact は次の3件**（いずれも 2026-08-21 時点で実在）:

- `expfam/results/story_diagnostics/y_sparsity_stress_20260713.csv`
- `expfam/results/story_diagnostics/y_sparsity_stress_20260713_agg.csv`
- `expfam/results/story_diagnostics/y_sparsity_stress_20260713_runinfo.csv`

A の waiver 本体は `tools/validate_registry_paths.py` 内の定数として持たれており、
validator はその定数側の「訂正後の参照」を毎回ワーキングツリーに対して解決する（この .md を読みに行くわけではない）。
両者が食い違わないよう、**定数の原文トークンと訂正後参照がこの文書に実際に書かれていることを self-test で照合している**
（照合対象は文書全体である。原文トークンは historical row にも現れるため、実質的にこの節を守っているのは訂正後参照のほうである）。
waiver は（source document, 原文トークン）の完全一致でのみ効き、訂正後の参照が解決しなくなった時点で失効する。
したがってこの節は原文を隠す免罪符ではなく、**原文の誤りを可視化したまま非ブロッキングにするための記録**である。

なお `.gitignore` により Git 管理外とされている実験成果物への参照は、
研究用ワークステーションには存在し fresh checkout には存在しない。
これらは `LOCAL_ONLY_ARTIFACT` として非ブロッキングに分類され、
**存在確認済み（`EXISTS_LITERAL`）とは別にカウントされる**。
**分類自体**はワークステーションでも fresh checkout でも変わらない。
一方で存在に由来するフィールド（`local_presence`・`matches`・`resolved_via`）とそこから計算される集計値は環境で変わる。

**重要**: この分類は拡張子からの推測では決まらない。
`tools/validate_registry_paths.py` の `LOCAL_ONLY_ARTIFACT_REFERENCES` に
（source document, 原文トークン, 想定される repository-relative path/pattern, 想定される .gitignore 規則）
を明示登録した参照だけが対象であり、登録は KNOWN_NOTATION_DEFECT と同じ完全一致で効く。
`.gitignore` は登録を**裏付ける証拠**であって、登録を**作り出す権限ではない**。
したがって未登録の参照は、拡張子が無視対象であっても通常どおり判定される
（例: expfam/results/ 配下に wine_typoooo.npy のような打ち間違いを書いても TRUE_BROKEN のままである。
1文字違いも、別文書に現れた同一トークンも、登録を継承しない。
なおこの例をバッククォートで囲むと validator が実際に TRUE_BROKEN として検出するため、意図的に平文で書いている）。
登録が根拠とする .gitignore 規則が消えた場合、その登録は黙って残らず失効する。

2026-08-21 時点の登録は次の3件。
issue #19 Finding B が名指しした artifact は `expfam/data/movielens_pilot/*.npy` と
`expfam/results/wine_F.npy` の2つだが、後者は registry 内で
**bare basename 形式と明示パス形式の2通りで書かれている**。
ただし正確には、bare basename 形式は historical row（Wine実験の行）に元からあるもので、
**明示パス形式が現れるのは Phase 5a.1 で追加したこの節の中だけ**（すぐ上のこの段落と、下の登録表）であり、
historical row には現れない。
明示パス形式は issue #19 Finding B が用いている綴りでもあるため、
平文に落とさず登録して validator の検査対象に残す判断をした。
登録は raw token の完全一致で効き、ある綴りから別の綴りへ一般化しないため、
2つの綴りはそれぞれ別エントリとして登録する（したがって artifact 2件・登録3件）。
下表は self-test で機械的に検査している: 各行がちょうど1つの登録トークンを挙げること、
登録の集合と行が挙げるトークンの集合が一致すること、行の重複がないこと、
各行が対応する .gitignore 規則を明記していること。
「想定 path/pattern」列は 同左／同上 という相対表記のため機械比較の対象外であり、人手レビューで担保する。

| source document | 原文トークン | 想定 path/pattern | .gitignore 規則 |
|---|---|---|---|
| `EXPERIMENT_REGISTRY.md` | `expfam/data/movielens_pilot/*.npy` | 同左 | *.npy |
| `EXPERIMENT_REGISTRY.md` | `expfam/results/wine_F.npy`（明示パス形式） | 同左 | *.npy |
| `EXPERIMENT_REGISTRY.md` | 同 cell 先行の `expfam/results/wine_dual_results.csv` から rebase される `wine_F.npy`（bare basename 形式） | 同上 | *.npy |

新しい local-only 参照を registry に書く場合は、上記に登録するまで TRUE_BROKEN として報告される。
これは意図した失敗方向であり、**未登録の参照を黙って非ブロッキングにしない**ための設計である。
詳細な意味と限界は `tools/validate_registry_paths.py` の docstring を参照。

---

## complementary blocks 検証フェーズ（2026-08-21、issue #27、branch: experiment/27-complementary-blocks-consistent、objective-consistent numerics 使用）

Issue #28 / PR #29 の evidence-driven audit（`reports/model_refinement/evidence_driven_model_refinement_audit_20260821.md`）が
Issue #27 を RUN NEXT と判定したことを受けて実施した、事前登録済みの人工データ検証実験。
**objective-consistent lineage（Issue #25 / PR #26）を実験で使用した最初の実行**である。
per-column は引き続き **prototype** であり、本実験は修論の正式提案手法への昇格を意味しない。
実データに関する主張も行わない。総括は
`reports/story_diagnostics/complementary_blocks_consistent_report_20260821.md` を参照。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| complementary blocks（consistent, trials=10） | 属性 block ごとに異なる潜在次元を主に担う complementary-F 人工データ（n=80, d=9, K_TRUE=3, bern→z1 / gauss→z2 / pois→z3）で、`y_obs_rate ∈ {1.0 (dense negative control), 0.1 (sparse primary)}` × 6条件（`y_only` / `single_bernoulli` / `single_gaussian` / `single_poisson` / `per_column_all` / `all_gaussian`）を strict held-out で比較。全 fit `numerics_mode="consistent"`、generator clipping なし、120 fits | `tools/research_audit/run_complementary_blocks_consistent.py`, `expfam/src/experimental/model_dual_expfam_consistent.py` | `expfam/results/story_diagnostics/complementary_blocks_consistent_20260821_{summary,agg,paired,runinfo,generator,blockdiag}.csv` | `figures/story_diagnostics/complementary_blocks_consistent_20260821_{rmse_z,dimwise_rmse,test_y_ll}.png` | current_support | ✗ | **事前登録**: primary domain `y_obs_rate=0.1`、primary endpoint whole-space Procrustes RMSE_Z、primary contrasts は `per_column_all` vs `single_bernoulli`/`single_gaussian`/`single_poisson`/`y_only`、delta = comparator − per_column。**結果**: sparse-Y で4本とも per_column 優位（+0.512 / +0.422 / +0.389 / +0.203、10/10・10/10・10/10・9/10）、dense-Y では同方向だが約1桁縮小（+0.051 / +0.053 / +0.049 / **+0.009**）。**integrity**: 120/120 consistent、internal retry 0、NaN 0、q_bic_failed 0、warning 0、hash 整合 OK。**限定**: ①K_TRUE=3 で既存 sparse-Y 証拠（k\*=2）とは complementary 構造と潜在次元の2点が異なる ②block 間の local-curvature imbalance（gauss/bern 53.9×）は family だけの効果ではなく `sigma_G=0.3` を含む本 generator 設計との組合せ ③`all_gaussian` vs `per_column_all` は same-column misspecification contrast で M-step optimizer 経路が交絡 ④`single_*` vs joint は観測 X 列数も異なる ⑤Poisson X の marginal var > mean は latent heterogeneity であり overdispersion ではない ⑥prototype・実データ主張なし |

---

## matched latent-coverage ablation フェーズ（2026-08-21、issue #31、branch: experiment/31-matched-latent-coverage-ablation、objective-consistent numerics 使用）

Issue #27 / PR #30 の sparse-Y 結果（`per_column_all` が `single_gaussian` より +0.203 RMSE_Z、9/10）が
dimension-coverage 機構と整合的だったものの因果的に isolate されていなかったことを受け、
**latent-coverage / block-rank geometry をより厳密に狙った**事前登録済み ablation。
「alone」「fully isolated」とは主張しない（Bern/Pois の曲率は eta 依存、両者の true block trace は近似一致のみ、
有限標本 latent correlation が残る、joint model 自身の precision 幾何も regime 間で変化する）。
per-column は引き続き **prototype**、実データ主張なし。総括は
`reports/story_diagnostics/matched_latent_coverage_ablation_report_20260821.md` を参照。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| matched latent-coverage ablation（consistent, trials=10） | 同一 F 行を latent-coordinate permutation（`np.roll`, shift=(target−source)%K）した2 regime — `complementary`（bern→z1/gauss→z2/pois→z3）と `full_coverage`（各 family の row1→z1, row2→z2, row3→z3）— を、`y_obs_rate ∈ {1.0 (dense negative control), 0.1 (sparse primary)}` × 4条件（`single_bernoulli`/`single_gaussian`/`single_poisson`/`per_column_all`）＋ regime 非依存の共有 `y_only` で比較。n=80, d=9, K_TRUE=3, sigma_G=0.3, dominant=0.9/minor=0.15。X は **common-random-number inverse-CDF coupling**（Poisson は q=0 を `nextafter(0,1)` のみ置換、eta/mu clipping なし）、Gaussian は共有 `E_gauss` を source-array 同一性と hash で検証。全 fit `numerics_mode="consistent"`、**180 fits** | `tools/research_audit/run_matched_latent_coverage_ablation.py`, `expfam/src/experimental/model_dual_expfam_consistent.py` | `expfam/results/story_diagnostics/matched_latent_coverage_ablation_20260821_{summary,agg,paired,interaction,runinfo,generator,blockdiag}.csv` | `figures/story_diagnostics/matched_latent_coverage_ablation_20260821_{rmse_z,interaction,dimwise_rmse,coverage_spectrum}.png` | current_support | ✗ | **事前登録**: primary domain `y_obs_rate=0.1`、primary endpoint whole-space Procrustes RMSE_Z、primary comparator `single_gaussian`、**唯一の primary estimand** `I_t = delta_G(comp,t) − delta_G(full,t)`。**必須分解成分（co-primary ではない）** `D_G`/`D_J` と恒等式 `I = D_G − D_J`。**結果**: `delta_G` は +0.2280 (10/10) → +0.1141 (10/10)、**I = +0.1139（std 0.0915、median +0.1364、9/10）**、`D_G` = +0.3151 (10/10)、`D_J` = +0.2012 (10/10)、恒等式誤差 max 5.55e-17。dense-Y control は I = +0.0058 (6/10) と約1桁縮小。**secondary は primary に追随しない**: `single_bernoulli` の I = −0.2041（**0/10**）、`single_poisson` の I = −0.0046（6/10）。**integrity**: 180/180 consistent、internal retry 0、NaN 0、q_bic_failed 0、warning 0、hash 整合 OK、generator 15基準 + Gaussian 共有ノイズ provenance 全 PASS、Gaussian true block trace は両 regime で厳密一致（max abs err 2.13e-14、coverage_index 0.0034→0.2233、effective_rank 1.09→2.70）。**限定**: ①「alone / fully isolated」とは書かない ②I は単独解釈禁止・`D_J`=+0.201 と併記必須 ③操作は comparator の block rank も下げる（構成上の事実）④secondary の符号不一致は単一機構説明を支持しない ⑤block trace drift bern −0.240% / gauss +0.000% / pois −0.210%（rescale しない）⑥latent \|corr\| max 0.2943 ⑦K_TRUE=3（既存 sparse-Y 証拠は k\*=2）⑧Issue #27 との bitwise 再現は主張しない（sampling path が異なる／統計モデルは同一）⑨effective_rank は `Pbar_b` 固有値ベース定義に事前固定、3行ブロックで `coverage_index ≤ 1/3`・`effective_rank ≤ 3` ⑩Q ベース基準は条件間ランキングに不使用 ⑪prototype・実データ主張なし |

---

## MovieLens user-disjoint real-data validation フェーズ（2026-08-22、issue #33、branch: experiment/33-movielens-userdisjoint-validation、objective-consistent numerics 使用）

read-only 監査（main = e4be01af）で、既存 MovieLens pilot の 100 映画 subset が
**full-data popularity で選ばれていた**ことを一次確認した（`prepare_movielens_data.py:428` の
`rpm` = 全 u.data、`select_genre_stratified` L.161-167 が `rpm[m]` 降順、選択 100 本すべてが
full-data popularity の第73.6パーセンタイル以上、42/100 が上位10%）。したがって旧 subset を固定した
まま user split を行っても selection leakage が残るため、**movie selection を各 split の train users
のみから再実行**する設計とした。attribute（mean_rating / ratings_count）と z-score・AUC/AP 閾値の
leakage も同時に除去している。**category E（同一 users・同一 214 日窓に由来する依存）と
category F（表現仮説が同一 corpus の先行 diagnostic 由来）は残存し、開示のうえ凍結している。**
per-column は引き続き **prototype**、本文採用不可。総括は
`reports/real_data/movielens_userdisjoint_validation_report_20260822.md` を参照。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| MovieLens user-disjoint validation（consistent, 30 splits） | MovieLens 100K を **simple random user-disjoint split**（`default_rng(130000+s).permutation(943)` → 471 train / 471 test / 1 unused）で 30 回反復。各 split の **train users のみ**から genre-stratified に 100 映画（10 genre × 10 本、rate 閾値 30/943・200/943、fallback 20/943-300/943・10/943-500/943、再チューニングなし）を選択し、**train-only 由来属性**（`mean_rating_train`・`log_count_train` Gaussian、`count_train_raw` Poisson）と external metadata（genre19 Bernoulli、year Gaussian）で 6 条件（`y_only` / `genre_only` / `genre_year` / `genre_logcount_train` / `mixed_train_log` / `mixed_train_raw_poisson`）を比較。学習は `Y_train`（train users の共評価カウント、全 4950 ペア観測）、評価は `Y_test`（test users）上の **Poisson mean log score per pair**。K=3 固定・L=5・num_iter=8・2 model seeds、全 fit `numerics_mode="consistent"`、**360 fits** | `tools/research_audit/run_movielens_userdisjoint_validation.py`, `expfam/src/experimental/model_dual_expfam_consistent.py` | `expfam/results/real_data/movielens_userdisjoint/movielens_userdisjoint_20260822_{summary,agg,paired,splitdiag,provenance,runinfo}.csv` | `figures/real_data/movielens_userdisjoint/movielens_userdisjoint_20260822_{delta_stability,condition_ll,decomposition}.png` | current_support | ✗ | **事前登録**: 唯一の primary estimand `Delta_s = LL_test(mixed_train_log) − LL_test(genre_only)`、trial unit = user split（split 内 2 seeds を先に平均、**n=30**、60 ではない）、必須分解 `Delta = A + B`、descriptive positive control `P = genre_only − y_only`。**結果**: `Delta` mean **+0.004248**（median +0.006875、**23/30**、std 0.012276、std/\|mean\| **2.89**、empirical 10th-90th percentile [−0.009931, +0.016536]）、`A` +0.002009（22/30）、`B` +0.002239（19/30）、恒等式誤差 **0.000e+00**、positive control `P` +0.012437（25/30、spread ratio 1.07）。secondary: `mixed − y_only` +0.016685（28/30）、`genre_year − genre_only` −0.002222（16/30）、**`mixed_train_raw_poisson − mixed_train_log` −0.100274（1/30 = 29/30 で悪化）**。record-only rank corr(log_event_ratio, Delta) = −0.0234（`rankdata`+`corrcoef`、**p 値なし**）。**integrity**: 360/360 consistent、internal retry 0、NaN 0、q_bic_failed 0、warning 0、非有限 metric 0、重複キー 0、`test_n_pairs`=4950、fit-time ledger **360/360 valid**（`x_input==expected` / `y_input==y_train_hash` / `y_input!=y_test_hash`）、structural 210 行、L2 lint pass ×2、**L3 falsification 7 guards 全発火（checker が空虚でないことを実証）**、L4 独立参照の float 誤差 **4 block すべて 0.000e+00**（tol 1e-12、事後緩和なし）、train/test uid hash 30/30 distinct・重複 0。**限定**: ①primary は **Bernoulli/Gaussian heterogeneous-X** の評価であり、実データ上の Bernoulli/Gaussian/Poisson 同時統合は**検証していない**（条件6は diagnostic 専用）②表現仮説は同一 corpus の先行 leaky diagnostic を見た後に設定（category F、開示のうえ凍結）③**untouched external confirmation ではない** ④30 split は同一 943 users を再利用しており independent replicates ではない。**p 値・信頼区間・検出力・MDE・bootstrap を一切計算していない** ⑤category E 依存は残存（corr(count_full,count_train)=0.943、corr(mr_full,mr_train)=0.976）⑥movie node set は split 間で異なる（連続 split 重なり 70-85）⑦閾値定数 30/200 は 2026-06 full-data pilot 設計由来 ⑧Y は overdispersed（split 半分で var/mean 5.0-5.6、KI-012）。**Poisson LL は score であり正しく指定された尤度ではない** ⑨exposure mismatch は record only・split の drop/redraw/rebalance なし（最大 s=2 で log_event_ratio +0.1962）⑩K=3 は事前固定の設計定数、K 依存性は未確立 ⑪Q ベース基準（Schwarz BIC ではない、KI-010）は K 選択にも条件ランキングにも不使用 ⑫AUC/AP は算出せず、test 由来閾値なし、`mu_y` の rescale なし ⑬prototype・本文採用不可 ⑭事前登録からの逸脱は record-only diagnostic の符号規約（fit 実行前に修正）と console print label（実行後、計算値・CSV・図に影響なし）の 2 点のみ。報告書 §7 に記録 |

---

## K-selection score diagnostic pilot（2026-08-23、issue #37、objective-consistent prototype使用）

同一の42 fits上でQ-based complete-data criterionのlineageを分離し、C1 `bic_impl`、C2 `S_cf`、C3 `S_laplace_post`のcandidate Kに対する挙動を比較したdiagnostic pilot。objective-consistent実装はexperimental/prototypeであり、本文採用可能なモデルへの昇格、Schwarz BICの検証、K-selection consistency、paper Experiment 2 reproductionを意味しない。監査済み総括は `reports/k_selection_theory/k_selection_score_pilot_report_20260823.md` を参照。Issue #37のformal decisionは `C: DESIGN_HELDOUT_K_SELECTION_NEXT`。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| Phase 7b K-selection score pilot | objective-consistent prototypeでC1/C2/C3のK-selection diagnostic（n={75,150}、K_TRUE=3、k=1..7、3 trials、42 fits） | `tools/research_audit/run_k_selection_score_pilot.py` | `expfam/results/k_selection/k_selection_score_pilot_20260823_summary.csv`, `expfam/results/k_selection/k_selection_score_pilot_20260823_agg.csv`, `expfam/results/k_selection/k_selection_score_pilot_20260823_selection.csv`, `expfam/results/k_selection/k_selection_score_pilot_20260823_runinfo.csv` | `figures/k_selection/k_selection_score_pilot_20260823_score_curves.png`, `figures/k_selection/k_selection_score_pilot_20260823_log_det_A.png` | current_support | ✗ | objective-consistent prototype; diagnostic only; Issue #37; decision C。C1/C3はk=3 interiorを6/6、C2はk=7 range boundaryを6/6で選択。C2のstrict decreaseは5/6のみ。correct BIC / corrected BIC / ELBO / marginal-likelihood approximation / consistencyの主張は禁止 |


---

## Phase 7e full held-out K-selection pilot（2026-08-24、issue #43、objective-consistent prototype使用）

Phase 7c (#39) で設計し Phase 7d (#41) で実装・two-canary falsification した leakage-safe held-out K-selection protocol を、候補 K={1,...,7} と 3 dataset replicate へ拡張して exactly once 実行した full pilot。frozen 42-row manifest（replicate {1,2,3} × K {1..7} × start {1,2}）どおりに EM fit を 42 回だけ実行し、全 fit clean（internal retry 0 / warning 0 / Q failure 0 / NaN 0）。EM 開始前に 3 replicate すべての split を PAIR-MASK TOPOLOGY ONLY guard で検証し、score target は各 replicate の 14 clean fit 完了後に 1 回ずつ計 3 回だけ生成した。objective-consistent 実装は experimental/prototype であり、**本文採用不可**。K-selection consistency、BIC・C1/C2/C3 に対する優越、一般的な true-K recovery、実データ妥当性、漸近的性質は主張しない。監査済み総括は `reports/k_selection_theory/heldout_k_selection_full_pilot_report_20260824.md` を参照。Issue #43 の formal decision は `A: REPORT_HELDOUT_PILOT_TO_ADVISOR`。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| Phase 7e full held-out K-selection pilot | transductive dyad holdout（`test_ratio=0.20`）で held-out Bernoulli plug-in mean log score（raw `eta = w0 + w z_i^T z_j`、`y*eta - logaddexp(0,eta)`）による K 選択。family_x=poisson、family_y=bernoulli、K_TRUE=3、n=75、d=15、L=5、num_iter=8、`numerics_mode="consistent"`、candidate K=1..7、2 starts/K、3 dataset replicates、**42 fits** | `tools/research_audit/run_heldout_k_selection_pilot.py`（`--full --allow-em --confirm-full-pilot`）, `tools/research_audit/audit_heldout_full_pilot.py`, `tools/research_audit/build_heldout_full_pilot_report.py`, `expfam/src/experimental/model_dual_expfam_consistent.py` | `expfam/results/k_selection/heldout_full_pilot_20260824/{manifest,fit_results,replicate_selection,aggregate_summary,score_by_k}.csv`, `expfam/results/k_selection/heldout_full_pilot_20260824/runinfo.json` | （なし） | current_support | ✗ | objective-consistent prototype; Issue #43; decision A。RUN_CODE_SHA `b9311e64a7b36c0a8a9704fff0ee7b38efe36a8a`、base main `a11406ca5e93c216bd4faa875fdbe0ca73c406c6`。**結果**: selected K = replicate1:3、replicate2:3、replicate3:5（tie candidates はいずれも単一）、selected-K counts {3:2, 5:1}、K_TRUE selected count 2、**descriptive pilot recovery rate 2/3 = 0.6667**。**integrity**: 42/42 clean、internal retry 0、warning 0、q_failure 0、NaN 0、非有限 0、duplicate/missing key 0、score target ちょうど 3、score rows 42。independent self-audit verdict PASS（BLOCKER 0 / HIGH 0 / MEDIUM 0 / LOW 0）、2-start mean score の runtime との差分 **0.0**、K 別集約の差分 1.73e-18（frozen tolerance 1e-12 未満、丸め順序差、選択結果に影響なし）。**限定**: ①replication unit は独立生成 dataset replicate で **わずか 3 個**、recovery rate は記述値であり信頼区間を伴う推定量ではない ②held-out dyad は node を共有し独立ではない。held-out pair 数（555）は独立標本サイズではない ③score は plug-in であり parameter・Z の不確実性を積分していない（posterior predictive / marginal likelihood / ELBO ではない）④候補 K のモデルは回転不定性を持ち操作上入れ子とは限らない ⑤MCEM 近似（L=5）と有限反復（num_iter=8）が予測ランキングに影響しうる ⑥transductive dyad holdout であり inductive / new-node 一般化（Design B）は現行 API 未サポート ⑦replicate3 の best-second margin は 0.000744 と小さいが、**margin は選択規則に一切使っていない。統計的有意差ではない** ⑧prototype・本文採用不可。**p 値・信頼区間・検出力・bootstrap は一切計算していない** |

---

## 監査・設計・実装フェーズ（2026-08-21〜2026-08-31、append-only 追記）

この節は 2026-08-31 の canonical integration で追加した。**既存行は一切書き換えていない。**
ここに載るのは **EM fit を伴わない監査・設計・実装成果物**であり、
上の各表の「実験」行とは役割が異なる（`理論監査フェーズ` 節と同じ扱い）。
Phase 6 の実験（issue #27 / #31 / #33）と Phase 7b / 7e の実験は既に上の節に登録済みであり、
**重複行を追加していない。**

| 成果物 | issue / PR | 内容 | EM fit | 参照 |
|---|---|---|---|---|
| `reports/per_column_family/per_column_math_code_audit_20260821.md` | #23 / PR #24 | per-column prototype（`DualExpFamLSMPerColumn`）の数理・コード監査。内点は独立導出・有限差分と一致（勾配 2.26e-10 / 曲率 7.51e-09）。**PC-001 HIGH**（Poisson clip 外で目的関数と実装導関数が不整合）・**PC-002 MEDIUM**（Bernoulli floored tail）。検証補助は `tools/research_audit/audit_per_column_math.py` | なし（read-only 監査＋決定論的 fixture） | KI-015 |
| `reports/per_column_family/objective_consistency_fix_20260821.md`＋`expfam/src/experimental/model_dual_expfam_consistent.py` | #25 / PR #26 | PC-001/PC-002 の **forward 修正**として objective-consistent lineage（`DualExpFamLSMConsistent` / `DualExpFamLSMPerColumnConsistent`）を新設。**過去結果は再計算していない。`numerics_mode` の既定は `legacy` のまま** | なし（実装＋単体テスト） | KI-015 |
| `reports/model_refinement/evidence_driven_model_refinement_audit_20260821.md` | #28 / PR #29 | 一次 CSV から全数値を再計算した read-only 監査。failure map F1〜F9（**F9 は本監査が新規に発見**）。model modification は 1 つも JUSTIFIED_NOW に到達しないと判定し、issue #27 を RUN NEXT とした | なし（read-only、再計算のみ） | — |
| `reports/k_selection_theory/k_selection_theory_audit_20260822.md`＋`k_selection_next_experiment_plan_20260822.md` | #35 / PR #36 | Phase 7a。潜在次元 K 選択・識別可能性・Q-based criterion の理論監査。E1–E26 を確立。**原論文 Eq.(26) の当てはまり項 Eq.(16) `ln L` が `p(Z)` を含まず `Z` も積分していないことを原論文 PDF で一次確認**。決定は `D: INVESTIGATE_ALTERNATIVE_CRITERION_BEFORE_K_SWEEP` | なし（read-only） | KI-010 |
| `reports/k_selection_theory/heldout_k_selection_design_20260823.md`／`heldout_k_selection_leakage_matrix_20260823.md`／`heldout_k_selection_implementation_plan_20260823.md` | #39 / PR #40 | Phase 7c。leakage-safe held-out K-selection の設計・leakage ledger・実装計画。primary design は transductive dyad holdout。two-canary gate と test-Y flow prohibition を凍結 | なし（設計のみ） | — |
| `tools/research_audit/run_heldout_k_selection_pilot.py`＋`tools/research_audit/test_heldout_k_selection_pilot.py` | #41 / PR #42 | Phase 7d。上記 protocol の harness 実装、two-canary falsification、K={2,3,4} smoke。**full pilot は本フェーズでは未実行**（`--full` は blocked）。決定は `A: RUN_FULL_HELDOUT_K_SELECTION_PILOT_NEXT` | smoke のみ（full pilot なし） | — |
| `tools/research_audit/audit_heldout_full_pilot.py`（強化）＋`test_heldout_k_selection_pilot.py`（negative test 25 件追加） | #43 / PR #44（commit `18176e545c7732aeb91c68032b18f3a3e8a6db0f`） | Phase 7e の **post-run audit hardening**。independent Codex review の MEDIUM finding B（artifact completeness の fail-open）に対応し、required artifact 存在・21 行/7 行/12 行の構造・pilot key 集合・`descriptive_recovery_rate` の NaN fail-open・runinfo required field を fail-closed 化。**scientific execution に使われた code（RUN_CODE_SHA `b9311e64...`）とは別 commit であり、42 fits は再実行していない** | **なし（artifact-only）** | KI-017 |
| `reports/k_selection_theory/heldout_k_selection_full_pilot_provenance_addendum_20260831.md` | #43 / PR #44 | Phase 7e の **provenance addendum（append-only）**。independent Codex review の MEDIUM finding A に対応。`stdout.log` を生成した outer capture command は **`NOT RECOVERABLE FROM REPOSITORY EVIDENCE`**。保存 artifact から言えるのは「frozen RUN_CODE_SHA 後に 42 clean fits からなる 1 successful recorded execution が存在する」ことまでで、**「削除された先行実行の不存在まで含めて externally proven exactly once」とは書かない**。2026-08-24 の report・runinfo・result CSV は一切変更していない | なし | KI-017 |

**この節の運用:** ここに載る成果物は `状態` / `原稿採用` 列を持たない。
いずれも **EM fit を伴わない**ため実験 provenance の対象外であり、
数値主張の根拠として引用する場合は上の実験表の該当行（および一次 CSV）へ遡ること。
per-column（lineage F）と objective-consistent（lineage E）はいずれも **prototype・本文採用不可**である
（root `CLAUDE.md` §3、`RESEARCH_MASTER.md` §12.1）。

---

## Phase 8b S2c real smoke execution（2026-09-02、issue #55、objective-consistent prototype使用）

Phase 8b K_TRUE robustness harness の **frozen execution pipeline を実データ規模の合成セルで
運用検証**するために、人間が Issue #55 で明示承認した予算どおり **real canary 2 fits →
証跡の永続化 → 独立 canary audit（PASS）→ real smoke 6 fits → 独立 final audit** を
exactly once 実行したもの。**total real EM は 8 fits ちょうど**で、full 336-fit sweep は
実行しておらず承認もされていない（`full_fits_executed = 0`）。Phase 7e の成果物は再実行して
いない（`phase7e_rerun_count = 0`）。objective-consistent 実装は experimental/prototype であり、
**本文採用不可**。

**これは K recovery evidence ではない。** candidate K = {2,3,4} に K_TRUE = 1 は含まれておらず、
一致は設計上不可能である。したがって `selected_k = 2` は `selected_k_interpretation = record_only`
の運用記録にすぎず、artifact 自身も `k_recovery_evaluated = False` を記録している。
本実行の目的は **凍結実行パイプラインの operational validation** であり、K 選択の正しさ・
consistency・true-K recovery・実データ妥当性はいずれも主張しない。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| Phase 8b S2c real smoke execution | 凍結セル estimand=A / role=primary / K_TRUE=1 / replicate=1 に対し、candidate K={2,3,4} × starts={1,2} の **6 fits** を実行（family_x=poisson、family_y=bernoulli、n=75、d=15、L=5、num_iter=8、`numerics_mode="consistent"`、test_ratio=0.20、mask_design=S_C、random_design=CRN、w0_true=-1.0、w_true=1.5）。事前に leakage falsification 用の **real canary 2 fits**（K_est=1、start=1、model_seed=641011）を実行し、証跡を永続化したうえで独立 canary audit を通してから smoke を開始した。seeds: data_seed=61101、split_seed=42001、smoke model_seed={641021,641022,641031,641032,641041,641042} | `tools/research_audit/run_k_true_robustness_sweep.py`（`--canary --allow-em` / `--smoke --allow-em`）, `tools/research_audit/audit_k_true_robustness_sweep.py`（`--mode canary --write-report` / `--mode smoke --write-report`）, `expfam/src/experimental/model_dual_expfam_consistent.py` | `expfam/results/k_selection/k_true_robustness_smoke_20260901/smoke_fit_results.csv`, 同ディレクトリ `smoke_summary.json`, `runinfo.json`, `authorization.json`, `canary.json`, `canary_audit.json`, `audit_report.json` | （なし） | current_support | ✗ | objective-consistent prototype; Issue #55（protocol origin は Issue #53）; **operational validation のみ**。RUN_CODE_SHA `a56b8aebd136915dbecd9a154256cdf494a3e2f1`、approved scientific baseline `68c78e1191889609dead05ea5a9fb11525ce92e2`（両者は別物。前者は実行コード provenance、後者は承認された科学ベースライン）、frozen protocol hash `1f6fae965cffcfc362836554a171152f2e60e67a801eb5ec09b034976315ec09`。**実行数**: canary 2 / smoke 6 / total real EM 8 / full 0 / Phase7e rerun 0。**結果（記述のみ）**: 2-start mean held-out score は K=2 −0.49184576285600023、K=3 −0.5038382403069639、K=4 −0.5331053010194591、`selected_k = 2`、`tie_candidates = [2]`。**integrity**: canary status PASS（initialization_equal / final_outputs_equal true、internal retry 0、warning 0、q_failure false、NaN 0、finite true、frozen tolerance atol 1e-12 / rtol 1e-10、Phase 7e replicate-1 anchor mask hash 一致）、独立 canary audit PASS（BLOCKER 0 / HIGH 0 / MEDIUM 0）、独立 final smoke audit PASS（BLOCKER 0 / HIGH 0 / MEDIUM 0、findings 空）、`canary_audit.json` は authorization.json / canary.json の exact-byte SHA-256 を記録し監査後も一致。**限定**: ①**K_TRUE=1 は candidate set {2,3,4} の外にあるため、これは K-recovery evidence ではない**。`selected_k` は record_only、`k_recovery_evaluated = False` ②replicate は 1 個のみで反復ではない。p 値・信頼区間・検出力・bootstrap は一切計算していない ③score は plug-in held-out mean log score であり posterior predictive / marginal likelihood / ELBO ではない ④transductive dyad holdout であり inductive 一般化は評価していない ⑤prototype・本文採用不可 ⑥再実行・置換 fit・seed 変更・tolerance 緩和・retry はいずれも行っていない |

---

## Phase 8b K_TRUE robustness full sweep — Attempt 2（2026-09-04、issue #59、objective-consistent prototype使用）

Phase 7e (Issue #43) で凍結した leakage-safe held-out K-selection protocol を、**generator の
`K_TRUE` を {1,2,4,5} へ拡張**して **exactly once** 実行した本番 sweep。人間が Issue #59
comment `5529711820` で承認した scope どおり **336 fits ちょうど**（A 168 / B 168）を実行し、
独立 artifact 監査（`--mode full`）で PASS を得た。`K_TRUE=3` は Phase 7e の 42 fits を
**READ-ONLY で参照するだけ**で再実行していない（`phase7e_rerun_count = 0`）。

**Attempt 1（`k_true_robustness_full_20260902/`）は ABORTED_BY_OPERATOR_INTERRUPT であり、
provenance 記録としてのみ保全する。科学的主張には使用しない。** Attempt 1 の部分結果は
Attempt 2 に一切再利用していない（`partial_results_reused = False`）。両ディレクトリを
削除・改変しない。

**K 選択基準の明示（混同防止）:** 本実験の K 選択は **frozen Phase 7e held-out predictive
score**（held-out Bernoulli raw-eta plug-in mean log score、2 start の非加重平均、
tie tolerance 1e-12、smallest-K tie rule）である。**`Q_strict` / EM の Q 関数基準 /
ICL-type complete-data criterion / Schwarz BIC / marginal likelihood は使用していない。**
`calc_bic_dual` に関する KI-010 の論点は legacy 基準の話であって本実験の基準とは別物である
（KI-019）。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| Phase 8b K_TRUE robustness full sweep（Attempt 2） | estimand A（primary、`w_true = 1.5` 固定）と estimand B（sensitivity、`w_K = 1.5·√(3/K_TRUE)`）の 2 系列について、`K_TRUE ∈ {1,2,4,5}` × replicate {1,2,3} × candidate K {1,...,7} × start {1,2} = **各 168 fits・合計 336 fits** を実行（family_x=poisson、family_y=bernoulli、n=75、d=15、L=5、num_iter=8、`numerics_mode="consistent"`、test_ratio=0.20、mask_design=S_C、random_design=CRN、hierarchy=H3_A、w0_true=-1.0）。seed base: data 51000 / model 530000 / anchor split 42000（split seed 42001-42003 は Phase 7e と意図的に共有し、`anchor_match=True` を 24 セルすべてで確認） | `tools/research_audit/run_k_true_robustness_sweep.py`（`--full --allow-em --confirm-k-true-sweep --estimand AB`）, `tools/research_audit/audit_k_true_robustness_sweep.py`（`--mode full --write-report`）, `tools/research_audit/build_k_true_robustness_report.py`, `expfam/src/experimental/model_dual_expfam_consistent.py` | `expfam/results/k_selection/k_true_robustness_full_attempt2_20260904/full_fit_results.csv`, 同ディレクトリ `selection_matrix.csv`, `full_summary.json`, `runinfo.json`, `authorization.json`, `manifest.csv`, `mask_provenance.csv`, `config_gate.csv`, `leakage_gate.csv`, `audit_report.json` | （なし） | current_support | ✗ | objective-consistent prototype（lineage E）; Issue #59（protocol origin は Issue #49）; report は `reports/k_selection_theory/k_true_robustness_full_report_20260904.md`。**provenance**: role 1 approved scientific baseline `68c78e1191889609dead05ea5a9fb11525ce92e2`、role 2 reviewed full-execution main `ddc9b0b4c38da995fedf43ceef12f17dfb4db353`、role 3 runtime RUN_CODE_SHA `ef85b4c921546129b8d4f7440f8a09a41aa652e5`、Phase 7e anchor RUN_CODE_SHA `b9311e64a7b36c0a8a9704fff0ee7b38efe36a8a`、frozen protocol hash `2d19c5fe6edadd0823925ed7dd051cb27837bccf51d5102e0bcee53271654eb9`、`execution_attempt_id = phase8b-full-attempt-2`、human approval Issue #59 comment `5529711820`。**実行数**: full 336（A 168 / B 168、global fit_index 1..336、重複 0 / 欠番 0）/ K_TRUE=3 新規行 0 / retry 0 / replacement 0 / seed rescue 0 / tolerance 緩和 0 / Phase7e rerun 0 / canary rerun 0 / smoke rerun 0。**結果（記述のみ、新規グリッド {1,2,4,5}）**: A の selected K は K_TRUE=1 で [1,1,1]、K_TRUE=2 で [2,3,2]、K_TRUE=4 で [4,4,4]、K_TRUE=5 で [4,4,5]（真値一致 **9/12**）。B は K_TRUE=1 で [1,1,1]、K_TRUE=2 で [2,3,2]、K_TRUE=4 で [4,4,4]、K_TRUE=5 で [3,4,5]（真値一致 **9/12**）。A と B が異なるのは K_TRUE=5 replicate 1 のみ（A=4 / B=3）。**`K_TRUE=3` は Phase 7e anchor の READ-ONLY 参照であり selected K = [3,3,5]・真値一致 2/3。A 行と B 行は同一の anchor 証拠を共有しており、6 個の独立実験ではない。** 全 24 セルで tie 候補は 1 個のみ。**integrity**: 336/336 clean、`finite_state` 全 True、`q_failure` 全 False、`nan_occurred` 全 False、`warning_count` 全 0、`internal_retry` 全 0、`failure.json` 不在、`config_gate` 103 件すべて passed、`leakage_gate` 336 行すべて pre/post passed かつ `fit_boundary_status=clean`、独立 full audit PASS（BLOCKER 0 / HIGH 0 / MEDIUM 0、findings 空）。**証拠の数え方**: 新規 336 + Phase 7e anchor 42（READ-ONLY 再利用）= **統合ユニーク 378**。**420 ではない**（A/B が同一 anchor を参照するため anchor を二重計上しない）。**限定**: ①各条件 3 replicate のみ。p 値・信頼区間・検出力・bootstrap は一切計算していない ②score は plug-in held-out mean log score であり posterior predictive / marginal likelihood / ELBO ではない。**Q_strict / ICL-type / Schwarz BIC は使用していない（KI-019）** ③transductive dyad holdout であり inductive 一般化は評価していない ④prototype・本文採用不可 ⑤consistency / asymptotic consistency / universal K recovery / BIC consistency / 理論保証は主張しない ⑥`K_TRUE=5` の under-selection の原因は未同定（margin を記述しただけ）。A/B 差 1 セルから信号強度スケーリングの一般効果を推論しない ⑦再実行・置換 fit・seed 変更・tolerance 緩和・retry はいずれも行っていない |
| Phase 8b K_TRUE robustness full sweep（Attempt 1、**中断・provenance のみ**） | 同一 protocol hash の full sweep を開始したが operator interrupt により fit_index 3 で停止。`attempted_fit_count = 3` / `clean_fit_calls = 2` / `scored_rows = 0` / `retry_count = 0` / `replacement_fits_executed = 0`、`status = FAILED` | `tools/research_audit/run_k_true_robustness_sweep.py`（RUN_CODE_SHA `1946953ffc7e7db586dda2933c9a25a6f0235d07`） | `expfam/results/k_selection/k_true_robustness_full_20260902/failure.json`, 同ディレクトリ `authorization.json`, `manifest.csv`, `mask_provenance.csv`, `config_gate.csv`, `leakage_gate.csv`, `full_fit_results.csv`（**header のみ・data 行 0**） | （なし） | **aborted** | ✗ | **ABORTED_BY_OPERATOR_INTERRUPT / provenance only / no scientific use。** `artifact_version = phase8b-full-artifact-v1`。この 2 clean fits を科学的主張の根拠にしない。Attempt 2 は本結果を再利用していない（`partial_results_reused = False`）。**削除しない・改変しない** |

---

## clean true-K n-sweep（2026-09-04、identifiability フェーズ、canonical clean generator 使用）

先生のゼミ指摘（「K_TRUE を設定しただけでは識別可能な真の K とは限らない」「`n→∞` の
理論的性質を考える必要がある」）に対応するため、**canonical model から literal に生成する
新しい generator** を作り、その上で `n` を掃引した K-selection 実験を exactly once 実行したもの。

**historical generator（`expfam/src/data_generator_expfam.py`）は使っていない。** 一次コードの
確認により、historical generator は `Z` と Gaussian-X を事後に列 z-score し、`F` の行を正規化し、
Poisson の `η` を `[−20,10]` で切り、`sigma_x_true` を使っていないことが判明している（KI-021）。
これらは **Poisson-X 識別可能性命題（unclipped link と iid `N(0,I)` を要求）の前提を壊す**ため、
本実験では forward-only の `data_generator_canonical.py`（`canonical-clean-v1`）を新設した。
**historical generator は 1 文字も変更していない。**

**`K_TRUE` と `K*` は別物である。** 本実験の「真値一致」は `K_TRUE`（generator の手続き上の設定）
との一致であって、観測分布の最小潜在次元 `K*` との一致ではない（`RESEARCH_MASTER.md` §17.2）。

**選択基準の名称:** S1 は held-out Bernoulli raw-eta plug-in mean log score（Phase 7e/8b と同一定義）。
S2 は `−2 Q_strict + p log n` の **Q ベース基準であり Schwarz BIC ではない**（KI-010・KI-019）。
S3 は本 runner 内で完結に定義した **plug-in conditional 基準であり、原論文 Eq.(26) ではない**
（原論文の評価手続きは本文から特定不能。`paper_bic_reproduction_alignment_20260904.md`）。
S4 は構造診断であり **selected K を作らない**。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| clean true-K n-sweep | canonical clean generator（`canonical-clean-v1`）で `K_TRUE ∈ {1,3,5}`（反復 4/4/8）× `n ∈ {50,75,100,150}` × candidate K {1..7} × start {1,2} = **896 fits** を実行（family_x=poisson、family_y=bernoulli、d=15、L=5、num_iter=8、`numerics_mode="consistent"`、test_ratio=0.20、w0_true=−1.0）。**信号強度を K_TRUE 間で整合**させるため `f_scale = sqrt(0.5·d/K)`（平均 `‖f_l‖²=0.5` 一定）と `w_K = 1.0·sqrt(3/K)`（`w²K=3.0` 一定）を採用。seed: data `810000+K·10000+n·10+rep`、split `820000+…`、model `830000+K·100000+n·1000+rep·100+K_est·10+start` | `tools/research_audit/run_clean_true_k_sweep.py`（`--full --allow-em --confirm-clean-true-k-sweep`）, `tools/research_audit/audit_clean_true_k_sweep.py`（`--write-report`）, `tools/research_audit/build_clean_true_k_report.py`, `expfam/src/experimental/data_generator_canonical.py`, `expfam/src/experimental/model_dual_expfam_consistent.py` | `expfam/results/k_selection/clean_true_k_asymptotics_20260904/fit_results.csv`, 同ディレクトリ `selection_matrix.csv`, `gram_spectrum.csv`, `generator_provenance.csv`, `manifest.csv`, `protocol.json`, `summary.json`, `runinfo.json`, `audit_report.json` | （なし） | current_support | ✗ | objective-consistent prototype（lineage E）; report は `reports/identifiability/clean_true_k_results_20260905.md`。**provenance**: protocol hash `547880a16aef6530cfdf7903c4e32f16062397e0bacc0c109d5c77fb9892ccc0`、run_code_sha `63e1202258a71256a55732fc1832db13d7f7b2bd`、generator `canonical-clean-v1`、python 3.13.14 / numpy 2.3.5、wall clock 8823.1 s。**実行数**: 896（expected=actual=unique、重複 0・欠番 0）/ retry 0 / replacement 0 / seed rescue 0 / tolerance 緩和 0 / resume False / NaN 0 / 非有限 0 / Q・BIC 失敗 0。**generator 不変量**（全 64 セル）: `rank(F)=K_TRUE`、`normalization_policy="none"`、`link_policy="canonical_no_clipping_fail_fast"`、平均 `‖f_l‖²=0.500000`、`w²K=3.000000`、Y density 0.318–0.340。**結果（真値一致、記述のみ）**: S1（held-out）K_TRUE=1 で 4/4・4/4・4/4・4/4、K_TRUE=3 で 1/4・1/4・3/4・4/4、K_TRUE=5 で 2/8・0/8・4/8・8/8（合計 **39/64**）。S2（Q ベース）K_TRUE=1 で 4/4 ×4、K_TRUE=3 で 2/4・3/4・4/4・4/4、K_TRUE=5 で 0/8・0/8・1/8・7/8（合計 **37/64**）。S3（plug-in conditional）合計 **3/64** でほぼ全セルが候補上限 K=7。K_TRUE=5 の平均 selected K は S1 が 2.62→3.00→4.50→5.00、S2 が 1.75→3.25→3.62→4.88。criterion 一致は S1 vs S2 44/64、S1 vs S3 2/64、S2 vs S3 0/64、三者一致 0/64。S4 は全 64 セルで推定 Gram の最小固有値が負（中央値 −1.80〜−0.52）、閾値なし階数は常に d=15 で **K を返さない**。**独立監査**: artifact-only auditor（runner を import せず全定数を独立 literal 保持、selection を生値から再計算）verdict **PASS**、BLOCKER 0 / HIGH 0 / MEDIUM 0 / LOW 2。**限定**: ①**有限標本の記述にすぎない**。`n` は 4 点、反復は 4 または 8。信頼区間・検定・検出力は一切計算していない ②**平均 selected K は単調増加したが真値一致数は単調でない**（S1 は n=75 で 0/8 に下がる）。**「n を増やすと K_TRUE に収束した」とは書かない** ③**`K_TRUE=1` の 4/4 は good recovery の証拠ではない**。支配的な誤り方が under-selection で、`K=1` は候補下端、tie rule は最小 K を選ぶため**下限効果と交絡**している ④**一致は `K_TRUE` との一致であって `K*` との一致ではない**（U9 未検証）⑤`family_y=bernoulli` は識別可能性（U2）も非入れ子性（U5）も**未証明の領域**。強い理論結果 P2・P3 は Gaussian-Y 限定 ⑥**S1 が population で何を選んでいるかは未解決（U10）**。plug-in raw-eta score は proper scoring rule ではない ⑦**S3 の失敗を原論文 BIC の失敗と読んではならない** ⑧**有効標本数が未定義**。S2・S3 の罰則は `log n`（ノード数）を使うが Y は `n(n−1)/2` dyad を供給する ⑨prototype・**本文採用不可** ⑩再実行・置換 fit・seed 変更・tolerance 緩和・retry・resume はいずれも行っていない |

### この節の EM なし成果物

| 成果物 | 内容 | EM fit | 参照 |
|---|---|---|---|
| `reports/identifiability/true_k_identifiability_hardened_20260904.md`＋`true_k_identifiability_review_20260904.md`＋`tools/research_audit/verify_identifiability_identities.py` | true-K 定義と family 別識別可能性の理論監査。命題 P1（Poisson-X）・P2（Gaussian-Y 単一 dyad）・P3（Gaussian-Y 非入れ子）・P6（Poisson-Y モーメント存在）・P8（三角形が `w` の符号を識別）を証明し、独立敵対レビュー 2 名（BLOCKER 3・HIGH 12 採択）で改訂。数値検証 81 rows / failure 0（**独立 41 行 / 構成上 PASS 40 行**） | **なし** | KI-020, KI-021, `RESEARCH_MASTER.md` §17 |
| `reports/identifiability/canonical_clean_generator_spec_20260904.md`＋`expfam/src/experimental/data_generator_canonical.py`＋`test_data_generator_canonical.py` | canonical clean generator の仕様・実装・テスト 46 件。historical generator は不変 | **なし**（generator と決定論的テストのみ） | KI-021 |
| `tools/research_audit/audit_clean_true_k_sweep.py`＋`test_clean_true_k_sweep.py` | artifact-only 独立監査器と 32 件のテスト。15 種の単一欠陥変異（selected_k 改竄・fit 欠落・seed rescue・legacy lineage・historical generator policy・退化 F・retry/resume 宣言・failure marker・信号整合破壊・summary 水増し・protocol hash 相違・非有限値・必須ファイル欠落）をすべて検出することを確認 | **なし** | — |

### clean true-K n-sweep の図（2026-09-05、EM なし）

| 成果物 | 内容 | 生成 script | 元 artifact | EM fit | 注意 |
|---|---|---|---|---|---|
| `expfam/figures/clean_true_k_20260905/F8-1_selected_k_vs_n_ktrue5.png` | `K_TRUE=5` の selected K の n 依存（主要図）。S1・S2 を並置し replicate 点と平均線、真値 5 の水平線 | `tools/research_audit/plot_clean_true_k_figures.py` | `clean_true_k_asymptotics_20260904/selection_matrix.csv`, `fit_results.csv` | **なし** | **有限標本の記述であり一致性の主張ではない。** 一致は `K_TRUE` とのものであって `K*` とのものではない。lineage E・本文採用不可 |
| 同 `F8-2_criterion_disagreement.png` | 64 セル × 3 基準の selected K ヒートマップ（白点＝真値一致） | 同上 | 同上 | **なし** | S1 vs S2 は 44/64 一致、S1 vs S3 は 2/64、S2 vs S3 は 0/64、三者一致 0/64。**どれが正しいかは決められない** |
| 同 `F8-3_s3_overselection.png` | S3（plug-in conditional）が candidate K とともに単調改善し罰則が追いつかないこと | 同上 | `fit_results.csv` | **なし** | **S3 は本研究が定義した基準であり原論文 Eq.(26) ではない。** S3 の失敗を原論文 BIC の失敗と読まない |
| 同 `F8-4_start_disagreement.png` | 2 初期値が別の K を選ぶセルの割合の n 依存 | 同上 | `fit_results.csv` | **なし** | criterion 由来か最適化由来かは**分離できていない** |
| 同 `F8-5_gram_spectrum.png` | 推定 Poisson-X Gram の固有値スペクトル | 同上 | `gram_spectrum.csv` | **なし** | **全 64 セルで非 PSD、閾値なし階数は常に d=15。rank 閾値は設定していない（U7）。この図は selected K を作らない** |

---

## Phase 9 K 選択研究（2026-09-23〜29、Issues #72〜#124、objective-consistent prototype 使用、append-only 追記）

統合 report: `reports/k_selection_theory/phase9_k_selection_synthesis_20260929.md`（Issue #126、zero-experiment）。claim ledger: `RESEARCH_MASTER.md` §19。
**すべて lineage E（experimental prototype）・本文採用は未決定（MANUSCRIPT_ADOPTION_STATUS: NOT_DECIDED_BY_HUMAN）。**
共通条件（特記なし）: n=75、d=12、X = Gaussian×3 / Bernoulli×6 / Poisson×3、Y = Bernoulli、L=5、探索・refit 8/8、候補 K=1..5、start_B のみ、retry / replacement / seed rescue 0。
**基準の呼称**: `C_Q` = Q-based complete-data / ICL-type（Schwarz BIC ではない、KI-010）、`C_Lap` = Candidate B（Laplace 近似 + d_K ln N、厳密な周辺尤度ではない）。

| 実験ID | 内容 | 実装/スクリプト | 結果 | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| Phase 9D joint family + K | 3 dataset × 2 start の family + K 同時選択（C_Q） | `expfam/src/experimental/run_joint_family_k_selection.py` | `expfam/results/joint_family_k_selection/gate75b_20260927/` | なし | current_support | ✗ | #75 / PR #80。exact 4/6 path（start は独立 replicate ではない） |
| Phase 9E K repeatability | 20 dataset（seed 971000+r）の C_Q の K 選択 | `expfam/src/experimental/run_k_repeatability.py` | `expfam/results/k_repeatability/phase9e_20260927/` | なし | current_support | ✗ | #81 / PR #83。C_Q の K=3 17/20。Phase 9K とは別の seed の組 |
| Phase 9H Candidate B 評価関数 | Laplace 評価関数の zero-EM 検証 | `expfam/src/experimental/laplace_k_criterion.py` とテスト | （テストのみ） | なし | current_support | ✗ | #88 / PR #89。勾配・同時 Hessian が有限差分と ~1e-9 で一致 |
| Phase 9I Laplace pilot | 3 dataset の C_Lap と C_Q | `expfam/src/experimental/run_laplace_pilot.py` | `expfam/results/laplace_pilot/phase9i_20260928/` | なし | current_support | ✗ | #90 / PR #91。評価可能 15/15、C_Lap K3 3/3、C_Q K3 1/3 |
| Phase 9J Laplace IS 診断 | K=2,3 の Laplace 近似の IS 補正 | `expfam/src/experimental/run_laplace_is_diagnostic.py`, `expfam/src/experimental/laplace_importance.py` | `expfam/results/laplace_is_diagnostic/phase9j_20260928/` | なし | current_support | ✗ | #92 / PR #93。IS の重みが退化（相対 ESS 0.4〜12%）。厳密な周辺尤度は得られていない |
| Phase 9K Lap vs Q 20 dataset | 20 dataset（seed 1001000+r）で同じ refit の C_Lap と C_Q | `expfam/src/experimental/run_lap_vs_cq_20.py` | `expfam/results/lap_vs_cq_20/phase9k_20260928/` | なし | current_support | ✗ | #94 / PR #95。C_Lap K3 19/20、C_Q K3 14/20。EM 200/200、Candidate B 100/100 OK |
| Phase 9M θ̂ 停留性 | 60 保存状態の勾配と 1 ステップ | `expfam/src/experimental/theta_stationarity_diagnostic.py` | `expfam/results/theta_stationarity/phase9m_20260928/` | なし | current_support | ✗ | #98。EM 0。θ̂ は停留点ではない、1 ステップで順序 20/20 保持 |
| Phase 9N multistep pilot | 最小 5 マージンの 20 ステップ | `expfam/src/experimental/multistep_local_pilot.py` | `expfam/results/multistep_local/phase9n_20260928/` | なし | current_support | ✗ | #100。EM 0。INCONCLUSIVE（3 状態が DERIVATIVE_UNAVAILABLE） |
| Phase 9O failure 分類 | 9N の失敗の分類 | `expfam/src/experimental/derivative_failure_classification.py` | `expfam/results/derivative_failure_classification/phase9o_20260928/` | なし | current_support | ✗ | #102。EM 0。3/3 が片側 1 座標の NOT_STATIONARY |
| Phase 9P relational w | w = 1/√2, √2（w0=−1）、baseline は 9K | `expfam/src/experimental/run_w_sensitivity.py` | `expfam/results/relational_w_sensitivity/phase9p_20260928/` | なし | current_support | ✗ | #104。EM 400。平均 edge 密度も変わる（w-sensitivity） |
| Phase 9Q / 9R weak 小さな差 | weak-w の最小 5 マージンの 1 / 20 ステップ | `expfam/src/experimental/weak_small_gap_one_step.py`, `expfam/src/experimental/weak_small_gap_multistep.py` | `expfam/results/weak_small_gap_one_step/phase9q_20260928/`, `expfam/results/weak_small_gap_multistep/phase9r_20260928/` | なし | current_support | ✗ | #106 / #108。EM 0。9Q STABLE、9R INCONCLUSIVE |
| Phase 9S / 9S2 w0 較正 | 平均 edge 確率を揃える w0 の較正 | `expfam/src/experimental/density_w_calibration.py`, `expfam/src/experimental/density_w_recalibration.py` | `expfam/results/density_controlled_w_design/phase9s_20260928/`, `expfam/results/density_controlled_w_recalibration/phase9s2_20260928/` | なし | current_support | ✗ | #110 / #112。EM 0。9S NEEDS_REVISION、9S2 READY（1e-12） |
| Phase 9T density-controlled w | 較正した w0 で weak / strong、baseline は 9K | `expfam/src/experimental/run_density_controlled_w.py` | `expfam/results/density_controlled_w_sensitivity/phase9t_20260928/` | なし | current_support | ✗ | #113。EM 400。揃えたのは母集団の平均 edge 確率だけ |
| Phase 9U / 9V attribute scale | Z・Y を共有した対応生成器で f_scale = 1, √2, 2 | `expfam/src/experimental/paired_attribute_scale.py`, `expfam/src/experimental/run_attribute_scale_sensitivity.py` | `expfam/results/attribute_scale_design/phase9u_20260928/`, `expfam/results/attribute_scale_sensitivity/phase9v_20260928/` | なし | current_support | ✗ | #116 / #118。EM 593/600 試行、592 成功。strong rep04 不完全。9V PARTIAL |
| Phase 9W / 9X matched K_true | K_true=1..4 の信号を揃えた設計と実行（rep01..rep10、K3 は 9K を再利用） | `expfam/src/experimental/matched_k_true_design.py`, `expfam/src/experimental/run_matched_k_true.py` | `expfam/results/matched_k_true_design/phase9w_20260928/`, `expfam/results/matched_k_true_sensitivity/phase9x_20260928/` | なし | current_support | ✗ | #120 / #122。EM 300（K3 は 0）。C_Lap exact 10/10/10/8、C_Q 10/9/7/1 |
| Phase 9Y K3→K4 分解 | 9X の K_true=4 と 9K の K_true=3 の既存の値の分解 | `expfam/src/experimental/k34_boundary_decomposition.py` | `expfam/results/k34_boundary_decomposition/phase9y_20260929/` | なし | current_support | ✗ | #124。EM 0。再構成 ≤ 1.6e-12。原因の証明ではない |

## 分布誤指定 M1（2026-10-13、Issue #134、lineage E-consistent）

Issue #130 の research synthesis で凍結した最小実験。Phase 9K と同じ data（seed 1001001..1001020）で、真の Bernoulli 6 列を Bernoulli（正）または Poisson（誤、support-compatible）として fit。K_fit = 3 固定、family 選択なし。報告: `reports/advisor_feedback/misspecification_m1_bernoulli_to_poisson_20261013.md`。

| 実験ID | 内容 | 実装/スクリプト | 結果 | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| M1 Bernoulli→Poisson | 20 replicate × Y 学習観測率 {dense = pool の 100%, sparse = 10%}（test 10% を固定）× {G3/B6/P3, G3/P6/P3}、Procrustes RMSE_Z の対比較 | `expfam/src/experimental/run_misspecification_m1.py`（`31ebcac`）、`test_misspecification_m1.py` | `expfam/results/misspecification_m1/phase_m1_20261013/` | なし | current_support | ✗ | #134。EM 80/80 成功、retry 0。delta（wrong − correct）は dense 平均 +0.020（15/20）、sparse +0.066（17/20）。観測率は mask であり edge 密度ではない。1 つの固定条件 |

## Issue #128 K 選択基準の同一 fit 比較（2026-10-06〜2026-11-04、objective-consistent prototype 使用、append-only 追記）

report: `reports/k_selection_theory/k_criterion_comparison_report_20261104.md`（計画: `reports/k_selection_theory/k_criterion_same_fit_comparison_plan_20261006.md`）。
**すべて lineage E・本文採用は未決定（MANUSCRIPT_ADOPTION_STATUS: NOT_DECIDED_BY_HUMAN）。** `C_Q` は Schwarz BIC ではない。`C_Lap` は厳密な周辺尤度ではない。`C_cond_*` は原論文 BIC ではない。
retry / replacement / seed rescue / resume 0。数はこの固定条件のデータセット数であり率ではない。

| 実験ID | 内容 | 実装/スクリプト | 結果 | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| #128 A1 clean n-sweep + C_Lap | canonical clean n-sweep（Poisson-X / Bernoulli-Y, K_TRUE 1,3,5, n 50..150, 候補 K 1..7）の同一 fit に C_Lap を追加 | `tools/research_audit/run_clap_clean_nsweep.py`, `expfam/src/experimental/k_criterion_panel.py`, `tools/research_audit/audit_clap_clean_nsweep.py` | `expfam/results/k_selection/clap_clean_nsweep_20261006/` | `expfam/figures/k_criterion_comparison_20261006/` | current_support | ✗ | EM 再現 448 + npz 448。C_Q exact 37/64、C_Lap 47/64（INCOMPLETE 4）。監査 PASS 24161 checks |
| #128 B paper-type generator | `set_true_params`（n=150, d=15, K_TRUE 1,3,5,7,9, 候補 K 1..10, Gaussian-X / Bernoulli-Y, L=5, 8 反復, 2 start, R=5）で C_Q / C_Lap / C_cond_* | `tools/research_audit/run_paper_condition_k_criteria.py`, `tools/research_audit/audit_paper_condition_k_criteria.py` | `expfam/results/k_selection/paper_condition_k_criteria_20261006/` | `expfam/figures/k_criterion_comparison_20261104/` | current_support | ✗ | **原論文 Experiment 2 の再現ではない**。EM 520（pilot 20 + full 500）。C_Q 25/25、C_Lap 19/19 完了分（INCOMPLETE 6）、C_cond_* 過大 25/25 完了分。監査 PASS 11305 checks |
| #128 派生表 | A1 / B の一次 CSV からの集計表・図（EM 0） | `tools/research_audit/analyze_k_criterion_comparison.py` | `expfam/results/k_selection/k_criterion_comparison_analysis_20261104/` | `expfam/figures/k_criterion_comparison_20261104/` | current_support | ✗ | 既存ファイルを上書きしない。分解は算術であり原因の証明ではない |

## 研究改善サイクル 1：Z の点推定と MC ノイズの診断（2026-11-04、EM 0、append-only 追記）

report: `reports/research_improvement/research_improvement_cycle1_20261104.md`。**事後的な探索診断であり、既存の選択規則・指標・結論を置き換えない。**

| 実験ID | 内容 | 実装/スクリプト | 結果 | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| Cycle1 D1/D2 point-estimator / MC-noise diagnostic | #128 A1 / B の保存状態から、同じ θ̂ で Z の点推定（last / mean5 / mode）を比べ、RMSE_Z と S1 の K 選択を再計算する。EM convergence-sensitivity（commit `dad67b1`）の反復ログから MC ノイズの床を集計する | `tools/research_audit/diagnose_z_point_estimator.py` | `expfam/results/diagnostics/z_point_estimator_20261104/` | なし | exploratory | ✗ | EM 0。S1（last）の再計算は記録と 5.6e-17 以内で一致。A1 の S1 の真値一致は last 39/64、mode 52/64。post-hoc であり、確認は事前登録の実験で行う |

## E1：Z の点推定による M1 の再評価（Issue #141、2026-11-04、lineage E-consistent per-column、append-only 追記）

report: `reports/research_improvement/e1_z_point_estimator_m1_20261104.md`。**M1 の artifact は変更していない。本文採用不可（prototype）。**

| 実験ID | 内容 | 実装/スクリプト | 結果 | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| E1 Z point-estimator re-evaluation of M1 | Part A: M1 の 80 fit の replay（seed `1343000+r`）。Part B: seed `1344000+r` の 80 fit。同じ θ̂ で Z を last / mean5 / joint mode（Z0 = last、#128 の solver）で評価する | `expfam/src/experimental/run_z_point_estimator_e1.py` | `expfam/results/z_point_estimator_e1/e1_20261104/` | なし | current_support | ✗ | 160/160 成功。Part A は M1 の 480 値と abs diff 0.0。mode は 320/320 が OK。mode の Δ_dense +0.015/+0.009（13/20）、Δ_sparse +0.076/+0.087（18/20、20/20）。last の dense は A +0.020 と B +0.002 で再現せず。seed は初期値と MC の両方を決める |

## E2a：初期値と MC 乱数の切り分け（Issue #142、2026-11-04、lineage E-consistent per-column、append-only 追記）

report: `reports/research_improvement/e2a_seed_separation_20261104.md`。**E1・M1 の artifact は変更していない。本文採用不可（prototype）。**

| 実験ID | 内容 | 実装/スクリプト | 結果 | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| E2a seed separation | E1 の sparse-Y 条件で (初期値 seed, MC seed) ∈ {A, B}² の 2×2。AA = E1 Part A、BB = E1 Part B を再利用し、AB / BA の 80 fit を新規実行。`run_em_experimental` に opt-in の `init_seed` / `mc_seed` を追加 | `expfam/src/experimental/run_seed_separation_e2a.py`、`em_runner.py`（`368b938`） | `expfam/results/seed_separation_e2a/e2a_20261104/` | なし | current_support | ✗ | 80/80 成功、retry 0。smoke 4 fit は E1 と完全一致。mode 160/160 OK。mode の Δ 対比は MC 0.042・初期値 0.040（COMPARABLE）。解の位置は初期値でほぼ決まる。水準 2 つの 2×2 で、一般的な分散分解ではない |

## EM 収束感度実験（2026-09-05／06、lineage E）

`clean true-K n-sweep` で `K_TRUE=5` の小標本側に見られた under-selection について、
**反復数だけを変えて**挙動を見た診断実験。同じ data・split・mask・initialization・
generator・family・数値実装系列の上で、同一の `L=5` stochastic MCEM を
iteration 8 から 40 まで継続し、checkpoint {8,12,16,24,32,40} で評価した。

**これは pure optimization effect の測定ではない。** 追加反復では L=5 の潜在サンプルが
毎反復あらためて引かれるため、最適化の進行と Monte-Carlo 変動の増加はこの設計では分離できない。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|------|----|----------|-------|---|----|------|----|
| EM convergence sensitivity | `K_TRUE=5` × `n ∈ {50,75,100,150}` × replicate 1..8 × candidate K {1..7} × start {1,2} = **448 fits**、各 `max_iter=40`、checkpoint {8,12,16,24,32,40} で S1・S2・S3・Q_strict を評価（family_x=poisson、family_y=bernoulli、d=15、L=5、`numerics_mode="consistent"`、test_ratio=0.20、adaptive stopping なし、`on_nan=fail`）。data/split/model seed は `clean_true_k_asymptotics_20260904` と同一規約 | `tools/research_audit/run_em_convergence_sensitivity.py`（`--replication-gate --allow-em`, `--full --allow-em --confirm-em-convergence-sweep`）, `tools/research_audit/audit_em_convergence_sensitivity.py`, `expfam/src/experimental/em_runner_instrumented.py` | `expfam/results/k_selection/em_convergence_sensitivity_20260905/checkpoint_results.csv`, 同ディレクトリ `fit_results.csv`, `iteration_diagnostics.csv`, `audit_selection_matrix.csv`, `audit_p2_replicate.csv`, `audit_p2_summary.csv`, `protocol.json`, `runinfo.json`, `replication_vs_baseline.json`, `audit_report.json`, `STATE_ARCHIVE.md` | （なし） | current_support | ✗ | 設計は `reports/k_selection/em_convergence_sensitivity_CURRENT.md`（現行）と `em_convergence_sensitivity_design_20260905.md`（設計時の記録）。**provenance**: protocol hash `bd7b02df61afba32c7e2bc6ead2dcc0c46c0e8a1382724f89a41ad040fb4151c`、run_code_sha `1affe0cbd9c79ab7c6677cf35659d60666d8827a`、python 3.13.14 / numpy 2.3.5 / scipy 1.16.3 / scipy-openblas 0.3.30、wall clock 21009.0 s。**実行数**: 448（expected=actual）、checkpoint 行 2688、iteration 行 17920 / NaN 0 / retry 0 / failed fit 0 / stopping_reason 全件 `fixed_budget` / actual_iterations 全件 40 / rerun 0。**再現性検査**: checkpoint 8 が `clean_true_k_asymptotics_20260904` と厳密一致（tolerance なし）、**448/448、mismatch 0**。事前 replication gate（n=50, replicate 1, 14 fits）も PASS。checkpoint 8 の真値一致数は旧実験の報告値（2/8・0/8・4/8・8/8）と一致。**結果（記述のみ）**: S1 の真値一致数は n=50 で 2/8→2/8、n=75 で 0/8→1/8、n=100 で 4/8→6/8、n=150 で 8/8→7/8（cp8→cp40）。全体では 14/32→16/32 だが checkpoint 間は非単調（cp12 で 8/32 まで下がる）。32 セル中 25 セルが ladder の途中で selected K を変える。start disagreement は n=50 で cp8 8/8・cp40 6/8、n=150 で 1/8→3/8。winning margin の中央値は全条件で 0.004–0.017。P2（candidate K ごとの `0.5·Σ_start[S1(40)−S1(8)]`）は pooled で K=4 が最大の正（+0.00477）、**K=5 は負（−0.00187）**。**独立監査**: artifact-only auditor（runner を import せず S1・S3・Q_strict・S2 を 2688 checkpoint すべてで再計算、selected K を再導出）verdict **PASS**、BLOCKER 0 / HIGH 0 / MEDIUM 0 / LOW 3（宣言済みの限界）。**結論（これ以上強くしない）**: **`K_TRUE=5` で 8→40 iteration へ継続しても、K 選択は一貫して 5 へ改善しなかった。挙動は n 依存かつ checkpoint 間で非単調だった。したがって 8 iteration 固定だけでは過去の under-selection を説明できない。** **限定**: ①**pure optimization effect の証明ではない**。追加反復は新しい Monte-Carlo draw も増やし、両者はこの設計では分離できない ②**convergence の証明ではない**。反復ごとの変化量は記述的 trace であり、停止規則にも選択基準にも使っていない ③**consistency の主張ではない** ④「8 反復が under-selection の原因だった」とは書かない ⑤「選択基準が正しい／誤っている」とは書かない ⑥winning margin が小さく start disagreement が多いことは観察された事実だが、その原因はこの設計では切り分けられない ⑦`K_TRUE` との一致であって `K*` との一致ではない ⑧prototype・**本文採用不可** ⑨rerun・条件変更・部分 fit の除外はいずれも行っていない ⑩`checkpoint_states.npz`（49 MB）は repository 外に保管（`STATE_ARCHIVE.md` に保管先と sha256）。再監査するときは戻すこと |


## C_Lap の checkpoint 再評価（2026-11-05、lineage E、MCEM 0、append-only 追記）

EM 収束感度実験（`dad67b1`）の保存状態を再評価した。**新しい MCEM fit はない。** EM 収束感度実験と A1 の artifact は変更していない。本文採用不可（prototype）。

| 実験ID | 内容 | 実装/スクリプト | 結果 | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| clap_checkpoint_reeval_20261105 | K_TRUE=5、n ∈ {50,75,100,150}、8 rep、K 1..7、2 start の 448 fit について、checkpoint {8,12,16,24,32,40} の保存状態（2,688 件）で C_Q を再計算し、C_Lap を評価した。checkpoint 8/40 では q_Lap=N(Ẑ,H⁻¹) の 200 draw で termA と R3 も計算した | `tools/research_audit/run_clap_checkpoint_reeval.py` | `expfam/results/k_selection/clap_checkpoint_reeval_20261105/` | なし | current_support | ✗ | C_Q は記録値と完全一致（差 0.0）。checkpoint 8 の C_Lap も A1 と完全一致（差 0.0）。Laplace は OK 2,684 件、NOT_STATIONARY 4 件（補完なし）。npz の sha256 は `5e4390f1…af84`。MCEM は収束していない（1% の基準で 0/448）。L は変えていない |


## 実験2：d-sweep（2026-11-05、lineage E、append-only 追記）

事前登録した設計（`c3a9a08`）。fit を始める前にゲート（`4832e97`）を通過した。A1、EM 収束感度実験、checkpoint 再評価の artifact は変更していない。本文採用不可（prototype）。

| 実験ID | 内容 | 実装/スクリプト | 結果 | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| dsweep_k_selection_20261105 | n=75、K_GEN=5、Poisson-X / Bernoulli-Y、d ∈ {15,30,60}、8 rep、K 1..7、2 start、L=5、8 反復。d=15 は EM 収束感度実験の checkpoint 8 の状態を再評価した。d=30/60 では Z・Y・マスク・元の X 15 列をビット単位で保ったまま、元と同じ QR 構成の Poisson ブロックを追加した（新規 224 fit） | `tools/research_audit/run_dsweep_k_selection.py`、`tools/research_audit/analyze_dsweep_k_selection.py`、`expfam/src/experimental/em_runner_instrumented.py`（dad67b1 と同じ blob） | `expfam/results/k_selection/dsweep_k_selection_20261105/` | なし | current_support | ✗ | 224/224 成功、Laplace は 336/336 が OK。再現確認の 2 fit は保存状態とビット単位で一致した（集計には入れていない）。fit の状態は外部の npz（sha256 `471ac490…d02d7`）。正解数は C_Q 0/3/5、C_Lap 3/3/6（/8、d=15/30/60）。H1〜H3 は事前登録した規則で支持された。限界：8 データセット、n=75 だけ、MCEM は収束していない |


## 実験 R1/R2：MCEM 推定条件の頑健性と n×d（2026-11-05、lineage E、append-only 追記）

事前登録（`e33f90f`、`prereg.json` sha256 `487cc561…3d62`）。R1 ゲート `5637377`、R2 ゲート `2a67c82`、n=150 実行判定 `2e11917`。判定は、選択結果を見る前に固定した資源基準だけで行った。
A1、EM 収束感度実験、checkpoint 再評価、d-sweep の artifact は変更していない。本文採用不可（prototype）。統合経路：作業ブランチ `experiment/k-selection-robustness-r1-r2` → PR #153 で `integration/dsweep-on-reeval` へ → 最終統合 PR（`integration/dsweep-on-reeval` → `main`） で main へ。main に入るのは最終統合 PR のマージ時である。

| 実験ID | 内容 | 実装/スクリプト | 結果 | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| k_selection_robustness_20261105 | R1：d-sweep と同じデータ（n=75、K_GEN=5、d ∈ {15,30,60}、8 rep、K 1..7、2 start）を L=10、16 反復で再推定し、checkpoint 8 と 16 を評価した（新規 336 fit）。R2：L=5、8 反復、d=30 で n ∈ {50,100,150} を新規に fit した（各 112 fit）。d=30 の拡張は d-sweep と同じ規則で、各 n の A1 データに適用した。d=15 と n=75・d=30 は既存の状態を再評価した | `tools/research_audit/run_k_selection_robustness.py`、`tools/research_audit/analyze_k_selection_robustness.py` | `expfam/results/k_selection/k_selection_robustness_20261105/` | なし | current_support | ✗ | 新規 672 fit と smoke 4 fit は、いずれも非有限値による失敗 0。Laplace は n=150・d=30・rep1 の K=3（start 1）だけ NOT_STATIONARY（max\|∇Φ\| = 3.9e−8、許容値 1e−8）で、事前規則によりそのデータセットの C_Lap を INCOMPLETE とした（補完なし）。外部の npz の sha256：r1 `50aebf21…3267`、n50 `8583d501…bba1`、n100 `cacf488c…147c`、n150 `f4428bec…a6a8`。異なる n のデータは入れ子ではなく、独立な条件として扱う。MCEM は収束していない（K=5 の Gram 相対変化の中央値は 6〜14%） |

## 追記：K 選択実験（元論文 Exp.2 に対応する条件、指数型分布族への一般化、2026-11-25）

lineage E の scalar 版（`DualExpFamLSMConsistent`、prototype）による追加検証。本文採用不可（Human Gate 未通過）。fixed 系列・0.5 系列の結果と混ぜない（KI-002）。基準 C_Q は Schwarz BIC ではない。作業ブランチ `experiment/k-selection-exp2-generalization-20261125`（local commit のみ。main 未統合）。

| 実験ID | 内容 | 実装/スクリプト | 結果 | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| k_exp2_generalization_20261125 | canonical-clean-v1、n=150、d=15、Series O（G/B）・A（P/B）・B（G/P）・C（B/G）× K_TRUE {1,3,5,7,9} × 候補 K 1..10 × 10 データ × 2 初期値 × 信号 regime a（方向ごと固定、PRIMARY）・b（全体固定、感度分析）= 8,000 fit。L=10、10 反復、fail_fast。protocol v2 SHA-256 `14757d4a…ad`、実行 head `d4e5eb9` | `expfam/src/experimental/k_exp2_design.py`、`tools/research_audit/run_k_exp2_generalization.py`、`tools/research_audit/analyze_k_exp2_generalization.py` | `expfam/results/k_selection/k_exp2_generalization_20261125/`（`main/`、`analysis/`）、`reports/k_selection_exp2_generalization/results_report.md` | `analysis/fig_*.png` | current_support | ✗ | 8,000/8,000 OK。regime a は 20 セルすべて 10/10。regime b は A の K_TRUE=7（1/10）・9（0/10）と B の K_TRUE=9（5/10）で過小選択、他は 10/10。過大選択 0/400。生成時 K との一致で、O・B では K*=K_TRUE 未証明。B-b-9 は MCEM 打ち切りの影響を否定できない。regime a・b の K_TRUE=3 は設計上同一。fit の状態 `main/states/`（132 MB）は git 外 |
| k_exp2_convergence_sensitivity_20261125 | 探索的（本実験の結果を見た後に計画）。B-b-9・O-b-9・A-b-9 × 10 データ × 候補 K 1..10 × 2 初期値 = 600 fit。本実験と同じ seed で num_iter=40 として新しく実行（resume ではない）、checkpoint 10・20・40 で C_Q を評価。protocol SHA-256 `4ff80adc…65b9`、凍結 commit `ab6163d`。8 worker、メモリ逼迫による中断 1 回（272/600）の後、凍結した再開規則で再開 | `tools/research_audit/run_k_exp2_convergence_sensitivity.py`、`tools/research_audit/tally_k_exp2_convergence_independent.py` | `expfam/results/k_selection/k_exp2_generalization_20261125/convergence_sensitivity/`（`run/`、`analysis/`、`independent_tally/`）、`reports/k_selection_exp2_generalization/convergence_sensitivity_results.md` | `convergence_sensitivity/analysis/fig_*.png` | current_support | ✗ | 600/600 OK。checkpoint 10 の C_Q は本実験と 600/600 でビット単位で一致。K=9 の正解数（10/20/40 反復）：B-b-9 5/8/7、O-b-9 10/10/10、A-b-9 0/0/0。過大選択 0。B-b-9 の過小選択の一部は 10 反復での打ち切りによる（探索的）、A-b-9 は打ち切りでは説明できない。40 反復での収束や C_Q の一致性は示していない。lineage E、C_Q は Schwarz BIC ではない。NPZ（9 MB）は git 外 |
| k_exp2_clap_comparison_20261126 | 探索的（8,000 fit・600 fit の C_Q の結果を見た後に計画）。保存済み状態の上で C_Lap を評価（MCEM なし）：系列 O・A・B の main 10 反復目 6,000 状態 ＋ 収束感度の 40 反復目 600 状態 = 6,600 評価。Z_last 開始、evaluator v1、N = n。protocol SHA-256 `ae62f041…3432`、凍結 commit `dd95ff9`。4 worker、1,514 s | `tools/research_audit/run_k_exp2_clap_comparison.py`、`tools/research_audit/tally_k_exp2_clap_independent.py` | `expfam/results/k_selection/k_exp2_generalization_20261125/clap_comparison/`（`run/`、`analysis/`、`independent_tally/`）、`reports/k_selection_exp2_generalization/clap_comparison_results.md` | `clap_comparison/analysis/fig_*.png` | current_support | ✗ | 6,600/6,600 記録。OK 6,543、NOT_STATIONARY 52、HESSIAN_NOT_PD 5。C_Lap の INCOMPLETE は main10 で 47/300、conv40 で 3/30。C_Lap の正解（C_Q）：A-b-9 6/10（0/10、10・40 反復とも）、A-b-7 10/10（1/10）、B-b-9 10/10（5/10、10 反復）。完了したデータで C_Lap の過大選択 0（余裕は C_Q より小さい）。C_Q と C_Lap の差は評価点・事前密度・ln|H| の組合せで、P_Z 単独の原因とは言えない。C_Lap は厳密な周辺尤度ではない。lineage E、C_Q は Schwarz BIC ではない |
| k_exp2_clap_followup_AB_20261126 | 探索的（数値感度、MCEM なし）。A：C_Lap の同時 mode の開始点を Z_mean に変更（A-b-9/A-b-7/B-b-9/O-b-9 main10 ＋ A-b-9/B-b-9/O-b-9 conv40、1,400 評価、protocol `c8479a7a`）。B：公式の NOT_STATIONARY 52 評価を max_iter 400 で 1 回（＋ HESSIAN_NOT_PD 5 評価の固有値記録、protocol `e77c4614`）。凍結 commit `6d48883` | `tools/research_audit/run_k_exp2_clap_followup_ab.py`、`tools/research_audit/tally_k_exp2_followup_abc.py` | `expfam/results/k_selection/k_exp2_generalization_20261125/clap_followup_20261126/`、`reports/k_selection_exp2_generalization/followup_abc_results_20261126.md` | `expA/analysis/fig_ab9_gap8_9_by_start.png` | current_support | ✗ | A：両方完了したデータの選択は 59/59 一致、A-b-9 の 6/10 と K=8・9 の差は開始点によらない。開始点による status の変化 14/1,400、余分な次元での別の mode 4。B：52 件中 6 件だけ収束（すべて K>K_TRUE）、INCOMPLETE は main10 で 47→44。HESSIAN_NOT_PD は余分な次元で負の固有値 1 個の鞍点。公式の 6,600 評価は不変。C_Lap は厳密な周辺尤度ではない |
| k_exp2_mixedx_highk_20261126 | 探索的。混合分布 X（Gaussian 5・Bernoulli 5・Poisson 5、Y Bernoulli）、regime b と同じ信号規則、K_TRUE 5/7/9 × 10 データ × 候補 K 1..10 × 2 初期値 = 600 fit（＋ 技術 pilot 80 fit、別 seed）。lineage E DualExpFamLSMPerColumnConsistent、consistent、fail_fast、L=10、10 反復。C_Q と C_Lap を同じ状態で評価。protocol `5ed0cc12`、凍結 commit `32c3b9a`。4 worker、10,477 s | `tools/research_audit/run_k_exp2_mixedx_highk.py`、`tools/research_audit/tally_k_exp2_followup_abc.py` | `expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_highk_20261126/`、`reports/k_selection_exp2_generalization/followup_abc_results_20261126.md` | `mixedx_highk_20261126/analysis/fig_*.png` | current_support | ✗ | 600/600 OK。正解（C_Q / C_Lap）：K_TRUE=5 10/10・6/10（INCOMPLETE 4）、7 6/10・10/10、9 0/10・9/10。過大選択 0（C_Lap の余裕は 27〜82）。中央値の曲線は C_Lap では全 K_TRUE で K_TRUE が最小。単一 X との比較は記述的で、family の混合の効果とは言わない。K の識別可能性は未証明。NPZ（53 MB）は git 外 |
| k_exp2_mixedx_regime_a_20261201 | 探索的（混合 X・regime b の結果を見た後に計画）。混合分布 X（Gaussian 5・Bernoulli 5・Poisson 5、Y Bernoulli）、**regime a**（F = √(d/6)·Q、w = 1.0、w0 は K-exp2 protocol_v2 の a-K 較正値）、regime b と同じ data seed（Z・Q は共有、Bernoulli/Poisson X と Y は非共有）、K_TRUE 5/7/9 × 10 データ × 候補 K 1..10 × 2 初期値 = 600 fit（＋ 技術 pilot 80 fit、別 seed）。lineage E、consistent、fail_fast、L=10、10 反復。C_Q と C_Lap を同じ状態で評価。protocol `df45ff94`、凍結 commit `d07f147`。6 worker、8,177 s | `tools/research_audit/run_k_exp2_mixedx_regime_a.py`、`tools/research_audit/tally_k_exp2_mixedx_regime_a.py` | `expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_regime_a_20261201/`、`reports/k_selection_exp2_generalization/mixedx_regime_a_results_20261201.md` | `mixedx_regime_a_20261201/analysis/fig*.png` | current_support | ✗ | 600/600 OK。正解（C_Q / C_Lap）：K_TRUE=5 10/10・8/10（INCOMPLETE 2、NOT_STATIONARY）、7 10/10・10/10、9 10/10・10/10。過小・過大 0。regime b との対応比較で C_Q の過小選択（7：4 データ、9：10 データ）はすべて解消。s・w・w0・X/Y ノイズが同時に変わるので要因は分けない。K の識別可能性は未証明。独立集計 36/36。NPZ（53 MB）は git 外 |

## 追記：独立確認実験 G（C_Q と C_Lap v2 の事前登録した比較、2026-12-02、lineage E、append-only）

事前登録した確認実験。ただし、セルは K-exp2 の結果を見た後に選んだので、示すのはこの 4 条件での有限標本の性質であり、一般化ではない。C_Q は Schwarz BIC ではない。C_Lap は厳密な周辺尤度ではなく、Laplace 近似の精度は検証していない。Laplace v2 の本評価（`laplace_v2_main_20261202`）は別の実験として扱い、この行には含めない。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| k_confirmation_G_main_20261202 | 4 セル（A-b-9 PRIMARY-1、B-b-9 PRIMARY-2、A-b-3・A-a-9 は対照）× 新しい seed の 30 データ × 候補 K 1..10 × 2 初期値 = 2,400 fit。lineage E（K-exp2 の fit_one、L=10、10 反復、consistent、fail_fast）。同じ状態で C_Q と C_Lap v1・v2（r3）を評価。主要な検定：正確な片側 McNemar ＋ Holm（2 セル）。protocol r2.1 SHA-256 `48004e8c…5f3a`、凍結 commit `44aed7d`、本実行の head `6d28475`。6 worker、31,261 s | `tools/research_audit/run_k_confirm_g.py`、`tools/research_audit/analyze_k_confirm_g.py`、`tools/research_audit/k_confirm_g_stats.py`、`tools/research_audit/audit_k_confirm_g_independent.py` | `expfam/results/k_selection/k_confirmation_G_main_20261202/`、`reports/k_selection_confirmation_G_20261202/06_main_results.md` | なし | current_support | ✗ | 2,400/2,400 完了（MCEM FAILED 0、v2 OK 2,400、v1 NOT_STATIONARY 13）。正解数 C_Q / v2：A-b-9 0/26（b=26、c=0、Holm 後の p 2.98e-8、棄却）、B-b-9 22/30（b=8、c=0、Holm 後の p 0.0039、棄却）、A-b-3 30/30、A-a-9 30/30。差の 95 % 区間（Newcombe 10 / 11）：A-b-9 [0.668, 0.947] / [0.635, 0.956]、B-b-9 [0.098, 0.444] / [0.070, 0.462]。v2 による過大選択はすべてのセルで 0。独立監査 B1〜B10 PASS |

注記（2026-12-03、追記のみ）：上の `k_confirmation_G_main_20261202` 行の「棄却」は、各セルの帰無仮説 H0（P(v2 だけ正解) = P(C_Q だけ正解)）を Holm 補正のもとで棄却したという意味であり、対立仮説（v2 の正解率 > C_Q の正解率）は G の条件で支持された。数値と判定は変わらない。統合と修論向けの表・図は `reports/k_selection_synthesis_20261203/`（新しい実験なし）。

## 追記：registry-links の前方訂正（2026-12-03、append-only、既存行は変更しない）

K-exp2 の registry 行（`k_exp2_generalization_20261125` から `k_exp2_mixedx_regime_a_20261201` まで）の「図」列などに、実験ディレクトリからの相対パスで書かれた参照が 6 件あり、CI の `registry-links` が TRUE_BROKEN と判定していた。既存行は書き換えず、正しい参照をここに記録する。`tools/validate_registry_paths.py` の `KNOWN_NOTATION_DEFECTS` に（文書, 元の表記）の完全一致で登録し、訂正先が実在する間だけ非ブロッキングにする。

| 元の表記（既存行のまま） | 訂正後の参照 | 備考 |
|---|---|---|
| `analysis/fig_*.png` | `expfam/results/k_selection/k_exp2_generalization_20261125/analysis/fig_*.png` | git 管理下に 3 件 |
| `convergence_sensitivity/analysis/fig_*.png` | `expfam/results/k_selection/k_exp2_generalization_20261125/convergence_sensitivity/analysis/fig_*.png` | 4 件 |
| `clap_comparison/analysis/fig_*.png` | `expfam/results/k_selection/k_exp2_generalization_20261125/clap_comparison/analysis/fig_*.png` | 3 件 |
| `mixedx_highk_20261126/analysis/fig_*.png` | `expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_highk_20261126/analysis/fig_*.png` | 2 件 |
| `mixedx_regime_a_20261201/analysis/fig*.png` | `expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_regime_a_20261201/analysis/fig*.png` | 6 件 |
| `main/states/` | `expfam/results/k_selection/k_exp2_generalization_20261125/main/states_sha256_manifest.csv` | 状態ファイル（.npz、132 MB）は元の行のとおり git の外にあり、repo にはない。訂正先は状態の SHA-256 manifest で、状態ファイルが存在するという意味ではない |

## 追記：n・d 感度実験 H（2026-12-03、lineage E、探索的、append-only）

探索的な感度分析（G の結果を見た後に計画）。仮説検定なし、条件をまとめた正解率なし、G との比較は確認的でない。C_Q は Schwarz BIC ではない。C_Lap は厳密な周辺尤度ではない。本文採用不可（Human Gate 未通過）。作業ブランチ `experiment/k-nd-sensitivity-H-20261203`（main 未統合）。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| k_nd_sensitivity_H_main_20261203 | Series A（Poisson-X / Bernoulli-Y）、regime b（f_scale = √(0.5d/9)、w = √(3/9)、w0 は K-exp2 の b-K9 較正値）、K_TRUE 9、候補 K 1..10、2 初期値、新しい seed。(n, d) = (150,15) 基準・(75,15)・(300,15)・(150,12)・(150,30) × 10 データ = 1,000 fit（全 COMPLETE）。推定は G と同じ（L=10、10 反復）。C_Q と C_Lap v1・v2（r3）。protocol r1.1 SHA-256 `f2f45b1c…53531`、凍結 commit `86bdcdc`、実行 head `86bdcdc` | `tools/research_audit/run_k_nd_h.py`、`tools/research_audit/analyze_k_nd_h.py`、`tools/research_audit/audit_k_nd_h_independent.py` | `expfam/results/k_selection/k_nd_sensitivity_H_main_20261203/analysis/summary.csv` | `expfam/results/k_selection/k_nd_sensitivity_H_main_20261203/analysis/fig01_exact_by_n.png` ほか fig02〜fig10 | current_support（探索的） | ✗ | exact（C_Q / v2）：n75 0/0、基準 0/7、n300 10/10、d12 0/8、d30 0/6（各 /10）。過大選択 0。独立監査は 1 回目 C9 不合格（監査ツールの BLAS スレッド設定）→ 修正後 PASS。NPZ は git 外。報告 `reports/k_nd_sensitivity_H_20261203/02_results.md` |

注記（2026-12-03、追記のみ）：K 選択の統合レポート改訂版 `reports/k_selection_synthesis_v2_20261203/01_K_selection_synthesis_v2.md`（新しい fit・評価なし）。G と H の比較図表は `expfam/results/k_selection/k_selection_synthesis_v2_20261203/g_h_figures/`。上の `k_nd_sensitivity_H_main_20261203` 行の数値は変わらない。ただし H の報告書 §5 の n = 300 の解釈（事後エントロピーの追加の罰則が小さくなる）は、事後の分解（`expfam/results/k_selection/k_selection_synthesis_v2_20261203/posthoc/logdet_k8_k9_summary.csv`）で支持されなかった（同報告書の末尾に前方訂正を追記）。

## 追記：MISSPEC-K（2026-12-04、lineage E、事前登録、append-only）

誤った分布・従来モデルで fit したとき、C_Q が選ぶ K が正しい分布での選択からどれだけ動くか（ΔK）。C_Q は Schwarz BIC ではない（Q 関数型、ICL 型）。C_Lap v2 は厳密な周辺尤度ではない。prototype で本文採用不可（Human Gate 未通過）。作業ブランチ `experiment/misspec-k-main-run-20261203`（main 未統合）。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| misspec_k_main_20261203 | K-exp2 の regime a（n=150、d=15、L=10、10 反復、初期値 2 つ、K 1..10、K_TRUE 3/7、各 10 データ）。誤った arm は W1（P-X/B-Y を G-X/B-Y で fit）・W2（W1 ＋ 列中心化）・W3（B-X/G-Y を P-X/G-Y で fit）・W4（G-X/B-Y を G-X/P-Y で fit）の 1,600 fit（全 OK）。正しい分布の側は K-exp2 main の再利用（reuse rule S1〜S4 PASS、承認記録あり）。secondary は C_Lap v2（W1・W2・W4、1,200 状態）と K_TRUE での Procrustes RMSE(Z)。protocol SHA-256 `a71cefac…`、凍結 commit `70b7405`・`0d06a9d`、実行 head `793dc73` | `tools/research_audit/run_misspec_k.py`、`analyze_misspec_k.py`、`secondary_misspec_k.py`、`figures_misspec_k.py` | `expfam/results/k_selection/misspec_k_20261203/analysis/summary_by_arm.csv`、`secondary_analysis/clap_summary_by_arm.csv`、`secondary_analysis/rmse_z_paired.csv` | `expfam/results/k_selection/misspec_k_20261203/figures/fig01_cq_curves.png`、`fig02_selected_k_cq_vs_clap.png` | current_support（事前登録・系列 E） | ✗ | ΔK（C_Q）：W1 +1 が 20/20、W3 +1 が 20/20、W2 0 が 20/20、W4 0 が 20/20。C_Lap v2 でも W1 は +1 以上が 20/20。RMSE(Z) の比は W1 2.69/1.85、W2 1.09/1.20、W3 1.00、W4 1.10。切片の吸収という説明は仮説。NPZ は git の外。報告 `reports/misspec_k_20261203/01_results.md` |

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| fair_x_comparison_20261204 | 系列 E（masked + consistent、prototype）。真の X が Poisson（PB、K-exp2 series A と同じデータ）または Bernoulli（BB、新 seed）、Y は Bernoulli。正しい X family（COR）と Gaussian-X（GS：標準化 X が主比較、GC：中心化 X・GR：生 X は参考）を同じデータ・初期値・MC seed で対比較。K_TRUE 3・7 × 10 データ × 2 初期値 × 10/40 反復 = 640 fit、held-out Y（20% ペア、COR・GS、40 反復）80 fit。全 720 fit OK、NaN・retry・M-step の Q 減少 0。protocol SHA-256 `8c89df0f…eac`、凍結 commit `2b4c20d`、実行 head `4f4614a` | `expfam/src/experimental/fair_x_design.py`、`tools/research_audit/run_fair_x_comparison.py` | `expfam/results/fair_x_comparison_20261204/analysis/paired_summary.csv`、`heldout_summary.csv`（一次は `run/per_fit.csv`・`run/heldout.csv`） | なし | current_support（synthetic・prototype） | ✗ | 主指標 中心化 Procrustes RMSE(Z)（2 初期値平均、40 反復）。COR − GS：PB は K3・K7 とも全 10 データで COR が良い（比 1.09・1.20、CI が 0 を含まない）、BB は差なし（比 1.00・1.00）。10/40 反復で結論は同じ。40 反復でも収束は保証しない。`analysis/paired_per_dataset.csv` の一部の列は `np.float64(...)` 表記（値は正確） |

注記（2026-12-04、追記のみ、`fair_x_comparison_20261204`）：
- 派生 CSV `expfam/results/fair_x_comparison_20261204/analysis/paired_per_dataset_float.csv` を追加した。生成スクリプトは `tools/research_audit/derive_fair_x_per_dataset_float.py`。
  - 凍結済みの `analysis/paired_per_dataset.csv` は変更していない。その列 D・comp・cor が `np.float64(...)` 表記になっているため、通常の浮動小数点数として読み込めるように作った。
  - 行と順序は元の CSV と同じ 1,440 行。`source_row`（元の行番号）と `cell_scope`（K_TRUE 別のセルか pooled か）の 2 列を加えた。
  - 全行が一次の `run/per_fit.csv` からの再計算とビット単位で一致した（許容誤差 0）。
- 比較している Gaussian-X は、標準化 X（GS）・中心化 X（GC）・生の X（GR）。元論文の μ_x（X の切片）を同時推定するモデルとは直接比較していない。
- held-out Y の log score（COR − GS、40 反復）：
  - PB K7 は +0.011（10/10 データで正）で、小さな改善。
  - BB K7 は +0.004 で正だったが、データセット単位では不確実性が残る（t 区間が 0 を含む、Wilcoxon p = 0.08、D>0 は 7/10）。明確な改善とはしない。
  - K3 は PB・BB とも明確な差なし。

## 追記：MUX・MUX-R2・MUX-HET（2026-12-05、lineage E、事前登録、append-only）

属性切片 μ_x（原論文の X 側の平均項）を試験実装し、真の μ ≠ 0 の synthetic データで、μ の有無と X family の指定を分けて比較した。prototype で本文採用不可（Human Gate 未通過）。作業ブランチ `experiment/mu-x-intercept-20261204`（main 未統合）。報告書 `reports/mu_x_intercept_20261204/`。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| mux_20261204 | 系列 E ＋ μ_x 試験実装。PB・BB × K_TRUE 3/7 × 5 データ × arm A（正しい family、μ=0）・B（正しい family＋μ）・C（Gaussian 生 X、μ=0）・D（Gaussian 生 X＋μ）・R（標準化 Gaussian）× 2 初期値、40 反復 = 200 fit、held-out B/D 40 fit。全 240 OK。protocol SHA-256 `1c8831f4…48a9` | `expfam/src/experimental/{model_dual_expfam_intercept,em_runner_intercept,mu_x_design}.py`、`tools/research_audit/run_mux_comparison.py` | `expfam/results/mu_x_intercept_20261204/mux/run/per_fit.csv`・`heldout.csv`、`combined_analysis/paired_summary.csv` | `combined_analysis/fig_B_vs_D_scatter.png`、`fig_single_contrasts.png` | current_support（synthetic・prototype・exploratory） | ✗ | 主指標 中心化 Procrustes RMSE(Z)（初期値平均）。D − B：PB pooled +0.065（10/10 で B が良い）、BB 差なし。凍結 runner の `reading()` 列は RMSE で向きが逆（数値は正しい）。40 反復は収束ではない |
| mux_r2_20261204 | mux と同一設計・新 seed（`20_261_208_000` 系列、Phase 1 解析前に凍結）。240 fit 全 OK。protocol SHA-256 `aa04884f…07c5` | `expfam/src/experimental/mu_x_design_r2.py`、`tools/research_audit/run_mux_r2.py` | `expfam/results/mu_x_intercept_20261204/mux_r2/run/per_fit.csv`・`heldout.csv`、`combined_analysis/paired_summary.csv` | 同上 | current_support（同上） | ✗ | P1 と全セルで方向が一致。P1+P2：PB D − B +0.086（CI 0.067–0.106、比 1.38、20/20）、BB +0.001（差なし）。A − B は PB +0.225・BB +0.059 |
| mux_het_20261204 | X = B×5・P×5・G×5（μ ≠ 0）、K_TRUE 3/7 × 5 データ、M1（列ごと正しい family＋μ）・M2（μ=0）・M3（全列 Gaussian＋μ）・M4（Y のみ）× 2 初期値 = 80 fit、held-out M1/M3 20 fit。全 100 OK、M-step の Q 減少 1（M4、相対 1.6e-8）。protocol SHA-256 `27a2db15…d709` | `expfam/src/experimental/mu_x_hetero_design.py`、`tools/research_audit/run_mux_het.py` | `expfam/results/mu_x_intercept_20261204/mux_het/run/per_fit.csv`・`heldout.csv`、`mux_het/analysis/block_summary.csv`、`combined_analysis/paired_summary.csv` | `combined_analysis/fig_het_contrasts.png` | current_support（synthetic・prototype・exploratory） | ✗ | M3 − M1 +0.032（CI 0.020–0.043、10/10）、M2 − M1 +0.195、M4 − M1 +0.034。ブロック ablation なし（family 別の Z への寄与は未測定） |

注記（2026-12-05、追記のみ）：独立解析 `tools/research_audit/analyze_mux_all.py` → `expfam/results/mu_x_intercept_20261204/combined_analysis/`。整合性の問題 0 件、580 fit の再計算差 ≤ 3.3e-16。技術 pilot 12 fit は `pilot/`（結果ではない）。合計 592 fit。

注記（2026-12-05、追記のみ、`mux_20261204`・`mux_r2_20261204`）：レビュー指摘への対応。凍結 CSV は変更していない。
- 判定ラベルの修正：`mux/analysis_derived/`・`mux_r2/analysis_derived/` に `paired_summary_reading_corrected.csv` を置いた（凍結 runner の `reading()` が RMSE で逆向きになる問題を、ラベルだけ修正）。数値は一次 CSV から独立に再計算し、元の値と差 0。生成は `tools/research_audit/derive_mux_reading_corrected.py`。
- 区間：K 別（n=5）の t 区間を `combined_analysis_derived/contrasts_with_t_intervals.csv` に置いた。bootstrap と t 区間で判定が分かれる 6 行は、t 区間ではすべて差なし。
- Bernoulli の μ̂ の偏り：方向を訂正した（まれな列で真値より極端側にずれる。0 側には縮まない）。真の Z を使うロジスティック回帰でも近い誤差になった（相関 0.959）。`posthoc_bernoulli_mu_oracle/`、`tools/research_audit/oracle_bernoulli_mu_check.py`（事後・探索的）。

## 追記：MUX-EXT（2026-12-05、lineage E、事前登録、append-only）

μ_x 付きモデル（MUX）の追加検証。研究者の 2026-12-05 の承認（新規 fit 最大 240）の範囲で実行した。prototype で本文採用不可（Human Gate 未通過）。作業ブランチ `experiment/mu-x-extended-20261205`（main 未統合）。protocol は 4 つとも結果を見る前に凍結した（freeze commit `d1cca25`、承認記録は各 `protocol/APPROVED_BY_RESEARCHER.txt`）。C_Q は Schwarz BIC ではない。再計算は同じ作成者による別経路で、独立した第三者レビューではない。合計 236 fit（本実験 226 ＋ pilot 10）、失敗 0。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| mux_ext_abl_20261205 | MUX-HET と同じ 10 データ・seed・mask で、ブロック除外 M5（P のみ）・M6（B+G）・M7（P+G）・M8（B+P）× 2 初期値 ＋ M5 held-out = 90 fit（全 OK、Q 減少 0）。M1〜M4 は凍結済みの mux_het を読み取りだけで使用 | `expfam/src/experimental/mu_x_ext_design.py`、`tools/research_audit/run_mux_ext.py`、`recompute_mux_ext.py` | `expfam/results/mu_x_extended_20261205/abl/analysis/paired_summary.csv`、`block_summary.csv` | `expfam/results/mu_x_extended_20261205/figures/fig1_block_ablation.png` | current_support（探索的） | ✗ | M1 0.262 に対し M7 0.264（差は不明確）、M5・M8 0.272（M1 が良い）、M6 0.285（10/10）。情報の割合は寄与ではない。分布の多様性と情報量・属性数は分離していない |
| mux_ext_yd_20261205 | Gaussian-Y（K-exp2 系列 C の規則）・Poisson-Y（系列 B の規則）× K_TRUE 3/7 × 3 データ × Y1（列ごと＋μ）・Y2（全列 Gaussian＋μ）・Y3（Y のみ）× 2 初期値 = 72 fit、全 fit を 80% 学習ペアで推定（全 OK） | 同上 | `expfam/results/mu_x_extended_20261205/yd/analysis/paired_summary.csv` | `expfam/results/mu_x_extended_20261205/figures/fig2_y_distribution.png` | current_support（探索的） | ✗ | Poisson-Y：Y2/Y1 比 1.11（6/6）、Y3/Y1 比 1.64。Gaussian-Y：差はほぼなし。Y3 で M-step の Q 減少 50 回（相対 ≤ 1.6e-5、DIAGNOSTIC）。log score は Y 分布の間で比べない |
| mux_ext_ksel_20261205 | PB・BB（真の μ ≠ 0、新 seed）× K_TRUE 3（候補 2/3/4）・7（5/7/9）× 2 データ × μ なし・あり × 初期値 1 = 48 fit。C_Q と C_Lap v2 を同じ fit で評価（C_Lap 48/48 OK） | 同上 | `expfam/results/mu_x_extended_20261205/ksel/analysis/selection.csv`、`selection_tally.csv` | `expfam/results/mu_x_extended_20261205/figures/fig3_k_selection.png` | current_support（探索的） | ✗ | μ なしで過大選択（C_Q 6/8、C_Lap 7/8）、μ ありで正解（C_Q 7/8・過小 1、C_Lap 8/8）。1 条件 2 データで検定なし |
| mux_ext_iter_20261205 | MUX P1・P2 の PB・BB × K_TRUE 3/7 の rep 0・初期値 0・arm B/D を同じ seed で 80 反復 = 16 fit（全 OK） | 同上 | `expfam/results/mu_x_extended_20261205/iter/analysis/iteration_check.csv`、`paired_summary.csv` | なし | current_support（探索的） | ✗ | 40 反復目の状態は凍結記録とビット単位で一致（Q 診断値 2 件だけ相対 4e-16 の差）。D−B は PB で 40・80 反復とも比 1.4（4/4）、BB は差なし〜D がわずかに良い（−0.003）。収束は示さない |

注記（2026-12-05、追記のみ）：報告は `reports/mu_x_extended_20261205/`（01 結果、02 テーマ別統合、03 分布自動選択の整理、04・05 指導教員向け資料）。NPZ は git 管理外で、`C:/Users/tento/research_backups/npz_mux_ext_20261205/` に複製した（SHA-256 は各 per_fit.csv）。

注記（2026-12-06、追記のみ）：MUX-EXT 報告の正誤表 `reports/mu_x_extended_20261205/00_errata_20261206.md` を追加した（w0・w の M-step は Newton ではなく Adam。Y のみのモデルの Q 減少の原因と、未解明の最大事例 1 件）。報告の本文・数値・CSV は変更していない。

## 追記：KSEL-C（2026-12-06、lineage E、事前登録の確認実験、append-only）

MUX-EXT KSEL（探索的、8 データ）の「μ なしで K を過大選択」を、新 seed の 40 データで確認した。研究者の 2026-12-06 の承認（本番 480 fit、pilot ≤ 8、上限 488）の範囲で実行。prototype で本文採用不可（Human Gate 未通過）。作業ブランチ `experiment/mu-x-ksel-confirm-20261206`（main 未統合、PR #196 の上）。protocol は fit 前に凍結（`fff8936`、SHA-256 `7cfc8bb8…cb2f9`）。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| ksel_confirm_20261206 | PB・BB（真の μ ≠ 0、新 seed 基点 20_261_213_000）× K_TRUE 3（候補 2/3/4）・7（5/7/9）× 10 データ × μ なし A・あり B × 初期値 2 = 480 fit（全 OK、C_Lap 480/480 OK、Q 減少 0）＋ pilot 4 fit。選択は初期値平均の argmin、確認検定は片側正確 McNemar ＋ Holm | `expfam/src/experimental/mu_x_ksel_confirm_design.py`、`tools/research_audit/run_ksel_confirm.py`、`recompute_ksel_confirm.py`、`test_ksel_confirm.py`、`posthoc_ksel_offset_direction.py`（事後・記述） | `expfam/results/mu_x_ksel_confirm_20261206/analysis/selection.csv`、`selection_tally.csv`、`k_hat_A_vs_B.csv`、`summary.json`、`mechanism_probe_summary.csv` | なし | current_support（確認、この生成条件のみ） | ✗ | 過大選択：C_Q A 27/40・B 0/40（B 過小 1）、C_Lap A 38/40・B 0/40。McNemar b/c = 27/0・38/0、Holm 後 p 7.5e-9・7.3e-12。初期値規則の感度で不変。過大は常に候補の最大値（格子の上限で大きさは測れない）。機構の probe は記述で因果ではない |

注記（2026-12-06、追記のみ）：報告は `reports/mu_x_ksel_confirm_20261206/`（01 結果、02 探索的との比較、03 機構と Y のみの Q 減少の診断、04 Lazega 事前仕様案、05 テーマ別影響と μ_x 採用の判断材料、06 指導教員向け）。03 §5 で、MUX-EXT 報告の「w0・w の Newton」を「Adam」に前向き訂正した（PR #196 の文書は書き換えていない）。NPZ は git 管理外で、`C:/Users/tento/research_backups/npz_ksel_confirm_20261206/` に複製した（SHA-256 は `run/per_fit.csv`）。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| formal_main_20261207 | 正式モデル（μ_x 推定、lineage E intercept 推定器、L = 10、2 初期値）の主要実験。A1 480（X 分布指定 × 切片、40 反復）・C2 1600（K 選択 1〜10、誤指定 × μ、10 反復、K-exp2/MISSPEC-K と同一データ）・C1 360（G A-b-9/B-b-9、K 5〜10）・B1 360（d = 30 異種属性）・A2 800（Y 分布、信号量合わせ）＝ 3600 fit（全 OK）＋ pilot 15 fit（凍結記録とのビット一致 4/4）。protocol は実行前に凍結（SHA は各 `protocol/APPROVAL.txt`）。D-1・E-1 は未実行（`reports/formal_main_20261207/00`） | `expfam/src/experimental/formal_model.py`、`formal_main_design.py`、`test_formal_model.py`、`test_formal_main.py`、`tools/research_audit/run_formal_main.py`、`analyze_formal_main.py`、`plot_formal_main.py`、`explore_c2_offset_dim.py`（事後・探索）、`explore_a2_across_y.py`（事後・探索） | `expfam/results/formal_main_20261207/<a1,c2,c1,b1,a2>/run/per_fit.csv`、各実験の analysis フォルダ（例 `expfam/results/formal_main_20261207/c2/analysis/summary.csv`、`expfam/results/formal_main_20261207/b1/analysis/contrasts.csv`）、`c2/exploratory/offset_dim.csv`、`a2/exploratory/across_y.csv` | `expfam/results/formal_main_20261207/figures/*.png` | current_support（この生成条件のみ、synthetic、n = 150） | ✗ | A1：FG−F1（PB）+0.023〜+0.090 全 CI > 0、BB 差なし、O の μ 固定（真 μ≠0）+0.37/+0.17。C2：誤指定での K+1 過大は μ なし 40/40 → 正式 C_Q 1/40・C_Lap 0/20。C1：C_Q 過小・C_Lap 30/30 正解は正式でも不変。B1：同列数で P10<G10<M10<B10、列数増で改善。A2：同一 Y 内で A1 と同方向、P vs Gm 差は検出されず（探索・対応なし）。反復固定で収束は未判定（KI-024）。YO で微小な Q 減少。NPZ は `C:/Users/tento/research_backups/npz_formal_main_20261207/`（SHA は per_fit.csv）。報告 `reports/formal_main_20261207/01_results.md` |
| formal_main_20261207_posthoc_info | FORMAL-MAIN B1・A2 の事後の記述的解析（MCEM なし）。真のパラメータでの各ノードの事後精度から Z の RMSE を予測し、観測値と並べる。B1 の各列の真の μ と情報量も出す。結果を見た後の解析で、事前規定ではない | `tools/research_audit/formal_main_info_predictor.py` | `expfam/results/formal_main_20261207/posthoc_info_predictor_20261207/b1_predictor.csv`、`expfam/results/formal_main_20261207/posthoc_info_predictor_20261207/a2_predictor.csv`、`expfam/results/formal_main_20261207/posthoc_info_predictor_20261207/b1_columns.csv` | — | 完了（記述的） | 記述として可（因果の分解ではない） | `reports/formal_main_20261207/01_results.md` §7。B1 の S_M10 は μ の低い列に偏る |

## 追記：FORMAL-ROBUST（2026-12-07、lineage E、正式モデル、事前登録、append-only）

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| formal_robust_20261207 | 正式モデル（μ_x 推定、FORMAL-MAIN と同じ推定器、L = 10、2 初期値）の追加検証。B2 320（n = 150、10 列の X の期待情報量 J_X = 2I をそろえた P10・G10・B10・混合 MA/MB × 正しい分布/全 Gaussian、YO、K_TRUE 3/7 × 10 新データ、40 反復）・C2R 256（FORMAL-MAIN C2 の series A/C × K_TRUE 3/7 の最初の 2 データ × 正しい/誤った分布 × μ あり/なし、候補 K_TRUE−1〜+2、80 反復で 10/40/80 反復目を評価）・DIAG 8（C2 A-W1 KT7 r7 の事後の診断）・NS 320（B2 の生成器で n = 75/300、K_TRUE 3/7 × 8 新データ、P10・MA × 正しい分布/全 Gaussian、YO）＝ 904 fit（全 OK）＋ pilot 14 fit。protocol は実行前に凍結（SHA は各 `protocol/APPROVAL.txt`） | `expfam/src/experimental/formal_robust_design.py`、`expfam/src/experimental/test_formal_robust.py`、`tools/research_audit/run_formal_robust.py`、`tools/research_audit/analyze_formal_robust.py`、`tools/research_audit/plot_formal_robust.py`、`tools/research_audit/posthoc_c2r_agreement_magnitude.py`（事後） | `expfam/results/formal_robust_20261207/{b2,c2r,diag,ns}/run/per_fit.csv`、`expfam/results/formal_robust_20261207/analysis/` | `expfam/results/formal_robust_20261207/figures/` | current_support（synthetic・正式モデル） | ✗ | 報告 `reports/formal_robust_20261207/00〜05`。B2：多様さの効果は検出されず（CI 幅 ±0.003〜0.005）、全 Gaussian は K7 で悪化。C2R：選択は 10/40/80 反復で不変（正式は正解、μ なし誤指定は K+1）、正式誤指定の gap は series A で縮小。C2R の 10 反復目は凍結記録とビット一致せず（最大相対 8.7e-14、事後に記録）。NS：X の寄与は n 75 で大、n 300 で小。NPZ は git 外、同じ PC の複製 `C:/Users/tento/research_backups/formal_robust_20261207/`（外部バックアップではない）。80 反復でも収束とは言わない |

## 追記：FORMAL R1A（2026-12-08、lineage E、正式モデル、事前登録、append-only）

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| formal_r1r3_20261207/r1a | 正式モデル（μ_x 推定、L = 10、2 初期値、40 反復）で真の K を与えた推定精度。K_TRUE 1〜9 × 10 新データ、n = 150、d = 15。regime I（方向あたりの X・Y の情報量を固定：P-COR / P-FG / M-COR / M-FG / YO）900 fit、regime T（合計を固定：K_TRUE 1・5・9、P-COR / P-FG / YO）180 fit。protocol v1 SHA `d0ebbfb2…ae3d04`、研究者の承認ファイルあり（R1A のみ）。R1B・R3 は未実行 | `expfam/src/experimental/formal_r1r3_design.py`、`tools/research_audit/run_formal_r1r3.py`、解析 `analyze_formal_r1r3.py`（凍結）、QA・図 `qa_formal_r1a.py`（結果を見る前に commit） | `expfam/results/formal_r1r3_20261207/r1a/run/per_fit.csv`（SHA `05da9502…6d3fbe`）、`expfam/results/formal_r1r3_20261207/analysis/r1a_*.csv`、`r1a/qa/*.csv` | `expfam/results/formal_r1r3_20261207/r1a/qa/fig_r1a_*.png` | 1,080/1,080 OK。Draft PR #203、**main 未採用** | 不可（main 採用後に判断） | 報告 `reports/formal_r1r3_design_20261207/06_R1A_result.md`。regime I の P-COR：RMSE 0.252〜0.277、「観測 − 予測」の K への傾きは 0 と区別できない。regime T：0.161 → 0.453。P-FG − P-COR は K ≥ 4 で正（CI が 0 を含まない）、K ≤ 3 は差なし。K = 9 は 40 反復で Q が上昇中、収束とは言わない（KI-024）。NPZ 1,080 個は git 外でこの PC のみ、外部バックアップなし |

## 追記：FORMAL R3（2026-12-09、lineage E、正式モデル、事前登録、append-only）

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| formal_r1r3_20261207/r3 | 正式モデル（μ_x 推定、L = 10、2 初期値、40 反復）で属性数 d を変えた推定精度。K_TRUE 3・7 × 10 データ、n = 150。mode A（列あたりの情報量を固定、d = 5・10・15・30・60：G-COR / B-COR / B-FG / P-COR / P-FG / M-COR / M-FG）、mode B（X の情報量の合計を固定、d = 5・10・30・60：P-COR / P-FG / M-COR / M-FG）。新規 1,880 fit ＋ R1A からの再利用 200 fit（d = 15 の P・M・YO）。protocol v1 SHA `087132ef…c061eb`、研究者の承認ファイルあり（R3 のみ）。R1B v2 は未実行 | `expfam/src/experimental/formal_r1r3_design.py`、`tools/research_audit/run_formal_r1r3.py`、解析 `analyze_formal_r1r3.py`・`analyze_formal_r1r3_v2.py`（凍結）、QA・図 `qa_formal_r3.py`（結果を見る前に commit） | `expfam/results/formal_r1r3_20261207/r3/run/per_fit.csv`（SHA `37d69108…4078d1`）、`expfam/results/formal_r1r3_20261207/analysis/r3_*.csv`、`r3/qa/*.csv` | `expfam/results/formal_r1r3_20261207/r3/qa/fig_r3_*.png` | 1,880/1,880 OK。Draft PR #203、**main 未採用** | 不可（main 採用後に判断） | 報告 `reports/formal_r1r3_design_20261207/08_R3_result.md`。mode A：全 arm で RMSE が d とともに低下（P-COR 0.267 → 0.220、0.274 → 0.220）。mode B：正しい指定の傾きは 0 と区別できない（0.254〜0.264）。属性数の効果と情報量の合計の効果を混同しない。d = 5・K_TRUE = 7（ランク不足）と mode B・混合の Bernoulli 強飽和 3 条件は別集計。FG − COR は mode A で d とともに増え、mode B で d が小さいほど大きい。収束とは言わない（KI-024）。NPZ 1,880 個は git 外でこの PC のみ、外部バックアップなし |

## 追記：FORMAL R1B v2（2026-12-11、lineage E、正式モデル、事前登録、append-only）

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| formal_r1r3_20261207/r1b_v2 | 正式モデル（μ_x 推定、L = 10、2 初期値、40 反復で打ち切り、10・20 反復の状態も保存）で潜在次元 K を選択。候補 max(1, K_TRUE − 3)〜K_TRUE + 3、データ単位で 2 初期値の平均の基準値が最小の K。n = 150、d = 15、Bernoulli-Y。regime I：P-COR・P-FG（K_TRUE 1〜9）、M-COR（2・5・8）。regime T：P-COR（5・9）。2,940 fit、各セル 10 データ。protocol v2 SHA `2c2878e4…f5a438`、研究者の承認ファイルあり（R1B v2 のみ）。R1B v1（20 反復）は実行していない | `expfam/src/experimental/formal_r1r3_design.py`・`formal_r1b_v2_design.py`、`tools/research_audit/run_formal_r1b_v2.py`、解析 `analyze_formal_r1r3_v2.py R1B2`（凍結）、QA・図 `qa_formal_r1b_v2.py`（本番の前に commit） | `expfam/results/formal_r1r3_20261207/r1b_v2/run/per_fit.csv`（SHA `a510c3f7…53dd9a6`）、`expfam/results/formal_r1r3_20261207/analysis/r1b2_*.csv`、`r1b_v2/qa/*.csv` | `expfam/results/formal_r1r3_20261207/r1b_v2/qa/fig_r1b2_*.png` | 2,940/2,940 OK（964 fit の後に session 終了で停止し、resume で残りを実行、重複なし）。Draft PR #203、**main 未採用** | 不可（main 採用後に判断） | 報告 `reports/formal_r1r3_design_20261207/09_R1B_v2_result.md`。確認的な検定（regime I、K_TRUE 2〜9 の 80 データ、exact McNemar、Holm）：(i) C_Lap 80 vs C_Q 76（p = 0.125、Holm 0.25、有意でない）。(ii) P-COR 76 vs P-FG 76（Holm 1.0）。(ii) は 20 と 40 で方向が変わるため打ち切り依存とし、主張しない。regime I：K_TRUE ≤ 7 は全て正解、C_Q は K_TRUE 8・9 で過小 1・3、C_Lap は全て正解、過大は 0。regime T・K_TRUE 9：C_Q 0/10（全て候補の下端 K = 6、過小の幅は下限）、C_Lap 2/10。選択は全て「40 反復の時点」で、収束とは言わない（KI-024）。C_Q は Schwarz BIC ではない（KI-010）。NPZ 2,940 個（約 600 MB）は git 外でこの PC のみ、外部バックアップなし |

## 追記：前方訂正（2026-12-11、FORMAL R1A・R3・R1B v2 の行、append-only）

既存の行は書き換えず、次のとおり読み替える。

- 結果 CSV 列のパスの訂正：FORMAL R1A・R3・R1B v2 の行の結果 CSV 列にある `r1a/qa/*.csv`・`r3/qa/*.csv`・`r1b_v2/qa/*.csv` は、`expfam/results/formal_r1r3_20261207/` からの相対パスである。
  - 正しいパス：`expfam/results/formal_r1r3_20261207/r1a/qa/*.csv`、`expfam/results/formal_r1r3_20261207/r3/qa/*.csv`、`expfam/results/formal_r1r3_20261207/r1b_v2/qa/*.csv`
  - registry-links CI は、この 3 つを `tools/validate_registry_paths.py` の KNOWN_NOTATION_DEFECTS で扱う。
- R1B v2 の protocol SHA の省略表記の訂正：FORMAL R1B v2 の行にある「`2c2878e4…f5a438`」は誤記である。
  - 正式な SHA-256：`2c2878e4011b256735257612444d0a552718dbf24f397d963900497e5bf2a438`（`r1b_v2/protocol/APPROVAL.txt` および凍結時の hash と一致）
  - 省略して書くときは `2c2878e4…bf2a438` とする。
  - 同じ誤記が `reports/formal_r1r3_design_20261207/08_R3_result.md` §9 にもある。日付入りの報告書なので本文は書き換えず、この訂正で読み替える。

## 追記：FORMAL Y-MISSPEC（2026-12-17、lineage E、正式モデル、事前指定・correct arm の結果を知った後に追加した比較、append-only）

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| formal_y_misspec_20261216 | 正式モデル（μ_x 推定、L = 10、2 初期値、40 反復）で関係データ Y の分布を Gaussian に誤指定したときの Z の推定精度（rmse_c_mean）。YM-B（真の Y = Bernoulli、correct arm は R1A を再利用）と YM-P（真の Y = Poisson、correct arm は A2 を再利用）× K_TRUE 3・7 × 10 データ × 2 初期値 = 新規 80 fit。**正しい Y の結果を知った後に計画した比較**（integrity.json の planned_after_correct_results_known = true）。比較は family だけでなくリンク・平均構造・分散関数を含む。protocol SHA `28390e52…a904949`、研究者の承認ファイルあり | `expfam/src/experimental/formal_y_misspec_design.py`、`tools/research_audit/run_formal_y_misspec.py`、解析 `tools/research_audit/analyze_formal_y_misspec.py`（凍結） | `expfam/results/formal_y_misspec_20261216/run/per_fit.csv`（SHA `eff484d5…9f16f8`）、`expfam/results/formal_y_misspec_20261216/analysis/*.csv` | `reports/formal_y_misspec_run_20261217/figures_v2/` | 80/80 OK（実行時 commit `e37e9449`）。初回は YM-B K7 の 7 fit がデータ生成時の MemoryError（研究値 0 件）で、研究者の承認（案 B、一度限り）により初回を保存したうえで最初から再実行。逸脱記録 `expfam/results/formal_y_misspec_20261216/PROTOCOL_DEVIATION_20261217_MEMORYERROR.md`。Draft PR、**main 未採用** | 不可（main 採用後に判断） | 報告 `reports/formal_y_misspec_run_20261217/09_FINAL_REPORT.md`、保存記録 `reports/formal_y_misspec_run_20261217/10_PRESERVATION_RECORD_20261217.md`。平均 Δ（Gaussian-Y − 正しい Y、データセット単位、10 件）：YM-B は K_TRUE 3 で +0.0167（t 区間 +0.0108〜+0.0226）、7 で +0.0342（+0.0296〜+0.0388）、どちらも 10/10 で悪化。YM-P は 3 で −0.0013（−0.0030〜+0.0004）、7 で +0.0008（−0.0014〜+0.0030）で差は検出されなかった。悪化率は平均 RMSE の比で 6.5 %・13.1 %（13.1387397 %）。v1 報告の 13.2 % はデータセットごとの相対変化の平均（13.1646717 %）で定義が違う。NPZ・ログは Git 外（`D:/tento/research_backups/formal_model_backup_20261217/`） |

## 追記：FORMAL DENS / BAL（2026-12-14、lineage E、正式モデル、事前登録、append-only）

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| formal_dens_bal_20261212 | 正式モデル（μ_x 推定、L = 10、2 初期値、40 反復で打ち切り）で、Y の密度（DENS：0.02〜0.5、w 固定）、平均 I_Y を 8 にそろえた密度（DENS-M：0.05・0.5）、X–Y の情報バランス（BAL：Y の I_Y 2・8 × X λ 0.5・2・8）が Z の推定精度と K 選択に与える影響。n = 150、d = 15、Bernoulli-Y、K_TRUE 3・7・9 × 10 データ（案 S：R1 とデータ・seed を共有し、**R1 から独立した再現ではない**）。新規 4,340 fit（Z 推定 2,340・K 選択 2,000）＋ K = K_TRUE の K 選択 fit を Z 推定に流用 300 ＋ 再利用（R1A 300・R1B v2 400）。protocol SHA `868ae12d…2fa7`、研究者の承認ファイルあり | `expfam/src/experimental/formal_dens_bal_design.py`、`tools/research_audit/run_formal_dens_bal.py`、解析 `tools/research_audit/analyze_formal_dens_bal.py`（凍結） | `expfam/results/formal_dens_bal_20261212/run/per_fit.csv`（SHA `632e7636…69eacb02`）、`expfam/results/formal_dens_bal_20261212/analysis/*.csv` | なし | 4,340/4,340 OK（Windows Update の自動再起動で 1,500 件の時点で中断し、`--resume` で再開、失敗 0）。Draft PR #207、**main 未採用** | 不可（main 採用後に判断） | 報告 `reports/formal_density_balance_design_20261212/03_result.md`。Z（P-COR、K_TRUE 9）：密度 0.02 → 0.5 で 0.535 → 0.246。YO − P-COR は 0.271 → 0.027。平均 I_Y 8 でも密度 0.05 は 0.426（密度 0.2 は 0.353。w・w0 も変わるので、密度だけの因果効果ではない）。P-FG − P-COR は X λ 8 で 0.04〜0.15、λ 0.5 では 0 と区別できない。K 選択：C_Lap は全条件で 9/10 以上。C_Q は密度 0.02 で 0/30（すべて過小選択）、過大選択は 0。M-step の Q 減少 70 回はすべて YO（原因は未調査）。予測 RMSE は厳密な下限ではない。収束とは言わない（KI-024）。C_Q は Schwarz BIC ではない（KI-010）。NPZ 4,340 個（約 0.6 GB）は git 外でこの PC のみ、外部バックアップなし |
| formal_dens_m_k_20261214 | 正式モデル（μ_x 推定、L = 10、2 初期値、40 反復で打ち切り）での DENS-M の K 選択。条件は M005（密度 0.05、平均 I_Y 8、X λ 2、P-COR）。n = 150、d = 15、Bernoulli-Y、K_TRUE 3・7・9 × 10 データ、候補は K_TRUE ± 3。DENS/BAL・R1 とデータ・seed を共有しているので、**独立した再現ではない**。新規 400 fit。比較には DENS/BAL の K 選択 fit（Y8-X2・D005-X2・D002-X2）と R1B v2（D020-X2）を再利用。protocol SHA `732ad534…a053`、研究者の承認ファイルあり | `expfam/src/experimental/formal_dens_m_k_design.py`、`tools/research_audit/run_formal_dens_m_k.py`、`tools/research_audit/formal_run_session_v3.py`、解析は `tools/research_audit/analyze_formal_dens_m_k.py`（凍結） | `expfam/results/formal_dens_m_k_20261214/run/per_fit.csv`（LF SHA `19ef8dce…c9854d`）、`expfam/results/formal_dens_m_k_20261214/analysis/*.csv` | なし | 400/400 OK。中断なし。K = K_TRUE の 60 件は DENS/BAL の Z 推定 fit と 60/60 件一致。Draft PR、**main 未採用** | 不可（main 採用後に判断） | 報告は `reports/formal_density_balance_design_20261212/06_dens_m_k_result.md`。40 反復目の正解数（K_TRUE 3/7/9）：M005 は C_Lap 10/10/9、C_Q 9/0/0。Y8-X2（密度 0.2、I_Y 8）は C_Q 9/5/2。D005-X2 は C_Q 9/0/0。外れはすべて過小選択。主な比較（McNemar、記述的）の p は 0.063（K_TRUE 7）と 0.50（K_TRUE 9）。w・w0 も一緒に変わるので、密度だけの因果効果ではない。M050 は計画外で未実行。収束とは言わない（KI-024）。C_Q は Schwarz BIC ではない（KI-010）。NPZ 400 個（約 93 MB）は git の外でこの PC のみ、外部バックアップなし |

## 追記：正式モデルの結果の main への統合（2026-12-18、append-only）

- 上の正式モデルの行（FORMAL-MAIN、KSEL-C、FORMAL-ROBUST、FORMAL R1A・R3・R1B v2、FORMAL Y-MISSPEC、FORMAL DENS / BAL、DENS-M）の結果は、2026-12-18 に merge commit で main に統合された。既存の行とパスは変えていない。
- 各実験の merge commit、実行時の commit、結果ディレクトリ、protocol の SHA-256、承認記録、NPZ の保存場所（OneDrive）は、`docs/data_management/thesis_experiment_map.csv` と `docs/data_management/experiment_storage_map.csv` にある。
- 統合の記録：`docs/data_management/integration_record_20261218.md`。R2-K/R3-K（`formal_r2k_r3k_20261211`）は設計記録だけで、**未実行・保留**。

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| data_management_20261218 | 正式モデルの結果の main への統合記録と、GitHub・OneDrive の保存場所の対応表（新しい fit なし） | `docs/data_management/backup_manifests/formal_model_backup_20261217/tools/verify_backup.py` | `docs/data_management/experiment_storage_map.csv`, `docs/data_management/thesis_experiment_map.csv` | — | 記録 | — | NPZ・ログは Git の外（OneDrive の `research_backups/`）。manifest の SHA-256 で照合する |

<!-- forward append 2026-12-18 (experiment/movielens-formal-prep-20261218) -->

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| ML-FORMAL-PREP_20261218 | MovieLens 100K を正式モデルで扱う実データ実験の設計と実装準備（学習群のみの基礎集計、M0〜M3、比較法、評価コード） | `tools/research_audit/movielens_formal_prep.py` | `reports/movielens_formal_prep_20261218/train_descriptives.csv`, `within_train_half_baselines.csv` | — | 設計のみ。**実データの fit は未承認・未実行** | 5.7 候補 | 評価群は未使用。MovieLens は再配布不可（ml-100k.zip が公開リポジトリで追跡されている件は要判断）。報告 `reports/movielens_formal_prep_20261218/01_design.md` |

<!-- forward append 2026-12-18 (experiment/movielens-formal-run-20261218) -->

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| ML-FORMAL_20261218 | MovieLens 100K を正式モデルで扱う実データ実験（設計 B：利用者分割＋映画対 20% マスク、X 16 列固定、K = 3、M0〜M3 × 30 分割 × 2 初期値 = 240 fit、予備 8 fit） | `tools/research_audit/run_movielens_formal.py`, `tools/research_audit/analyze_movielens_formal.py`, `tools/research_audit/figures_movielens_formal.py` | `expfam/results/movielens_formal_20261218/run/per_fit.csv`, `expfam/results/movielens_formal_20261218/analysis/contrasts.csv`, `expfam/results/movielens_formal_20261218/analysis/descriptive.csv` | `expfam/results/movielens_formal_20261218/figures/fig_ml_scores.png`, `expfam/results/movielens_formal_20261218/figures/fig_ml_contrasts.png` | 完了（240/240、失敗 0） | 5.7 候補 | protocol は実行前に凍結（SHA-256 6f574805…）。主比較 M2 − M1 は差なし。分割は利用者を共有するため検定なし。NPZ は Git の外（`NPZ_SHA256SUMS.txt`）。報告 `reports/movielens_formal_20261218/03_results.md` |

<!-- forward append 2026-12-19 (experiment/movielens-obsfrac-prep-20261219) -->

| 実験ID | 内容 | 実装/スクリプト | 結果CSV | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| ML-FORMAL-EXTRA_20261219 | ML-FORMAL_20261218 の保存済み 240 fit の追加分析（潜在構造の類似度、plug-in 情報量、分割 2、疎な Bernoulli 列）。新規 fit なし | `tools/research_audit/analyze_movielens_extra.py`, `tools/research_audit/figures_movielens_extra.py` | `expfam/results/movielens_formal_20261218/extra_analysis_20261219/information.csv`, `expfam/results/movielens_formal_20261218/extra_analysis_20261219/similarity.csv` | `expfam/results/movielens_formal_20261218/extra_analysis_20261219/figures/fig_ml_info_fraction.png` | 完了（探索的、評価結果を見たあとの分析） | 5.7 候補 | 情報量は推定値に基づく plug-in で真値ではない。報告 `reports/movielens_formal_20261218/04_extra_analysis_and_obsfrac_design.md` |
| ML-OBSFRAC_20261219 | 観測割合（40/20/10%）を変えた M0〜M2 の追加実験の設計とコード（540 fit）。**未実行・保留** | `tools/research_audit/run_movielens_obsfrac.py` | `expfam/results/movielens_obsfrac_20261219/check/mask_stats.csv` | — | 設計のみ（fit なし） | — | 探索的。実行には protocol の凍結と研究者の承認が必要 |
| ML-OBSFRAC-RUN_20261219 | ML-OBSFRAC_20261219 の本実行：観測割合 40/20/10%（80% は ML-FORMAL を再利用）× M0〜M2 × 30 分割 × 2 初期値＝新規 540 fit。protocol_v2 SHA-256 `1fb1eca32d3168b415d896e5af9bd93bb706191f313f5c15cef6f6680f782f4f`（v1 は wrapper の再帰で fit 0 件のまま停止、記録を保存） | `tools/research_audit/run_movielens_obsfrac.py`, `tools/research_audit/analyze_movielens_obsfrac.py`, `tools/research_audit/figures_movielens_obsfrac.py` | `expfam/results/movielens_obsfrac_20261219/run_v2/per_fit.csv`, `expfam/results/movielens_obsfrac_20261219/analysis_v2/contrasts.csv`, `expfam/results/movielens_obsfrac_20261219/analysis_v2/table1.csv`, `expfam/results/movielens_obsfrac_20261219/analysis_v2/table2.csv` | `expfam/results/movielens_obsfrac_20261219/analysis_v2/figures/fig_obs_rmse.png`, `expfam/results/movielens_obsfrac_20261219/analysis_v2/figures/fig_obs_contrasts.png`, `expfam/results/movielens_obsfrac_20261219/analysis_v2/figures/fig_obs_information.png` | 完了 540/540（探索的：80% の結果を見たあとに設計） | 5.7 候補 | 系列は正式モデル（μ_x あり）。分割は利用者を共有し独立でないため検定なし。情報量は推定値に基づく plug-in で真値ではない。報告 `reports/movielens_obsfrac_20261219/01_results.md` |
