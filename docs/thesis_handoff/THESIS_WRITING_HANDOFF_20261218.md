# 修士論文の執筆セッションへの引き継ぎ（2026-12-18）

- 対象：修士論文の第一版を書く Claude Code のセッション（と研究者）。
- 研究基盤：Git タグ **`thesis-v1-research-base-20261218`**（注釈付き。タグのオブジェクトは `e284a65`、指す commit は main の `b2c55a068aa07871b3d9e2782cecf593828848de`）。
  最終版ではなく、**第一版の執筆開始時点の研究基盤**。この資料の数値・パスは、すべてこの commit で確認した。
- この資料は引き継ぎのための要約であり、一次資料ではない。数値を本文に書く前に、§5 の根拠資料（一次 CSV・凍結解析・報告書）で確かめる。
  対外的な資料に出す前には、`verify-research-claim` の skill を使う（`CLAUDE.md`）。
- 研究方針（案 D）、実験の採否、研究結果は、この資料で変えていない。研究の指示の正本は `AGENTS.md`（`CLAUDE.md` から import される）。

## 0. まだ確認していないこと（重要）
- **案 D の原本との照合は未実施。** 案 D の決定資料、修論の構成案、研究概要、LaTeX 原稿は、`D:/tento/kennkyu-thesis-planning`（`docs/thesis_planning/`・`thesis/`）と `D:/tento/thesis_sources` にあり、**まだ Git にも OneDrive にもない**。
  別のセッションが作業中のため、研究者が終了を確認するまで、このセッションは触れていない。
  下の章・節の割り当ては、2026-12-17 の監査がその資料から記録した値（`docs/data_management/thesis_experiment_map.csv` の `thesis_section_plan_D_20261216` 列）を写したもの。
- 執筆セッションは、研究者の確認を得たうえで、まず案 D の原本を読み、この資料と対応表の割り当てが合っているかを確かめる。違っていたら研究者に報告する（対応表は勝手に書き換えない）。

## 1. 正式モデルの概要（`RESEARCH_MASTER.md` §24・§24.1）
```
z_i  ~ N(0, I_K)
x_ic ~ ExpFam_c( μ_c + f_cᵀ z_i )        列ごとに Gaussian / Bernoulli / Poisson を分析者が指定
y_ij ~ ExpFam_Y( w0 + w z_iᵀ z_j )   i < j   Gaussian / Bernoulli / Poisson
```
- 2026-12-07 に研究者が正式モデルとして採用した。修論では、最初からこのモデルを提案モデルとして定義する（μ_x の有無そのものは研究の主題ではない）。
- μ_x の導入は新規性ではない（元論文も μ_x を推定する）。研究の中心は、X・Y の指数型分布族への拡張と、異種の属性・関係データへの対応。
- 推定：MCEM（E-step は Laplace 近似、M-step は Adam、反復回数は固定）。入口は `expfam/src/experimental/formal_model.py`（lineage E、objective-consistent numerics、extra 1/2 なし）。
- K 選択の基準：C_Q（Q 関数にもとづく ICL 型。**Schwarz BIC ではない**、KI-010）と C_Lap v2（Laplace 近似。厳密な周辺尤度ではない）。
- 検証の範囲：**人工データだけ**（ほとんどが n = 150）。正式モデルの実データ実験はない（KI-025）。分布族の自動選択は正式仕様に含まない。

## 2. 案 D の章構成（記録されている部分だけ）
| 位置 | 内容（記録から） |
|---|---|
| 6.3 実験 1 | X の分布の指定（A1）、Y が G/P のときの X の指定（A2）、関係データ Y の分布の誤指定（Y-MISSPEC、6.3.4） |
| 6.4 実験 2 | 列を加える効果（B1）、属性の多様さの効果（B2） |
| 6.5 実験 3 | n の影響（N-SENS）、真の K と推定精度（R1A）、属性数 d と推定精度（R3）、Y の密度・情報配分（DENS/BAL・DENS-M） |
| 6.6 実験 4 | 困難なセルでの基準の比較（C1）、K の選択（R1B v2）、密度と K 選択（DENS/BAL・DENS-M）。6.6.5 は R2-K/R3-K を実行した場合だけ |
| 6.7 実験 5 | 誤指定と切片（C2）、切片の欠落と過大選択（KSEL-C）、反復回数と C2 の再現（C2-R） |
| 7 章 | C_Q の過小選択の要因（探索的） |
| 付録 D | D.1 A2 の全表、D.2 B1、D.3 C2-R、D.4 N-SENS、D.5 C1、D.6 DENS-M、D.7 C_Q 過小選択の全表、D.8 μ_x 試験実装（MUX 系） |
| 付録 E | 制限モデル（μ = 0）の経緯。E.2 K-exp2・Laplace v2・G・H、E.3 MISSPEC-K・FAIR-X、E.4 実データ（任意）、E.5 分布族の自動選択 AF1〜AF9（任意） |
- 1〜5 章と 8 章以降の構成は、記録に無い。案 D の原本で確認する。

## 3. 正式モデルの 16 実験（目的・結果・対応章）
- 共通の条件：人工データ、n = 150（N-SENS は 75・300）、各セル 8〜10 データセット、反復回数を固定した時点の値。すべての fit が OK（失敗 0）。
- 一覧（実行時の commit・protocol・承認記録・結果・OneDrive の保存場所）：`docs/data_management/thesis_experiment_map.csv`。
- 結果の欄は、`reports/formal_r1r3_design_20261207/10_formal_synthetic_consolidation.md` §2.2・§7.1 と各実験の報告書を要約したもの（OBSERVED）。

| 実験 | 章（案 D） | 目的 | 主な結果 | 区分 |
|---|---|---|---|---|
| A1 | 6.3 | X の分布指定 × 切片 | Poisson-X を Gaussian として扱うと 4 セルすべてで RMSE(Z) が悪化（+0.023〜+0.090）。Bernoulli-X では差が検出されない。真の μ ≠ 0 で μ を 0 に固定すると +0.37・+0.17 悪化 | 事前規定の記述 |
| A2 | 6.3（全表は D.1） | Y が G/P のときの X の指定 | 同じ Y の中では A1 と同じ向き。Y の分布の間の差は検出されない | 事前規定の記述（Y 間の比較は探索的） |
| B1 | 6.4（要点、全表は D.2） | 列を加える効果 | 同じ列数で P10 < G10 < M10 < B10（RMSE）。列を増やすと改善 | 事前規定の記述 |
| C1 | 6.6（全表は D.5） | 困難なセルでの C_Q 対 C_Lap | C_Q は過小選択し、C_Lap は 30/30 正解 | 事前規定の記述 |
| C2 | 6.7 | 誤指定と切片 | 誤指定での K + 1 の過大選択は、μ なしで 40/40、正式モデルで C_Q 1/40・C_Lap 0/20 | 事前規定の記述（10 反復） |
| KSEL-C | 6.7 | 切片の欠落と過大選択（確認実験） | 過大選択：C_Q は μ なしで 27/40、μ ありで 0/40。C_Lap は 38/40 と 0/40。どちらも Holm 補正後に有意 | **確認的**。μ_x 試験実装（正式推定器と同じ計算、正式採用より前の実行） |
| B2 | 6.4 | 属性の多様さ（情報量をそろえた混合 X） | 混合と単一分布の差は −0.007〜+0.004 で、多様さの効果は検出されない。混合を全部 Gaussian として扱うと K7 で悪化（+0.004〜+0.006） | 事前に固定した読み方の規則 |
| C2-R | 付録 D.3 | 反復回数と C2 の再現 | 選択は 10・40・80 反復で変わらない | 事前規定の記述（8 データ） |
| N-SENS | 6.5（全表は D.4） | n の影響（75・300） | X を加える効果は n = 75 で +0.06〜+0.11、n = 300 で +0.006〜+0.011 | 事前規定の記述 |
| ROBUST-DIAG | 補足 | FORMAL-ROBUST の事後診断（8 fit） | — | 診断。主張の根拠にしない |
| R1A | 6.5 | 真の K と推定精度（regime I・T） | regime I で P-COR の「観測 − 予測」の傾きは 0 と区別できない（H1a 支持）。regime T では RMSE が 0.161 → 0.453 | 事前登録の仮説の判定 |
| R3 | 6.5 | 属性数 d と推定精度（mode A・B） | mode A では d とともに RMSE が下がる（K3 0.267 → 0.220）。mode B（全体の情報量一定）では 0.254〜0.264 で傾きは 0 と区別できない | 事前登録の仮説の判定 |
| R1B v2 | 6.6 | K の選択（C_Q 対 C_Lap） | 確認的な検定 (i) C_Lap 80 対 C_Q 76（Holm p = 0.25）、(ii) P-COR 76 対 P-FG 76（Holm p = 1.0）。どちらも有意でない。regime I では K_TRUE ≤ 7 で全件正解 | **確認的な検定 2 つ（どちらも有意でない）**、他は記述 |
| DENS/BAL | 6.5・6.6 | Y の密度と X-Y の情報配分 | K_TRUE 9 の P-COR で、密度 0.02 → 0.5 で RMSE が 0.535 → 0.246。C_Lap は全条件で 9/10 以上正解。C_Q は密度 0.02 で 0/30（すべて過小） | 事前規定の記述 |
| DENS-M | 6.5・6.6（全表は D.6） | 平均情報量をそろえた密度の効果 | 平均 I_Y 8 で密度 0.05（M005）の C_Q は K_TRUE 7・9 で 0/10（Y8-X2 では 5/10・2/10）。C_Lap は 10・10・9 | 事前規定の記述。McNemar は記述的 |
| Y-MISSPEC | 6.3.4 | 関係データ Y の分布の誤指定 | YM-B（二値の Y を Gaussian で当てはめる）：差 +0.0167（K3）・+0.0342（K7）、10/10 で悪化。YM-P（カウントの Y）：差は検出されない | 凍結 protocol による事前指定。ただし比較は correct arm の結果を知った後に追加 |
- 関連：C_Q の過小選択の追加解析（7 章・付録 D.7）は**探索的（事後）**。新しい fit は無く、保存された値と NPZ から計算した。

## 4. 主張できることと、その限界（`10_formal_synthetic_consolidation.md` §3 による）
**主張できること**（すべてに §3 の共通の条件を付ける）：
1. **μ_x の必要性**（KSEL-C の確認的な検定、A1・C2）：真の μ ≠ 0 で μ を 0 に固定すると、Z の推定が悪化し、K を過大に選ぶ。μ を推定するモデルではこれが起きない。
2. **X の分布の正しい指定の価値**（A1・B2・N-SENS・R1A・R3）：Poisson の属性を Gaussian として扱うと悪化する。大きさは n・K・d・情報量の配分で変わる。Bernoulli の属性では差が検出されない。
3. **異種属性の価値は「多様さ」ではなく列の情報量**（B2）。
4. **K と d の影響は情報量で整理できる**（R1A の H1a、R3 の mode A と B）。
5. **K 選択**（R1B v2 の記述、C2・C2-R、DENS/BAL・DENS-M）：方向あたりの情報量が十分なら正しい K を選ぶ。K_TRUE が大きい・Y の情報が少ないと過小選択が起き、C_Q でより多い。正式モデルでは、誤指定があっても K + 1 の過大選択は起きない。
6. **関係データ側の分布の指定**（Y-MISSPEC）：この人工データの条件では、二値の関係を Gaussian で当てはめると Z の推定誤差が大きくなる。弱いカウントの関係では差が検出されない。

**主張できないこと**（`KNOWN_ISSUES.md`「まだ主張してはいけないこと」と各報告書による）：
- 正式モデルが実データで有効（実データ実験は無い）。
- C_Lap が C_Q より有意に優れる（R1B v2 の検定 (i) は有意でない）。分布の誤指定は K 選択に影響しない（検定 (ii) は有意でなく、打ち切りにも依存する）。
- EM が収束した、推定量が一致性を持つ（反復回数は固定、KI-024）。
- BIC（Schwarz）で K を選んだ（KI-010）。分布族を自動選択できる。
- 属性は多いほどよい、または属性数は精度に影響しない（効くのは情報量の合計）。
- 結果が n・d・Y の family・密度によらない（ほとんどの条件は n = 150・Bernoulli-Y・密度 0.2）。
- Y-MISSPEC の YM-P で同等性がある（同等性の範囲を事前に定めていない）。Y-MISSPEC の差が純粋な分布族の効果である（リンク・分散関数・初期化が一緒に変わる）。
- 制限モデル（μ = 0）の過去の結果や学会予稿（0.5 系列、KI-001）を、正式モデルの結果として書く（KI-023）。元論文と同じ推定法である。
- DENS/BAL・DENS-M の差が密度だけの効果である（w・w0 も一緒に変わる）。DENS/BAL・DENS-M・R1 は同じデータを共有しており、独立した再現ではない。

## 5. 主要な数値の根拠資料
| 実験 | 一次 CSV・凍結解析 | 報告書 |
|---|---|---|
| A1・A2・B1・C1・C2 | `expfam/results/formal_main_20261207/<a1,a2,b1,c1,c2>/run/per_fit.csv`、同 `analysis/` | `reports/formal_main_20261207/01_results.md` |
| KSEL-C | `expfam/results/mu_x_ksel_confirm_20261206/analysis/summary.json`・`selection_tally.csv` | `reports/mu_x_ksel_confirm_20261206/01_confirmation_results.md` |
| B2・C2-R・N-SENS・DIAG | `expfam/results/formal_robust_20261207/<b2,c2r,ns,diag>/`、`analysis/` | `reports/formal_robust_20261207/00_integrated_report.md`・`01〜03` |
| R1A・R3・R1B v2 | `expfam/results/formal_r1r3_20261207/analysis/`（`r1a_*`・`r3_*`・`r1b2_*`） | `reports/formal_r1r3_design_20261207/06_R1A_result.md`・`08_R3_result.md`・`09_R1B_v2_result.md` |
| DENS/BAL | `expfam/results/formal_dens_bal_20261212/analysis/` | `reports/formal_density_balance_design_20261212/03_result.md` |
| C_Q 過小選択（探索的） | `expfam/results/formal_dens_bal_20261212/analysis/`・`formal_dens_m_k_20261214/analysis/cq_boundary*.csv` | `reports/formal_density_balance_design_20261212/04_cq_underselection_analysis.md` |
| DENS-M | `expfam/results/formal_dens_m_k_20261214/analysis/k_selection_tally.csv`・`k_comparisons.csv` | `reports/formal_density_balance_design_20261212/06_dens_m_k_result.md` |
| Y-MISSPEC | `expfam/results/formal_y_misspec_20261216/analysis/contrasts.csv` | `reports/formal_y_misspec_run_20261217/09_FINAL_REPORT.md`・`07_THESIS_ADOPTION_RECOMMENDATION.md` |
| 全体のまとめ | — | `reports/formal_r1r3_design_20261207/10_formal_synthetic_consolidation.md`（§2・§3・§7） |
- 数値を引用するときは、実装の系列（lineage E、正式モデル）を必ず付け、制限モデルの結果と同じ表に混ぜない（KI-002・KI-023）。

## 6. 執筆時の表現上の注意点（2026-12-16 のレビューの指摘を含む）
### 6.1 R1A：「精度は一定」と書かない
- 一次データ：`expfam/results/formal_r1r3_20261207/analysis/r1a_k_trend.csv`。
  - regime I でも、RMSE の K への傾きはすべての arm で正で、95% 区間が 0 を含まない（M-COR 0.00194 [0.00085, 0.00303]、YO 0.00385 [0.00284, 0.00487]。切片は約 0.25）。
  - 「観測 − 予測」の傾きは、M-COR・M-FG・P-COR では 0 を含み、P-FG・YO では含まない。
- 書き方の例（判断は研究者）：「regime I では、K が 1 増えるごとに RMSE は約 0.002〜0.004 増えた（切片 0.25 に対して小さい）。方向あたりの情報量から予測される値との差は、P-COR では 0 と区別できなかった」。
  regime T（RMSE 0.161 → 0.453）とは区別して書く。

### 6.2 DENS-M：McNemar 検定を密度の効果の根拠にしない
- 凍結解析で「exact McNemar (descriptive)」と定義されている（`k_comparisons.csv` の列 `test`）。各セルは 10 組の対応しかない。
  例：M005-X2 対 Y8-X2、K_TRUE 7、C_Q、40 反復では、正答がそれぞれ 0/10 と 5/10、片方だけ正解の組は 0 対 5 で、p = 0.0625。
- 正答数の表（`k_selection_tally.csv`）と Wilson 区間を主にし、McNemar は記述的な補足として書く。検出力がほとんど無いことを注記する。
  M005 と Y8 の差には、密度のほかに w・w0 の違いも含まれる。

### 6.3 Y-MISSPEC：13.1% と 13.2% の定義を区別する
- **13.1%**（13.1387397%）は、平均 RMSE の比（ratio of means）。**13.2%**（13.1646717%）は、データセットごとの相対変化の平均（mean of ratios）。K = 3 では 6.5407317% と 6.5444285%。
- 凍結解析の主要指標は差（mean_delta、K7 で +0.0342 [+0.0296, +0.0388]）。比は補足。本文で使う定義を 1 つに決め、定義を明記する。
- 方法の節に、次を書く：correct arm（A2・R1A）の結果を知った後に追加した比較であること。初回は MemoryError で中断し、研究者の承認で一度だけ再実行したこと（`expfam/results/formal_y_misspec_20261216/PROTOCOL_DEVIATION_20261217_MEMORYERROR.md`）。
- YM-P で差が検出されなかったことを、同じ重みで書く。同等性は主張しない。

### 6.4 KSEL-C：p 値の表記
- 一次データ：`expfam/results/mu_x_ksel_confirm_20261206/analysis/summary.json` の `confirmatory`。
  - C_Q：過大選択が μ なし（arm A）でだけ起きた組は 27、μ あり（arm B）でだけ起きた組は 0。片側の正確検定で p = 7.45 × 10⁻⁹、Holm 補正後も 7.45 × 10⁻⁹。
  - C_Lap：38 対 0。p = 3.64 × 10⁻¹²、Holm 補正後は 7.28 × 10⁻¹²。
- 「片側」「正確検定」「Holm 補正（2 つの基準）」を明記し、組の数（27 対 0、38 対 0）を p 値と一緒に書く。有効数字は 2〜3 桁にそろえ、「p = 0」や「p < 0.05」だけの表記にしない。
- KSEL-C は μ_x 試験実装（正式推定器と同じ計算）で、正式採用（2026-12-07）より前の実行であることを、表か脚注で示す。

### 6.5 そのほか
- 制限モデル（μ = 0）と正式モデルの結果を、同じ表・図に混ぜない（KI-023）。学会予稿の数値は 0.5 系列（KI-001）。
- `calc_bic_dual`・C_Q を「Schwarz BIC」と呼ばない（KI-010）。
- 収束を主張しない（固定 40 反復、Adam の M-step では Q の単調増加が保証されない、KI-024）。
- 1/2 係数：原論文の印刷された式には 1/2 があり、本研究の採用式（extra 1/2 なし）との差は独立な再導出にもとづく（`AGENTS.md` §2）。
- C_Q の過小選択の追加解析は探索的で、82 件を独立とみなさない。
- 確認的な検定（KSEL-C、R1B v2 の (i)・(ii)）と、事前規定の記述的な比較と、事後の探索的な解析を、本文で区別する。

## 7. 保留中の追加実験
- **R2-K/R3-K**（n・d と K 選択）：**未実行・保留**。指導教員との相談の後に実行するか決める。研究用の fit は 0 件で、修論への採用は未定。本文 6.6.5 は、実行した場合だけ書く。
  - 設計（#205、main）：`reports/formal_r2k_r3k_design_20261211/01_design.md`。protocol v1〜v3 は未実行のまま置き換えた。protocol v4（`expfam/results/formal_r2k_r3k_20261211/protocol_v4/`）は #209 で main に入っている。
  - v4 の承認記録、技術パイロット（P0・P1、研究結果ではない）、実行前監査：Draft PR #210（保留）。
- **正式モデルの実データ実験**：未実施（候補は `10_formal_synthetic_consolidation.md` §5、いずれも新しい protocol と承認が必要）。
- **付録 E の候補**：#204（E.4 CORA-SH1 ほか・E.5 AF1〜AF8）と #182（E.5 AF9）は**保留**。これらの実行時の commit は main に無く、PR のブランチにある（ブランチは削除しない）。使うかどうかは研究者が判断する。
- 新しい実験・再学習は、研究者の承認なしに始めない（`AGENTS.md` §6 の Human Gate）。

## 8. GitHub と OneDrive の参照方法
- GitHub（public）：`H-T-0726/expfam-lsm-attributed-relational-data`。タグ `thesis-v1-research-base-20261218` で研究基盤を参照する（`git checkout thesis-v1-research-base-20261218`）。
- 対応表：`docs/data_management/thesis_experiment_map.csv`（実験 ↔ 章・節・commit・protocol・承認記録・結果・OneDrive）と `experiment_storage_map.csv`（commit ↔ OneDrive の保存場所）。
- 統合の記録：`docs/data_management/integration_record_20261218.md`。データ管理の方針と復元手順：`docs/data_management/README.md`、`backup_manifests/<アーカイブ>/README_RESTORE.md`。
- OneDrive（研究者の個人用、非共有）：`OneDrive/research_backups/` に 3 つのアーカイブがある。
  - `formal_model_backup_20261217`（正式モデル）、`legacy_model_backup_20261217`（正式モデル以外）、`artifacts_backup_20261217`（正式モデル以外、`kennkyu_artifacts`）。
  - NPZ・ログは Git の外にあり、ここにしか写しが無い（原本は `D:/tento/kennkyu-*` の各 worktree）。照合は `python <アーカイブ>/tools/verify_backup.py <アーカイブ>`。
- 本文の数値は Git の中の CSV で足りる。NPZ が必要なのは、再計算や、C_Q 過小選択の YO 部分のような追加の検証のときだけ。

## 9. 既知の問題（執筆に関係するもの）
- pytest の既存の失敗 8 件、順序依存、CRLF に依存する SHA の照合：`KNOWN_ISSUES.md` KI-026。研究結果には影響しない。改善計画は `docs/thesis_handoff/REPRODUCIBILITY_IMPROVEMENT_PLAN_20261218.md`（未実施、執筆と並行して対応する予定）。
- 修論計画資料と LaTeX は未保存（§0）。研究者が別セッションの終了を確認した後に、GitHub と OneDrive に保存する予定。
