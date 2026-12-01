# 01 K 選択研究の証拠一覧（2026-12-01 時点）

- 種類：INVENTORY。数値は各実験の一次 CSV・報告書から転記し、K-exp2 系の主要な数（失敗件数・INCOMPLETE）は本監査の Part A で再集計して一致を確認した（`03` §1.1）。それ以外の数値は既存の独立集計・監査に依拠し、本監査では再計算していない。
- **統合状態の区別**（`AGENTS.md` §3：未マージの結果を main 採用済みとして扱わない）：
  - **main**：`origin/main` = `1b5030b`（2026-11-06 に #150〜#154 で統合）
  - **未マージ**：Draft PR または PR のない作業ブランチ
- **Phase 9 系（2026-09、n = 75、d = 12、G3/B6/P3、K_TRUE ≤ 4）と、2026-11〜12 の K-exp2 系（n = 150、d = 15、K_TRUE ≤ 9）は条件が違う。数を並べて比べない。**
- 全実験が lineage E（prototype）。本文採用は NOT_DECIDED_BY_HUMAN。C_Q は ICL 型で Schwarz BIC ではない。C_Lap は厳密な周辺尤度ではない。
- 「正解」は生成時の K（K_TRUE）との一致。最小次元 K* との一致ではない。

## 1. 一覧

### 1.1 理論・監査（fit なし）

| ID・Issue/PR | 目的 | 主な結論 | 未解決 | 根拠 | 状態 |
|---|---|---|---|---|---|
| Phase 7a（#35） | K 選択・識別・Q 型基準の理論監査 | `calc_bic_dual` は Schwarz BIC ではない（KI-010） | 一致性 | `reports/k_selection_theory/k_selection_theory_audit_20260822.md` | 完了（main） |
| 真の K の識別（§17） | K_TRUE と K* の関係 | Poisson-X（P1）・Gaussian-Y（P2）で K* = K_TRUE。Bernoulli-Y・Gaussian-X は未証明 | U2・U5、Anderson–Rubin 条件外の K | `RESEARCH_MASTER.md` §17.2〜17.4 | 完了（main） |
| Phase 9A/9F（#72・#84） | C_Q の分解 | P_Z = nK(1+ln 2π)、C_Q ≈ BIC_ELBO + 2H（ICL と同型） | — | `cq_theoretical_clarification_20260927.md` | 完了（main） |
| Phase 9G/9H（#86・#88） | C_Lap の設計と実装 | 同時 mode・完全 Hessian の Laplace + d_K ln N。勾配・Hessian は有限差分と ~10⁻⁹ で一致 | 近似誤差 | `laplace_evaluator_zero_em_verification_20260928.md` | 完了（main） |
| Phase 9J（#92） | Laplace 誤差の重点サンプリング診断 | 重みが退化し、誤差は評価できなかった | Z9-U7 | §19 | 完了（main、結論は UNRESOLVED） |
| Phase 9L（#96） | θ 罰則と有効標本数 | **RETAIN_N_EQ_n_QUALIFIED**：K 依存は F だけ、情報は Θ(n) | O(1) 定数、導関数レベルの近似 | Issue #96 の closing comment（merge `0e5b8ae`） | 完了（main） |
| Phase 9M・9N・9O・9R（#98・#100・#102・#108） | 保存 θ̂ の ℓ_Lap に対する停留性と局所最適化 | θ̂ は ℓ_Lap の停留点ではない。1 ステップの改善は最大 2.81（基準の単位）で順位の入れ替わり 0/20。多段の最適化は INCONCLUSIVE だが、**改善は 5/5 組で大きい K の側に多く積み上がった**（9R）。導関数が得られない終点は、正定値の near-threshold NOT_STATIONARY 型（9O） | Z9-U2 | 各 Issue の closing comment | 完了（main） |
| PR #163 | Eq.(26)・C_Q・ELBO・Laplace の導出と候補比較 | Eq.(26) は条件付き尤度で Z の評価点は不明。C_Q* = C_marg + 2H(π)。新しい BIC の必要性は示せない | 一致性 | `reports/k_selection_theory/bic_theory_candidate_assessment_20261108/` | **未マージ（Draft）** |
| K-exp2 生成器監査 | 生成器が canonical か、K* = K_TRUE か | historical 生成器は不適。canonical-clean-v1 を採用。Poisson-Y は w ≤ 0.208 | Gaussian-X の K = 9 の識別 | `reports/k_selection_exp2_generalization/mathematical_validity.md` | **未マージ** |
| **本監査** | パラメータ数・C_Q・C_Lap・失敗・誤選択 | `02`・`03` | `02` §6、`03` §6 | 本ディレクトリ | **未マージ（作業ブランチ）** |

### 1.2 Phase 7〜8（held-out、K_TRUE 可変の旧系）

| ID | 目的 | 条件 | 規模 | 基準 | 結果 | 状態 |
|---|---|---|---|---|---|---|
| Phase 7e（#43） | held-out による K 選択 pilot | 旧条件 | — | held-out score | `RESEARCH_MASTER.md` §14 の範囲 | 完了（main） |
| Phase 8b（#47〜#59） | K_TRUE を変えた held-out の頑健性 | historical 生成器 | 336 fit | held-out | §16。historical 生成器の問題（KI-021）があり、本研究の主結果には使わない | 完了（main） |

### 1.3 clean 生成器での C_Q・C_Lap（2026-09〜11、main）

| ID・Issue | 目的 | X/Y | 条件（n、d、K_TRUE、候補 K、L、反復） | 規模 | 基準 | 結果 | 状態 |
|---|---|---|---|---|---|---|---|
| clean n-sweep（§17.5） | n による K 回復 | P/B | n 50〜150、d 15、K_TRUE 1/3/5、K 1..7、L 5、8 反復 | 896 fit | S1 held-out、S2 = C_Q、S3 条件付き | K_TRUE = 5：C_Q 0/8 → 0 → 1 → 7/8。S3 は 61/64 が過大 | 完了（main） |
| Phase 9I〜9Y（#90〜#124） | C_Lap vs C_Q（n = 75、d = 12） | G3/B6/P3 / B | n 75、K_TRUE 1〜4、MCEM 8 反復 | 各 3〜20 データ | C_Q、C_Lap | 9K：C_Lap 19/20、C_Q 14/20。9X（K_TRUE 1〜4）：C_Lap 10/10/10/8、C_Q 10/9/7/1、過大 0 | 完了（main、§19） |
| EMC（§20、#150・#151） | 8 → 40 反復の感度と C_Lap の再評価 | P/B | n 50〜150、K_TRUE 5、L 5 | 448 fit | C_Q、C_Lap | C_Q の過小選択は 40 反復でも持続。n = 100 で C_Lap 8/8 | 完了（main） |
| d-sweep（§21、#152） | 属性列数 d | P/B | n 75、d 15/30/60、K_TRUE 5 | 224 fit | C_Q、C_Lap | C_Q 0 → 3 → 5/8、C_Lap 3/3/6 | 完了（main） |
| R1/R2（§22、#153） | L・反復と n×d | P/B | L 5/10、8/16 反復、n 50〜150、d 15/30 | 336 + 336 fit | C_Q、C_Lap | 傾向は推定条件で頑健。d = 30 で C_Q 0 → 3 → 4 → 8/8 | 完了（main） |
| #128（A1・B） | 同じ fit での基準比較 | P/B、G/B | — | — | C_Q、C_Lap、C_cond | A1 は EMC・R2 に統合。B（原論文型生成器）は #165 で実施 | Issue open |

### 1.4 2026-11 の原因分析（未マージの Draft PR 群、n = 75 中心）

| PR | 目的 | 規模 | 主な結果 | 状態 |
|---|---|---|---|---|
| #155 | 過小選択の原因、信号強度の統制実験 | 新規 448 fit | n = 75 で F・w を強めると C_Q の 4→5 の余裕が増える（A 0/8、D 3/8）。n = 150 で 7/8 | Draft |
| #156 | 64 反復での安定性 | 128 fit × 64 反復 | 効果は維持。安定性規則を満たす fit は 0/128 | Draft |
| #157 | MCEM の推定変動と MC 誤差の分離、L パイロット | 再解析 128 + L 20/50 の 32 | 反復ごとの変化は MC 雑音と同程度（1/√L）。L 5 → 50 で選択は不変 | Draft |
| #159 | Q_Z（P_Z）の役割 | 既存 3,076 状態 | Q_Z を除くと全件過大選択 | Draft |
| #160・#161・#162 | 原論文モデルとの同値性、旧推定器との比較 | 659 + 112 fit | モデルは同値、実装は非同値（1/2、KI-001）。n = 150・全ペアで C_Q 8/8。Laplace IS は 45/48 で退化 | Draft |
| #164 | C_Q・C_Lap・C_ELBO の統制比較 | 既存 448 + 新規 448 fit | C_Lap と C_ELBO の選択は 27/27・28/30 で一致。余裕の差は 2ΔH にほぼ対応 | Draft |
| #165 | 原論文 Fig.3 に近い条件 | 500 fit | C_Q 29/50、C_Lap 24/44、誤りはすべて K_GEN+1 への過大 | Draft |

### 1.5 K-exp2 系（2026-11-25〜12-01、未マージ。branch `experiment/k-selection-exp2-generalization-20261125` とその上の PR #183）

| 実験 | 目的 | X/Y | 条件 | 規模 | 基準 | 結果 | 未解決 | 根拠 | 状態 |
|---|---|---|---|---|---|---|---|---|---|
| **K-exp2 本実験** | 元論文 Exp.2 に対応する条件での一般化 | O=G/B、A=P/B、B=G/P、C=B/G | n 150、d 15、K_TRUE 1/3/5/7/9、K 1..10、L 10、10 反復、2 初期値、regime a（方向ごとの信号固定）・b（全体の信号固定） | 8,000 fit（400 データ） | C_Q | **regime a：20 セルすべて 10/10**。regime b：17 セルが 10/10、A-b-7 1/10、A-b-9 0/10、B-b-9 5/10。**過大選択 0/400** | 系列間の差の原因 | `results_report.md`、`main/per_fit.csv`、`analysis/` | 完了（未マージ） |
| 収束感度 | 10/20/40 反復 | B-b-9、O-b-9、A-b-9 | 40 反復、checkpoint 10/20/40 | 600 fit | C_Q | B-b-9 5 → 8 → 7、O-b-9 10/10/10、A-b-9 0/0/0 | 収束の証明 | `convergence_sensitivity_results.md` | 完了（未マージ） |
| C_Q vs C_Lap | 同じ θ̂ で基準だけを変える | O・A・B（C は評価器が非対応） | main10 + conv40 | 6,600 評価 | C_Q、C_Lap | A-b-9：C_Q 0 → C_Lap 6/10。A-b-7：1 → 10/10。B-b-9：5 → 10/10。C_Lap の完了データで過大 0。INCOMPLETE 47/300 + 3/30 | INCOMPLETE、近似誤差 | `clap_comparison_results.md` | 完了（未マージ、探索的） |
| 追加 A（開始点） | Z_last vs Z_mean | 4 セル | — | 1,400 評価 | C_Lap | 両方完了したデータで選択は 59/59 一致 | mode の一意性 | `followup_abc_results_20261126.md` | 完了（未マージ） |
| 追加 B（反復上限） | max_iter 200 → 400 | 失敗 57 件 | — | 57 評価 | C_Lap | 52 件中 6 件だけ収束。INCOMPLETE 47 → 44 | 非停留の原因 | 同上 | 完了（未マージ） |
| **混合 X・regime b**（追加 C） | 複数分布 X での高次元 K | G5/B5/P5 / B | n 150、d 15、K_TRUE 5/7/9、K 1..10、L 10、10 反復 | 600 fit | C_Q、C_Lap | C_Q 10/6/0、C_Lap 6（INC 4）/10/9（残り 1 件は K = 8）。過大 0 | 混合 X の K 識別 | 同上 | 完了（未マージ） |
| **混合 X・regime a** | 同、方向ごとの信号固定 | 同上 | 同上 | 600 fit | C_Q、C_Lap | C_Q 10/10/10、C_Lap 8（INC 2）/10/10。regime b との対応比較で C_Q は「a だけ正解」14 対、逆は 0 | 要因の分離 | `mixedx_regime_a_results_20261201.md` | 完了（**PR #183**） |
| two-gaps Exp B | Gaussian-X と Poisson-X の差は情報量で説明できるか | G01 / GM（trace を Poisson にそろえた Gaussian）/ P、Y = B | K_TRUE 9、regime b 型 | 600 fit | C_Q、C_Lap | C_Q：G01 10/10、GM 0/10、P 0/10。C_Lap：9（INC 1）/8/9（INC 1） | trace 以外の情報の違い | `expfam/results/k_selection/two_gaps_20261127/results_report.md`（branch `experiment/k-exp2-two-gaps-20261127` 系） | 完了（未マージ） |

### 1.6 その他の関連（K 選択が主題ではないもの）

| ID | 内容 | 状態 |
|---|---|---|
| canonical Gaussian-Y の K 回復（2026-09-07） | Gaussian-Y の C_Q による K 回復と w の感度 | 未マージ（branch `experiment/canonical-gaussian-y-k-recovery-20260907`）。本監査では内容を検証していない |
| 列ごと混合 X の K 選択（2026-09-07） | per-column 系列での K 選択 | 未マージ。本監査では内容を検証していない |
| Phase 9D（#75） | 分布族 + K の同時選択 | 完了（main）。family は K によらず 180/180 で Bernoulli |
| PR #180・#181 | 追加実験計画（P0-1 MIX-K-INFO、P0-2 MISSPEC-K）と P0-2 の実装 | 未実行（Human Gate 待ち） |
| Issue #142 | E2：L と iterate averaging | open。E2a のみ実施（PR #146、main） |

## 2. 分類：実験済み・未実施・未解決

### 2.1 既存実験で十分に答えが出ていること（追加の実験は不要）

| 問い | 答え | 根拠 |
|---|---|---|
| 分布によってパラメータ数は違うか、それは K 選択に影響するか | 違うが、family を固定した K 選択には影響しない | `02` §1（0/390・0/334 で確認） |
| C_Q はなぜ過小選択するか | 潜在変数の事後エントロピー（2H）を含み、方向ごとの情報が少ないとそれが改善を上回る | `02` §3.3〜3.4、#163、§20〜22、two-gaps Exp B |
| 方向ごとの信号を固定した設計で、4 つの family の組合せと混合 X で K_TRUE ≤ 9 を選べるか | この条件（n 150、d 15）では C_Q・C_Lap とも選べた | K-exp2 regime a、混合 X regime a |
| C_Q の過小選択は MCEM の反復不足か | B-b-9 は一部そう、A-b-9 は 40 反復でも解消しない | 収束感度、EMC、PR #156・#157 |
| C_Lap の結果は mode の開始点に依存するか | 完了したデータでは依存しない（59/59） | 追加 A |
| 原論文型の条件付き尤度に戻せば解決するか | しない（過大選択する） | §17.5 S3、#159、#165 |

### 2.2 部分的に答えが出ていること

| 問い | 分かっていること | 足りないこと |
|---|---|---|
| C_Lap の INCOMPLETE は結論を変えるか | 停滞型（21 データ）は値に影響しない（事後の感度分析で 21/21 正解）。注目セルの結論は変わらない | 鞍点型の 35 データで過大選択が隠れていないか |
| family の差は何によるか | two-gaps Exp B で X の情報量（trace）と整合 | trace 以外（方向ごと・ノードごとの情報）の寄与 |
| C_Lap でも残る過小選択の原因 | 罰則 1 段分と同程度の境界の問題。θ̂ の反復と開始点は原因ではない | Laplace 近似の誤差、罰則の定数 |

### 2.3 未実施・未解決

| 問い | 状態 |
|---|---|
| Gaussian-Y（系列 C）の C_Lap | 評価器が非対応（実装の注意点は `02` §5.1） |
| Laplace 近似の誤差 | 重点サンプリングは退化（9J、#160）。別の方法が必要 |
| 一致性・漸近 | 未着手（理論） |
| 実データでの K の妥当性 | 人工データの K 選択の基準は実データに適用していない（CORA では K = 6 を固定して使用） |
| n・d・family 構成の一般性（K-exp2 の条件） | n = 150・d = 15 の 1 条件だけ |
