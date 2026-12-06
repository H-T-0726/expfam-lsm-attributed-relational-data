# μ_x（属性切片）付きモデル：小規模比較・再現・異種複数属性実験 結果報告（2026-12-05）

- 系列：**系列 E（masked + consistent numerics）prototype**。列ごと family（per-column）も prototype。**本文採用不可（Human Gate 未通過）**。
- 作業ブランチ `experiment/mu-x-intercept-20261204`（main 未統合）。数値はすべて synthetic データ・exploratory。
- 一次データ：`expfam/results/mu_x_intercept_20261204/{mux,mux_r2,mux_het}/run/{per_fit,heldout}.csv`、state NPZ、runinfo。
  独立解析：`expfam/results/mu_x_intercept_20261204/combined_analysis/`（`tools/research_audit/analyze_mux_all.py`）。
- ラベル：FACT（一次資料で確認）/ DERIVED（数式的導出）/ OBSERVED（実験結果）/ INTERPRETATION / HYPOTHESIS。
- **訂正履歴（2026-12-05、レビュー後）**：
  - §3.3：Bernoulli の μ̂ の偏りの向きを訂正した（0 側ではなく、極端な側）。
  - §3.1：K 別の t 区間を追記した。
  - §2：判定ラベルを正した派生 CSV を追記した。
  - 他の数値は変更していない。

## 0. 目的と位置づけ

原論文（Mikawa et al. 2024）の X 側モデルにある属性切片 μ_x を、系列 E に試験的に戻したときの効果を、指導教員との相談材料として示す。
新規性の主張ではない。既存の FAIR-X・MISSPEC-K・K 選択・自動選択の結果は変更していない（§6）。

モデル（試験実装 `expfam/src/experimental/model_dual_expfam_intercept.py`）：

```
z_i ~ N(0, I_K)
x_ic ~ ExpFam_c( η_ic = μ_c + f_c^T z_i )          （従来の系列 E は μ_c = 0）
y_ij ~ Bernoulli( sigmoid(w_0 + w z_i^T z_j) )      i < j
```

## 1. 実行の記録（FACT）

| Phase | 内容 | protocol SHA-256 | fit | 状態 |
|---|---|---|---|---|
| pilot | 5 反復の技術確認（G/B/P 計算・初期化・同一データ・漏洩・NaN・Q 記録） | — | 12 | 全 OK、漏洩なし（test Y を反転しても Z・F・Σ・μ・w0・w がビット一致） |
| 1 MUX | PB・BB × K_TRUE 3/7 × 5 データ × arm A/B/C/D/R × 2 初期値、held-out B/D | `1c8831f4…48a9` | 240 | 240/240 OK |
| 2 MUX-R2 | Phase 1 と同一設計・新 seed（Phase 1 解析前に凍結） | `aa04884f…07c5` | 240 | 240/240 OK |
| 3 MUX-HET | B×5・P×5・G×5 の異種属性、K_TRUE 3/7 × 5 データ、M1〜M4 × 2 初期値、held-out M1/M3 | `27a2db15…d709` | 100 | 100/100 OK |
| 計 | | | **592**（実験 580 ＋ pilot 12） | 上限 580 / 600 以内 |

- 共通条件：n = 150、d = 15、Y は Bernoulli（密度 ≈ 0.20）、K = K_TRUE、40 反復、L = 10、`failure_policy=fail_fast`、
  retry・置換・seed rescue 0。held-out は Y ペアの 20%（init 0）。
- data seed 系列は MUX `20_261_206_000`、R2 `20_261_208_000`、HET `20_261_209_000`。V3・FAIR-X・MISSPEC-K と重ならないことを test で確認した（FAIR-X PB の K-exp2 データ再利用は設計どおり）。
- 実行時はすべて git clean（runinfo の `git_dirty` 空）。protocol SHA は承認記録 `APPROVED_BY_RESEARCHER.txt` と一致した。

## 2. 技術的妥当性（Phase 4・5）

**完全性・来歴**（OBSERVED、`combined_analysis/integrity.json`）
- P1・P2・P3 とも次の問題は 0 件：
  - manifest に対する欠損・余分・重複
  - seed の不一致
  - データ hash の不一致（preflight と比較。再生成データも一致）
  - state NPZ の sha 不一致
  - code hash の不一致
- held-out mask はすべて train と disjoint で、n_test は CSV と一致した。
- 主要指標を NPZ から独立に再計算した（scipy の Procrustes と logsumexp の log score、580 fit）。CSV との最大差は 3.3e-16。
- `git diff origin/main` は追加 48 ファイルのみ（変更・削除 0）。既存の正式モデル・凍結 artifact は変更していない。

**数値・最適化**（OBSERVED）

| 項目 | P1 | P2 | P3 |
|---|---|---|---|
| 失敗・NaN/Inf | 0 | 0 | 0 |
| M-step の Q 減少 | 0 | 0 | **1**（MHM-KT3-r0-M4-t0、Y のみの arm、反復 25、相対 1.6e-8） |
| 最終反復の相対 Q 変化（中央値 / 最大） | 7.4e-4 / 6.3e-3 | 8.4e-4 / 4.1e-3 | 6.1e-4 / 3.1e-3 |
| Adam M-step と BFGS 最適の Q_X 差（arm B・M1、中央値 / 最大、nat） | 0.007 / 0.042 | 0.005 / 0.021 | 0.006 / 0.010 |

- P3 の Q 減少 1 件は最適化の丸め程度の大きさで、除外していない。
- **40 反復は収束と同じではない（OBSERVED）。** 最終反復の相対 Q 変化は 0 になっていない。
  RMSE の最終反復値（`rmse_c_last`）と MC 平均（`rmse_c_mean`）にも差がある。いずれも「40 反復時点の比較」である。
- 反復ごとの勾配ログは保存していない（FACT）。代わりに最終状態での事後勾配を使った（`mstep_posthoc_diagnostics.csv`）：
  - node ごとの最大勾配は BB で ~1e-3、PB で ~1e-2。
  - P1/P2 の NPZ には Q 履歴がなく、CSV の要約列だけがある。P3 の NPZ には `q_after`・`q_before` がある。
- Poisson の切り捨て：生成器の λ_max = 1e6 は打ち切りではなく停止条件である。真の rate の最大は 318（P2）で、上限に達したセルは 0（FACT/OBSERVED）。
  正しい family の arm の推定 η の最大は ~5–7 で、数値エラーはなかった。
- 実装検証（前タスクで実施し、本タスクで test 37 件を再実行して全 pass）：
  - μ = 0 のとき、親クラスとビット一致した（V0、FAIR-X 4 fit も一致）。
  - E-step の勾配・精度、Laplace の勾配・Hessian、Q_X の (μ, F) 勾配が数値微分と一致した（V1）。
  - Gaussian の閉形式解と Adam による Q_X の増加を確認した（V2）。
- **観測された異常 1 件**（OBSERVED）：MRM-PB-KT7-r3-C-t0（arm C、Gaussian 生 X・μ なし）。
  - 状態：Z の 1 次元の SD が 0.15 に縮み、F の行ノルムが最大 1e4 に膨らんだ（F と Z のスケールのずれ）。
  - 影響：status は OK で、RMSE は 0.445（同じデータの t1 は 0.426）。
  - 比較対象外の arm なので、主比較 B vs D には関係しない。除外していない。
- 凍結 runner `run_mux_comparison.py` の `reading()` 列には欠陥がある（FACT）：
  - RMSE 系の比較で「どちらが良いか」のラベルが逆になる。数値と CI は正しい。
  - code hash を凍結しているため修正していない。本報告の判定は `analyze_mux_all.py` と `run_mux_het.py` の正しいラベルを使う。
  - **〔追記 2026-12-05〕** 凍結 CSV は変更せず、ラベルだけを正した派生 CSV を作った：
    - 派生 CSV：`mux/analysis_derived/paired_summary_reading_corrected.csv`、`mux_r2/analysis_derived/paired_summary_reading_corrected.csv`
    - 生成スクリプト：`tools/research_audit/derive_mux_reading_corrected.py`（凍結 runner を import しない）
    - 対応：派生 CSV の各行は、元 CSV の行に 1 対 1 で対応する。追加した列は `frozen_reading`、`corrected_reading`、`label_changed`、`t_lo`、`t_hi`、`reading_t`。
    - 数値：一次 CSV から独立に再計算し、元 CSV の全数値列（bootstrap CI を含む）と差 0 で一致した（`verification.json`）。
    - 変更されたラベル：P1 は 114 行中 74 行、P2 は 114 行中 67 行。すべて RMSE 系の行で、held-out の log score の行（高いほど良い）は変更 0。

## 3. 単一属性 family の比較（Phase 1・2）

主指標：中心化 Procrustes RMSE(Z)。2 初期値を平均した、データセットごとの値。差は「第 1 arm − 第 2 arm」で、正なら第 2 arm が良い。
95% CI はデータセット単位の bootstrap（B = 10000）で、初期値を独立なサンプルとして数えていない。

arm：

| arm | X family | μ | X の前処理 |
|---|---|---|---|
| A | 正しい family | 0 固定 | なし |
| B | 正しい family | 推定（提案） | なし |
| C | Gaussian | 0 固定 | 生の X |
| D | Gaussian | 推定 | 生の X |
| R | Gaussian | 0 固定 | 列標準化（FAIR-X の GS 相当） |

### 3.1 主比較 D − B（OBSERVED）

| 系列 | K_TRUE | P1：平均差（CI）・B が良い数 | P2：平均差（CI）・B が良い数 | P1+P2（10 データ） 平均・中央値・比 D/B・CI |
|---|---|---|---|---|
| PB | 3 | +0.040（0.020, 0.060）5/5 | +0.097（0.064, 0.138）5/5 | +0.069・0.064・1.31・（0.044, 0.097）10/10 |
| PB | 7 | +0.090（0.072, 0.108）5/5 | +0.115（0.084, 0.161）5/5 | +0.103・0.096・1.44・（0.083, 0.129）10/10 |
| PB | pooled | +0.065（0.045, 0.086）10/10 | +0.106（0.081, 0.137）10/10 | **+0.086・0.079・1.38・（0.067, 0.106）20/20** |
| BB | 3 | +0.002（0.000, 0.005）4/5 | −0.002（−0.006, 0.001）2/5 | +0.000・0.001・1.00・（−0.003, 0.003）6/10 |
| BB | 7 | +0.002（−0.002, 0.007）2/5 | +0.000（−0.004, 0.004）3/5 | +0.001・0.000・1.00・（−0.002, 0.004）5/10 |
| BB | pooled | +0.002（−0.000, 0.005）6/10 | −0.001（−0.004, 0.002）5/10 | **+0.001・0.000・1.00・（−0.001, 0.003）11/20** |

- **P1 と P2 は全セルで同じ方向になった。** 該当セル：PB は B が良い、BB は明確な差なし。
  BB K3 の P1 だけは CI 下限がわずかに 0 を超えたが、P2 と合わせると差はない。
- held-out Y の log score（B − D、正なら B が良い）：
  - PB pooled：+0.0132（0.0094, 0.0172）で、20/20 データで B が良い。K3 は +0.0052、K7 は +0.0213。
  - BB pooled：−0.0000（−0.0014, 0.0014）。
- BB の D − B（平均 0.0006）は、同じ arm の初期値間のばらつき（|t0 − t1| の平均 ≈ 0.005）より小さい。
- **〔追記 2026-12-05〕K 別（n = 5）の区間について**
  - 5 データの percentile bootstrap は区間が狭く出やすい。そこで、データセット単位の 95% t 区間を併記した派生 CSV を作った
    （`combined_analysis_derived/contrasts_with_t_intervals.csv`）。
  - bootstrap と t 区間で判定が分かれたのは 6 行。t 区間ではいずれも「明確な差なし」になる：
    - P1 BB K3 D − B：bootstrap（0.0001, 0.0046）、t（−0.0014, 0.0061）
    - P1 BB K3 A − B：t（−0.042, 0.102）
    - P1 PB K7 R − D
    - P2 PB pooled C − A
    - P1+P2 PB K7 R − D
    - P1+P2 BB K3 A − B：t（−0.012, 0.047）
  - 上の表の P1 BB K3「4/5」は、t 区間では差なしと読む。
  - 統合 20 データ（K pooled）の判定は、t 区間でもすべて変わらない：
    - PB D − B：t（0.064, 0.107）
    - BB D − B：t（−0.002, 0.003）
  - K 別の判定と統合 20 データでの判定は区別して読むこと。

### 3.2 μ_x の効果（A − B、C − D）と副比較（OBSERVED、P1+P2）

| 比較 | PB pooled 平均（CI）・比・良い数 | BB pooled 平均（CI）・比・良い数 | 備考 |
|---|---|---|---|
| A − B（正しい family で μ なし − あり） | +0.225（0.179, 0.271）・1.99・20/20 B | +0.059（0.036, 0.082）・1.20・17/20 B | BB K3 は +0.017（0.002, 0.045）と小さい。BB K7 は +0.10 |
| C − D（Gaussian 生 X で μ なし − あり） | +0.164（0.120, 0.210）・1.52・20/20 D | +0.177（0.137, 0.218）・1.61・20/20 D | |
| R − B（標準化 Gaussian − 正しい family＋μ） | +0.084（0.065, 0.103）・1.37・20/20 B | +0.001（−0.001, 0.003） | D − B とほぼ同じ |
| R − D（標準化 − 生＋μ、ともに Gaussian） | −0.002（−0.003, −0.001）・0.99 | +0.000（−0.002, 0.002） | 実質的に同等 |
| C − A（μ なし同士の family 比較） | +0.025（0.009, 0.044）A が良い | +0.119（0.063, 0.178）A が良い | |

- K_TRUE 別では A − B が PB K3 で特に大きかった：0.541 vs 0.219（P1+P2、比 2.47）。
- パラメータの状態（OBSERVED、`state_by_arm.csv`）：
  - μ のない arm A・C は w0 を真値より低く推定する。例：P1 PB K7 A は −3.60（真値 −2.57）、P2 PB K7 A は −3.77。
  - μ のある arm B・D・R は真値に近い w0 を回復した。
  - Gaussian 生 X の arm C・D は F が大きい。PB K7 では F_fro が 20–40 で、上記の異常 1 件を除く。

### 3.3 μ̂ の回復（arm B、OBSERVED）

| 系列 | μ̂ RMSE P1 / P2 | corr(μ̂, μ) | 参考：μ = 0 としたときの RMSE |
|---|---|---|---|
| PB | 0.084 / 0.096 | 0.996 / 0.995 | 1.10 |
| BB | 0.346 / 0.262 | 0.974 / 0.978 | 1.32 |

- BB（P1）の誤差は、平均バイアスが −0.126、corr(誤差, μ) が +0.38、中心化して調整した RMSE が 0.34。Z の中心のずれでは説明できない。
- **〔訂正 2026-12-05〕** 初版で「極端な logit ほど 0 側に縮む」と書いたのは誤りで、向きが逆だった。
  - OBSERVED：まれな属性の列で、推定値が真値より極端な方向（0 から遠ざかる方向）にずれる。
    - 真の μ = −2.5 の列（1 の数は 150 件中平均約 14）の平均誤差は P1 −0.57、P2 −0.20。
    - μ = 1.0 の列の平均誤差はほぼ 0（+0.003）。
  - OBSERVED（事後の軽い計算、MCEM ではない）：真の Z を説明変数に入れたロジスティック回帰でも、近い誤差パターンが出た。
    - P1+P2 の BB arm B 全列で、誤差の相関は 0.959。
    - RMSE は、真の Z を使った場合 0.284、MCEM の μ̂ は 0.32。
    - 出力：`expfam/results/mu_x_intercept_20261204/posthoc_bernoulli_mu_oracle/`
    - スクリプト：`tools/research_audit/oracle_bernoulli_mu_check.py`
  - INTERPRETATION：まれな列でのロジスティック最尤推定の有限標本誤差が有力な説明である。ただし、原因が完全に確定したわけではない。
    MCEM 側（Z の不確実性、Adam の M-step）の寄与は小さいと見られるが、分離はしていない。
  - 初版の HYPOTHESIS「事前分布 N(0, I) による Z の縮小」は、上の観測と合わず、支持されない。

## 4. 異種複数属性（Phase 3、MUX-HET）

データ：X = [X_B（5 列）, X_P（5 列）, X_G（5 列、σ = 1）]。μ は非ゼロの固定グリッド。
- Bernoulli：−2.5 〜 1.0
- Poisson：log 0.5 〜 log 8
- Gaussian：−1 〜 3

モデル：

| モデル | X の family | μ |
|---|---|---|
| M1 | 列ごとに正しい family | 推定 |
| M2 | 列ごとに正しい family | 0 固定 |
| M3 | 全列 Gaussian（生 X） | 推定 |
| M4 | Y のみ（F = 0 固定） | — |

### 4.1 Z 回復（OBSERVED、5 データ/セル、pooled 10）

| 比較 | K3 平均（CI）・比 | K7 平均（CI）・比 | pooled 平均（CI）・比・M1 が良い数 |
|---|---|---|---|
| **M3 − M1** | +0.018（0.007, 0.029）・1.07 | +0.045（0.035, 0.056）・1.16 | **+0.032（0.020, 0.043）・1.12・10/10** |
| M2 − M1 | +0.275（0.252, 0.298）・2.11 | +0.116（0.108, 0.124）・1.42 | +0.195（0.145, 0.245）・1.74・10/10 |
| M4 − M1 | +0.026（0.015, 0.036）・1.11 | +0.042（0.035, 0.049）・1.15 | +0.034（0.026, 0.042）・1.13・10/10 |
| M3 − M2 | −0.258（M3 が良い） | −0.070（M3 が良い） | −0.164（−0.222, −0.104）0/10 |

- 平均 RMSE：M1 0.262、M3 0.294、M4 0.297、M2 0.458。
- held-out Y（M1 − M3、正なら M1 が良い）：
  - pooled：+0.0026（0.0009, 0.0045）で、8/10 データで M1 が良い。
  - K7：+0.0045（0.0017, 0.0070）。
  - K3：+0.0007（−0.0003, 0.0017）で、明確な差なし。
- 事後・記述のみ（protocol の比較ではない）：M3 − M4 は K3 で −0.009（4/5 で M3 が良い）、K7 で +0.003（3/5）。
  全列 Gaussian の X は、この設計では Y のみの場合より Z 回復をほとんど改善しなかった。
- `rmse_c_last` でも M3 − M1 は pooled +0.027（0.014, 0.039）で同じ方向（K3 は CI が 0 を含む）。
- 初期値間のばらつき（|t0 − t1| 平均）：M1 0.0035、M3 0.0054。最大は 0.012。

### 4.2 family ブロック別（OBSERVED、`mux_het/analysis/block_summary.csv`、pooled）

| 指標 | Bernoulli ブロック | Poisson ブロック | Gaussian ブロック |
|---|---|---|---|
| M1 μ̂ RMSE | 0.347 | 0.072 | 0.081 |
| M3 μ̂ RMSE | （尺度が異なり比較不可） | （同左） | 0.081 |
| M1 F RMSE（回転後） | 0.260 | 0.070 | 0.081 |
| M3 F RMSE | 0.347 | 2.29 | 0.082 |
| M2 F RMSE | 0.78 | 0.51 | 0.75 |

- M3 の B・P ブロックの F は、生の X の尺度で Gaussian の平均に対応する。真の canonical な F とは意味が異なるので、誤差の大きさを優劣として読まない。
- Gaussian ブロックは M1 と M3 で同じ尤度になるため、μ̂ と F の回復も同等だった（0.081 vs 0.081）。
- DERIVED（真のパラメータでの X の Fisher 情報の割合、preflight）：

  | K_TRUE | Poisson | Gaussian | Bernoulli |
  |---|---|---|---|
  | 3 | 0.48–0.77 | 0.20–0.44 | 0.03–0.09 |
  | 7 | 0.78–0.89 | 0.09–0.19 | 0.02–0.03 |

  Poisson ブロックが Z の情報の大半を占める設計だった（Poisson の最大カウントは 27–243）。
- ブロックを除いた ablation は実施していない。**各 family が Z にどれだけ寄与したかは直接測っていない**（未検証）。
  「曲率の高い family が悪い」という主張は、このデータからはできない。
  - M1 と M3 の差は「正しい情報の利用」と「誤指定」のどちらによるかを分離していない。
  - INTERPRETATION：情報の割合と P 単独の MUX の結果から、Poisson ブロックの誤指定が主な寄与と推測する。

## 5. FAIR-X との関係

- FACT（`EXPERIMENT_REGISTRY.md` の `fair_x_comparison_20261204` 行、`analysis/paired_summary.csv`）。FAIR-X は μ = 0 で生成したデータで比較した：
  - COR − GS は PB で COR が良い（比 1.09・1.20、全 10 データ）。
  - BB は差なし。
- 本実験は μ ≠ 0 のデータで、両方の側に切片をそろえて（B vs D）比較した。結果は同じ型で、PB は正しい family が良く、BB は差なしだった（OBSERVED）。
  - データ生成が異なる（μ の有無、rate の範囲）ため、比の大きさ（本実験 1.38）を FAIR-X の値と直接比べない。
- R − D ≈ 0（OBSERVED）：Gaussian X では、列の標準化が μ の推定とほぼ同じ働きをする（DERIVED：Gaussian の切片は列平均で吸収される）。
  したがって FAIR-X の GS は、実質的に「切片付き Gaussian」に近い比較対象だった（INTERPRETATION）。
- 本結果は FAIR-X を否定しない。FAIR-X の結論を、μ ≠ 0 のデータと切片をそろえた比較へ広げて確認した。ただし synthetic・K 既知・40 反復の範囲に限る。

## 6. 公平性の確保と限界

確保したこと（FACT）：
- 同一データ（hash で確認）・同一の K・同一の初期値 seed と MC seed・同一の反復数・同一の Y モデル・同一の数値系列で比較した。
- 比較条件・指標・除外規則は実行前に凍結した。Phase 2 の protocol は Phase 1 の解析より前に凍結した。結果を見てから条件を追加していない。
- 失敗 fit・異常 fit を除外していない。
- M-step の差：Gaussian X（D・M3）は μ・F・Σ の閉形式による厳密な M-step、正しい family（B・M1）は Adam 50 反復の近似 M-step。
  同じ反復数なら、最適化の面では比較対象側に有利な条件である（INTERPRETATION）。

限界（未検証・範囲外）：
- synthetic データのみ。n = 150・d = 15・K は既知・40 反復のみ（収束は保証しない）。1 セル 5 データ（P1+P2 で 10）。
- K の誤指定、より大きい n、過分散、カテゴリ属性、有向 Y は扱っていない。
- arm D は「原論文型の X モデル（Gaussian＋切片）」に構造上対応するが、実装は系列 E（1/2 なし、consistent numerics）である。原論文の実装そのものではない。
- per-column の family は prototype。μ_x 付きモデルは試験実装であり、正式採用は Human Gate。

## 7. ファイル

- 設計：`expfam/src/experimental/{mu_x_design,mu_x_design_r2,mu_x_hetero_design}.py`
- runner：`tools/research_audit/{run_mux_comparison,run_mux_r2,run_mux_het,pilot_mux_all}.py`
- test：`expfam/src/experimental/test_model_dual_expfam_intercept.py`、`tools/research_audit/{test_run_mux_comparison,test_mux_extensions}.py`（37 件 pass）
- 結果：`expfam/results/mu_x_intercept_20261204/{pilot,mux,mux_r2,mux_het,combined_analysis}/`
- 図（`combined_analysis/` 内）：
  - `fig_B_vs_D_scatter.png`：データセットごとの B vs D の散布図
  - `fig_single_contrasts.png`：単一属性 family の比較の分布
  - `fig_het_contrasts.png`：異種属性の比較の分布
