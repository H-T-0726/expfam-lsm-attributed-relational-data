# 研究の進捗（詳細版 B：式・実験条件・一次結果の参照先、2026-12-05）

> **正誤表あり（2026-12-06 追記）**：Y 側の w0・w の M-step は Newton ではなく Adam である。Y のみのモデルで Q が減る原因の記述も訂正した。本文と数値は 2026-12-05 のまま変えていない。訂正は `00_errata_20261206.md` を参照。

- 実装は lineage E（prototype、`expfam/src/experimental/`）。人工データだけの結果。本文採用は Human Gate 未通過。
- C_Q は Schwarz BIC ではない（Q 関数型・ICL 型）。C_Lap v2 は厳密な周辺尤度ではない。
- 再計算は同じ作成者（Claude Code）による別のコード経路で、独立した第三者レビューではない。
- 記号：FACT（一次資料・コードで確認）／DERIVED（式の導出）／OBSERVED（実験）／INTERPRETATION／HYPOTHESIS。

## 1. 研究の目的

Mikawa et al.（2024）の潜在構造モデルを、X 側・Y 側で独立に指数型分布族へ一般化し、次を人工データで評価する。一般化が有効であることは前提にしない。

- ① 拡張の有効条件と限界
- ② 異種の複数属性を同時に使う意味
- ③ 潜在次元 K の選択
- ④ 分布族の自動選択

## 2. 元論文と提案モデルの違い

```
z_i  ~ N(0, I_K)
y_ij ~ ExpFam_Y( w0 + w z_iᵀ z_j )          i < j、w0・w はスカラー
x_il ~ ExpFam_{X,l}( μ_l + f_lᵀ z_i )       μ_l は今回戻した属性の切片
```

- FACT：元論文は X が Gaussian、Y が Bernoulli。標準の一般化モデル `DualExpFamLSM` は X の分布を全列で 1 種類にする。列ごとの分布（`family_x_list`）は `experimental/model_dual_expfam_percolumn.py` の prototype。
- FACT（AGENTS.md §2、KI-001）：原論文の印刷式（Eq.19/20/22/23）には 1/2 がある。本研究の採用式（無向ペアの条件付き尤度の独立な再導出）には余分な 1/2 がない。lineage E はこの採用式に従う。
- E-step の精度行列では分散パラメータを落とさない：V_Y(η) = A_Y''(η)/φ_Y（Gaussian-Y は φ_Y = σ_Y²）。確定式は `RESEARCH_MASTER.md` §6。

## 3. μ_x を導入した理由

- FACT：元論文の X 側には属性の平均項がある。lineage E は当初これを省いていた（AF の設計 HG-5「X の切片なし」）。
- OBSERVED（MUX）：真の切片が 0 でないデータでは、μ なしのモデルが Z を大きく誤推定し（混合属性で 0.458 vs 0.262）、Y 側の w0 にも偏りが出た。
- OBSERVED（MUX-EXT KSEL、探索的）：μ なしでは K を過大に選んだ（C_Q 6/8、C_Lap 7/8）。
- 位置づけ：μ_x は新規性ではない。分布ごとの比較を公平にし（Gaussian 側にも切片がある状態で比べる）、K の選択を成り立たせるための前提として戻した。
- 実装：`model_dual_expfam_intercept.py`（η_x = μ + Fz を平均・分散関数の hook に入れる）、`em_runner_intercept.py`。
  - `estimate_mu=False` は元のモデルとビット単位で同じ（test 済み）。
  - μ の初期値は列平均の正準リンク。

## 4. 現在の推定アルゴリズム（`em_runner.py`）

1. E-step：各標本 l = 1..L（L=10）で、Newton 法（最大 10 回）で z_i の最頻値を求め、Laplace 近似 N(mode, A_i⁻¹) から標本を引く。
2. Z の標本を全体の平均二乗で尺度合わせする（`scale_Z`。中心化はしない）。
3. M-step（この順）：
   - μ・F：all-Gaussian は閉形式、それ以外は [μ | F] の Adam（50 回、lr 0.01）
   - Gaussian-X の分散
   - w0（Newton、最大 50 回）
   - w（Newton、最大 50 回）
   - σ_Y（Gaussian-Y、学習ペアでの MLE）
4. 40 反復で打ち切る（MUX-EXT ITER で 80 反復と比較）。
5. 診断：M-step 前後で同じ Z 標本の Q を比べ、減少を記録する。
6. held-out：学習ペアだけで M-step・E-step を行う（`train_mask`）。テストペアの値を変えても推定値が変わらないことを test と pilot で確認した。

## 5. 主要な人工データ実験

| 実験 | 内容 | fit | 一次結果 |
|---|---|---|---|
| FAIR-X | 真の μ=0、正しい分布 vs 標準化 Gaussian-X | — | main `56976a4`（PR #194） |
| MUX P1・P2 | PB・BB × K_TRUE 3・7 × 5 データ × 5 arm（A 正しい分布・μ なし、B 正しい分布＋μ、C Gaussian・μ なし、D Gaussian＋μ、R 標準化 Gaussian）× 2 初期値（P2 は新 seed） | 各 200＋held-out 40 | `expfam/results/mu_x_intercept_20261204/mux/`・`mux_r2/`（読みのラベルは `analysis_derived/` を使う） |
| MUX P3（HET） | 混合属性 B5・P5・G5、M1〜M4 | 80＋held-out 20 | `.../mux_het/` |
| MUX-EXT ABL | M5〜M8 ＋ M5 held-out | 90 | `expfam/results/mu_x_extended_20261205/abl/` |
| MUX-EXT YD | Gaussian-Y・Poisson-Y × Y1〜Y3 | 72 | `.../yd/` |
| MUX-EXT KSEL | μ なし／あり × 候補 K 3 つ | 48 | `.../ksel/` |
| MUX-EXT ITER | 80 反復 | 16 | `.../iter/` |

共通：n=150、L=10、consistent numerics、fail_fast。protocol は実行前に凍結した（SHA-256 は各 `protocol/APPROVED_BY_RESEARCHER.txt`）。評価は Z の中心化 Procrustes RMSE（回転のみ）と held-out Y の平均対数スコア（20% のペア）。単位はデータセット。

## 6. 分布ごとの結果とその解釈

| 比較 | 値 | データ数 | 出典 |
|---|---|---|---|
| Poisson-X：Gaussian＋μ / 正しい分布＋μ | 0.313 / 0.228（比 1.38） | 20/20 | `mux*/analysis_derived/`、`combined_analysis/` |
| 同、80 反復 | 比 1.40 | 4/4 | `iter/analysis/paired_summary.csv` |
| Bernoulli-X：同 | 0.291 / 0.291 | 差なし | 同上 |
| μ なし / μ あり（Poisson 属性） | 0.45 / 0.23 | 20/20 | 同上 |
| Gaussian-Y：Y2 − Y1 | +0.001（区間は 0 を含む） | 5/6 | `yd/analysis/paired_summary.csv` |
| Poisson-Y：Y2 − Y1 | +0.053（比 1.11、t [+0.014, +0.092]） | 6/6 | 同上 |
| Poisson-Y：Y3 − Y1 | +0.314（比 1.64） | 6/6 | 同上 |

INTERPRETATION：
- Poisson の大きなカウントは、Gaussian として扱うと各観測の重み（曲率）を誤る。
- Bernoulli は Gaussian 近似との差が小さい。
- Y の情報が強い（Gaussian-Y、w=1）と、X の分布指定の差は見えにくい。

限界：
- 信号の強さは既存の規則を流用し、2 水準だけ。
- n・d は固定。

## 7. 混合属性の結果

| モデル | RMSE（10 データ） | M1 との比較 |
|---|---|---|
| M1 全ブロック（正しい分布＋μ） | 0.262 | — |
| M7 B を除外 | 0.264 | 差は不明確（6/10） |
| M5 P のみ | 0.272 | M1 が良い（8/10） |
| M8 G を除外 | 0.272 | M1 が良い（10/10） |
| M6 P を除外 | 0.285 | M1 が良い（10/10） |
| M3 全列 Gaussian＋μ | 0.294 | M1 が良い（10/10） |
| M4 Y のみ | 0.297 | M1 が良い（10/10） |
| M2 μ なし | 0.458 | M1 が良い（10/10） |

- DERIVED：真の Fisher 情報の割合は P 0.67〜0.85、G 0.13〜0.29、B 0.02〜0.05。除外による悪化の順と一致した。**情報の割合は寄与ではない。**
- 分布の多様性と、情報量・属性数の効果は分離できていない。
- 図：`expfam/results/mu_x_extended_20261205/figures/fig1_block_ablation.png`。

## 8. K 選択・分布自動選択の現状

**K 選択の基準：**
- C_Q = −2 Q̄_strict + p_K ln n、p_K = Kd − K(K−1)/2（Gaussian-X の分散 +d、Gaussian-Y +1）。
- C_Lap = −2 ℓ_Lap + d_K ln n。ℓ_Lap は Z を Laplace 近似で積分したもの（v2：信頼領域 Newton、開始点 Z_last・Z_mean）。
- μ の d 個は K に依存しないので、K の順位を変えない。

**既存の結果（真の μ=0）：**
- G：Poisson-X/Bernoulli-Y、K_TRUE 9 で C_Q 0/30 → C_Lap v2 26/30。
- H：n=75 では両方 0/10、n=300 では両方 10/10。
- MISSPEC-K：分布を誤ると K̂ が +1 ずれる条件がある。

**今回（真の μ ≠ 0、8 データ）：**

| | C_Q | C_Lap |
|---|---|---|
| μ なし | 正解 2、過大 6 | 正解 1、過大 7 |
| μ あり | 正解 7、過小 1 | 正解 8 |

図：`figures/fig3_k_selection.png`。

**分布の自動選択：**
- G/B/P の範囲では support でほぼ決まる。
- 近い分布（Poisson vs CMP2）では、事前登録した確認実験 AF6・AF9 が失敗した。
- AF はすべて μ なしのモデルで行った。詳細は `03_family_auto_selection.md`。

## 9. 実データへの適用可能性

まだ実施していない。決める必要があること：

1. 有向の関係の対称化。
2. カテゴリ属性の扱い（現在の分布族にない）。
3. カウント属性の過分散（Poisson の前提）。
4. K の候補の範囲と基準（真の切片がある前提で μ ありのモデルを使う）。
5. Y の信号が強いデータでは、X の分布指定の価値は小さい可能性がある（YD の Gaussian-Y）。

## 10. 今後の研究方針と残る課題

- 確立した主張（人工データ・特定条件）：
  - Poisson-X で正しい分布の指定が効き、Bernoulli-X では効かない。
  - 真の切片がある場合、μ_x が必要。
  - 全属性を正しい分布で使うモデルが最良（P3）。
  - G の条件で C_Lap v2 が C_Q より良い。
- 探索的：
  - Y 分布による違い
  - ブロックの寄与
  - 切片の欠落による K の過大選択
- 未完成：近い分布の自動選択、family と K の同時選択、実データ。
- 次の実験の候補（決定は研究者・指導教員）：
  1. 切片の有無による K の過大選択の事前登録の確認実験。
  2. μ ありのモデルでの、G の主要条件（regime b、K_TRUE 9）の再確認。
  3. 実データ 1 件での試行（前処理の決定が前提）。

数値の一次資料はすべて各実験ディレクトリの `run/per_fit.csv`・`analysis/*.csv`。本文に数値を出す前に `verify-research-claim` で確認する。
