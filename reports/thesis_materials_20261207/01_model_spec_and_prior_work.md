# 正式モデルの仕様と、先行研究との比較（2026-12-07、論文用の資料案）

- 状態：論文用の資料（案）。正本は `RESEARCH_MASTER.md` §24（2026-12-07 の forward update）と `AGENTS.md` §1。この文書は、それらを論文用に整理したもの。
- 数式の詳細（E-step・M-step・MCEM・Laplace、分布ごとの勾配とヘッセ行列）は `02_math_derivations.md`。

## 1. 正式モデル（formal-mu-x-v1）

```
z_i  ~ N(0, I_K)                                         i = 1..n
x_ic ~ ExpFam_c( η_ic^X = μ_c + f_c^T z_i )              c = 1..d、family_c ∈ {G, B, P}（列ごと）
y_ij ~ ExpFam_Y( η_ij^Y = w_0 + w z_i^T z_j )            i < j、family_Y ∈ {G, B, P}
```

- パラメータ θ = { μ ∈ R^d, F ∈ R^{d×K}, w_0, w ∈ R } ＋ Gaussian の X 列の分散 σ_c² ＋ Gaussian-Y のときの σ_Y²。
- 分散パラメータ φ：Bernoulli と Poisson は 1、Gaussian は σ²。E-step の精度行列では φ を落とさない（`V = A''(η)/φ`）。
- Y は対称で、自己ループはない。尤度は unique な無向ペア（i < j）だけで数える（extra 1/2 なし。`AGENTS.md` §2）。
- **制限モデル**：μ = 0 に固定したもの。2026-12 より前の実験は、すべてこの制限モデルで実行した（KI-023）。
- パラメータ数（`formal_model.parameter_counts`）：
  - K に依存する部分は、負荷量 Kd − K(K−1)/2（回転の自由度を除く）。
  - K に依存しない部分は、μ の d、Gaussian の X 列の分散、w_0 と w の 2、σ_Y²。
  - μ は K に依存しないので、K 選択の argmin は μ を罰則に含めるかどうかで変わらない。
- 推定器（凍結）：lineage E の intercept 推定器（`formal_model.fit_formal` → `em_runner_intercept.run_em_intercept`）。
  - MC-EM：Laplace サンプリング（L = 10）。
  - E-step：ノードごとに Newton（最大 10 回）。
  - M-step：[μ|F] は、X がすべて Gaussian なら閉形式、それ以外は Adam。w_0 と w は Adam。
  - 反復回数は固定（40 または 10）。Q は単調とは限らない（KI-024）。

## 2. 先行研究（Mikawa et al. 2024）との比較

- 一次資料：`paper/A_study_on_latent_structural_models_for_binary_rel.pdf`。

| 項目 | Mikawa et al. 2024（FACT） | 本研究（正式モデル） | 新規性かどうか |
|---|---|---|---|
| 属性 X の分布 | Gaussian（x_i ~ N(F z_i + μ_x, Σ)） | 列ごとに G / B / P | **拡張（本研究の中心）** |
| 属性の切片 μ_x | あり（Eq.(11) で推定） | あり（μ_c） | 新規性ではない（元論文にある） |
| 関係 Y の分布 | Bernoulli（2 値の関係） | G / B / P | **拡張** |
| Y の線形予測子 | w_0 + w z_i^T z_j（スカラー） | 同じ | 同じ |
| 潜在変数の事前分布 | N(0, I) | 同じ | 同じ |
| 推定 | EM と Laplace 近似。印刷された式には Y 側に 1/2 がある（Eq.19/20/22/23、Appendix） | MC-EM と Laplace サンプリング。独立に再導出した式を採用し、extra 1/2 はない（`AGENTS.md` §2、KI-001） | 導出の差は意図的なもの |
| 異種の属性（列ごとに異なる分布） | なし | あり（B1） | **拡張** |
| K 選択 | （元論文の扱いは `reports/k_selection_theory/` を参照） | C_Q（Q に基づく基準。Schwarz BIC ではない）と C_Lap v2（Laplace 近似の周辺尤度） | 基準の比較は本研究の評価 |

- 論文で書いてよいこと：
  - 「元論文のモデル（Gaussian-X に μ_x、Bernoulli-Y）を、X・Y ともに指数型分布族へ、X は列ごとに一般化した」。
  - 「μ_x は元論文にもある」。
- 論文で書いてはいけないこと：
  - 「切片を新たに導入した」。
  - 「元論文の式にも 1/2 がない」。
  - 「元論文より優れている」（限定なし）。
  - 制限モデル（μ = 0）の結果を「元論文のモデルとの比較」と呼ぶこと（RESEARCH_MASTER §23 の注記）。
- 他の先行研究（潜在空間モデル、指数型分布族の因子モデルなど）：リポジトリ内に、確認済みの文献リストがない。
  - 引用と位置づけは、研究者が文献を確認してから書く。この資料では文献名を挙げない。根拠のない引用を避けるため。

## 3. 制限モデル（μ = 0）との関係

- DERIVED：正式モデルで μ = 0 に固定すると、制限モデルと一致する。
  - 実装でも、凍結記録とビット単位で一致した（pilot 4/4：FAIR-X COR、K-exp2、MISSPEC-K、G）。
- 旧実験の結果は「真の μ = 0、μ を 0 に固定」の結果として、条件を明記して引用する（`03_conditions_and_changes.md` §2）。
