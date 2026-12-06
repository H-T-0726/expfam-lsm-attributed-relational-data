# 従来モデルと μ_x 付きモデルの比較表（2026-12-05）

数値はすべて系列 E（masked + consistent）prototype、synthetic、K = K_TRUE、40 反復。本文採用不可。
- 一次 CSV：`expfam/results/mu_x_intercept_20261204/combined_analysis/paired_summary.csv`（MUX・MUX-R2・MUX-HET）
- FAIR-X の値：`expfam/results/fair_x_comparison_20261204/analysis/paired_summary.csv`

## 1. 式

共通：`z_i ~ N(0, I_K)`、`y_ij ~ Bernoulli(sigmoid(w_0 + w z_i^T z_j))`（i < j、w_0・w はスカラー）、Y 側は extra 1/2 なしの採用式。

| モデル | X の式 | X の family | 追加パラメータ | 位置づけ |
|---|---|---|---|---|
| 原論文（Mikawa et al. 2024） | `x_il ~ N(μ_l + f_l^T z_i, σ_l²)` 型（切片あり） | Gaussian | μ（d 個） | 印刷式には 1/2 あり（KI-001） |
| 従来の系列 E（`DualExpFamLSM` 系、FAIR-X の COR） | `x_il ~ ExpFam_X(f_l^T z_i)` | 全列共通の 1 種 | なし（バイアスなし） | 本研究の基本モデル（AGENTS.md §1） |
| FAIR-X の GS（比較対象） | `x̃_il ~ N(f_l^T z_i, σ_l²)`。x̃ は列ごとに標準化した X | Gaussian | なし（前処理で中心化） | FAIR-X の主比較 |
| **μ_x 付き（試験、arm B・D、M1・M3）** | `x_ic ~ ExpFam_c(μ_c + f_c^T z_i)` | 全列共通の 1 種、または列ごと（prototype） | μ（d 個、K に依存しない） | 試験実装、未採用 |

- arm A・C・M2 は μ = 0 に固定した試験モデルで、従来の系列 E と同じ式である（μ = 0 で親クラスとビット一致することを V0 で確認済み）。
- arm R は FAIR-X の GS と同じ。
- 原論文の Gaussian X に平均項 μ_x があることは、`RESEARCH_MASTER.md` の Claim Ledger（Scenario A 行の注 ④「Gaussian-X には元論文の平均項 μ_x がない」）と、`model_dual_expfam_intercept.py` の docstring にもとづく。
  arm D は構造上これに対応するが、原論文の実装そのもの（印刷式には 1/2 あり）ではない。

## 2. 結果（Z 回復：中心化 Procrustes RMSE、データセット単位、P1+P2 は 20 データ、HET は 10 データ）

| 比較 | 真の X | 旧（または比較対象） | 新 | 平均 RMSE 旧 → 新 | 差（95% CI） | 新が良いデータ数 | 判定 |
|---|---|---|---|---|---|---|---|
| μ の効果（正しい family） | Poisson | A：正しい family、μ なし | B：＋μ | 0.452 → 0.228 | 0.225（0.179, 0.271） | 20/20 | 新が良い |
| μ の効果（正しい family） | Bernoulli | A | B | 0.349 → 0.291 | 0.059（0.036, 0.082） | 17/20 | 新が良い |
| μ の効果（Gaussian 生 X） | Poisson | C：Gaussian、μ なし | D：Gaussian＋μ | 0.478 → 0.313 | 0.164（0.120, 0.210） | 20/20 | 新が良い |
| μ の効果（Gaussian 生 X） | Bernoulli | C | D | 0.468 → 0.291 | 0.177（0.137, 0.218） | 20/20 | 新が良い |
| family（切片をそろえる） | Poisson | D：Gaussian＋μ | B：正しい family＋μ | 0.313 → 0.228 | 0.086（0.067, 0.106） | 20/20 | 新が良い |
| family（切片をそろえる） | Bernoulli | D | B | 0.291 → 0.291 | 0.001（−0.001, 0.003） | 11/20 | 明確な差なし |
| FAIR-X 型の比較対象 vs 新 | Poisson | R：標準化 Gaussian | B | 0.311 → 0.228 | 0.084（0.065, 0.103） | 20/20 | 新が良い |
| FAIR-X 型の比較対象 vs 新 | Bernoulli | R | B | 0.291 → 0.291 | 0.001（−0.001, 0.003） | 13/20 | 明確な差なし |
| 異種 B/P/G | 混合 | M3：全列 Gaussian＋μ | M1：列ごと＋μ | 0.294 → 0.262 | 0.032（0.020, 0.043） | 10/10 | 新が良い |
| 異種 B/P/G | 混合 | M2：列ごと、μ なし | M1 | 0.458 → 0.262 | 0.195（0.145, 0.245） | 10/10 | 新が良い |
| 異種 B/P/G | 混合 | M4：Y のみ | M1 | 0.297 → 0.262 | 0.034（0.026, 0.042） | 10/10 | 新が良い |

held-out Y の log score（新 − 旧、正なら新が良い）：

| 比較 | 差（95% CI） | 新が良いデータ数 |
|---|---|---|
| PB：B − D | +0.0132（0.0094, 0.0172） | 20/20 |
| BB：B − D | −0.0000（−0.0014, 0.0014） | — |
| HET：M1 − M3 | +0.0026（0.0009, 0.0045） | 8/10 |

参考（FAIR-X、μ = 0 で生成したデータ、別のデータ・別の実験）：
- PB：COR − GS は COR が良い（比 1.09・1.20、全 10 データ）。
- BB：明確な差なし。
- 本表の値と大きさを直接比べない。

## 3. 読み方

- 同じ「新が良い」でも中身が異なる：
  - μ の効果（A → B、C → D）は、切片のある真のデータに切片を入れた効果である。
  - family の効果（D → B）は、切片をそろえたうえでの分布の指定の効果である。
- Bernoulli の X は、切片をそろえると Gaussian でも正しい family でも Z 回復の差が見えなかった。差は初期値間のばらつき（≈ 0.005）以下である。
- いずれも K 既知・40 反復時点・synthetic の結果である。
