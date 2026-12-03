# MISSPEC-K 本実験の結果（2026-12-04）

- 種類：事前登録した実験の結果（primary は `protocol.json`、secondary は `secondary_protocol.json`。どちらも fit の前に凍結）
- 実装系列：**E（scalar の `DualExpFamLSMConsistent`、numerics_mode = consistent）。prototype で、本文への採用は Human Gate を通っていない**
- 基準：C_Q = −2 Q_strict + p ln n は Q 関数型（ICL 型）の基準で、**Schwarz BIC ではない**。C_Lap v2 は Z を Laplace 近似で積分した値で、厳密な周辺尤度ではない
- branch：`experiment/misspec-k-main-run-20261203`（origin/main `eb6f4c8` ＋ PR #181 の merge `b523b76`）。main には統合していない
- 研究目的の 4 本柱（06、指導教員の了承前）のうち、①（指数型分布族の指定）と③（K 選択）をつなぐ実験。分布の自動選択（④）が成功したという主張ではない

## 1. 研究問いと条件（凍結したとおり、変更なし）

**問い**：データ・初期値・seed が同じで、分布だけを誤って指定する（または従来モデルを当てる）と、C_Q が選ぶ K は正しい分布のときから変わるか。

**推定対象**：ΔK = K̂(誤った arm) − K̂(正しい分布、同じデータ)。K_TRUE と一致したかどうかは記述統計にとどめる。誤指定したモデルには「正しい K」がないため。

| arm | データ（真の分布） | fit する分布 | 前処理 | 比較の相手 |
|---|---|---|---|---|
| W1 | Series A：Poisson-X / Bernoulli-Y | Gaussian-X / Bernoulli-Y（従来モデル、μ_x なし） | なし | 正しい分布（P-X/B-Y） |
| W2 | Series A | Gaussian-X / Bernoulli-Y | X の列中心化 | **W1 とだけ比べる** |
| W3 | Series C：Bernoulli-X / Gaussian-Y | Poisson-X / Gaussian-Y | なし | 正しい分布（B-X/G-Y） |
| W4 | Series O：Gaussian-X / Bernoulli-Y | Gaussian-X / Poisson-Y | なし | 正しい分布（G-X/B-Y） |

- 共通条件は K-exp2 の regime a：n = 150、d = 15、モンテカルロ数 L = 10、MCEM 10 反復、初期値 2 つ、候補 K = 1..10、K_TRUE ∈ {3, 7}、各 10 データ。
- 規模：3 系列 × K_TRUE 2 × 10 データ = 60 データ。fit 数は 4 arm × 20 データ × K 10 × 初期値 2 = **1,600**。
- 正しい分布の側は、K-exp2 の main の結果（1,200 fit）を再利用した。条件は reuse rule S1〜S4 で、判定は `reuse_check/reuse_decision.json`、承認は `reuse_approval.json` にある。
  - S1：コード 25 ファイルが一致
  - S3：60 データの hash が一致
  - S4：6 fit を再実行し、bit 単位で一致
- 選択規則：K ごとに初期値 2 つの C_Q を平均し、最小の K を選ぶ。差が 1e-9 以内なら小さい K を選ぶ。20 fit のどれかが失敗したら INCOMPLETE とする。
- 区間：Clopper–Pearson の 95% 区間。データ単位で 10 個。初期値は反復（replicate）ではない。

## 2. 技術的な妥当性（科学的な結果とは分けて記録）

| 項目 | 結果 |
|---|---|
| fit | **1,600 / 1,600 OK**。FAILED 0、INCOMPLETE 0、retry・replacement・seed rescue 0 |
| 計画との照合 | fit_id は manifest の 1,600 件と過不足なく一致。重複 0。seed 3 種は manifest と 0 件不一致 |
| データ | 60 データそれぞれで (x_hash, y_hash) が全 fit で一致。W2 だけ x_used_hash が異なる（中心化した X、設計どおり） |
| 状態ファイル | 1,600 個の NPZ の SHA-256 が per_fit.csv と全件一致（NPZ は git の外、`*.npz` は gitignore） |
| 数値 | NaN 0、M-step で Q が減った回数 0、C_Q の再計算差 0 |
| 最終反復の q_rel_change | 中央値 6.6e-4、最大 0.010（0.01 を超える fit は 0） |
| 実行 | 2026-12-04 00:13 開始、約 3.7 時間（8 worker）。fit 1 件あたり平均 64.8 s、最大 79.1 s。runinfo の git head は `793dc73` |
| 主解析 | `analysis_status = FINAL`。欠損・失敗は誤った arm 側、正しい分布側ともに 0 |
| C_Lap v2 | 1,200 / 1,200 OK（W1・W2・W4 の状態、starts は {Z_last, Z_mean}）。正しい分布側は `laplace_v2_main_20261202` の 800 状態（すべて OK） |
| RMSE(Z) | 280 / 280 OK（K = K_TRUE、Z_mean、直交 Procrustes） |

- runinfo の `git_dirty = true` は、実行開始時に作られた自分の出力 directory（untracked）が原因。実行器は開始前に追跡対象と untracked の両方で clean を確認しており、clean でなければ STOP する。
- 技術 pilot（rep 900、12 fit）は主統計に含めていない（`pilot_tech/`）。

## 3. 主要な結果（C_Q、primary）

`expfam/results/k_selection/misspec_k_20261203/analysis/summary_by_arm.csv`

| arm | K_TRUE | 正しい分布の K̂ | arm の K̂ | ΔK = 0 | ΔK < 0 | ΔK > 0（95% CI） |
|---|---|---|---|---|---|---|
| W1 | 3 | 3（10/10） | 4（10/10） | 0 | 0 | **10/10**（0.69–1.00） |
| W1 | 7 | 7（10/10） | 8（10/10） | 0 | 0 | **10/10**（0.69–1.00） |
| W2 | 3 | 3（10/10） | 3（10/10） | 10 | 0 | 0/10（0–0.31） |
| W2 | 7 | 7（10/10） | 7（10/10） | 10 | 0 | 0/10（0–0.31） |
| W3 | 3 | 3（10/10） | 4（10/10） | 0 | 0 | **10/10**（0.69–1.00） |
| W3 | 7 | 7（10/10） | 8（10/10） | 0 | 0 | **10/10**（0.69–1.00） |
| W4 | 3 | 3（10/10） | 3（10/10） | 10 | 0 | 0/10（0–0.31） |
| W4 | 7 | 7（10/10） | 7（10/10） | 10 | 0 | 0/10（0–0.31） |

- **OBSERVED**：W1（従来の Gaussian-X を count データに当てる）と W3（0/1 データに Poisson-X を当てる）は、60 データ中 40 データすべてで K を **ちょうど 1 つ大きく**選んだ。ΔK が −1 や +2 以上になったデータはない。
- W2（W1 に列中心化を加える）と W4（Bernoulli-Y を Poisson-Y で fit）は、40 データすべてで K が変わらなかった。
- 初期値ごとの選択（`selection_per_init.csv`。初期値は反復ではない）：W1 の K_TRUE = 7 だけ 20 中 2 件で K = 9、残りはデータ単位の選択と同じだった。
- 正しい分布の側は、この条件（regime a）で 60/60 が K_TRUE を選んだ（記述）。

**大きさ**（`criterion_steps.csv`。K を 1 つ増やしたときの C̄_Q の変化。負なら増やす方が選ばれる。10 データの中央値と [最小, 最大]）：

| arm | K_TRUE | 正しい分布：K_TRUE→K_TRUE+1 | arm：K_TRUE→K_TRUE+1 | arm：K_TRUE+1→K_TRUE+2 |
|---|---|---|---|---|
| W1 | 3 | +321 [302, 365] | **−664** [−872, −319] | +292 [232, 342] |
| W1 | 7 | +302 [272, 336] | **−160** [−241, −70] | +217 [**1.9**, 264] |
| W3 | 3 | +317 [310, 354] | **−226** [−333, −178] | +337 [286, 369] |
| W3 | 7 | +286 [276, 335] | **−289** [−335, −227] | +311 [302, 334] |

- W1 の K_TRUE = 7 では、1 データで K = 8 から 9 への差が +1.9 しかなく、K = 9 と僅差だった。ほかのデータは差が数百あり、選択は安定していた。
- 図：`figures/fig01_cq_curves.png`（C_Q の K に対する曲線、正しい分布と arm の比較）

## 4. C_Q と C_Lap v2 の比較（secondary）

`secondary_analysis/clap_summary_by_arm.csv`、`clap_selection_per_dataset.csv`。W3 は対象外とした。Gaussian-Y が、検証済みの v2 evaluator の範囲外であるため（fit の前に決めた）。

| arm | K_TRUE | 正しい分布の K̂_Lap | arm の K̂_Lap | ΔK_Lap > 0 | C_Q の ΔK > 0 |
|---|---|---|---|---|---|
| W1 | 3 | 3（10/10） | 4（10/10） | 10/10 | 10/10 |
| W1 | 7 | 7（10/10） | 8（9/10）、9（1/10） | 10/10 | 10/10 |
| W2 | 3 | 3（10/10） | 3（10/10） | 0/10 | 0/10 |
| W2 | 7 | 7（10/10） | 7（9/10）、8（1/10） | 1/10（0.003–0.445） | 0/10 |
| W4 | 3 | 3（10/10） | 3（10/10） | 0/10 | 0/10 |
| W4 | 7 | 7（10/10） | 7（10/10） | 0/10 | 0/10 |

- **OBSERVED**：W1 の過大選択（+1）は、Z を積分した C_Lap v2 でも同じように現れた。C_Q が情報の少ない条件で K を過小に選ぶ偏り（確認実験 G）とは別の現象で、Q 関数型であることによる偏りでは説明できない。
- W2 の K_TRUE = 7 では、C_Lap v2 が 1 データで K = 8 を選んだ（C_Q は 10/10 が 7）。差はこの 1 件だけ。
- 図：`figures/fig02_selected_k_cq_vs_clap.png`

## 5. K = K_TRUE での Z の推定精度（secondary）

`secondary_analysis/rmse_z_paired.csv`。Procrustes RMSE(Z)（Z_mean）を、同じデータで正しい分布と比べた。データ 10 個の対応のある差で、区間は t 分布の 95%。

| arm | K_TRUE | 正しい分布 | arm | 比 | 差（95% CI） | arm が悪いデータ数 |
|---|---|---|---|---|---|---|
| W1 | 3 | 0.244 | 0.656 | 2.69 | +0.412 [0.363, 0.461] | 10/10 |
| W1 | 7 | 0.267 | 0.494 | 1.85 | +0.226 [0.209, 0.244] | 10/10 |
| W2 | 3 | 0.244 | 0.267 | 1.09 | +0.023 [0.015, 0.030] | 10/10 |
| W2 | 7 | 0.267 | 0.322 | 1.20 | +0.054 [0.041, 0.068] | 10/10 |
| W3 | 3 | 0.0896 | 0.0897 | 1.001 | +0.0001 [−0.0005, 0.0008] | 3/10 |
| W3 | 7 | 0.0895 | 0.0897 | 1.002 | +0.0002 [−0.0003, 0.0008] | 6/10 |
| W4 | 3 | 0.169 | 0.187 | 1.11 | +0.018 [0.014, 0.022] | 10/10 |
| W4 | 7 | 0.174 | 0.191 | 1.10 | +0.017 [0.013, 0.021] | 10/10 |

- **OBSERVED**：
  - W3 は、K = K_TRUE では Z の推定精度が正しい分布と区別できなかった。それでも K は 20/20 で +1 だった。K 選択への影響と、K を固定したときの Z の推定への影響は、一致しない。
  - W4 は、Z の精度が約 10% 悪くなったが、K は変わらなかった。
  - W2 は、W1 より大きく改善したが、正しい分布よりは 1.09〜1.20 倍悪い。

## 6. 分析項目ごとの答え（依頼の 1〜10）

1. **正しい分布で選ばれた K**：60/60 データで K_TRUE（記述）。
2. **W1〜W4 で選ばれた K**：W1 と W3 は K_TRUE + 1 が 40/40。W2 と W4 は K_TRUE が 40/40。
3. **ΔK の分布**：W1・W3 はすべて +1。W2・W4 はすべて 0。−1 や ±2 以上は 0 件。
4. **K_TRUE との一致**（記述のみ）：W2・W4 は 40/40、W1・W3 は 0/40。誤指定したモデルには「正しい K」がないため、これを誤りの率とは読まない。
5. **過大・過小選択**：変化した場合はすべて過大（+1）。過小選択は 0。
6. **C_Q と C_Lap v2**：W1・W2・W4 で、ほぼ同じ判断だった。違いは 2 件だけ。W2 の K_TRUE = 7 の 1/10（C_Lap だけ +1）と、W1 の K_TRUE = 7 の 1/10（C_Q は +1、C_Lap は +2）。W1 の +1 は C_Lap でも残る。
7. **W1 と W2**：列中心化で ΔK は +1 から 0（40/40 → 0/40）になり、RMSE(Z) の悪化も 2.69 / 1.85 倍から 1.09 / 1.20 倍に縮んだ。
   - INTERPRETATION（仮説）：切片のない Gaussian-X が count の列平均（正の値）を表せず、余分な 1 次元がそれを吸収している可能性。
   - ただし protocol の制約で、W2 は W1 とだけ比べ、「切片だけが原因」という因果は主張しない。中心化は平均以外の要素（分散の構造など）も変える。
8. **W3 と W4**：X 側の誤指定（W3）は K を変えたが、Z の精度はほぼ変えなかった。Y 側の誤指定（W4）は K を変えず、Z の精度を約 10% 悪くした。
   - 誤指定の向きと位置によって、K への影響と Z への影響が別々に現れる。
   - INTERPRETATION（仮説）：W3 も切片のない Poisson-X で、0/1 の列平均（約 0.5）と exp(0) = 1 の差を余分な次元で吸収している可能性。この実験では確かめていない。
9. **失敗と INCOMPLETE**：fit の FAILED 0、INCOMPLETE 0。C_Lap と RMSE の評価もすべて OK。除外したものはない。
10. **既存の誤指定実験との関係**：
    - fixed 系列の Exp4（`expfam/results/fixed_official/exp4/`）は、K を固定したときの RMSE(Z) の悪化を調べた。系列（fixed と E）も条件も違うため、同じ表には並べない（KI-002）。
    - 今回分かったのは、K を選ぶ段階の影響で、次の 3 点。
      - (a) 誤指定によって K̂ が系統的に動く場合がある（W1・W3）。
      - (b) K を固定したときの Z の悪化の大きさは、K が動くかどうかを予測しない（W3 は悪化ほぼ 0 で K が動いた。W4 は悪化しても K が動かない）。
      - (c) 従来モデルでの過大選択は、列中心化で消えた（W2）。

## 7. まだ言えないこと・限界

- 「K を選ぶ前に分布を選ばなければならない」とは結論しない。
  - K が動いたのは 3 種の誤指定のうち 2 種で、そのうち W1 は列中心化で消えた。
  - 誤指定したモデルの K̂ = K_TRUE + 1 は、そのモデルの中では妥当な選択でありうる（余分な次元が実際に適合を良くしている）。
- 条件は n = 150、d = 15、regime a、K_TRUE ∈ {3, 7} だけ。n・d・信号の強さを変えたときの一般性は調べていない。各セルは 10 データで、Clopper–Pearson の区間は広い（10/10 でも下限は 0.69）。
- W1 と W3 の過大選択の仕組み（切片の吸収）は仮説で、検証していない。
- 系列 E は prototype。C_Q は Schwarz BIC ではない。C_Lap v2 は Laplace 近似で、その精度は未検証。
- W3 は C_Lap の対象外（Gaussian-Y）。
- 正しい分布の側は K-exp2 の再利用。同じ seed とコードで bit 単位の一致は確認したが、今回 1,200 fit を再実行したわけではない（reuse rule で承認済み）。

## 8. ファイル

| 種類 | パス（`expfam/results/k_selection/misspec_k_20261203/` からの相対） |
|---|---|
| 計画・manifest | `plan/` |
| 凍結した protocol | `protocol/protocol.json`（SHA-256 `a71cefac…`）、`secondary_protocol/secondary_protocol.json` |
| 再利用の判定・承認 | `reuse_check/`（reuse_decision・reuse_approval・human_gates_record） |
| 一次結果 | `wrong_arms/per_fit.csv`、`run_events.jsonl`、`runinfo.json`（NPZ は git の外） |
| 主解析 | `analysis/`（selection_per_dataset・selection_per_init・criterion_steps・summary_by_arm・analysis_status） |
| secondary | `secondary_clap/`、`secondary_rmse/`、`secondary_analysis/` |
| 図 | `figures/fig01_cq_curves.png`、`figures/fig02_selected_k_cq_vs_clap.png` |
| スクリプト | `tools/research_audit/run_misspec_k.py`、`analyze_misspec_k.py`、`secondary_misspec_k.py`、`figures_misspec_k.py` |
