# 02 数学・実装監査：パラメータ数、C_Q、C_Lap（2026-12-01）

- 種類：THEORY / AUDIT。新しい MCEM・fit はしていない。数値の確認は保存済みの一次 CSV の再集計だけ（`tools/research_audit/diag_k_completion_audit_20261201.py` Part A、出力 `expfam/results/k_selection/k_completion_audit_20261201/partA/`）。
- 基点：branch `audit/k-selection-completion-audit-20261201`（親 `bb7c5b2` = PR #183 の head。K-exp2 系は main 未マージ）。
- 対象の実装系列：lineage E（`DualExpFamLSMConsistent` / `DualExpFamLSMPerColumnConsistent`、prototype、本文採用は Human Gate 未通過）。
- ラベル：FACT（コード・一次資料で確認）／DERIVED（導出）／OBSERVED（保存結果の再集計）／INTERPRETATION／UNRESOLVED／LIT（文献）。
- 既存の導出（`reports/k_selection_theory/cq_theoretical_clarification_20260927.md`、PR #163 `bic_theory_candidate_assessment_20261108/`、Issue #96 の結論、`RESEARCH_MASTER.md` §19〜22）を出発点にし、重複する導出は参照で済ませた。新しく加えたのは §1.3 の数値確認、§2.4 の K > d の注意、§3.4 の K-exp2 での 2H_Lap の確認、§5 の実装上の指摘である。

---

## 1. パラメータ数 p_K（C_Q）と d_K（C_Lap）

### 1.1 推定するもの・固定するものの一覧（FACT）

| 量 | 次元 | 扱い | K 依存 | family 依存 | C_Q の p_K に入るか | C_Lap の d_K に入るか | 根拠 |
|---|---|---|---|---|---|---|---|
| F（loading） | d×K | M-step で推定（`calc_F`） | **あり** | なし | Kd − K(K−1)/2 | Kd − K(K−1)/2 | `eval_utils.py:232-256`、`laplace_k_criterion.py:283-290` |
| w0（Y の切片） | 1 | 推定（`calc_w0`） | なし | なし | 数えない（NOLTA 2024 の規約を踏襲） | 数えない | `eval_utils.py:242`、`em_runner.py` M-step |
| w（Y の係数、スカラー） | 1 | 推定（`calc_w`） | なし | なし | 数えない | 数えない | 同上 |
| Σ_X（Gaussian-X の条件付き分散、対角） | Gaussian 列数 d_G | 推定（`calc_sigma`） | なし | **Gaussian 列だけ** | +d（単一 Gaussian-X）／+d_G（混合 X） | 数えない（K に依存しないため） | `eval_utils.py:245-250` |
| σ_Y²（Gaussian-Y の分散） | 1 | 推定（`calc_sigma_y`、実装は SD を保持） | なし | **Gaussian-Y だけ** | +1 | 評価器が Gaussian-Y 非対応 | `eval_utils.py:251-252`、`laplace_k_criterion.py:31` |
| NB の r | 1 | モーメント法で推定（`nb_r_estimated=True` のとき） | なし | **NB-Y だけ** | +1 | 非対応 | `eval_utils.py:253-254` |
| Bernoulli・Poisson の追加母数 | 0 | なし（φ = 1） | — | — | 0 | 0 | canonical link |
| X の平均（バイアス μ_X） | — | **モデルにない**（η^X = f_lᵀ z_i） | — | — | — | — | `AGENTS.md` §1 |
| var_z（Z の事前分散） | 1 | **1 に固定** | — | — | — | — | `load_state` が var_z = 1 を確認 |
| Z（潜在変数） | n×K | パラメータではない。C_Q は E-step 標本で平均、C_Lap は Laplace で積分 | あり | なし | — | — | §2・§3 |

- 混合 X の K-exp2（G5/B5/P5）では p_K = Kd − K(K−1)/2 + 5（FACT、`followup_abc_results_20261126.md`）。
- AF 系の CMP の ν など、prototype の追加母数は本監査の対象外（K 選択には使われていない）。

### 1.2 指導教員の指摘への答え（DERIVED）

**「分布が違えば推定するパラメータ数も変わる」は正しい。** Gaussian-X は d 個、Gaussian-Y と NB-Y は 1 個多い。

**しかし、分布を固定して K だけを比べる場合、K の選択は変わらない。** 理由：

- 基準は C(K) = −2·(対数尤度型の項)(K) + [g(K) + c_family]·ln n と書ける。g(K) = Kd − K(K−1)/2 は d と K だけで決まり、family によらない。c_family（d、d_G、1 など）は K によらない。
- argmin_K {A(K) + c·ln n} = argmin_K A(K)。定数の加算は argmin を変えない。
- C_Q と C_Lap の罰則の違いも、K-exp2 では (p_K − d_K)·ln n = c_family·ln n で K によらない。したがって **C_Q と C_Lap の選択の違いは、罰則の数え方ではなく、対数尤度型の項の違い（§3）から生じている。**

**family が K 選択に影響する経路は、パラメータ数ではなく、尤度の形と潜在変数についての情報量である**（INTERPRETATION、§3.4 と two-gaps Exp B の結果に基づく）。

**パラメータ数の違いが選択に効くのは、次の別の問題のとき**（DERIVED）：

1. **K ごとに family の割り当てが変わる場合**（分布と K の同時選択、列ごとの family 選択を K ごとに行う場合）：c_family が K の関数 c(K) になり、[c(K) − c(K′)]·ln n が選択に入る。Phase 9D では全 180 件で family が K によらなかった（`family_by_k.csv`、PR #180 §2 の指摘）。
2. **異なる family の基準値どうしを比べる場合**：連続分布の密度（Gaussian）と離散分布の確率（Bernoulli・Poisson）は基準測度が違い、値を直接比べられない（PR #180 で support をまたぐ同時選択を BLOCKED とした理由と同じ）。
3. **K ≥ d+2 の候補を含む場合**（§2.4）。

### 1.3 数値での確認（OBSERVED、Part A の A3）

保存済みの全評価（7,800 状態、390 データ：main10 300、conv40 30、混合 X regime b 30、regime a 30）で、

| 確認 | 結果 |
|---|---|
| 記録された p_K が Kd − K(K−1)/2 + (Gaussian 列数) と一致 | 不一致 0/7,800 |
| 記録された d_K が Kd − K(K−1)/2 と一致 | 不一致 0/7,800 |
| C_Q の罰則を原論文型 (K+1)d − K(K−1)/2 に置き換えたときの選択の変化 | **0/390** |
| p_K に w0・w の 2 個を加えたときの選択の変化 | **0/390** |
| p_K を F だけ（分散を数えない）にしたときの選択の変化 | **0/390** |
| C_Lap に K によらない定数（分散の個数 + 2）·ln n を加えたときの選択の変化 | **0/334**（C_Lap が完了したデータ） |

出力：`partA/summary.json` の `A3_*`。

### 1.4 元論文との比較（FACT・DERIVED）

- 元論文の罰則 (K+1)d − K(K−1)/2 は、本研究の Gaussian-X の p_K（Kd − K(K−1)/2 + d）と**同じ**である。
- 元論文と本研究の C_Q の違いは**罰則ではなく対数尤度の項**である。元論文 Eq.(26) の L は Eq.(16) の条件付き尤度 log p(X, Y | Z, θ) で、p(Z) を含まず、Z の評価点が本文から決まらない（PR #163 で PDF 本文を確認）。現行 C_Q は ln p(Z) を含む Q 関数である。
- 条件付き尤度型の基準を再構成すると、ほぼ常に過大選択した（clean n-sweep の S3 は 61/64 が過大、PR #159 で Q_Z を除くと全件過大、PR #165 の条件付き尤度型 3 種は全試行で過大）。**「元論文の BIC の数え方を直せば解決する」問題ではない。**

---

## 2. p_K = Kd − K(K−1)/2 の導出と成立条件

### 2.1 F の Kd（FACT）

F ∈ ℝ^{d×K} の全成分を推定する。制約（下三角化など）は課していない。

### 2.2 回転不変性による K(K−1)/2 の差し引き（DERIVED）

R ∈ O(K)（直交行列）について (Z, F) → (ZR, FR) と変換すると、

- p(Z)：z_i ~ N(0, I_K) は等方的なので、Rᵀz_i も N(0, I_K)。
- X：η^X_il = f_lᵀ z_i → (Rᵀf_l)ᵀ(Rᵀz_i) = f_lᵀ R Rᵀ z_i = f_lᵀ z_i（不変）。
- Y：η^Y_ij = w0 + w z_iᵀ z_j → z_iᵀ R Rᵀ z_j = z_iᵀ z_j（不変）。

したがって変数変換（|det R| = 1）により、観測データの尤度は p(X, Y | F, w0, w) = p(X, Y | FR, w0, w)。F の軌道 {FR} の次元は dim O(K) = K(K−1)/2（固定化群 {R : FR = F} が自明、すなわち rank F = K のとき）。よって局所的に識別できる自由度は Kd − K(K−1)/2。

**成立に必要な仮定**：

| 仮定 | 内容 | K-exp2 での状況 |
|---|---|---|
| A1 | rank F = K（K ≤ d） | 推定値では一般に成立。真の F は rank K_TRUE |
| A2 | 回転以外の連続的な不変性がない | var_z = 1 で Z の尺度、w の尺度が固定される。X にバイアスがない。符号反転は O(K) の離散部分で次元に寄与しない |
| A3 | モデルが正則（商空間上の Fisher 情報が正則） | **K > K_0（過大な候補）では成り立たない**（§2.3） |
| A4 | 候補 K ≤ d + 1 | d = 15、K ≤ 10 で成立（§2.4） |

### 2.3 過大な K での特異性（DERIVED・LIT）

- 真の F の rank が K_0 < K のとき、真の分布は K 次元モデルの中で F の余分な列が 0 の集合に乗る。その点では Fisher 情報が退化し、モデルは**特異**になる。
- 特異モデルでは周辺尤度の漸近展開の罰則係数は (d_K/2)·ln n ではなく λ·ln n（λ は実対数閾値、λ ≤ d_K/2）になる（LIT：Watanabe 2009 *Algebraic Geometry and Statistical Learning Theory*；Drton & Plummer 2017, JRSS-B, singular BIC）。
- **含意**：K ≤ K_0 の比較と K > K_0 の比較では、d_K ln n の正当化の度合いが違う。過大選択の起きにくさを「罰則で理論的に守られている」と書くことはできない。C_Lap の過大側の余裕が小さい（27〜82）ことと合わせ、**過大選択への頑健性は未証明**（UNRESOLVED）。
- 同じ構造は Z 側にも現れる（§4 の鞍点、`03_numerical_failures_and_misselection.md` §2）。

### 2.4 K が d に近い・超える場合（DERIVED、新規の注意）

- K ≥ d では rank F ≤ d で、軌道空間は FFᵀ（d×d の半正定値行列）で表され、次元は d(d+1)/2。
- Kd − K(K−1)/2 は K = d と K = d+1 のどちらでも d(d+1)/2 に等しい。**K ≥ d+2 では過小に数える**（例：d = 15、K = 17 では Kd − K(K−1)/2 = 255 − 136 = 119 だが、正しくは 120）。
- 本研究の人工データ（d = 15、K ≤ 10）には影響しない。**d の小さい実データで K ≥ d+2 の候補を使う場合は、min{Kd − K(K−1)/2, d(d+1)/2} を使う必要がある**（実装の修正案。現時点の結果には影響しないので、変更していない）。
- Gaussian-X だけを見た識別（因子分析）には Ledermann の条件 (d−K)² ≥ d+K が要り、d = 15 では K ≤ 10。K-exp2 の候補 K = 10 はちょうど境界にある（`mathematical_validity.md` §9）。Y が加わると識別できる範囲は広がりうるが、証明はない（UNRESOLVED）。

### 2.5 w0・w を数えない理由（FACT・DERIVED）

- K によらない 2 個なので、K の選択には影響しない（§1.3 で 0/390 を確認）。
- 罰則の ln の中身について：w0・w はペア n(n−1)/2 個から推定されるので、数えるなら ln(ペア数) が自然だが、これも K によらない（PR #163 の結論と同じ）。

### 2.6 Gaussian-Y で同じ式が成り立つか（DERIVED）

- 回転不変性の議論（§2.2）は Y の family によらない。σ_Y² は K によらない 1 個。したがって K 依存部分は同じ Kd − K(K−1)/2。
- K-exp2 の系列 C（Bernoulli-X / Gaussian-Y）の C_Q はこの式で計算されている（p_K = Kd − K(K−1)/2 + 1）。
- C_Lap は Gaussian-Y に未対応である（§5.1）。

---

## 3. C_Q の監査

### 3.1 実装が計算しているもの（FACT）

```
C_Q(K) = −2·Q̄_strict + p_K·ln n
Q̄_strict = (1/L) Σ_l [ ln p(Z^(l)) + ln p(X | Z^(l), θ̂) + ln p(Y | Z^(l), θ̂) ] + 正規化定数の補正
```

- Z^(l)（l = 1..L、L = 10）は最後の E-step の標本。E-step は、ノードごとに減衰 Newton（最大 10 回）で z_i を更新し、そのノードの精度行列 A_i（ブロック対角、1e−6 のリッジ付き）で N(z_i, A_i⁻¹) から 1 点を引く操作を、ノードを順に回しながら L 回繰り返す（`reproduction/src/model.py:360-466`）。**結合事後分布からの厳密な標本ではない。**
- その後 `scale_Z` で、全ノード・全次元・全標本の二乗平均が 1 になるように一括して尺度を変える（`model.py:468-505`、`em_runner.py:272`）。
- θ̂ は最後の M-step 後の値（10 反復または 40 反復）。
- 計算：`em_runner.py:337-347` → `eval_utils.calc_Q_dual_strict_exp`（`eval_utils.py:186-229`）と `calc_bic_exp`（`eval_utils.py:232-256`）。
- 正規化定数：Poisson の −Σ ln x!（X・Y）、Gaussian-Y の −½ ln 2π をペアごとに加える。Y は上三角（i < j）だけ数える（`0.5 * Σ(ln_p * mask)`）。

### 3.2 Z の事前分布の項と scale_Z（DERIVED、数値で確認済み）

- var_z = 1 なので (1/L)Σ ln p(Z^(l)) = −(nK/2) ln 2π − ½·(1/L)Σ‖Z^(l)‖²。
- scale_Z により (1/L)Σ‖Z^(l)‖² = nK。よって **−2·(Z の項) = nK(1 + ln 2π) =: P_Z**。n = 150 で 1 次元あたり 425.7。
- これは K だけで決まる量で、データにも θ̂ にもよらない（独立集計で誤差 4.5×10⁻¹³、`followup_abc_results_20261126.md` §5）。
- PR #163 命題 C-1：周辺尤度の停留点では E‖Z‖² = nK が成り立つので、P_Z が定数になるのは scale_Z だけの作為ではない。ただし実装は MCEM の各反復で強制的に尺度をそろえるので、EM の更新そのものも変えている（θ̂ の性質への影響は §4.5）。

### 3.3 C_Q と観測データの周辺尤度の関係（DERIVED、既存の恒等式）

- 観測データの対数尤度：ln p(X, Y | θ) = E_q[ln p(X, Y, Z | θ)] + H(q) + KL(q ‖ p(Z | X, Y, θ))。
- C_Q の −2Q̄ は第 1 項だけに当たり、**エントロピー H(q) を含まない。**
- 厳密な事後分布 π で評価する理想化では C_Q* = C_marg + 2H(π)（PR #163）。
- Laplace の正規近似 q_Lap = N(Ẑ, H⁻¹) では 2H_Lap = nK(1 + ln 2π) − ln|H| で、恒等式 **C_Q − C_Lap − 2H_Lap = termA + 2R3** が成り立つ（`RESEARCH_MASTER.md` §20。termA は E-step 標本と q_Lap の差・MC 誤差、R3 は Φ の非 2 次性）。
- 解釈：C_Q は「周辺尤度型の基準 + 2 × 潜在変数の事後エントロピー」で、離散潜在変数の ICL（Biernacki et al. 2000）と同型（LIT、既存の整理）。

### 3.4 K-exp2 での確認（OBSERVED、新規の再集計、Part A の A4）

K-exp2（単一 X の main10・conv40）と混合 X（regime a・b）の C_Lap が OK の全状態で、残差 r = C_Q − C_Lap − 2H_Lap − (p_K − d_K) ln n を計算した（`partA/A4_residual_by_cell_k.csv`）。

- 390 個の（source・系列・regime・K_TRUE・K）セルで、残差の中央値は −110〜+46（セル中央値の中央値 −3.3）。同じセルの 2H_Lap は最大 1,500 程度。
- **C_Lap + 2H_Lap で選んだ K は、C_Q の選択と 329/334 データで一致した**（main10 250/253、conv40 27/27、混合 X regime a 28/28、regime b 24/26）。一致しない 5 件は残差が選択を変えた例で、今回は個別に分析していない。
- 2H_Lap の K に対する形（中央値）：

| セル | K=1 | 3 | 5 | 7 | 8 | 9（K_TRUE） | 10 |
|---|---|---|---|---|---|---|---|
| A-a-9（Poisson-X、方向ごとの信号を固定） | −53 | −67 | −46 | −9 | 20 | 103 | 347 |
| A-b-9（Poisson-X、全体の信号を固定） | 77 | 282 | 531 | 833 | 1022 | 1230 | 1503 |
| O-b-9（Gaussian-X、全体の信号を固定） | 58 | 201 | 300 | 312 | 234 | **121** | 352 |
| B-b-9（Gaussian-X / Poisson-Y） | 187 | 512 | 762 | 894 | 940 | **891** | 1227 |
| 混合 X・regime b・K_TRUE = 9 | 83 | 258 | 425 | 597 | 749 | 922 | 1196 |

**読み取り（DERIVED + OBSERVED）**：

- 1 次元を加えたときの C_Q の追加の重み 2ΔH_Lap は、ガウス近似で Σ_i ln(2πe / λ_i)（λ_i は新しい方向のノード i の事後精度）。λ < 2πe ≈ 17.1 のとき正（PR #163）。
- regime a（A-a-9）では、K_TRUE まで 2H_Lap がほとんど増えない（1 次元あたり 0〜40 程度）。**事後分布が鋭く、C_Q の追加の重みが小さい。** → C_Q でも 10/10。
- regime b の A-b-9 と混合 X では、1 次元あたり約 100〜200 ずつ単調に増える。**方向ごとの情報が 1/K に薄まり、事後分布が広い。** → C_Q は過小選択（0/10）。
- O-b-9・B-b-9 では、K が K_TRUE に達すると 2H_Lap が**減る**（O-b-9：312 → 234 → 121）。Gaussian-X（分散 0.1）が正しい次元を鋭く決めるためと読める（two-gaps Exp B：期待 Fisher 情報の trace が Gaussian 0.1 で 75、Poisson で約 9.8、trace をそろえると Gaussian も C_Q で 0/10）。→ O-b-9 は C_Q で 10/10。B-b-9 は 2H_Lap の水準そのものが高く、C_Q は 5/10（10 反復）・7/10（40 反復）にとどまった。

**結論（INTERPRETATION）**：K-exp2 での C_Q の過小選択は、「C_Q が潜在変数の事後エントロピーを罰則として含み、方向ごとの情報が少ない条件ではその罰則が当てはまりの改善を上回る」ことで、ほぼ説明できる。分布（family）は、この情報量を通じて効く。ただし、どの程度の情報量で切り替わるかの閾値は、残差（termA + 2R3）とデータごとの変動があるので、2πe から直接は予測できない（`RESEARCH_MASTER.md` §21 の NOT ALLOWED：「閾値 2.84 で選択を予測できる」と書かない）。

### 3.5 C_Q の位置づけ（FACT）

- Schwarz BIC ではない（KI-010）。Q ベースの完全データ型（ICL 型）の基準である。関数名・CSV 列名 `BIC` は変更しない。
- 「C_Q は一致性をもつ」は示されていない。

---

## 4. C_Lap の監査

### 4.1 定義と近似している積分（FACT・DERIVED）

```
ln p(X, Y | θ̂, K) = ln ∫ exp Φ(Z) dZ,   Φ(Z) = ln p(Z) + ln p(X | Z, θ̂) + ln p(Y | Z, θ̂)
                 ≈ Φ(Ẑ) + (nK/2) ln 2π − ½ ln|H(Ẑ)|
C_Lap(K) = −2·[上式] + d_K ln N
         = −2ℓ(Ẑ) + ‖Ẑ‖² + ln|H(Ẑ)| + d_K ln N      （var_z = 1、ℓ = ln p(X|Z) + ln p(Y|Z)）
```

- Ẑ は Φ の**同時 mode**（E-step の標本ではない）。開始点は Z_last、減衰付き完全 Newton（H 正定値でなければ勾配方向）、Φ が減らない backtracking、停留条件 max|∇Φ| ≤ 10⁻⁸、H 正定値でなければ値を返さない（`laplace_k_criterion.py:202-276`）。リッジは加えない。
- N = n = 150（working convention、Issue #96 で「RETAIN_N_EQ_n_QUALIFIED」）。

### 4.2 Hessian（FACT・DERIVED、手で再導出して実装と照合した）

∂Φ/∂z_i = −z_i/var_z + Fᵀs_i + w Σ_j R_ij z_j（s_i = (x_i − μ^X_i)/φ、R_ij = (y_ij − μ^Y_ij)·mask_ij）。

H = −∇²Φ の (i,a),(j,b) 成分：

- 対角ブロック：H_ii = I/var_z + Fᵀ diag(c_i) F + w² Σ_j C_ij z_j z_jᵀ
- 非対角ブロック（i ≠ j）：[H_ij]_ab = w² C_ij z_{ja} z_{ib} − w R_ij δ_ab

（c_i は X の曲率 A″/φ、C_ij は Y の曲率。）実装 `negative_hessian`（`laplace_k_criterion.py:149-170`）の `blocks[i,j,a,b] = w²·c_y[i,j]·Z[j,a]·Z[i,b] − w·r_y[i,j]·δ_ab` と一致する。対称性も成り立つ。数値微分との一致は 5.5×10⁻¹⁰（混合 X の tech check）と ~10⁻⁹（Phase 9H）。

- **E-step の A_i はブロック対角（ノードごと）で、C_Lap の H は非対角ブロックを含む完全な nK×nK である。** 非対角ブロックの −w R_ij I の項は、Y の残差が大きいと H の固有値を下げる。これが §4.6 の鞍点に関わる。

### 4.3 各項の導出と「Hessian を加えたから改善した」という説明の誤り（DERIVED）

C_Q − C_Lap を項に分けると（K-exp2 の 4 項分解、`clap_comparison_results.md` §7）：

| 項 | 式 | 意味 |
|---|---|---|
| (1) 評価点 | −2[ℓ̄_MC − ℓ(Ẑ)] | E-step 標本での平均 vs mode での当てはまり |
| (2) 事前密度 | nK(1 + ln 2π) − ‖Ẑ‖² | P_Z と mode での事前密度の差 |
| (3) 体積 | −ln\|H\| | Laplace の体積項 |
| (4) 罰則 | (p_K − d_K) ln n | K によらない |

- **(2) + (3) = 2H_Lap − ‖Ẑ‖²** なので、scale_Z の下では恒等的に **(1) − ‖Ẑ‖² = termA + 2R3**（K によらない罰則の差 (4) を除く）になる。正規近似の下では E_q[−2ℓ] − (−2ℓ(Ẑ)) ≈ tr(H_ℓ H⁻¹) で、‖Ẑ‖² と同じ程度になり打ち消し合う。
- K-exp2 A-b-9 の 1 次元あたりの中央値：(1) +146、(2) +278、(3) −245。合計 +179 は、理想化した 2ΔH_Lap = 425.7 − 245 ≈ 181 とほぼ一致する（OBSERVED）。
- **したがって、C_Q と C_Lap の違いの本質は「C_Q が潜在変数の事後エントロピーを含むこと」であり、ln|H| はそのエントロピーの半分である。** 「Hessian の項を加えたので改善した」は不正確で、正しくは「C_Lap は Z を周辺化して事後エントロピーの罰則を取り除いた（ln|H| はその積分の体積として入る）」である。評価点の違い（(1)）は、主に事前密度の評価点の違い（‖Ẑ‖² vs nK）と打ち消し合う。

### 4.4 d_K ln n の根拠と有効標本数（DERIVED・Issue #96 の結論）

- θ の積分の Laplace 近似で、K に依存するのは F のブロックだけ。F の完全データ情報は O(n)（各列 l は n 個の x_il から推定される）で、周辺の観測情報も O(n) を超えない。正則性と非退化の仮定の下で Θ(n) なので、N = n が主要項として支持される（#96：RETAIN_N_EQ_n_QUALIFIED）。
- 未解決：
  - O(1) の K 依存の定数（ln|J_K| の有限標本の部分、事前分布 π_K(θ)）。
  - Z の Laplace 近似で得た ℓ_Lap に、正確な周辺尤度についての情報量の議論を持ち込むには、導関数のレベルの近似の仮定が要る。
  - 過大な K では §2.3 の特異性で (d_K/2) ln n が過大になる。
- **この定数の不定性は、残る誤選択を左右する大きさである**（`03` §4：A-b-9 の残る過小選択 4 件は、N を 22〜125 にすれば K = 9 が選ばれる。これは基準を変える提案ではなく、余裕を罰則の単位で表したものである）。

### 4.5 θ̂ が周辺尤度の最大化点でないことの影響（DERIVED・UNRESOLVED）

- C_Lap は θ̂ を代入したプラグイン型である。理論上は θ̂ ≈ argmax ℓ_Lap(θ) を前提にする。
- 実際の θ̂ は、(a) 近似 E-step（減衰 Newton・ブロック対角の正規分布・逐次の標本）、(b) scale_Z による尺度の強制、(c) L = 10 の MC 誤差、(d) 10〜40 回の有限反復、による MCEM の値で、ℓ_Lap の最大化点とは一致しない。
- 各 K で ℓ_Lap(θ̂_K) = max ℓ_Lap − δ_K（δ_K ≥ 0）なら、C_Lap は 2δ_K だけ大きくなる。δ_K が K とともに増えるなら過小選択の向きに偏る。
- 既存の観察：A-b-9 では 10 反復と 40 反復で C_Lap の選択が全データで同じで、K = 8 と 9 の差の変化は 1 以下だった（`03` §4）。**検証した反復の範囲では θ̂ の更新は選択に効かない**。ただし ℓ_Lap を直接最大化した θ での値は未計算（Z9-U2、UNRESOLVED）。

### 4.6 Laplace 近似の前提が破れうる点（DERIVED）

1. **積分の次元が n とともに増える**：nK 次元の積分なので、固定次元の Laplace 漸近論はそのまま使えない。精度はノードごとの事後分布の集中度（X の d 列 + Y の n−1 ペアからの情報）に依存する。Y の情報はノードあたり n に比例して増えるので w ≠ 0 なら集中は期待できるが、X 側の情報は d で固定。誤差の大きさは評価されていない（Phase 9J・PR #160 の重点サンプリングは重みが退化：45/48、Z9-U7）。
2. **過大な K での平坦な方向・鞍点**：θ̂ の F に小さい特異値の列があると、Φ がほぼ不変な方向（その部分空間内の回転）が生じ、H がほぼ特異になる。また、余分な方向がほぼ使われていない点は対称性により停留点になりやすく、Y の残差行列 R の最大固有値が大きい（w·λ_max(R) > 1/var_z）と、その方向で H が負になる（鞍点）。保存済み評価の失敗 63 件のうち、H が正定値でない点で止まった 38 件はすべて K > K_TRUE だった（`03` §2）。
3. **多峰性**：開始点を Z_last から Z_mean に変えると、1,386 評価中 4 評価（すべて K > K_TRUE）で別の mode に収束した（Exp A）。mode の一意性は示されていない。

### 4.7 元論文の BIC 型基準との違い（まとめ）

| | 元論文 Eq.(26) | 現行 C_Q | C_Lap |
|---|---|---|---|
| 尤度の項 | 条件付き尤度 ln p(X,Y\|Z,θ)、Z の評価点は不明 | Q 関数（ln p(Z) を含む、E-step 標本で平均） | 周辺尤度の Laplace 近似（Z を積分） |
| Z の扱い | 代入 | 近似事後標本で平均（エントロピーなし） | 同時 mode のまわりで積分 |
| 罰則 | (K+1)d − K(K−1)/2（Gaussian-X） | 同じ（family に応じた定数を加算） | F の数だけ（K によらない分は省略） |
| 既知の偏り（本研究の観察） | 再構成した条件付き型は過大選択 | 情報の少ない条件で過小選択 | 過小選択は減るが残る、過大側の余裕が小さい、計算失敗あり |
| Schwarz BIC か | いいえ（Z を積分していない） | いいえ（ICL 型） | θ について BIC 型、Z について Laplace（厳密な周辺尤度ではない） |

---

## 5. 実装上の指摘と修正案（いずれも既存の結果には影響しない）

### 5.1 Gaussian-Y を Laplace 評価器に入れるときの落とし穴（FACT・DERIVED）

- 現在は `_check_supported` が Gaussian-Y を `UnsupportedLaplacePath` で止めている（`laplace_k_criterion.py:83-91`）ので、既存の結果に影響はない。
- 評価器は Y の score を `(Y − _mean_function(η))·mask`（φ_Y = 1）、曲率を `_variance_function(η)·mask` で作る（`laplace_k_criterion.py:126-136`）。
- consistent モデルの Gaussian-Y では、`_mean_function` は η をそのまま返し、`_variance_function` は **1/σ_Y² で割った値**を返す（`model_dual_expfam_consistent.py:33-47`）。
- したがって、ガードを外すだけでは、**Hessian は正しく 1/σ_Y² で割られ、勾配は割られない**不整合が生じる。正しくは score_y = (Y − η)·mask / σ_Y²、curv_y = mask / σ_Y²（σ_Y は SD で保持されている点に注意）。
- 正規化定数：Φ には −½ ln(2πσ_Y²) をペアごとに含める必要がある。`calc_Q_dual_strict_exp` は −½ ln 2π を、`calc_log_likelihood_Y` は −½ ln σ_Y² を加えているので、Φ の値は一貫している（FACT）。
- 実装案と検証手順は `04_additional_experiment_plan.md` の実験 B。

### 5.2 K ≥ d+2 の罰則（§2.4）

`calc_bic_exp`・`loading_parameter_count` に min{Kd − K(K−1)/2, d(d+1)/2} を使う修正案。現時点の全実験は K ≤ d なので影響はなく、コードは変更していない。

### 5.3 停留判定（`03` §2.3）

max|∇Φ| ≤ 10⁻⁸ という絶対値の判定は、Φ ≈ 10⁴ の大きさでは、Φ の値の比較による backtracking が丸め誤差で決まる領域に入る。将来の protocol では Newton decrement（gᵀH⁻¹g）や相対的な基準を事前に定める案がある。**既存の結果に遡って適用しない。**

---

## 6. この監査で確定したこと・まだ言えないこと

**確定（FACT / DERIVED / 再集計による OBSERVED）**

1. family によってパラメータ数は違う（Gaussian-X は +d、Gaussian-Y・NB-Y は +1）。しかし family を固定した K の選択では定数なので、選択は変わらない（数式と 0/390・0/334 で確認）。
2. K 依存の罰則 Kd − K(K−1)/2 は O(K) 回転不変性から導かれ、rank F = K ≤ d+1 で成り立つ。過大な K では特異モデルになり、BIC 型の罰則の正当化は弱まる。
3. C_Q と C_Lap の選択の違いは罰則ではなく、C_Q が潜在変数の事後エントロピーを含むことから生じる。K-exp2 でも C_Q ≈ C_Lap + 2H_Lap で、選択は 329/334 で一致した。
4. 実装の Hessian（非対角ブロックを含む）は手での導出と一致する。

**まだ言えない（UNRESOLVED）**

- C_Lap の近似誤差の大きさ、θ̂ を ℓ_Lap の最大化点に置き換えたときの選択、d_K ln n の O(1) の定数、C_Q・C_Lap の一致性。
- K_TRUE と最小次元 K_0 の一致（Gaussian-X の K_TRUE = 9、混合 X は未証明）。
