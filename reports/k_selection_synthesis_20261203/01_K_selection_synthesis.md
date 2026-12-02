# K 選択研究の統合レポート：C_Q と Laplace 型基準 C_Lap（2026-12-03）

- 種類：SYNTHESIS。**新しい MCEM・fit・評価は実行していない。** 数値はすべて commit 済みの一次成果物から取った。表と図は `tools/research_audit/k_selection_synthesis_tables_20261203.py` で生成した（出力 `expfam/results/k_selection/k_selection_synthesis_20261203/`）。
- 基点：branch `docs/k-selection-synthesis-20261203`（親 `4fc4480` = 実験 G の本実行の記録）。main には未マージの系列（K-exp2 → #183 → 監査・v2 → G）の上にある。
- 実装系列：**lineage E**（`DualExpFamLSMConsistent` / `DualExpFamLSMPerColumnConsistent`、prototype、本文採用は Human Gate 未通過）。1/2 なしの採用式。本書の数値を、0.5 あり系列（学会予稿）の結果と同じ表に混ぜない。
- 用語：**C_Q は Schwarz BIC ではない**（Q-based complete-data criterion、ICL 型。関数名・CSV 列名 `BIC` は過去の名前）。**C_Lap は Laplace 近似で、厳密な周辺尤度ではなく、その最大化も保証しない。**
- ラベル：〔FACT〕一次資料・コードで確認、〔DERIVED〕数式の導出、〔OBSERVED〕実験結果、〔INTERPRETATION〕解釈、〔UNRESOLVED〕未解決、〔LIT〕文献。
- 正確な一次資料の場所は付録 A。実験 G の最終確認は付録 B。

---

## 1. 研究背景：潜在次元 K を選ぶ必要性

- 本研究のモデルは、ノード i に K 次元の潜在変数 z_i を置き、属性 X と関係 Y を同時に説明する。K は**潜在構造の複雑さ**を決める。
- K が小さすぎると、データの構造を表しきれない（属性・関係の予測が悪化し、潜在空間の解釈が不完全になる）。K が大きすぎると、余分な次元が雑音に当てはまり、推定が不安定になる（後述の特異性・多峰性）。
- K は観測されないので、データから選ぶ必要がある。**先行研究（Mikawa et al. 2024）は BIC 型の基準で K を選んでいるが、潜在変数 Z の扱いが本文から一意に決まらない**（§4.4）。本研究で X・Y を指数型分布族に一般化すると、分布によってパラメータ数・情報量が変わるので、K の選択基準を改めて検討する必要がある。
- 人工データでは生成時の K（K_TRUE）が分かるので、基準が K_TRUE を選ぶかで性能を調べられる。ただし「K_TRUE を選ぶこと」と「母集団で識別できる最小の次元 K_0 を選ぶこと」は同じとは限らない（§15.4）。

## 2. 対象モデルと指数型分布族

### 2.1 モデル〔FACT、`AGENTS.md` §1〕

```
z_i  ~ N(0, I_K)                                     i = 1..n
x_il ~ ExpFam_X( η_il^X = f_lᵀ z_i )                 l = 1..d（バイアスなし）
y_ij ~ ExpFam_Y( η_ij^Y = w_0 + w z_iᵀ z_j )         i < j（無向ペア）
```

- θ = { F = [f_1, …, f_d]ᵀ ∈ ℝ^{d×K}, w_0, w }（w_0・w はスカラー）。Gaussian-X のとき対角の Σ_X、Gaussian-Y のとき σ_Y² を加える。
- 標準モデルでは X の family は全列で共通。混合 X（列ごとの family）は `model_dual_expfam_percolumn.py` の prototype。

### 2.2 指数型分布族〔FACT・DERIVED〕

自然母数 η、分散母数 φ について

```
p(x | η) = h(x, φ) · exp{ (x η − A(η)) / φ },   E[x] = A′(η),   Var[x] = φ A″(η)
```

| family | A(η) | φ | h(x, φ) | 平均 | 分散関数 A″(η) |
|---|---|---|---|---|---|
| Gaussian | η²/2 | σ² | (2πσ²)^{−1/2} exp(−x²/2σ²) | η | 1 |
| Bernoulli | ln(1 + e^η) | 1 | 1 | σ(η) | σ(η)(1 − σ(η)) |
| Poisson | e^η | 1 | 1/x! | e^η | e^η |

### 2.3 完全データの対数尤度

```
ln p(X, Y, Z | θ) = Σ_i ln N(z_i; 0, I_K)
                  + Σ_i Σ_l [ (x_il f_lᵀ z_i − A_X(f_lᵀ z_i)) / φ_X + ln h_X(x_il) ]
                  + Σ_{i<j} [ (y_ij η_ij − A_Y(η_ij)) / φ_Y + ln h_Y(y_ij) ]
```

観測データの尤度は Z を積分したもの：p(X, Y | θ) = ∫ p(X, Y, Z | θ) dZ（nK 次元の積分。閉形式では計算できない）。推定は MCEM（E-step は Z の近似事後標本 L 個、M-step で θ を更新）。

## 3. K 選択におけるパラメータ数の導出

### 3.1 推定するものの一覧〔FACT、`reports/k_selection_completion_audit_20261201/02_math_audit.md` §1.1〕

| 量 | 次元 | K 依存 | family 依存 | C_Q の p_K | C_Lap の d_K |
|---|---|---|---|---|---|
| F | d×K | あり | なし | Kd − K(K−1)/2 | Kd − K(K−1)/2 |
| w_0, w | 1 + 1 | なし | なし | 数えない | 数えない |
| Σ_X（Gaussian-X、対角） | Gaussian 列数 d_G | なし | Gaussian 列だけ | + d_G | 数えない |
| σ_Y²（Gaussian-Y） | 1 | なし | Gaussian-Y だけ | + 1 | 評価器が非対応 |
| Bernoulli・Poisson の追加母数 | 0 | — | — | 0 | 0 |
| Z | n×K | — | — | パラメータではない | Laplace で積分 |

### 3.2 回転不変性による K(K−1)/2 の差し引き〔DERIVED〕

直交行列 R ∈ O(K) について (Z, F) → (ZR, FR) と変換すると：

- p(Z)：z_i ~ N(0, I_K) は等方的なので Rᵀ z_i も N(0, I_K)。
- X：(Rᵀ f_l)ᵀ (Rᵀ z_i) = f_lᵀ R Rᵀ z_i = f_lᵀ z_i（不変）。
- Y：(Rᵀz_i)ᵀ(Rᵀz_j) = z_iᵀ z_j（不変）。

変数変換（|det R| = 1）で p(X, Y | F, w_0, w) = p(X, Y | FR, w_0, w)。軌道 {FR : R ∈ O(K)} の次元は dim O(K) = K(K−1)/2（rank F = K のとき固定化群は自明）。したがって局所的に識別できる F の自由度は

```
g(K) = Kd − K(K−1)/2
```

成立の仮定：rank F = K ≤ d、回転以外の連続的な不変性がない（var_z = 1 で尺度を固定、X にバイアスなし）、正則性。**K > K_0（過大な候補）では Fisher 情報が退化して特異モデルになり、(g(K)/2) ln n の正当化は弱まる**（Watanabe 2009；Drton & Plummer 2017）〔LIT〕。K ≥ d + 2 では g(K) が d(d+1)/2 を下回り過小に数える（本研究は d = 15、K ≤ 10 なので影響なし）。

### 3.3 分布別のパラメータ数（d = 15、表 T2）

| X / Y | p_K（C_Q） | d_K（C_Lap） | p_K − d_K | K = 1 | K = 5 | K = 9 | K = 10 |
|---|---|---|---|---|---|---|---|
| Gaussian / Bernoulli | g(K) + 15 | g(K) | 15 | 30 / 15 | 80 / 65 | 114 / 99 | 120 / 105 |
| Poisson / Bernoulli | g(K) | g(K) | 0 | 15 / 15 | 65 / 65 | 99 / 99 | 105 / 105 |
| Gaussian / Poisson | g(K) + 15 | g(K) | 15 | 30 / 15 | 80 / 65 | 114 / 99 | 120 / 105 |
| Bernoulli / Gaussian | g(K) + 1 | 非対応 | — | 16 / — | 66 / — | 100 / — | 106 / — |
| 混合 G5/B5/P5 / Bernoulli | g(K) + 5 | g(K) | 5 | 20 / 15 | 70 / 65 | 104 / 99 | 110 / 105 |

（セルの値は p_K / d_K。元論文の罰則 (K+1)d − K(K−1)/2 は Gaussian-X の p_K と同じ。）

### 3.4 分布によってパラメータ数は違うが、K の選択は変わらない〔DERIVED + OBSERVED〕

基準は C(K) = A(K) + [g(K) + c_family] ln n と書ける。c_family（d_G、σ_Y² の 1 など）は K によらないので

```
argmin_K { A(K) + [g(K) + c_family] ln n } = argmin_K { A(K) + g(K) ln n }
```

- 保存済みの全 390 データで、p_K に w_0・w を加える・分散を数えない・元論文型の罰則にする、のどれでも選ばれる K は 0/390 で変わらなかった（completion audit Part A）。
- **family が K の選択に効く経路はパラメータ数ではなく、尤度の形と、潜在変数についての情報量である**（§4.3）。パラメータ数の違いが選択に効くのは、K ごとに family を変える場合・異なる family の基準値を比べる場合・K ≥ d + 2 の場合だけ。

## 4. 従来の C_Q の数式と性質

### 4.1 定義〔FACT、`eval_utils.calc_Q_dual_strict_exp`・`calc_bic_exp`〕

```
Q̄_strict(θ̂) = (1/L) Σ_{l=1}^{L} ln p(X, Y, Z^(l) | θ̂)        （正規化定数 ln h を含む）
C_Q(K)       = −2 Q̄_strict(θ̂) + p_K ln n
```

- Z^(l) は最後の E-step の標本（L = 10）。E-step はノードごとの減衰 Newton と、ノードごとの精度行列 A_i による N(z_i, A_i⁻¹) からの逐次の抽出で、**結合事後分布からの厳密な標本ではない**。
- 抽出後に `scale_Z` で (1/L)Σ_l ‖Z^(l)‖² = nK に尺度をそろえる。

### 4.2 Z の事前分布の項〔DERIVED〕

var_z = 1 なので ln p(Z) = −(nK/2) ln 2π − ½‖Z‖²。scale_Z のもとで

```
−2 · (1/L) Σ_l ln p(Z^(l)) = nK ln 2π + (1/L) Σ_l ‖Z^(l)‖² = nK (1 + ln 2π) =: P_Z
```

P_Z は K だけで決まる（n = 150 で 1 次元あたり 425.7）。データにも θ̂ にもよらない。

### 4.3 C_Q と周辺尤度の関係：事後エントロピーの罰則〔DERIVED〕

任意の密度 q(Z) について、ln p(X, Y | θ) = ln p(X, Y, Z | θ) − ln p(Z | X, Y, θ) を q で平均し、E_q[ln q] を足して引くと

```
ln p(X, Y | θ) = E_q[ ln p(X, Y, Z | θ) ] + H(q) + KL( q ‖ p(Z | X, Y, θ) )
```

q を厳密な事後分布 π にすると KL = 0 なので、理想化した C_Q（厳密な事後平均）は

```
C_Q* = −2 E_π[ ln p(X, Y, Z | θ̂) ] + p_K ln n = C_marg + 2 H(π),
C_marg := −2 ln p(X, Y | θ̂) + p_K ln n
```

つまり **C_Q は「周辺尤度型の基準 + 2 × 潜在変数の事後エントロピー」**であり、離散潜在変数の ICL（Biernacki, Celeux & Govaert 2000）と同じ構造をもつ〔LIT〕。

1 次元を加えたときのエントロピーの増分は、ガウス近似で新しい方向のノード i の事後精度を λ_i とすると

```
2 ΔH ≈ Σ_i ln( 2πe / λ_i )
```

λ_i < 2πe ≈ 17.1 のとき正になる。**方向ごとの情報が少ない（事後分布が広い）条件では、この追加の罰則が当てはまりの改善を上回り、C_Q は K を小さく選びやすい。** K-exp2 の regime b（信号を全体で固定し、方向ごとの信号が 1/K に薄まる）で C_Q が過小選択したことは、この構造でほぼ説明できた（completion audit §3.4。A-b-9 の 2H_Lap は K = 1 で 77、K = 9 で 1,230 と単調に増え、regime a の A-a-9 では K = 9 まで −53〜103 にとどまる）。

### 4.4 元論文の BIC 型基準との違い〔FACT・DERIVED〕

| | 元論文 Eq.(26) | 現行 C_Q |
|---|---|---|
| 尤度の項 | 条件付き尤度 ln p(X, Y \| Z, θ)、Z の評価点は本文から決まらない | Q 関数（ln p(Z) を含む、E-step 標本の平均） |
| 罰則 | (K+1)d − K(K−1)/2（Gaussian-X） | 同じ（family に応じた定数を加算） |
| 本研究の観察 | 条件付き尤度型を再構成するとほぼ常に過大選択（clean n-sweep 61/64 など） | 情報の少ない条件で過小選択 |

**元論文の罰則の数え方を直せば解決する問題ではない**（罰則は同じで、尤度の項が違う）。

## 5. C_Lap を導入する数学的な理由

### 5.1 狙い

§4.3 のとおり、C_Q の問題は「Z を積分せず、平均した完全データ対数尤度を使うため、事後エントロピーが罰則として入る」ことにある。そこで **Z を積分した周辺尤度 ln p(X, Y | θ̂) を近似する**基準を考える。

### 5.2 Z についての Laplace 近似〔DERIVED〕

Φ(Z) = ln p(X, Y, Z | θ̂)、Ẑ を Φ の局所最大点（同時 mode）、H = −∇²Φ(Ẑ)（nK × nK、正定値）とする。Ẑ のまわりの 2 次の Taylor 展開 Φ(Z) ≈ Φ(Ẑ) − ½ (Z − Ẑ)ᵀ H (Z − Ẑ) を積分すると、ガウス積分 ∫ exp{−½ uᵀHu} du = (2π)^{nK/2} |H|^{−1/2} から

```
ℓ_Lap := Φ(Ẑ) + (nK/2) ln 2π − ½ ln|H|   ≈ ln ∫ exp Φ(Z) dZ = ln p(X, Y | θ̂)
C_Lap(K) = −2 ℓ_Lap + d_K ln N,     d_K = Kd − K(K−1)/2,   N = n
```

var_z = 1 では −2Φ(Ẑ) − nK ln 2π = −2ℓ(Ẑ) + ‖Ẑ‖²（ℓ = ln p(X | Z) + ln p(Y | Z)）なので

```
C_Lap(K) = −2 ℓ(Ẑ) + ‖Ẑ‖² + ln|H(Ẑ)| + d_K ln N
```

- d_K ln N の部分は θ についての BIC 型の近似（θ の積分の Laplace 近似で K に依存する主要項）。N = n は Issue #96 の結論（RETAIN_N_EQ_n_QUALIFIED）。K によらない分散の個数は省略（§3.4 により選択は変わらない）。
- **これは厳密な周辺尤度ではない**：(a) θ は積分せず MCEM の θ̂ を代入、(b) Z の積分は 1 つの局所最大点のまわりの 2 次近似、(c) nK 次元の積分で次元が n とともに増えるので、固定次元の Laplace 漸近論はそのまま使えない。

### 5.3 Hessian〔DERIVED、実装 `negative_hessian` と照合済み〕

s_i = (x_i − μ_i^X)/φ_X、R_ij = (y_ij − μ_ij^Y)·mask_ij / φ_Y、c_i・C_ij を X・Y の曲率（A″/φ）として

```
∂Φ/∂z_i = −z_i + Fᵀ s_i + w Σ_j R_ij z_j
H_ii     = I_K + Fᵀ diag(c_i) F + w² Σ_j C_ij z_j z_jᵀ
[H_ij]_ab = w² C_ij z_{ja} z_{ib} − w R_ij δ_ab          (i ≠ j)
```

非対角ブロックの −w R_ij I は、Y の残差が大きいと H の固有値を下げる（鞍点の原因、§7）。数値微分との一致は 10⁻⁹〜10⁻¹⁰。

## 6. C_Q と C_Lap の違い

### 6.1 恒等式〔DERIVED〕

Laplace の正規近似 q_Lap = N(Ẑ, H⁻¹) のエントロピーは

```
H_Lap = ½ ln |2πe H⁻¹| = (nK/2)(1 + ln 2π) − ½ ln|H|,    2H_Lap = nK(1 + ln 2π) − ln|H|
```

で、scale_Z のもとで

```
C_Q − C_Lap = 2 H_Lap + (p_K − d_K) ln n + (termA + 2 R3)
```

termA は E-step 標本と q_Lap の差・MC 誤差、R3 は Φ の非 2 次性（`RESEARCH_MASTER.md` §20）。保存済みの K-exp2 では、C_Lap + 2H_Lap で選んだ K が C_Q と 329/334 データで一致した〔OBSERVED〕。

### 6.2 「Hessian を加えたから改善した」は不正確〔DERIVED〕

C_Q − C_Lap を項に分けると、(1) 評価点 −2[ℓ̄_MC − ℓ(Ẑ)]、(2) 事前密度 nK(1 + ln 2π) − ‖Ẑ‖²、(3) 体積 −ln|H|、(4) K によらない罰則の差。(2) + (3) = 2H_Lap − ‖Ẑ‖² で、(1) と ‖Ẑ‖² はほぼ打ち消し合う。K-exp2 A-b-9 の 1 次元あたりの中央値は (1) +146、(2) +278、(3) −245、合計 +179 で、2ΔH_Lap ≈ 181 とほぼ一致した〔OBSERVED〕。**正しい説明は「C_Lap は Z を周辺化して、事後エントロピーの罰則を取り除いた（ln|H| はその積分の体積として入る）」である。**

### 6.3 比較表（表 T1）

| | C_Q | C_Lap（v1・v2 で式は同じ） |
|---|---|---|
| 尤度の項 | −2·(Q 関数の MC 平均) | −2·(Z の Laplace 近似による周辺対数尤度) |
| Z の扱い | 近似事後標本で平均（エントロピーを含まない） | 同時 mode のまわりで積分 |
| K 依存の罰則 | g(K) ln n | g(K) ln N（N = n） |
| 理論上の位置づけ | ICL 型（周辺尤度型 + 2H(π)） | θ について BIC 型 + Z について Laplace。厳密な周辺尤度ではない |
| Schwarz BIC か | いいえ | いいえ（Schwarz BIC は観測データの最大対数尤度を使う） |
| 計算 | E-step の副産物（追加費用ほぼなし） | nK 次元の mode 探索と nK×nK 行列の分解（K = 10、n = 150 で 1 評価 数秒〜数十秒） |
| 既知の偏り | 情報の少ない条件で過小選択 | 過小選択は減るが残る。過大側の余裕は小さい。多峰性・数値失敗の可能性 |

## 7. Laplace 評価器 v1 の数値的な問題〔FACT・OBSERVED〕

v1（`laplace_k_criterion.py`）：開始点 Z_last、減衰付き完全 Newton（H が正定値でなければ勾配方向）、Φ が減らない backtracking、停留条件 max|∇Φ| ≤ 10⁻⁸、H が正定値でなければ値を返さない。

K-exp2 の保存状態 7,800 評価（main10 6,000・conv40 600・混合 X 1,200）で失敗 63 件（表 T4）：

| status | 件数 | K ≤ K_TRUE | K > K_TRUE | 原因 |
|---|---|---|---|---|
| NOT_STATIONARY | 57 | 19 | 38 | Φ ≈ 10⁴ の大きさでは、Φ の値の比較による backtracking が丸め誤差の領域に入り、絶対値の勾配基準 10⁻⁸ に届かない。38 件は H が正定値でない点（鞍点の近く）で停滞 |
| HESSIAN_NOT_PD | 6 | 0 | 6 | 停留点に着いたが H が正定値でない（鞍点）。余分な方向がほぼ使われていない点は対称性で停留点になりやすく、w·λ_max(R) > 1 だとその方向で H が負になる |

- 失敗により 390 データ中 56 データが INCOMPLETE（選択を確定できない）。失敗は K > K_TRUE に多いが、K ≤ K_TRUE にもある（NOT_STATIONARY 19）。
- 実験 G でも v1 は 2,400 fit 中 13 fit が NOT_STATIONARY（K ≤ K_TRUE 7、K > K_TRUE 6）、12 データが INCOMPLETE。

## 8. 評価器 v2 の改善内容〔FACT・DERIVED〕

v2（`laplace_k_criterion_v2.py` + `trust_region_mode.py`）は **Φ・Hessian・罰則の関数を v1 から import し、式は v1 と同一**。変えたのは mode の探索と収束判定だけ。

### 8.1 信頼領域 Newton（Moré–Sorensen）

Φ を最大化するために、各反復で 2 次モデル m(s) = Φ(Z) + gᵀs − ½ sᵀ H s を ‖s‖ ≤ Δ の範囲で最大化する（g = ∇Φ）。解は

```
(H + λI) s = g,   λ ≥ 0,   H + λI ⪰ 0,   λ (Δ − ‖s‖) = 0
```

を満たす（固有分解で解き、hard case も扱う）。**H が不定値でも負の曲率の方向へ進めるので、鞍点から抜けられる。**

- 保証：Φ が C²、Hessian がリプシッツ連続、上位集合 {Φ ≥ Φ(Z₀)} がコンパクトなら、反復の集積点は 2 次の必要条件（∇Φ = 0、H ⪰ 0）を満たす（Moré & Sorensen 1983；Conn, Gould & Toint 2000）。本モデルの Φ は −½‖Z‖² と上に有界な尤度項の和なので上位集合はコンパクト。**大域最大・有限回の反復での保証ではない。**

### 8.2 収束判定と証明書

- Newton decrement δ² = gᵀ H⁻¹ g ≤ 10⁻¹⁶（非退化な局所最大の近傍で Φ(Ẑ) − Φ(Z) ≈ ½δ²）。加えて max|∇Φ| ≤ 10⁻⁵、λ_min(H) > 0。
- **証明書**：収束点から Newton を 1 ステップ進めたときの C_Lap の変化 |ΔC| ≤ 10⁻⁶。
- 予測改善量が 100·ε·|Φ| を下回る領域では、Φ の比較ではなく δ² の減少で受理する。それ以上減らせない停止は PRECISION_FLOOR として区別する（実データでは 0 件）。

### 8.3 2 開始点と峰の選び方

- 開始点 Z_last と Z_mean（E-step 標本の平均）。OK の開始点のうち **Φ 最大の峰の値を主要値**とする。
- 2 開始点が別の峰に着いたら MULTIMODAL、Φ の順位と局所 Laplace 値 ℓ_Lap の順位が違えば RANK_DISAGREE の印を付ける。λ_min < 0.1 を WEAK_CURVATURE、2 次近似からのずれを NONQUADRATIC、途中で不定値の点を通ったら SADDLE_ENCOUNTERED。

### 8.4 結果（K-exp2 の保存状態、凍結 protocol r3、表 T4・T5・図 F2・F3）〔OBSERVED〕

| | v1 | v2 |
|---|---|---|
| 状態の OK | 7,737 / 7,800 | **7,800 / 7,800**（すべて decrement で収束、証明書の最大 3.7×10⁻⁷） |
| 選択（390 データ）exact / under / over / INCOMPLETE | 325 / 9 / 0 / 56 | **381 / 9 / 0 / 0** |

- v1 の失敗 63 件はすべて回復。**v1 で選択が確定していたデータで K̂ が変わったものは 0**。v2 による新しい過大選択は 0。
- v2 の 2 開始点が別の峰に着いた状態は 108、**すべて K > K_TRUE**。v1 の方が Φ の高い点を見つけた状態が 27 あり（すべて K > K_TRUE）、2 開始点では大域最大を見逃すことが実際にある。
- これは**独立な確認ではない**（v2 は同じデータと v1 の失敗の解析から設計した）。

## 9. K-exp2 の探索的実験〔OBSERVED、表 T3・図 F1〕

- 設計：4 系列（O：Gaussian-X / Bernoulli-Y、A：Poisson-X / Bernoulli-Y、B：Gaussian-X / Poisson-Y、C：Bernoulli-X / Gaussian-Y）× 2 regime × K_TRUE ∈ {1, 3, 5, 7, 9} × 10 データ × 候補 K 1..10 × 2 初期値 = 8,000 fit。n = 150、d = 15、10 反復、L = 10。
  - regime a：方向ごとの信号を固定（F = √(d/6)·Q、w = 1.0）。regime b：全体の信号を固定（F = √(0.5d/K)·Q、w = √(3/K)）。regime a・b は同じ Z・Q を共有するので独立なデータとして数えない。
- C_Q の結果（main10）：40 セル中 37 セルで 10/10。**例外は regime b の高い K：A-b-7 1/10、A-b-9 0/10、B-b-9 5/10（いずれも過小選択）。** 系列 C（Gaussian-Y）は全セル 10/10。過大選択 0。
- C_Lap（系列 O・A・B、系列 C は評価器が Gaussian-Y 非対応）：
  - v1：A-b-7 10/10、A-b-9 6/10（4 過小）、B-b-9 10/10。ただし INCOMPLETE が多い（O-a-3 5/10 など）。
  - v2：全セルで INCOMPLETE 0。A-b-9 6/10（4 過小）以外は 10/10。
- 40 反復（conv40）：A-b-9 C_Q 0/10・v2 6/10、B-b-9 C_Q 7/10・v2 10/10、O-b-9 C_Q・v2 10/10。反復を増やしても C_Q の過小選択は解消しなかった。
- 位置づけ：**探索的**（C_Lap の比較は 8,000 fit の C_Q の結果を見た後に計画した）。各セル 10 データなので、10/10 でも正解率の 95 % 区間の下限は 0.69。

## 10. 混合 X の探索的実験〔OBSERVED、表 T5〕

X を Gaussian 5・Bernoulli 5・Poisson 5 列の混合（Y Bernoulli）、K_TRUE 5/7/9 × 10 データ、lineage E の percolumn consistent。

| regime | K_TRUE | C_Q | v1 | v2 |
|---|---|---|---|---|
| b（mixB） | 5 | 10/10 | 6/10（INCOMPLETE 4） | 10/10 |
| b | 7 | **6/10**（過小 4） | 10/10 | 10/10 |
| b | 9 | **0/10**（すべて過小） | 9/10（過小 1） | 9/10（過小 1） |
| a（mixA） | 5 | 10/10 | 8/10（INCOMPLETE 2） | 10/10 |
| a | 7・9 | 10/10 | 10/10 | 10/10 |

- 単一 family の A 系列と同じ向き（regime b の高い K で C_Q が過小選択、C_Lap は改善）が、混合 X でも観察された。regime a では C_Q も 10/10。
- 位置づけ：探索的（regime a は regime b の結果を見た後に計画）。

## 11. 独立確認実験 G〔OBSERVED、表 T6〜T8・図 F4〜F6〕

### 11.1 設計（凍結 protocol r2.1、SHA-256 `48004e8c…5f3a`、凍結 commit `44aed7d`）

| セル | 役割 | X / Y | regime | K_TRUE |
|---|---|---|---|---|
| G-A-b-9 | PRIMARY-1 | Poisson / Bernoulli | b | 9 |
| G-B-b-9 | PRIMARY-2 | Gaussian / Poisson | b | 9 |
| G-A-b-3 | 対照（過大選択） | Poisson / Bernoulli | b | 3 |
| G-A-a-9 | 対照（regime） | Poisson / Bernoulli | a | 9 |

- 新しい seed（K-exp2 と重複 0）、各セル 30 データ × 候補 K 1..10 × 2 初期値 = 2,400 fit。推定器・評価器は K-exp2・v2 r3 のコードを変更せずに使用。
- 選択：2 初期値の平均 → argmin（差 ≤ 10⁻⁹ は小さい K）、20 値のどれかが OK でなければ INCOMPLETE（正解でないと数える）。
- 主要な検定：セルごとに、帰無仮説 H0「P(v2 だけ正解) = P(C_Q だけ正解)」に対する対立仮説「v2 の正解率 > C_Q の正解率」を、正確な片側 McNemar 検定 p = P(Bin(b + c, ½) ≥ b) で検定し、2 セルに Holm 補正（familywise α = 0.05）。

### 11.2 結果

| セル | C_Q | v1 | v2 |
|---|---|---|---|
| A-b-9 | 0/30（すべて過小） | 24/30（過小 3・INCOMPLETE 3） | **26/30**（過小 4） |
| B-b-9 | 22/30（過小 8） | 28/30（INCOMPLETE 2） | **30/30** |
| A-b-3 | 30/30 | 25/30（INCOMPLETE 5） | 30/30 |
| A-a-9 | 30/30 | 28/30（INCOMPLETE 2） | 30/30 |

対応のある正誤表（a 両方正解、b v2 だけ正解、c C_Q だけ正解、d 両方不正解）：

| セル | a | b | c | d | 片側 p | Holm 後の p | 判定 | Δ = v2 − C_Q | method 10 | method 11 |
|---|---|---|---|---|---|---|---|---|---|---|
| A-b-9 | 0 | 26 | 0 | 4 | 1.49×10⁻⁸ | 2.98×10⁻⁸ | **帰無仮説を棄却** | 0.867 | [0.668, 0.947] | [0.635, 0.956] |
| B-b-9 | 22 | 8 | 0 | 0 | 0.00391 | 0.00391 | **帰無仮説を棄却** | 0.267 | [0.098, 0.444] | [0.070, 0.462] |

- method 10（Newcombe 1998）は n = 30 で被覆率が名目の 95 % を下回ることがある（正確な計算で最小 0.786）。連続性補正つきの method 11 を感度分析として併記した。どちらでも下限は 0 を上回る。
- 対照：A-b-3・A-a-9 とも C_Q・v2 は 30/30。**v2 による過大選択は全セルで 0/30**（片側 95 % 上限 0.095）。
- A-a-9 と A-b-9 は同じ Z・Q を共有する 30 組（独立なデータは 30）：C_Q は 30 組すべてで「regime a でだけ正解」、v2 は 26 組で両方正解・4 組で a でだけ正解。
- 数値計算：MCEM の失敗 0/2,400、v2 OK 2,400/2,400、v1 NOT_STATIONARY 13 fit。独立監査 B1〜B10 PASS。付録 B の最終確認でも一次成果物から同じ値を再現した。

## 12. 実験結果の総合比較（条件ごと。条件をまとめた「一般的な正解率」は作らない）

| 条件（各セル） | データ数 | 位置づけ | C_Q | v1 | v2 |
|---|---|---|---|---|---|
| K-exp2 regime a（O・A・B・C の全 K_TRUE） | 10 × 20 セル | 探索的 | すべて 10/10 | INCOMPLETE が多い | 10/10（O・A・B） |
| K-exp2 regime b、K_TRUE ≤ 5 | 10 × 12 セル | 探索的 | すべて 10/10 | INCOMPLETE が多い | 10/10（O・A・B） |
| K-exp2 A-b-7 | 10 | 探索的 | **1/10** | 10/10 | 10/10 |
| K-exp2 A-b-9（10 反復 / 40 反復） | 10 | 探索的 | **0/10 / 0/10** | 6/10 / 6/10 | 6/10 / 6/10 |
| K-exp2 B-b-9（10 反復 / 40 反復） | 10 | 探索的 | **5/10 / 7/10** | 10/10 / 8/10 | 10/10 / 10/10 |
| K-exp2 O-b-7・O-b-9 | 10 | 探索的 | 10/10 | 10/10・9/10 | 10/10 |
| K-exp2 C（Gaussian-Y）全セル | 10 × 10 セル | 探索的 | 10/10 | 非対応 | 非対応 |
| 混合 X regime b、K_TRUE 7 / 9 | 10 | 探索的 | **6/10 / 0/10** | 10/10 / 9/10 | 10/10 / 9/10 |
| 混合 X regime a、K_TRUE 5・7・9 | 10 | 探索的 | 10/10 | 8〜10/10 | 10/10 |
| **G-A-b-9** | 30 | **確認（事前登録）** | **0/30** | 24/30 | **26/30** |
| **G-B-b-9** | 30 | **確認（事前登録）** | **22/30** | 28/30 | **30/30** |
| G-A-b-3（対照） | 30 | 確認 | 30/30 | 25/30 | 30/30 |
| G-A-a-9（対照） | 30 | 確認 | 30/30 | 28/30 | 30/30 |

**読み方**：C_Q と C_Lap の差が出たのは、regime b（方向ごとの信号が 1/K に薄まる）で K_TRUE が大きい条件だけである。それ以外の条件では両者とも K_TRUE を選んだ。確認の根拠になるのは G の太字の 2 セルだけで、K-exp2・混合 X は探索的な観察である。

## 13. 改善が確認された条件

| 強さ | 条件 | 根拠 |
|---|---|---|
| **確認（事前登録・新しい seed・Holm 補正）** | Poisson-X / Bernoulli-Y、regime b、K_TRUE = 9、n = 150、d = 15、lineage E・10 反復・L = 10 | G-A-b-9：0/30 → 26/30 |
| **確認** | Gaussian-X / Poisson-Y、regime b、K_TRUE = 9、同じ設定 | G-B-b-9：22/30 → 30/30 |
| 確認（害がないこと） | 同じ設定の K_TRUE = 3（regime b）・regime a の K_TRUE = 9 | G の対照：C_Q・v2 とも 30/30、過大選択 0 |
| 探索的 | A-b-7、混合 X regime b の K_TRUE 7・9、40 反復の A-b-9・B-b-9 | K-exp2・混合 X（各 10 データ） |
| 数値計算の改善（K の選択とは別） | v2 は v1 の失敗を回復し、INCOMPLETE を解消 | K-exp2 の 7,800 状態（63 件回復）、G の 2,400 fit（v1 13 件失敗、v2 0 件） |

## 14. 残る過小選択（表 T9）

| 出典 | データ | K_TRUE | K̂（C_Q / v1 / v2） | C_Lap v2 の差（K_TRUE − K̂） | 2 開始点で峰が分かれた状態 |
|---|---|---|---|---|---|
| K-exp2 main10・conv40（同じデータを 2 回） | A-b-KT9-r0 | 9 | 5 / 8 / 8 | 4.48・5.16 | 0 |
| 〃 | A-b-KT9-r1 | 9 | 5 / 8 / 8 | 1.30・1.76 | 0 |
| 〃 | A-b-KT9-r3 | 9 | 6 / 8 / 8 | 9.85・10.79 | 0 |
| 〃 | A-b-KT9-r5 | 9 | 4 / 7 / 7 | 28.83・27.92 | 0 |
| K-exp2 混合 X b | MX-KT9-r5 | 9 | 7 / 8 / 8 | 10.91 | 0 |
| G | G-A-b-KT9-r13 | 9 | 5 / 8 / 8 | 8.66 | 0 |
| G | G-A-b-KT9-r14 | 9 | 6 / 8 / 8 | 10.86 | 0 |
| G | G-A-b-KT9-r26 | 9 | 6 / INCOMPLETE / 8 | 7.32 | 0 |
| G | G-A-b-KT9-r29 | 9 | 6 / 8 / 8 | 1.80 | 0 |

（独立なデータは 9 個：K-exp2 の 4 データは 10 反復と 40 反復で同じデータ。）

**観察〔OBSERVED〕**：

- すべて K_TRUE = 9 の regime b（A 系列 8、混合 X 1）。v2 は 1 次元だけ（1 データは 2 次元）小さい K を選び、C_Q より K_TRUE に近い。
- v1 と v2 で K̂ が同じ（値も 10⁻⁷ の桁で一致）。G の 4 データでは 2 初期値とも K̂ = 8、K = 8・9 の状態に多峰の印はない。**数値計算や開始点の問題ではなく、基準そのものの性質と考えられる。**
- 10 反復と 40 反復で K̂ は変わらず、差もほぼ同じ（K-exp2 の 4 データ）。

**大きさの解釈〔DERIVED〕**：K = 8 から 9 への罰則の増分は (d_9 − d_8) ln n = 7 ln 150 = 35.07。C_Lap の差 Δ = C_Lap(9) − C_Lap(8) = −2[ℓ_Lap(9) − ℓ_Lap(8)] + 35.07 なので、残る過小選択の差 1.3〜10.9 は、**9 番目の次元による Laplace 対数尤度の増加が 12〜17 nats で、BIC 型の罰則の半分 17.5 nats にわずかに届かない**ことを意味する。罰則の境界付近にあり、regime b の K = 9 では 1 方向あたりの信号が 0.5/9 と小さいことと整合する。（K̂ = 7 の A-b-KT9-r5 では、K = 7 → 9 の罰則の増分 15 ln 150 = 75.2 に対し差 28〜29 で、2 次元分の増加は約 23 nats と罰則の半分 37.6 nats を下回る。）

**原因の候補〔UNRESOLVED〕**：(1) d_K ln N の O(1) の定数（ln|J_K|、事前分布）の不定性。N を 22〜125 にすれば K = 9 が選ばれる大きさ（completion audit `03` §4。基準を変える提案ではない）。(2) Laplace 近似の誤差。(3) θ̂ が ℓ_Lap の最大化点でないこと（10 反復と 40 反復で変わらないので、この範囲では効いていない）。(4) n = 150 では 9 番目の方向が母集団で識別できても有限標本では検出できない（一致性の問題）。どれが主因かは分かっていない。

## 15. 多峰性と Laplace 近似の限界

### 15.1 多峰性〔OBSERVED、表 T10・図 F7〕

- v2 の 2 開始点が別の峰に着いた状態：K-exp2 の 7,800 中 108、G の 2,400 中 27。**すべて K > K_TRUE**。峰の間の |ΔC_Lap| は中央値 1.5、最大 8.6（K-exp2）。
- RANK_DISAGREE（Φ の順位と ℓ_Lap の順位が違う）：K-exp2 60、G 16。すべて K > K_TRUE。
- 弱い曲率（λ_min < 0.1）・非 2 次性・鞍点の経由も K > K_TRUE に集中する。鞍点の経由は K ≤ K_TRUE でも起きる（G では K = K_TRUE の A-b-9 の 60 fit すべて）が、収束点は正定値で証明書つき。
- 峰の選び方の感度：Φ 最大・Z_last だけ・Z_mean だけ・峰の C_Lap の最小・最大・log-sum-exp のどれで選んでも、K-exp2 の 390 データの K̂ は変わらなかった。G でも log-sum-exp の診断値で選び直して 120 データとも同じ（事後の探索的な確認）。
- **現在のデータでは、多峰性は選ばれる K から離れた過大な K で現れるので、選択結果には影響しなかった。** ただし、過大な K の C_Lap は峰の選び方によって ±数単位動くので、過大選択に対する余裕の評価はこの条件付きの値に基づく。

### 15.2 Laplace 近似そのものの限界〔DERIVED・UNRESOLVED〕

1. **積分の次元が n とともに増える**（nK = 1,500 次元）。固定次元の Laplace 漸近論（誤差 O(1/n)）は使えない。精度はノードごとの事後分布の集中度に依存し、X 側の情報は d で固定。誤差の大きさは評価していない（重点サンプリングを試みた PR #160 では重みが退化した：45/48）。
2. **単峰の近似**：1 つの峰の値は、多峰の場合に積分全体を過小評価する（対称な 2 峰なら ln 2）。見つかっていない峰の寄与は分からない。
3. **大域最大の保証はない**：v2 が保証するのは 2 次の必要条件まで。K-exp2 では v1 の方が Φ の高い点を見つけた状態が 27 あった。
4. **プラグイン型**：θ̂ は MCEM の値（近似 E-step、scale_Z、L = 10 の MC 誤差、有限反復）で、ℓ_Lap の最大化点ではない。
5. **過大な K での特異性**：d_K ln n は過大な K では過大な罰則になりうる（特異モデルの実対数閾値 λ ≤ d_K/2）。過大選択への頑健性を「罰則で理論的に守られている」と言うことはできない。

### 15.3 「数値的に完了した」「K_TRUE を選んだ」「近似が正確」の区別

| 段階 | 状況 |
|---|---|
| 数値計算が完了した | v2 で確認（K-exp2 7,800、G 2,400、すべて証明書つき） |
| 生成時の K を選んだ | 条件付きで確認（G の 4 セル、K-exp2 の多くのセル） |
| Laplace 近似が周辺尤度を正確に近似している | **検証していない** |

### 15.4 K_TRUE と K_0

- 評価は「生成時の K_TRUE を選んだか」であり、母集団で識別できる最小の次元 K_0 との一致ではない。
- Poisson-X（A 系列）では K_0 = K_TRUE が構成上言える。Gaussian-X（O・B 系列）では Σ_X が未知の対角なので因子分析の識別が必要で、K_TRUE = 9 は Anderson–Rubin の十分条件（d ≥ 2K + 1、d = 15 で K ≤ 7）を満たさない（Ledermann の限界 K ≤ 10 の内側ではある）。B-b-9 の「正解」は K_0 = 9 を前提にしているが、この前提は証明されていない。混合 X も未証明。

## 16. 修論で主張できる内容

### 16.1 主張してよいこと（適用範囲を明記したうえで）

1. 〔DERIVED〕F の自由度は回転不変性から Kd − K(K−1)/2。分布によって K によらないパラメータ数（Gaussian-X の d、Gaussian-Y の 1）が変わるが、分布を固定した K の選択には影響しない。
2. 〔DERIVED〕C_Q は Schwarz BIC ではなく、理想化すると「周辺尤度型の基準 + 2 × 潜在変数の事後エントロピー」（ICL 型）である。方向ごとの情報が少ないとき、この追加の罰則で K を小さく選びやすい。
3. 〔DERIVED〕C_Lap は Z を Laplace 近似で積分した基準で、C_Q との差は主に 2H_Lap（事後エントロピー）である。
4. 〔OBSERVED〕Laplace 評価器 v2（信頼領域 Newton、2 開始点、証明書）は、K-exp2 の保存状態 7,800 と G の 2,400 fit のすべてで、証明書つきの停留点（数値的な厳密局所最大の候補）を与えた。v1 の数値失敗を解消し、v1 で確定していた選択は変えなかった。
5. 〔OBSERVED・確認〕事前登録した確認実験 G（新しい seed、各 30 データ）で、Poisson-X / Bernoulli-Y と Gaussian-X / Poisson-Y の regime b・K_TRUE = 9 において、v2 の C_Lap は C_Q より高い割合で生成時の K を選んだ（0/30 → 26/30、22/30 → 30/30。正確な片側 McNemar 検定、Holm 補正後 p = 3.0×10⁻⁸・0.0039 で帰無仮説を棄却）。同じ設定の対照 2 条件では、C_Q・v2 とも 30/30 で過大選択はなかった。

書き方の例：「n = 150、d = 15 の人工データ（lineage E、MCEM 10 反復）において、事前登録した確認実験で……」と条件を必ず書く。

### 16.2 主張してはいけないこと

- C_Lap は真の周辺尤度を正確に近似する／周辺尤度を最大化する。
- C_Lap は一般に C_Q より優れる。他の n・d・family・実データでも有効。
- C_Lap（または C_Q）は一致性をもつ。
- v2 は大域最大を見つける。
- 「Hessian の項を加えたので改善した」（正しくは事後エントロピーの罰則を取り除いた）。
- C_Q を「BIC」「Schwarz BIC」と呼ぶ。
- G で調べていない条件（Gaussian-Y、混合 X、別の n）で確認された。

## 17. 今後の課題

| 課題 | 重要度 | 内容 |
|---|---|---|
| Laplace 近似の積分精度 | 高（主張の範囲を決める） | 小さい n・K で参照値（重点サンプリング・熱力学的積分など）と比較。現時点では「近似精度は未検証」と書けば足りる |
| 残る過小選択の原因 | 中 | §14 の 4 候補の切り分け。罰則の O(1) の定数と有限標本の検出力が主な候補 |
| 一致性・n への依存 | 中 | n を増やしたときに残る過小選択が消えるか。理論的な一致性の証明は修論の範囲を超える |
| Gaussian-Y への評価器の拡張 | 低（系列 C では C_Q も 10/10） | 勾配と Hessian の 1/σ_Y² の不整合に注意（completion audit §5.1） |
| K ≥ d + 2 の罰則 | 低（現データに影響なし） | min{g(K), d(d+1)/2} にする修正案 |
| K_0 と K_TRUE の関係 | 中（Gaussian-X の解釈） | Gaussian-X で K_TRUE = 9 の識別は未証明 |

詳しい比較と推奨は `02_contributions_limits_and_next_steps.md`。

---

## 付録 A：一次資料

| 内容 | 場所 |
|---|---|
| 数学・実装監査 | `reports/k_selection_completion_audit_20261201/02_math_audit.md`、`03_numerical_failures_and_misselection.md` |
| K-exp2 | `reports/k_selection_exp2_generalization/`（protocol `preregistered_protocol.md`、結果 `results_report.md`・`clap_comparison_results.md`・`followup_abc_results_20261126.md`）、`expfam/results/k_selection/k_exp2_generalization_20261125/` |
| 混合 X | `reports/k_selection_exp2_generalization/mixedx_regime_a_results_20261201.md`、`expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_highk_20261126/`・`mixedx_regime_a_20261201/` |
| Laplace v2 | `reports/laplace_v2_design_20261202/`（`05_math_and_implementation.md`、`09_main_results.md`、protocol r3 SHA-256 `268f83dc…a54b`、凍結 commit `a39398d`）、`expfam/results/k_selection/laplace_v2_main_20261202/` |
| 実験 G | `reports/k_selection_confirmation_G_20261202/`（protocol r2.1 SHA-256 `48004e8c…5f3a`、凍結 commit `44aed7d`、結果 `06_main_results.md`）、`expfam/results/k_selection/k_confirmation_G_main_20261202/`（記録 commit `4fc4480`） |
| 本書の表・図 | `expfam/results/k_selection/k_selection_synthesis_20261203/`（`csv/T1〜T10`、`fig/F1〜F7`、`SHA256SUMS.txt`） |

表・図の対応：

| 依頼された図表 | ファイル |
|---|---|
| K 選択基準の比較表 | `csv/T1_criteria_comparison.csv`（本書 §6.3） |
| 分布別パラメータ数 | `csv/T2_parameter_counts_d15.csv`（§3.3） |
| K-exp2 の選択結果 | `csv/T3_kexp2_selection_main10.csv`、`fig/F1_kexp2_selection.png` |
| v1 と v2 の数値計算の成功率 | `csv/T4_numerical_success_by_k_minus_ktrue.csv`、`fig/F2_v1_v2_numerical_success.png` |
| v1 と v2 の K 選択 | `csv/T5_v1_v2_selection_by_cell.csv`、`fig/F3_v1_v2_selection.png` |
| G の 4 セル | `csv/T6_G_four_cells.csv`、`fig/F4_G_four_cells.png` |
| 主要 2 セルの正誤表 | `csv/T7_G_paired_tables.csv`、`fig/F5_G_paired_tables.png` |
| 正解率の差と区間 | `csv/T8_G_difference_ci.csv`、`fig/F6_G_difference_ci.png` |
| 残る過小選択 | `csv/T9_residual_under_selection_v2.csv`（§14） |
| 多峰性・弱い曲率 | `csv/T10_diagnostic_flags_by_k_minus_ktrue.csv`、`fig/F7_diagnostics_by_k.png` |

T4・T10 は状態（fit）の数を K − K_TRUE ごとに数えたもので、出典（K-exp2 の保存状態・G）は分けてある。正解率をセルをまたいで合算した表はない。

## 付録 B：実験 G の最終確認（commit `4fc4480` の一次成果物から、2026-12-03）

`tools/research_audit/recheck_k_confirm_g_20261203.py`（標準ライブラリのみ。凍結済みの解析・監査スクリプトとは別の実装）→ `expfam/results/k_selection/k_selection_synthesis_20261203/recheck_G.json`：**PASS（問題 0）**。

| 項目 | 結果 |
|---|---|
| `SHA256SUMS.txt` の 13 ファイル | 不一致 0 |
| 凍結 protocol | ファイルの SHA-256 = `FROZEN_SHA256_G.txt` の値 = `48004e8c1e5cf881aae9b1fc487715e42e82ccfea991a9bb097d248ee4425f3a`、status FROZEN |
| 2,400 fit の完全性 | 記録 2,400・一意 2,400・期待 2,400、欠落 0・余分 0。fit OK 2,400、retry・置き換え・seed rescue・NaN 0、M-step での Q の減少 0、G1 と data_equal はすべて真。run_summary：COMPLETE、head `6d28475`、manifest `bfe22f0f…1b95`。per_fit.csv の SHA-256 が run_summary と一致 |
| 独立監査 | `audit.json` の PASS = true、B1〜B10 の全項目 |
| 選択（独自に再計算） | 120 データ × 3 基準で、commit 済みの `selection_by_dataset.csv` と不一致 0 |
| A-b-9 | C_Q 0/30、v2 26/30（表 a 0・b 26・c 0・d 4） |
| B-b-9 | C_Q 22/30、v2 30/30（表 a 22・b 8・c 0・d 0） |
| McNemar・Holm | p = 1.49×10⁻⁸ / 0.00391、Holm 後 2.98×10⁻⁸ / 0.00391、どちらも帰無仮説を棄却。`primary.json` と一致 |
| Newcombe | method 10：[0.668, 0.947]・[0.098, 0.444]、method 11：[0.635, 0.956]・[0.070, 0.462]。`primary.json` と 10⁻¹² 以内で一致 |
| 対照 | A-b-3・A-a-9 とも C_Q・v2 30/30、v1 25/30・28/30（残りは INCOMPLETE）。過大選択はどの基準でも 0 |
| v1 と v2 の数値失敗 | v1 NOT_STATIONARY 13 fit（K < K_TRUE 7、K > K_TRUE 6）、13 fit とも v2 は OK。v1 の INCOMPLETE 12 データは v2 で正解 11・過小 1。v1 で確定していたデータで v2 が K̂ を変えたもの 0 |
| A-b-9 の残る過小選択 | r13・r14・r26・r29：2 初期値とも K̂ = 8、K = 9 との差 8.66・10.86・7.32・1.80、K = 8・9 の状態に多峰の印なし |

- 06 報告書の「棄却」は「帰無仮説を棄却」と明記した（§4・§5・§10、末尾に訂正の記録）。registry の G 行の「棄却」は追記で注記した（既存行は書き換えていない）。
