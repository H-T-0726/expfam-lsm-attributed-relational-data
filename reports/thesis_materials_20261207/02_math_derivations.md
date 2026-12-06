# 正式モデルの推定の数式：E-step・M-step・MC-EM・Laplace 近似、分布ごとの勾配とヘッセ行列（2026-12-07）

- 状態：論文用の資料（案）。式はすべて現行の実装（lineage E の intercept 推定器、`formal_model.py` が入口）と照合した。
- 照合したコード：
  - `model_dual_expfam_intercept.py`：[μ | F] の更新、X の対数尤度
  - `model_dual_expfam_percolumn.py`：列ごとの勾配・精度
  - `model_dual_expfam_masked.py`：w0・w の Adam、mask
  - `model_dual_expfam_consistent.py`：安定な数値計算
  - `laplace_k_criterion(_v2).py`：C_Lap
- ラベル：**FACT**（コードで確認）、**DERIVED**（式の導出）。
- モデルの定義と記号は `reports/mu_x_formal_transition_20261206/01_formal_model_spec.md` §1 に従う。

## 1. 分布ごとの量（正準形）

正準形の指数型分布族を p(x | η, φ) = h(x, φ) exp{(T(x) η − A(η)) / φ} と書く。

| 分布 | T(x) | A(η) | A'(η)（平均） | A''(η)（分散関数） | φ | ln h(x, φ) | 支持集合 |
|---|---|---|---|---|---|---|---|
| Gaussian | x | η²/2 | η | 1 | σ² | −x²/(2σ²) − ½ ln(2πσ²) | ℝ |
| Bernoulli | x | ln(1 + e^η) | σ(η) = 1/(1 + e^{−η}) | σ(η)(1 − σ(η)) | 1 | 0 | {0, 1} |
| Poisson | x | e^η | e^η | e^η | 1 | −ln x! | {0, 1, 2, …} |

- 数値計算（FACT）：`ln(1 + e^η)` は安定な softplus、σ(η) は安定な sigmoid で計算する。非有限値が出たら止める（fail_fast）。
- 正式モデルでは X の自然パラメータは η_ic^X = μ_c + f_cᵀ z_i、Y の自然パラメータは η_ij^Y = w0 + w z_iᵀ z_j。

## 2. 完全データ対数尤度と Q 関数

```
ℓ(θ; X, Y, Z) = Σ_i [ −½ z_iᵀ z_i − (K/2) ln 2π ]
              + Σ_i Σ_c [ (x_ic η_ic^X − A_c(η_ic^X)) / φ_c + ln h_c(x_ic, φ_c) ]
              + Σ_{(i,j)∈Ω, i<j} [ (y_ij η_ij^Y − A_Y(η_ij^Y)) / φ_Y + ln h_Y(y_ij, φ_Y) ]
Q(θ | θ_old) ≈ (1/L) Σ_{s=1..L} ℓ(θ; X, Y, Z^(s)),     Z^(s) ~ q(Z | θ_old)（§3）
```

- 各無向ペアは 1 回だけ数える。**extra 1/2 はない**（採用式、KI-001）。
  - 実装は対称行列の全要素の和を 2 で割っており、これは i < j の和と同じ（FACT、`calc_w0`・`calc_w` の `/(2 L φ)`）。
- Ω は学習に使うペアの集合。held-out のペアは mask で除き、0 としては扱わない（FACT）。
- Q_strict は h と事前分布の定数を含めた Q の値（FACT、`eval_utils`）。

## 3. E-step：各ノードのモードと Laplace 近似

z_i 以外（他のノードの Z の現在値と θ）を固定すると、z_i の対数条件付き密度は次のとおり。

```
ψ_i(z_i) = −½ z_iᵀ z_i + Σ_c (x_ic η_ic^X − A_c(η_ic^X)) / φ_c + Σ_{j:(i,j)∈Ω} (y_ij η_ij^Y − A_Y(η_ij^Y)) / φ_Y + const
```

**勾配（DERIVED、FACT：`_calc_gradient`）**

```
∇ψ_i = −z_i + Σ_c f_c (x_ic − A_c'(μ_c + f_cᵀ z_i)) / φ_c + w Σ_{j:(i,j)∈Ω} (y_ij − A_Y'(η_ij^Y)) / φ_Y · z_j
```

**負のヘッセ行列（精度行列）（DERIVED、FACT：`_calc_precision_matrix`）**

```
A_i = −∇²ψ_i = I_K + Σ_c (A_c''(μ_c + f_cᵀ z_i) / φ_c) f_c f_cᵀ + w² Σ_{j:(i,j)∈Ω} (A_Y''(η_ij^Y) / φ_Y) z_j z_jᵀ
```

**分布ごとの具体形**（列 c の寄与。r_ic は残差、v_ic は重み）

| X の分布 | 勾配への寄与 f_c · r_ic | 精度への寄与 v_ic f_c f_cᵀ |
|---|---|---|
| Gaussian | r_ic = (x_ic − μ_c − f_cᵀ z_i) / σ_c² | v_ic = 1/σ_c²（z_i によらない） |
| Bernoulli | r_ic = x_ic − σ(μ_c + f_cᵀ z_i) | v_ic = σ(η_ic)(1 − σ(η_ic)) ≤ 1/4 |
| Poisson | r_ic = x_ic − exp(μ_c + f_cᵀ z_i) | v_ic = exp(η_ic) |

Y についても同じ形になる。Gaussian の残差は (y − η)/σ_Y²、重みは 1/σ_Y²。Bernoulli の重みは σ(1 − σ)、Poisson の重みは e^η。

- すべての分布で A'' > 0 なので、A_i は正定値である（I_K を含む）。ψ_i は凹関数になり、モードは一意に定まる（DERIVED）。
- Newton 法：z_i ← z_i + A_i⁻¹ ∇ψ_i を最大 10 回行う（FACT）。
- 標本：z_i^(s) ~ N(ẑ_i, A_i⁻¹)、s = 1..L（L = 10）。これは事後分布の Laplace 近似からの標本で、厳密な事後分布の標本ではない。
- 各ノードを条件付きで扱い、ノード間の事後相関は無視する（平均場的な近似）。
- `scale_Z`（FACT）：毎反復、すべての標本の平均二乗を 1 にそろえる（中心化はしない）。これは理論的に正当化された処置ではない（theory audit U3）。
- μ の効果（DERIVED）：
  - Gaussian の列では、μ は残差をずらすだけで、精度には入らない。
  - Bernoulli・Poisson の列では、μ が重み v_ic を変える。そのため、μ を 0 に固定すると、z の不確かさの見積もりそのものが変わる。

## 4. M-step

更新の順序（FACT、`em_runner.run_em_experimental`）：[μ | F] → σ_c²（Gaussian の列）→ w0 → w → σ_Y²（Gaussian-Y）。

### 4.1 [μ | F]

Q の X の部分の勾配（DERIVED）を、z̃_i = (1, z_iᵀ)ᵀ、p_c = (μ_c, f_cᵀ)ᵀ として書く：

```
∂Q/∂p_c = (1/L) Σ_s Σ_i (x_ic − A_c'(p_cᵀ z̃_i^(s))) / φ_c · z̃_i^(s)
∂²Q/∂p_c∂p_cᵀ = −(1/L) Σ_s Σ_i A_c''(p_cᵀ z̃_i^(s)) / φ_c · z̃_i^(s) z̃_i^(s)ᵀ    （負定値：列ごとに凹）
```

- **全列が Gaussian の場合（FACT）**：閉じた形 [μ | F] = (Σ_s Xᵀ Z̃^(s)) (Σ_s Z̃^(s)ᵀ Z̃^(s))⁻¹。最小二乗で、M-step の最大値を厳密に与える。
- **それ以外（FACT）**：P = [μ | F]（d × (K+1)）をまとめて Adam で更新する。
  - 勾配は Σ_s Σ_i (x_ic − A_c'(η)) · w_c · z̃_i / L。
  - w_c は、列の分布が混在するとき Gaussian の列で 1/σ_c²、それ以外の列で 1。
  - 設定は lr 0.01、β = (0.9, 0.999)、最大 50 回。最大変化が 1e-6 未満になったら止める。M-step ごとにモーメントを 0 に戻す。
  - DERIVED：Q はこのブロックで凹なので、最適点は一意に存在する（標本の Z̃ が列フルランクのとき）。ただし 50 回の Adam はそこまで解く保証がない。

### 4.2 σ_c²（Gaussian の列）

σ_c² = (1/(nL)) Σ_s Σ_i (x_ic − μ_c − f_cᵀ z_i^(s))²。下限がある（FACT）。

### 4.3 w0・w

勾配（DERIVED、FACT：`calc_w0`・`calc_w`）：

```
∂Q/∂w0 = (1/(L φ_Y)) Σ_s Σ_{(i,j)∈Ω, i<j} (y_ij − A_Y'(η_ij^(s)))
∂Q/∂w  = (1/(L φ_Y)) Σ_s Σ_{(i,j)∈Ω, i<j} (y_ij − A_Y'(η_ij^(s))) · z_i^(s)ᵀ z_j^(s)
```

- w0 → w の順に、それぞれ Adam で更新する（lr 0.01、最大 50 回、tol 1e-8）。Newton 法ではない（PR #196 の正誤表）。
- DERIVED：Q は (w0, w) について凹である（A_Y'' > 0）。Gaussian-Y では最小二乗の閉じた形があるが、実装はそれを使っていない。

### 4.4 σ_Y²（Gaussian-Y）

σ_Y² = (1/(|Ω| L)) Σ_s Σ_{(i,j)∈Ω} (y_ij − η_ij^(s))²（FACT：学習ペアでの MLE）。

### 4.5 Adam の更新式（FACT）

```
g_t = −∇Q(θ_{t−1}),  m_t = β1 m_{t−1} + (1 − β1) g_t,  v_t = β2 v_{t−1} + (1 − β2) g_t²
θ_t = θ_{t−1} − α m̂_t / (√v̂_t + ε),   m̂_t = m_t/(1 − β1^t),  v̂_t = v_t/(1 − β2^t)
```

- 1 回の更新幅は、パラメータごとにおよそ α（= 0.01）以下になる。
- 勾配の大きさに比例しないので、最適点の近くでは行き過ぎて、Q が減ることがある（KI-024）。

## 5. MC-EM の全体

```
初期化（01 §5） → for t = 1..T:
    E-step：全ノードの Newton（§3）→ L 個の標本 → scale_Z
    M-step：§4 の順で 1 回ずつ
    診断：M-step の前後の Q（mstep_q_history）、Q_strict
```

- T は固定（40、または K 選択の旧実験との橋渡しでは 10）。収束の判定はしないので、収束も主張しない。
- E-step が近似（Laplace の標本、L = 10、scale_Z）で、M-step も厳密な最大化でない。そのため、EM の単調性（Q・尤度の非減少）は理論上も保証されない（DERIVED）。

## 6. K 選択の基準

**C_Q**（FACT：`calc_bic_dual`、列名 `BIC`）：

- 式：C_Q = −2 Q_strict + p ln n。
- p は p_K = Kd − K(K−1)/2 に、Gaussian-X なら列数を加えたもの。
- 観測データの周辺尤度ではなく、Q の MC 近似に基づく ICL 型の基準である。**Schwarz BIC ではない（KI-010）。**
- `scale_Z` のため、事前分布の項は −(nK/2)(1 + ln 2π) に固定される。−2Q には次元あたり n(1 + ln 2π) が加わる（n = 150 で約 426）。

**C_Lap v2**（FACT：`laplace_k_criterion_v2`）：

```
Φ(Z) = ℓ(θ̂; X, Y, Z)（推定した θ̂ で固定した完全データ対数密度、Z は n×K 全体）
Ẑ    = argmax Φ（信頼領域法。開始点は Z_last と Z_mean）
H    = −∇²Φ(Ẑ)（nK × nK。ノード間の項 w² … を含む）
ℓ_Lap = Φ(Ẑ) + (nK/2) ln 2π − ½ ln|H|,      C_Lap = −2 ℓ_Lap + p_K ln n
```

- ℓ_Lap は、θ = θ̂ に固定して Z を Laplace 近似で積分した値で、厳密な周辺尤度ではない。
- Ẑ が正定値の極大点で、勾配と証明書の条件を満たすときだけ、状態を OK とする。
- **Gaussian-Y には対応していない**（`UnsupportedLaplacePath`。FORMAL-MAIN の pilot で確認）。

**パラメータ数**（DERIVED）：K に依存するのは p_K だけである。μ（d）、σ_c²、w0・w、σ_Y² は、同じモデルの中で K を選ぶときの argmin を変えない。

## 7. 制限モデル（μ = 0）との関係

- μ ≡ 0 に固定し、[μ | F] の更新を F だけにしたものが制限モデル（2026-12 以前のモデル）。
- 実装では `estimate_mu=False` で、親の推定器とビット単位で一致する（FACT：`test_formal_model.py`、FORMAL-MAIN の pilot で凍結記録 4 件と一致）。
- 真の μ = 0 のデータでは、制限モデルは正式モデルの正しい特殊ケースである（DERIVED）。
- 真の μ ≠ 0 では、制限モデルは誤指定になる。
  - Gaussian 以外の列では、平均の水準を f_cᵀ z_i で表そうとするので、Z が偏る（INTERPRETATION。MUX・KSEL-C の観測と一致する）。
