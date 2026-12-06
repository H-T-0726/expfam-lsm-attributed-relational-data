# μ_x 付き正式モデルの数式仕様書（案、2026-12-06）

> **2026-12-07 追記**：研究者の指示により、この仕様の μ_x 付きモデルを正式モデルとして採用した（AGENTS.md §1、RESEARCH_MASTER §24）。M-step の推定量は既存の Adam に固定した（§4 の「選べること」は Adam のままに決定）。入口は `expfam/src/experimental/formal_model.py`。下の本文は 2026-12-06 の案のまま。

- **状態：案。** 正式モデルの変更（AGENTS.md §1、RESEARCH_MASTER §6・§7 の更新）は Human Gate で、この文書では行わない。この文書は、承認されたときに canonical docs へ写す内容を固定するためのもの。
- 研究者の方針（2026-12-06）：
  - 修士論文では、提案モデルを最初から η_ic^X = μ_c + f_cᵀ z_i として定義する。
  - 旧モデル（μ なし）で行った実験を、切片付きモデルの結果として書き換えない。
- 記号：FACT（コード・一次資料で確認）／DERIVED（式の導出）／INTERPRETATION／HYPOTHESIS。
- 「現行の実装」は lineage E の prototype を指す：
  - `model_dual_expfam_intercept.py`（`DualExpFamLSMPerColumnConsistentIntercept` など）
  - `em_runner_intercept.py`
  - `laplace_k_criterion_v2.py`

## 1. モデル

```
z_i   ~ N(0, I_K)                                           i = 1..n
x_ic  | z_i      ~ ExpFam_c( η_ic^X = μ_c + f_cᵀ z_i ),      c = 1..d,  family_c ∈ {G, B, P}
y_ij  | z_i, z_j ~ ExpFam_Y( η_ij^Y = w0 + w z_iᵀ z_j ),      i < j（無向、自己ループなし）
```

| 記号 | 意味 |
|---|---|
| θ | μ ∈ ℝ^d、F = [f_1 … f_d]ᵀ ∈ ℝ^{d×K}、σ_c²（Gaussian の列だけ）、w0, w ∈ ℝ（スカラー）、σ_Y²（Gaussian-Y のときだけ） |
| family_c | 列ごとに指定する（`family_x_list`）。**全列が同じ分布の場合は、その特別な場合**（現行の `DualExpFamLSM` の `family_x` に当たる） |
| φ_c | 分散パラメータ。Gaussian は σ_c²、Bernoulli・Poisson は 1。Y も同じで、φ_Y = σ_Y²（Gaussian）または 1 |
| 正準リンク | Gaussian は恒等、Bernoulli は logit、Poisson は log。A' と A'' は各分布の対数正規化関数の 1 階・2 階微分 |

**元論文との関係（FACT）**：
- 元論文（Mikawa et al. 2024）は x_i ~ N(F z_i + μ_x, Σ)、y は Bernoulli。θ は F, μ_x, Σ, σ_z², w0, w で、μ_x は Eq.(11) で推定する。
- 根拠：`reports/k_selection_theory/k_selection_theory_audit_20260822.md` §7.5 と `docs/math_notes/parameter_estimation_equation_check.md` 467・476 行。
- 本モデルは元論文の平均項を、列ごとの指数型分布族の正準リンクの切片へ一般化したもの。

元論文との違い：

| 項目 | 元論文 | 本モデル |
|---|---|---|
| z の事前分散 σ_z² | 推定する | 1 に固定し、`scale_Z` で尺度をそろえる（§3.3） |
| Y 側勾配の 1/2 | 印刷式にある | 採用式（独立導出）に従い、extra 1/2 なし（KI-001） |
| X の分布 | Gaussian だけ | G/B/P を列ごとに指定 |

## 2. 完全データ対数尤度（DERIVED）

```
ln p(X, Y, Z | θ) = Σ_i ln N(z_i; 0, I_K)
                  + Σ_i Σ_c [ (T_c(x_ic) η_ic^X − A_c(η_ic^X)) / φ_c + ln h_c(x_ic, φ_c) ]
                  + Σ_{i<j, (i,j)∈Ω} [ (T_Y(y_ij) η_ij^Y − A_Y(η_ij^Y)) / φ_Y + ln h_Y(y_ij, φ_Y) ]
```

- Ω は観測された（学習用の）ペアの集合で、held-out・欠損のペアは含まない。各無向ペアは 1 回だけ数える。
- Q 関数は、MC-EM の Z の標本 Z^(1..L) での上の式の平均。
- Q_strict は、h_c・h_Y（Poisson の階乗、Gaussian の正規化定数）と事前分布の定数を含めた値。実装は `eval_utils.py` の Q_strict で、X の項は intercept クラスが上書きした `calc_log_likelihood_X`（η = ZFᵀ + μ）を使う（FACT）。

## 3. E-step とラプラス近似

### 3.1 各ノードのモード（FACT：現行の実装、採用式）

z_i 以外を固定し、ln p(z_i | 他) の勾配と精度行列で Newton 法を行う（最大 10 回）：

```
g_i = −z_i + Σ_c f_c (T_c(x_ic) − A_c'(μ_c + f_cᵀ z_i)) / φ_c
           + w Σ_{j≠i, (i,j)∈Ω} (T_Y(y_ij) − A_Y'(η_ij^Y)) / φ_Y · z_j
A_i = I_K + Σ_c (A_c''(μ_c + f_cᵀ z_i) / φ_c) f_c f_cᵀ
          + w² Σ_{j≠i, (i,j)∈Ω} (A_Y''(η_ij^Y) / φ_Y) z_j z_jᵀ
```

- μ は X の自然パラメータの中だけに入る。Gaussian の列では A_c'' = 1 なので、精度は μ に依存しない。
- Σ_{j≠i} に extra 1/2 はない（採用式。旧 0.5 系列とは違う）。

### 3.2 標本

- 各 l = 1..L（L = 10）で、N(mode_i, A_i⁻¹) から z_i を引く（Laplace 近似の提案分布）。
- これは事後分布からの厳密な標本ではない（MC-EM の近似）。

### 3.3 `scale_Z`

- 毎反復、Z の全標本の平均二乗を 1 にそろえる（中心化はしない）。
- 経験的な処置で、理論上の正当化はない（theory audit U3）。
- 帰結（DERIVED）：Q_strict の事前分布の項は −(nK/2)(1 + ln 2π) という K だけで決まる定数になる。

## 4. M-step（FACT：現行の実装、この順に更新する）

| 対象 | 方法 | 限界 |
|---|---|---|
| [μ \| F] | 全列 Gaussian：[1, Z] への回帰の閉じた形。それ以外：[μ \| F] をまとめて Adam（lr 0.01、最大 50 回、tol 1e-6、M-step ごとにモーメントを 0 に戻す）。Gaussian の列は 1/σ_c² で重みを付ける | Adam は回数固定で、M-step の最適点まで解かない |
| σ_c²（Gaussian の列） | 残差 x − μ − Fz の 2 乗平均（下限 floor あり） | — |
| w0 | Adam（lr 0.01、最大 50 回、tol 1e-8） | 最適点の近くで行き過ぎ、Q が減ることがある（YD で確認。PR #196 の正誤表） |
| w | Adam（同じ設定） | 同上 |
| σ_Y²（Gaussian-Y） | 学習ペアでの MLE | — |

**限界として必ず書くこと**：
1. M-step は、回数を固定した Adam の上昇ステップで、最適点まで解かない。**Q の単調増加（EM の性質）は保証されない。** YD の Y のみのモデルで 50 回、MUX-HET で 1 回、Q の減少を記録した。最大の 1 件（−0.343）は未解明。
2. MC-EM は 40 反復で打ち切る。収束判定はない。ITER（80 反復）で主な結論が変わらないことだけを確認した。
3. w0 の最適点からのずれは 6×10⁻⁴ 以下（Gaussian-Y の診断）。

**正式仕様で選べること**（Human Gate。この文書では決めない）：
- 現行のまま Adam を使う（過去の μ 付き実験と同じ推定量になる）。
- Gaussian-Y の (w0, w)、Gaussian 列の (μ_c, f_c) を閉じた形にし、Bernoulli・Poisson は Newton か IRLS にする（単調になる）。この場合は**新しい推定量**になり、過去の結果の再現性の確認が必要。

## 5. 初期化（FACT）

| 対象 | 初期値 |
|---|---|
| μ | 列の平均の正準リンク：Gaussian は平均、Bernoulli は logit(平均)、Poisson は log(平均)。平均は [1e-3, 1 − 1e-3]（Bernoulli）、[1e-3, ∞)（Poisson）に切る。X だけから計算する（`link_of_column_means`） |
| Z・F | `initialize_params` の乱数（init seed）。Bernoulli・Poisson の列の F の行は 0.2 倍する |
| w0・w | Y の観測ペアから。Bernoulli は logit(密度) と w = 0.5、Poisson は log(正の値の平均) と w = 0.1、Gaussian は平均と w = 0.5（σ_Y は標準偏差） |
| seed | init seed と MC seed はデータ seed から決める（K-exp2 の規則：init = ds·10 + t、MC = ds·10 + 5 + t）。初期値は 2 つ（t = 0, 1） |

## 6. K 選択基準とパラメータ数

| 記号 | 数 | K に依存するか |
|---|---|---|
| F（回転の自由度を除く） | p_K = Kd − K(K−1)/2 | する |
| μ | d | しない |
| σ_c²（Gaussian の列） | d_G | しない |
| w0, w | 2 | しない |
| σ_Y² | 1（Gaussian-Y のとき） | しない |

- **C_Q** = −2 Q_strict + p ln n。Q に基づく ICL 型の基準で、**Schwarz BIC ではない**（KI-010）。現行の実装の p は p_K（Gaussian-X ならさらに列数を加える）。
- **C_Lap v2** = −2 ℓ_Lap + d_K ln n。ℓ_Lap は、同時モードのまわりで Z を Laplace 近似で積分した値（開始点は Z_last と Z_mean）。d_K = p_K。厳密な周辺尤度ではない。
- **同じモデルの中で K を選ぶとき**：K に依存しない項（μ・σ・w）は argmin を変えない（DERIVED）。KSEL-C では、`C_Q_with_mu` と `C_Lap_with_mu`（+ d ln n）でも 480 fit で選択が同じだった（FACT）。
- **分布族やモデルの間で比べるとき**（領域 D）：全パラメータ数を使う必要がある。μ の d 個は、比べるモデルが両方とも持っていれば打ち消し合う。
- **K に依存する定数**：
  - C_Q：`scale_Z` のため、−2Q に 1 次元あたり n(1 + ln 2π)（n = 150 で約 426）が加わり、小さい K に有利に働く。
  - C_Lap：Laplace 近似の定数と log det が K の積分として整合している。
  - 2 つの基準を同じ数直線で比べない。
- 元論文の罰則 (k+1)d − K(K−1)/2 は、p_K + d（d は μ か Σ の片方だけ）と同じ形で、EFA の慣行と一致する。

## 7. 対応範囲

| 項目 | 対応 | 備考 |
|---|---|---|
| Y | 無向・対称・自己ループなし。G/B/P | 有向 Y は範囲外。実データでは対称化（OR／AND）を事前に固定する |
| Y の欠損・held-out | mask で除外する（学習で 0 として扱わない） | masked lineage。held-out の漏洩がないことは test で確認済み（Y を +7 しても推定値はビット単位で同一） |
| X の欠損 | **未実装** | 実データでは、完全ケースにするか事前に決めた規則にする。X の mask は新しい実装になる |
| X の分布 | G/B/P、列ごと | カテゴリ、過分散（NB）、CMP、zero-inflation は範囲外。AF で試した CMP は prototype |
| 数値 | consistent numerics（安定な sigmoid・log1p。非有限値は fail_fast） | Poisson の η の上限は事前に記録する |

## 8. 旧モデルとの互換性

- μ ≡ 0 に固定すると旧モデル（AGENTS.md §1 の「バイアスなし」）になる。実装では `estimate_mu=False` が親クラスの推定とビット単位で一致する（PR #195 の test V0、FACT）。
- 旧モデルの実験はほぼすべて μ = 0 で生成したデータを使っている：
  - canonical 生成器 `data_generator_canonical.py` と `_mixed.py` は η = Fz。
  - historical 生成器 `data_generator_expfam.py` も X = ZFᵀ + noise。
  - そのため、旧モデルの実験は**「真の μ = 0 で、μ を既知の 0 に固定した推定」**の結果にあたる。正式モデルの推定量（μ を推定する）とは推定量が違う。
- 対応関係（DERIVED）：真の μ = 0 では、旧モデルは正式モデルの正しい特殊ケースである。μ を推定することの損失（分散の増加）が小さければ、旧結果の向きは正式モデルでも成り立つと予想できる。ただし、それは検証が必要（02 の「橋渡し実験」）。

## 9. 実装上の prototype と正式仕様の違い

| 項目 | 現状（prototype） | 正式化に必要なこと |
|---|---|---|
| クラス | `experimental/model_dual_expfam_intercept.py`（mixin。親は masked・percolumn・consistent） | 正式な系列名（例：lineage F）を決める。`expfam/src/` に置くか、experimental のまま正式系列とするかを決める |
| 列ごとの family | `model_dual_expfam_percolumn.py`（prototype） | 同時に昇格させる（全列同一はその特殊ケース） |
| test | intercept 26 件、MUX 系 27 件（ローカル）。CI は registry・構文・validator だけ | pytest の一部（intercept・numerics・held-out の漏洩）を CI に入れることを検討する |
| 数式文書 | 本文書（案） | AGENTS.md §1、RESEARCH_MASTER §6（E-step・M-step・μ の勾配）と §7（実装対応表）、KNOWN_ISSUES（新しい KI：切片の欠落、Adam の非単調）を更新する。すべて Human Gate |
| 推定量の設定 | Adam（固定回数）、40 反復、L = 10 | §4 の選択を Human Gate で決める。変えるなら pilot で旧推定量との差を測る |
