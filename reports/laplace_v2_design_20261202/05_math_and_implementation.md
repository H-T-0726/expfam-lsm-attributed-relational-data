# 05 数学的な再確認、v2 の実装、単体テストと技術検証の結果（2026-12-02）

- 種類：IMPLEMENTATION / TEST。**既存の 7,800 状態の本評価、新しい MCEM、v1 の置き換え、protocol の凍結はしていない。**
- 研究データとテストデータの区別：
  - 合成データ：単体テスト（21 件）と技術検証（`techcheck`）。テストの中で固定の seed から生成した。
  - 既存の技術 smoke 状態：v1 回帰テストと pilot の処理経路のテストの 2 件だけ。K-exp2 の smoke（本実験と重ならない seed で作った技術検証用の 20 fit。系列 C の 5 件を除く 15 件を使用）。選択は計算していない。

## 1. 数学的な再確認（依頼 §2 の 7 項目）

| # | 項目 | 結論 | 設計への反映 |
|---|---|---|---|
| 1 | Moré–Sorensen 型信頼領域法の保証と条件 | Φ が C²・Hessian がリプシッツ連続・上位集合 {Φ ≥ Φ(Z₀)} がコンパクトなら、反復の任意の集積点は 2 次の必要条件（∇Φ = 0、H 半正定値）を満たす（Moré & Sorensen 1983；Conn, Gould & Toint 2000 定理 6.6.8）。本モデルの Φ は −½‖Z‖² と上に有界な尤度項（Gaussian・Bernoulli は ≤ 定数、Poisson は xη − e^η ≤ x ln x − x）の和なので、上位集合はコンパクト（DERIVED）。**大域最大・厳密な局所最大は保証しない。有限回の反復での保証ではない** | `02` 冒頭・§3 を訂正 |
| 2 | 大域最大・局所最大・2 次停留点 | 大域最大：全空間で Φ が最大。厳密な局所最大：∇Φ = 0 かつ H 正定値（十分条件）。2 次停留点：∇Φ = 0 かつ H 半正定値（必要条件。H が特異なら局所最大でないこともある）。v2 の OK は「H 正定値の停留点（数値的）」＝厳密な局所最大の数値的な候補であり、大域最大の主張はしない | `03` §5・§6 |
| 3 | Φ 最大の峰と局所 Laplace 値最大の峰 | ℓ_Lap,m = Φ_m + (nK/2) ln 2π − ½ ln\|H_m\|。Φ が高く鋭い峰より、Φ が少し低く平らな峰の方が積分への寄与（exp ℓ_Lap,m）が大きいことがある。D-1 は Φ 最大を主とする | 両方を記録し RANK_DISAGREE の印（単体テストで確認） |
| 4 | 多峰性と周辺尤度の近似精度 | 1 峰の値は積分全体を過小評価する（対称な 2 峰なら ln 2）。離れた峰なら ln Σ exp ℓ_Lap,m が近似、重なれば二重計上。見つからない峰の寄与は不明。開始点 2 つで 1 峰しか見つからなくても単峰の証明ではない | `02` §5.2、`03` §6 |
| 5 | Newton decrement による誤差推定の成立条件 | 非退化な局所最大点の近傍で Φ が C³ のとき Φ(Ẑ) − Φ(Z) = ½δ² + O(‖H⁻¹g‖³)。**漸近的な推定で上界ではない**（自己整合関数の大域的な保証は Φ に使えない）。位置誤差 ≈ ‖H⁻¹g‖ は曲率が弱いと大きく、ln\|H\| の誤差は δ² で抑えられない | ε_δ を 10⁻¹⁶ に下げ、証明書（Newton 1 ステップ後の C_Lap の変化）で実測 |
| 6 | 浮動小数点精度で劣化する直線探索の改善 | v1 は Φ の値の比較だけで受理するので、改善量が 1 ulp を下回ると停滞する（`01` §2）。v2 は予測改善量が 100·ε·\|Φ\| 未満なら、Φ ではなく「δ² が減ること（正定値の点）」で受理する。それ以上減らせない停止は PRECISION_FLOOR として通常の収束と区別する | `trust_region_mode.py`、単体テスト 3 件 |
| 7 | Φ・Hessian・罰則を v1 と同一に保てるか | v1 の関数を import して使うので同一。単体テストで Φ と対称化 H のビット一致、v1 のファイルの SHA-256 不変、`loading_parameter_count` の同一性を確認 | `test_v2_uses_v1_functions_unchanged` |

## 2. 実装（新規ファイル。v1 のファイルは変更なし）

| ファイル | 内容 |
|---|---|
| `expfam/src/experimental/trust_region_mode.py` | 汎用の信頼領域最大化器（モデルに依存しない）。Moré–Sorensen の部分問題（固有分解、hard case、決定的な符号規約）、精度の経路、status：CONVERGED / PRECISION_FLOOR / NOT_CONVERGED_MAX_ITER / NOT_CONVERGED_TIME / STATIONARY_NOT_PD / NONFINITE |
| `expfam/src/experimental/laplace_k_criterion_v2.py` | v2 評価器。v1 の Φ・勾配・Hessian・罰則を import。開始点ごとの評価（`evaluate_start`）、峰の判定と主要値の選択（`combine`、モデル非依存）、証明書、診断の印 |
| `tools/research_audit/test_laplace_v2.py` | 単体テスト 23 件 |
| `tools/research_audit/techcheck_laplace_v2_20261202.py` | 合成データの技術検証（時間・メモリ・過大 K の挙動） |
| `tools/research_audit/run_laplace_v2_pilot.py` | 100 状態の技術 pilot の runner（今回は dry-run と、1 状態の処理の smoke 状態でのテストだけ実行） |

**v1 との差**：

| | v1 | v2 |
|---|---|---|
| 探索 | 減衰 Newton。H が不定値で Newton 方向が上昇方向でなければ尺度のない勾配方向。Φ の単調な backtracking | 信頼領域 Newton（厳密な部分問題）。負の曲率の方向を使う |
| 停止 | max\|∇Φ\| ≤ 10⁻⁸ | δ² ≤ 10⁻¹⁶（または PRECISION_FLOOR：δ² ≤ 10⁻¹⁰ で減らせない）＋ max\|∇Φ\| ≤ 10⁻⁵ ＋ λ_min > 0 ＋ 証明書 ≤ 10⁻⁶ |
| 開始点 | Z_last | Z_last と Z_mean。Φ 最大を主、Z_last を副 |
| 記録 | status、勾配、最小固有値 | 上に加え decrement、収束の型、証明書、λ_min・λ_max・条件数、峰の数と各 ℓ_Lap、印、v1 基準を満たすか |
| 評価する量 | Φ(Ẑ) + (nK/2) ln 2π − ½ ln\|H\|、d_K ln n | **同じ** |

## 3. 単体テストと数値的な正確性の検証

### 3.1 単体テスト：23/23 合格（既存の `test_k_exp2_clap_comparison.py` 11 件と合わせて 34/34）

| テスト | 内容 | 依頼の項目 |
|---|---|---|
| test_subproblem_kkt_random | 部分問題 300 件（hard case の構造 60 件を含む）で KKT 条件（(B+λI)s = −G、λ ≥ 0、B+λI 半正定値、相補性） | 最適化の正確性 |
| test_concave_quadratic_illconditioned | 条件数 10⁶ の凹 2 次関数 | 収束 |
| test_exact_stationary_saddle_escape | f = −x² + y² − y⁴ を**ちょうど原点（停留鞍点）**から開始。v1 と同じ手順は原点で「収束」（H 不定値）。v2 は hard case で抜けて y = ±1/√2 の極大へ | 人工的な停留鞍点からの脱出 |
| test_negative_curvature_nonstationary_start | 二重井戸 3 次元 + 条件数 10⁴ の 27 次元。負の曲率の未収束点から開始して極大へ | 負の曲率の未収束点の改善 |
| test_precision_floor_is_distinguished | −10⁴ のオフセットと 10⁻¹¹ の丸め的な雑音。r1 案の ε_δ = 10⁻¹⁰ では勾配 2×10⁻⁷ の点を 0 反復で受理すること（記録）、厳しい閾値では精度の経路で受理されることを確認。雑音のない関数では precision_limited にならない | 精度による停滞と正常な収束の区別 |
| test_precision_floor_status | 勾配に 10⁻⁷ の雑音の床 → PRECISION_FLOOR（CONVERGED と別）。床を認めない設定では NOT_CONVERGED | 同上 |
| test_positive_definite_small_gradient_residual | 正定値で勾配 3×10⁻⁷ が残る点。v1 の基準では NOT_STATIONARY、v2 は decrement で判定 | 正定値 Hessian で微小な勾配が残る場合 |
| test_near_singular_pd | 最小固有値 10⁻⁸ の 2 次関数 | 弱い曲率 |
| test_two_symmetric_modes | 対称な 2 峰を 2 つの開始点から | 2 開始点の比較 |
| test_combine_phi_vs_laplace_ranking_and_lse | Φ 最大と ℓ_Lap 最大が食い違う 2 峰：主要値は Φ 最大、RANK_DISAGREE、log-sum-exp の値、同じ峰の判定、OK の開始点がない場合 | Φ と局所 Laplace 値で順位が違う場合 |
| test_nonfinite_and_invalid_hessian | 非有限の値・勾配・Hessian で NONFINITE、試行点の overflow は棄却 | 非有限値・不正な Hessian |
| test_determinism_generic / test_determinism_model | 同じ入力で 2 回、ビット単位で一致 | 決定性 |
| test_v2_uses_v1_functions_unchanged | v1 の 3 ファイルの SHA-256 不変、Φ・H のビット一致、罰則の関数の同一性 | Φ・Hessian・罰則が v1 と同一 |
| test_finite_difference_gradient_hessian（4 種） | P/B、G/B、B/P、混合 X（G/B/P/P）で勾配・Hessian を中心差分と比較（相対 10⁻⁶） | 有限差分検証 |
| test_exact_integral_w0_gaussian_x | w = 0・Gaussian-X では Φ が Z の 2 次式で Laplace が厳密。閉形式 Σ_i ln N(x_i; 0, FFᵀ + Σ) + Σ_{i<j}[y w0 − ln(1 + e^{w0})] と相対 10⁻⁸ 以内で一致、NONQUADRATIC が付かない | 厳密積分との一致 |
| test_v1_equivalence_on_wellbehaved_synthetic | 単純な合成モデル 3 種で v1 と同じ峰・\|ΔC\| ≤ 10⁻⁶ | v1 との整合 |
| test_evaluate_two_starts_records_both | 2 開始点の記録と、主要値が Φ 最大であること | 2 開始点 |
| test_regression_smoke_states | 既存の技術 smoke 状態 15 件で v1 回帰（下記 §3.2） | v1 で正常だった状態の回帰 |
| test_pilot_evaluate_pair_on_smoke_states | pilot runner の 1 状態の処理（v1 再計算・証明書・v2・G1）を smoke 状態 3 件で実行 | pilot の準備 |

### 3.2 v1 回帰（技術 smoke 状態 15 件、OBSERVED）

- 14 件で v1 と同じ峰。差 C_v2 − C_v1 は、**v1 自身の Newton 1 ステップの証明書とほぼ同じ大きさ**だった（例：K = 10・λ_min = 0.0086 で −1.750×10⁻⁶ に対し証明書 1.758×10⁻⁶。λ_min ≥ 2 の状態では差 ≤ 10⁻⁸）。
  - 意味：**v1 の値には、曲率が弱い状態で最大 ~10⁻⁶ の数値誤差がある**。選択の余裕（1 以上）に比べて無視できる。
  - これを受けて G1 の許容値を max(10⁻⁶, 2 × v1 の証明書) にした（r1 の 10⁻⁶ 固定では、正しい v2 が誤って停止に引っかかる）。
- 1 件（O-a、K_TRUE = 1 に K = 10）で、**v2 は同じ Z_last から別の峰に着いた**（RMS 差 0.58、Φ が 0.66 高く、C_Lap が 1.45 低い）。過大な K で多峰性があり、v2 は v1 より Φ の高い峰に着くことがある。この向き（過大な K の C_Lap が下がる）は、**過大選択の余裕を縮める方向**に働く。

### 3.3 合成データの技術検証（OBSERVED、`techcheck/techcheck_synthetic.csv`）

4 種（P/B、G/B、G/P、混合 X）× seed 2 × 当てはめる K ∈ {3, 6, 10}、K_TRUE = 3、n = 150、d = 15。過大な K の θ は真の F に小さい列（0.05·N(0,1)）を加えたもの。**閾値の調整には使っていない。**

| K | 件数 | v1 OK | v2 OK | 収束の型 | 証明書の最大 | 多峰 | RANK_DISAGREE | WEAK_CURV | NONQUAD | 負の曲率を経由 | \|C_v2 − C_v1\| > 10⁻⁶ | 平均時間 v1 / v2（2 開始点） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3（= K_TRUE） | 8 | 8 | 8 | decrement 16/16 | 5.9×10⁻⁹ | 0 | 0 | 0 | 0 | 0 | 0（差 ≤ 4×10⁻⁹） | 0.06 s / 0.35 s |
| 6 | 8 | 8 | 8 | decrement 16/16 | 2.6×10⁻⁷ | 5 | 3 | 8 | 8 | 8 | 4（−2.53〜+1.23） | 1.3 s / 7.0 s |
| 10 | 8 | 8 | 8 | decrement 16/16 | 6.9×10⁻⁷ | 3 | 0 | 8 | 8 | 8 | 5（−4.95〜+0.61） | 6.1 s / 45.5 s |

読み取り：

- K = K_TRUE では v2 は v1 と 4×10⁻⁹ 以内で一致し、印も付かない。
- 過大な K では、**多峰性が普通に現れ**（16 件中 8 件）、v2 の主要値は v1 から ±数単位ずれる。ずれは両方向にある（v2 の主要値は Φ 最大で、ℓ_Lap 最大ではないため、C_Lap が上がることもある）。
- WEAK_CURVATURE と NONQUADRATIC は過大な K のすべての状態に付き、K = K_TRUE には付かなかった。**現在の閾値では、これらの印は「過大な K の状態」とほぼ同じ情報しか持たない**可能性がある（閾値は変えずに記録し、解釈で注意する）。
- 計算時間：過大な K で v2 は v1 の 5〜8 倍（2 開始点の合計。開始点あたりでは 3〜4 倍）。反復は 15〜80 回で、うち 8〜21 回が不定値の点（固有分解を要する）だった。

### 3.4 アルゴリズムの設定への依存（OBSERVED、合成データ）

- 初期半径を Δ₀ = 1 から Δ₀ = √(nK) に変えた比較（K = 10 の 4 件）：時間は明確に改善せず（13〜30 s → 19〜35 s）、**2/4 件で別の峰に着いた**（Φ の差 0.92、0.56）。
- Δ₀ = 1 を維持した。この結果は、過大な K での主要値が開始点の集合だけでなく、アルゴリズムの設定にも条件づけられることを示す（`02` §5.2 に記載）。

### 3.5 計算負荷（1 スレッド）

| 項目 | 実測 |
|---|---|
| nK = 1,500 の固有分解 / Cholesky | 0.61 s / 0.05 s |
| v2 の 1 評価（K = 10、合成、2 開始点） | 21〜74 s |
| ピークのトレース済みメモリ（K = 10） | 104 MB |
| 実データの v1（OK の評価） | 平均 0.76 s、K = 10 で平均 2.8 s（`evaluations.csv`） |

**本評価の見積もり（暫定、pilot で確定する）**：v1 の 7,800 評価は約 6,000 CPU 秒。v2 は過大な K で 5〜8 倍とすると約 3.6〜4.8 万 CPU 秒（10〜13 CPU 時間）、6 worker で 2〜2.5 時間。上限 1,000 回に多く達すると増える。メモリは 6 worker で 1 GB 未満。

## 4. 想定される未解決事項

1. **過大な K での多峰性**：v2 は多くの過大な K の状態で峰を 2 つ見つけると予想される。主要値（Φ 最大）は積分全体を表さず、開始点とアルゴリズムの設定に依存する。過大選択の判定（P2）は、この条件つきの値に基づくことになる。
2. **v2 が過大な K の C_Lap を下げる方向**：v1 より Φ の高い峰に着くと、過大選択の余裕が縮む。P2 の結果は v1 の「過大選択 0」を弱める方向に出る可能性がある。これは v2 の欠陥ではなく、v1 が低い峰で評価していた可能性を示す。
3. **印の識別力**：WEAK_CURVATURE・NONQUADRATIC が過大な K で常に付くなら、Laplace 近似が不適切な評価を区別する手段になっていない。
4. **Laplace 近似の誤差そのもの**：v2 では減らない。
5. **時間上限**：pilot の実測で決める。上限に達した評価は NOT_CONVERGED のまま。
6. **数学的な保証の範囲**：2 次の必要条件までで、大域最大ではない。
