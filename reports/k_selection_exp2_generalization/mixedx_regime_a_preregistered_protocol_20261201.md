# 混合分布 X・regime a の K 選択実験：事前登録 protocol（2026-12-01）

- 本書は本実験（600 fit）の **実行前** に作成し、同じ commit で `protocol.json` を凍結した。機械可読の正本は
  `expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_regime_a_20261201/protocol/protocol.json`
  （SHA-256 は凍結 commit のメッセージと `run/runinfo.json` に記録）。食い違う場合は JSON を正とする。
- **探索的実験**である。混合 X・regime b（follow-up C、2026-11-26）と単一 X の K-exp2 の結果を見た後に計画した。confirmatory evidence ではない。
- lineage E（`DualExpFamLSMPerColumnConsistent`、prototype、Human Gate 未通過）。C_Q は Q ベースの完全データ型（ICL 型）基準で **Schwarz BIC ではない**。C_Lap はラプラス近似で **厳密な周辺尤度ではない**。

## 1. 研究の問い

Gaussian・Bernoulli・Poisson が混在する属性 X（G5/B5/P5）で regime a の信号設定を使ったとき、生成時の K（K_TRUE = 5・7・9）を C_Q（主）と C_Lap（副）は選べるか。同じ data seed を使う既存の regime b と比べて、選択はどう変わるか。

## 2. 固定条件（regime b と同一）

| 項目 | 値 |
|---|---|
| 生成器 | `data_generator_canonical_mixed.generate_canonical_mixed_data`（canonical-clean-mixed-v1）。数理は変更せず、引数で regime a の値を渡す（wrapper は不要だった） |
| n, d | 150, 15 |
| X | Gaussian 5 列（条件付き分散 0.1）→ Bernoulli 5 列 → Poisson 5 列（この順） |
| Y | Bernoulli |
| K_TRUE / 候補 K | 5・7・9 / 1〜10 |
| データ数・初期値 | 各 K_TRUE で 10 データ、2 初期値（t = 0, 1）→ 600 fit |
| 推定 | `em_runner.run_em_experimental`（family_x_list、numerics_mode='consistent'、failure_policy='fail_fast'、L = 10、MCEM 10 反復） |
| 推定に渡すもの | X、Y、family（正しい family を事前指定）、候補 K、init/mc seed のみ。真の Z・F・K_TRUE は渡さない |
| 禁止 | clip、事後正規化、seed rescue、失敗 fit の再実行・置き換え |

## 3. 変更する条件：regime a

- F = s_a Q、s_a = √(d/6)（Q は d×K の列直交行列）。平均行ノルム² = 0.5 K / 3（1 方向あたりの信号を固定）。
- w = 1.0（K-exp2 の O/A 系列＝Bernoulli-Y の規則）。
- w0 = K-exp2 protocol_v2 の凍結較正表の `a-K` の値（母集団の平均辺確率 0.20）。tech check で `kd.calibrate_bernoulli_w0(1.0, K)` により再計算し一致を確認した。**regime b の w0 は使わない。**

| K_TRUE | f_scale | w | w0（regime a） | 参考：regime b の f_scale / w / w0 |
|---|---|---|---|---|
| 5 | 1.5811 | 1.0 | −2.28763 | 1.2247 / 0.7746 / −1.99901 |
| 7 | 1.5811 | 1.0 | −2.57219 | 1.0351 / 0.6547 / −2.01409 |
| 9 | 1.5811 | 1.0 | −2.83015 | 0.9129 / 0.5774 / −2.02292 |

## 4. seed と regime b との対応

- data_seed = 30,261,126,000 + 1000·K_TRUE + rep（rep 0〜9）。**regime b と同じ seed** を使う。
  init_seed = 10·data_seed + t、mc_seed = 10·data_seed + 5 + t（regime b と同じ規則）。
- 生成器は Z → F の元になる Gaussian 行列 → X の列 → Y の順に乱数を消費する。そのため（tech check で 30/30 データを確認）：
  - **共有されるもの**：Z（ビット一致）、Q（F / f_scale、差 < 10⁻¹²）、Gaussian 列の観測ノイズ。
  - **共有されないもの**：Bernoulli 列・Poisson 列の X、Y（0/30 で一致しない。確率が変わり、Poisson の乱数消費量も変わるため）。
- したがって regime a/b の比較は「同じ潜在構造 Z・方向 Q をもつデータ対」の記述的な対応比較であり、f_scale・w・w0・観測ノイズが同時に変わるので、差を 1 つの要因に帰属しない。
- pilot：data_seed に +6,000,000（regime b の pilot は +5,000,000）、K_TRUE 7・9、rep 100・101。本実験とは重ならない。

## 5. 評価

- **主要評価**：各 K_TRUE で、C_Q の選択が K_TRUE と一致したデータ数（分母 10、Clopper–Pearson 95% CI）。
- 選択規則（regime b と同一。`run_k_exp2_mixedx_highk.analyze_rows` をそのまま使う）：2 初期値の基準値の単純平均の argmin。差が 10⁻⁹ 以下の同点は小さい K。
- C_Q = −2 Q_strict + p ln n、p = Kd − K(K−1)/2 + 5。
- C_Lap = laplace_k_criterion v1（Z0 = Z_last、grad_tol 10⁻⁸、max_iter 200、d_K ln n）を同じ保存状態で評価する。
  - 事前に決めた副次解析：NOT_STATIONARY の評価だけ max_iter 400 で 1 回評価し直す（別に報告）。それ以上の再試行はしない。
- 副次：C_Lap の正解・過小・過大・INCOMPLETE、選択 K の全分布、完了データでの平均・中央値・絶対誤差（n を明記）、初期値間の一致、基準曲線、隣接差、family ごとの尤度の改善、収束診断、regime a/b の対応比較（(K_TRUE, rep) ごと）、C_Q と C_Lap のクロス集計。

## 6. 失敗の規則

- fit：例外・非有限値・retry > 0 は FAILED として 1 回だけ記録する。再実行・再 seed はしない。FAILED を含むデータは両基準で INCOMPLETE。
- C_Lap：20 評価のうち 1 つでも OK でなければ C_Lap は INCOMPLETE。
- 生成器の GeneratorStop：そのデータは INCOMPLETE（再 seed しない）。
- 停止：family 項の閉包の失敗、mode 再計算の不一致、code の sha256 の不一致、tracked file の未コミット変更。
- INCOMPLETE は補完しない。正解率の分母は常に 10。完了データだけの値は n を明記して別に示す。

## 7. 実行

- BLAS スレッド 1、worker 数は凍結時に記録（既定 6）。worker 数で結果が変わらないことを pilot で確認する（4 fit を逐次で再実行してビット一致）。
- 再開規則：fit_id が `per_fit.csv` にあれば完了。メモリ不足（1,500 MB 未満が 2 回）で新規投入を止める。
- AF9 の本実験が終わり、その計算プロセスが終了したことを確認してから開始する。
- NPZ（推定状態と E-step サンプル、M-step の Q 履歴）は gitignore。SHA-256 を `per_fit.csv` に記録する。

## 8. 解釈の規則

- 一致を数えるのは **生成時の K_TRUE** との一致であり、母集団の最小潜在次元 K_0 との一致ではない。混合 X での K の識別可能性は証明されていない（UNRESOLVED）。
- 単一 X の K-exp2 との比較は、生成器・family 構成が違うので記述的にとどめる。
- 「混合分布が原因」「regime a なら必ず K を選べる」「C_Lap は一般に優れている」とは書かない。
- pilot の結果（選択は計算しない）を見て設定を変えない。
