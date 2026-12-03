# 混合分布 X・regime a の K 選択実験：結果レポート（2026-12-01）

- branch `experiment/mixedx-kexp2-regime-a-20261201`（基点 `9d12dc4`）。protocol 凍結 commit `d07f147`、protocol SHA-256 `df45ff94…1797`。
- **探索的実験**である。混合 X・regime b（2026-11-26）と単一 X の K-exp2 の結果を見た後に計画した。confirmatory evidence ではない。
- protocol は本実験の前に凍結し、結果を見た後に条件・閾値・seed・比較対象を変えていない。
- 共通の限定：
  - lineage E（`DualExpFamLSMPerColumnConsistent`、prototype、Human Gate 未通過）
  - C_Q は Q ベースの完全データ型（ICL 型）の基準で、**Schwarz BIC ではない**
  - C_Lap はラプラス近似で、**厳密な周辺尤度ではない**
  - n = 150、d = 15、各条件 10 データ
- ラベル：FACT（一次資料で確認）／DERIVED（数式的導出）／OBSERVED（実験結果）／INTERPRETATION（解釈）／UNRESOLVED（未解決）。
- 記号：
  - **K_TRUE**：データ生成に使った潜在次元。
  - **K_0**：母集団分布を表せる最小の潜在次元。本書の「正解」は **K_TRUE との一致** で、K_0 との一致ではない。混合 X で K_TRUE = K_0 となるか（K の識別可能性）は証明されていない（UNRESOLVED）。
  - s：F の大きさ（f_scale）。w・w0：Y の線形予測子 w0 + w z_iᵀz_j の係数。

## 1. 目的

Gaussian・Bernoulli・Poisson が混在する属性 X（G5/B5/P5）で、信号を regime a（潜在方向 1 つあたりの信号を固定）にしたとき、
C_Q（主）と C_Lap（副）が K_TRUE = 5・7・9 を選べるかを調べる。同じ data seed を使った既存の regime b（全体の信号を固定）と、
データ対ごとに対応させて比べる。

## 2. 既存研究の結果（FACT、すべて lineage E・探索的）

- **単一 X の K-exp2（2026-11-25、8,000 fit）**：
  - regime a では、4 つの family 組合せの全 20 セル（K_TRUE 1〜9）で C_Q が 10/10 だった（`results_report.md` §2）。
  - 同書は「regime a で崩れなかったのは、信号が K とともに強くなる設計のもとでの結果」と限定している（同 §3）。
- **混合 X・regime b（2026-11-26、600 fit、`followup_abc_results_20261126.md`）**：
  - C_Q の正解は K_TRUE = 5・7・9 で 10/6/0 だった。K_TRUE = 9 では全データが過小選択で、選択 K は 6・7・8 だった。
  - C_Lap の正解は 6（INCOMPLETE 4）／10／9 だった。過大選択は 0 だった。

## 3. 新しい実験条件（FACT、`protocol/protocol.json`）

- 固定した条件（regime b と同一）：
  - 生成器 canonical-clean-mixed-v1。X は Gaussian 5（条件付き分散 0.1）→ Bernoulli 5 → Poisson 5 の順、Y は Bernoulli。
  - 候補 K 1〜10、各 K_TRUE で 10 データ、2 初期値、計 600 fit。
  - L = 10、MCEM 10 反復、numerics_mode='consistent'、failure_policy='fail_fast'。
  - 推定に渡すのは X・Y・正しい family の指定・候補 K・seed だけである。
- 変えた条件（regime a）：F = s_a Q、s_a = √(d/6) = 1.5811、w = 1.0。
- w0 は K-exp2 protocol_v2 の凍結較正表の `a-K` の値を使った（母集団の平均辺確率 0.20）。**regime b の w0 は使っていない。**

  | K_TRUE | s（a / b） | w（a / b） | w0（a / b） |
  |---|---|---|---|
  | 5 | 1.5811 / 1.2247 | 1.0 / 0.7746 | −2.28763 / −1.99901 |
  | 7 | 1.5811 / 1.0351 | 1.0 / 0.6547 | −2.57219 / −2.01409 |
  | 9 | 1.5811 / 0.9129 | 1.0 / 0.5774 | −2.83015 / −2.02292 |

- data seed は regime b と同じ 30,261,126,000 + 1000·K_TRUE + rep を使った。
- 共有の範囲（FACT、tech check と独立集計で 30/30 を確認）：
  - **regime b と共有**：Z（ビット一致）、方向 Q、Gaussian 列の観測ノイズ。
  - **共有しない**：Bernoulli 列・Poisson 列の X と Y。確率が変わり、Poisson 列の乱数消費量も変わるため。
- 実行：2026-12-01 04:51〜07:07（8,176.6 s、6 worker）。
- AF9 との関係：AF9 の結果 commit `c62a90a` は 04:40:35 で、本実験の開始より前である。計算プロセスが残っていないことは作業セッションで確認したが、それを示す artifact はない。
- 技術確認：
  - tech check は 27/27 合格した。Y の密度は 0.180〜0.223、Poisson X の最大値は 210 だった。
  - pilot（別 seed、80 fit）は 8/8 合格した。worker 数を変えても結果がビット一致することを確認した。選択は計算していない。

## 4. 評価方法（FACT、事前登録どおり）

- **主要評価**：各 K_TRUE で C_Q の選択が K_TRUE と一致したデータ数。分母は 10、95% CI は Clopper–Pearson。
- 選択規則：2 初期値の基準値の単純平均の argmin。差が 10⁻⁹ 以内の同点は小さい K を選ぶ。regime b と同じ関数（`analyze_rows`）を使った。
- C_Lap は同じ保存状態で評価した（Z0 = Z_last、grad_tol 10⁻⁸、max_iter 200）。20 評価のうち 1 つでも OK でないデータは INCOMPLETE とした。
- 副次解析：NOT_STATIONARY の評価だけを max_iter 400 で 1 回評価し直した。
- INCOMPLETE は補完しない。完了したデータだけの値は n を書いて別に示す。
- regime a/b の比較は (K_TRUE, rep) の対ごとに行った（McNemar 正確検定）。f_scale・w・w0・観測ノイズが同時に変わるので、差を 1 つの要因に帰属しない。

## 5. 実験結果（OBSERVED）

### 5.1 実行の健全性

- **fit**：600/600 OK。失敗・retry・置き換えは 0 だった。
- **基準値の再計算**：C_Q の再計算差は 0、family 項の閉包差は最大 3.6×10⁻¹² だった。
- **C_Lap**（598/600 OK）：NOT_STATIONARY が 2 評価あった（いずれも K_TRUE = 5、初期値 t = 1）。

  | 評価 | grad_inf（200 → 400 回） | Hessian の最小固有値 | 状況 |
  |---|---|---|---|
  | r2・K = 8 | 1.29×10⁻² → 1.16×10⁻² | −0.022 → −0.027 | 正定値でない |
  | r3・K = 5 | 1.80×10⁻⁸ → 1.80×10⁻⁸ | 3.54 | grad_tol 10⁻⁸ をわずかに超えたまま変わらない |

  - 凍結した規則どおり、2 データ（r2・r3）は C_Lap で INCOMPLETE とした。r3 を閾値の近さを理由に OK と扱い直すことはしていない。
- **独立集計**：runner を import しないスクリプトで 36/36 合格した（`independent_tally/tally_checks.json`）。
  - 確認した内容：seed、Z・Q の対応、C_Q の再計算、NPZ の SHA-256 600 件、C_Lap 12 状態の再評価でのビット一致、選択と集計の再導出、regime b の入力が変わっていないこと。

### 5.2 選択結果（分母はすべて 10）

| K_TRUE | C_Q：正解 / 過小 / 過大 / INCOMPLETE | 95% CI | C_Lap：正解 / 過小 / 過大 / INCOMPLETE | 95% CI |
|---|---|---|---|---|
| 5 | **10** / 0 / 0 / 0 | 0.69–1.00 | **8** / 0 / 0 / **2** | 0.44–0.97 |
| 7 | **10** / 0 / 0 / 0 | 0.69–1.00 | **10** / 0 / 0 / 0 | 0.69–1.00 |
| 9 | **10** / 0 / 0 / 0 | 0.69–1.00 | **10** / 0 / 0 / 0 | 0.69–1.00 |

- **選択 K の全分布**：
  - C_Q は全 30 データで K_TRUE を選んだ。
  - C_Lap は完了した 28 データすべてで K_TRUE を選んだ。
  - 完了データでの平均・中央値は K_TRUE と同じで、絶対誤差 0 だった（n = 10・10・10。C_Lap の K_TRUE = 5 だけ n = 8）。
- **max_iter 400 の副次評価**：結果は同じだった（K_TRUE = 5 で正解 8、INCOMPLETE 2）。
- **初期値間の一致**：初期値ごとの選択は、両方そろったデータですべて一致した（C_Q 30/30、C_Lap 28/28）。
- **C_Q と C_Lap**：両方完了した 28 データで、選択はすべて同じだった。
- **基準曲線**（図 E）：全データで K_TRUE が最小だった。隣の K との差の最小値（データ間の最小、`adjacent_gaps.csv`）は次のとおり。

  | 基準 | K_TRUE − 1 との差 | K_TRUE + 1 との差 |
  |---|---|---|
  | C_Q | 108〜423 | 246〜275 |
  | C_Lap | 184〜427 | 53〜70 |

  - C_Q の中で最も小さい差は、K_TRUE = 9 での K = 8 との差（108.3）だった。両基準を通した最小は C_Lap の K_TRUE + 1 側の 53.1（K_TRUE = 9、r9）だった。
  - 中央値の曲線は、regime b の C_Q の K_TRUE = 9（K = 7 付近が最小）とは形が違う。
- **データの記述**：Y の密度は 0.180〜0.223 だった。Poisson X の最大値は K_TRUE = 5・7・9 で 59・170・210 だった。

## 6. regime a / b の比較（OBSERVED、同じ (K_TRUE, rep) の対、各 10 対）

| K_TRUE | 基準 | 正解 a / b | a だけ正解 / b だけ正解 | McNemar 正確 p |
|---|---|---|---|---|
| 5 | C_Q | 10 / 10 | 0 / 0 | 1.0 |
| 7 | C_Q | 10 / 6 | 4 / 0 | 0.125 |
| 9 | C_Q | 10 / 0 | 10 / 0 | 0.0020 |
| 5 | C_Lap | 8 / 6（INCOMPLETE 2 / 4） | 4 / 2 | 0.69 |
| 7 | C_Lap | 10 / 10 | 0 / 0 | 1.0 |
| 9 | C_Lap | 10 / 9 | 1 / 0 | 1.0 |

- **C_Q**：
  - regime b で過小選択だったデータ（K_TRUE = 7 の 4 データ、K_TRUE = 9 の 10 データ）は、regime a ではすべて K_TRUE を選んだ。
  - 逆向き（a で外れて b で正解）は 0 対だった。
  - regime b の K_TRUE = 9 で初期値間の選択が一致しなかった 5 データも、regime a では一致した。
- **C_Lap の INCOMPLETE**：K_TRUE = 5 で、a は r2・r3、b は r0・r5・r6・r8 で、重なるデータはなかった。
- **補正なし**：表の 6 つの検定に多重比較の補正はしていない。10 対の記述的な比較である。

## 7. 考察

- **INTERPRETATION**：混合 X でも、regime a の信号設計では、C_Q と C_Lap はこの条件（n = 150、d = 15、K_TRUE ≤ 9、10 データ）で K_TRUE を選んだ。
  - これは単一 X・regime a の結果と同じ傾向である。
- **OBSERVED**：同じ Z・Q をもつデータ対で、regime a の設定では C_Q の過小選択が起きなかった。
- **INTERPRETATION**：したがって、この条件では、X が混合分布であることだけで過小選択が生じたわけではない。
  - 一方で、a/b では s・w・w0 と、Bernoulli・Poisson 列の X と Y の観測ノイズが同時に変わる。
  - そのため、regime b の過小選択の原因をどれか 1 つ（信号配分・混合分布など）に帰属することはできない（UNRESOLVED）。
- **DERIVED**：regime a では、1 方向あたりの信号は K によらず一定である。
  - F の行ノルム² の平均は 0.5K/3、Y の η の分散（w²K）は K で、どちらも K に比例する。
  - つまり K_TRUE が大きいほど全体の信号が強い。K_TRUE = 9 での成功は、この設計のもとでの結果である。
- **OBSERVED**：C_Lap の K_TRUE + 1 側の余裕（53〜70）は、C_Q（246〜275）より小さい。過大選択は 0 だった。
- **OBSERVED**：regime a の C_Lap の失敗は「NOT_STATIONARY → INCOMPLETE」だけで、誤選択はなかった。
  - r3・K = 5 の評価は勾配が閾値の 1.8 倍で止まっており、Hessian は正定値だった。数値的な下限に近い状況と考えられるが、凍結した規則どおり INCOMPLETE とした。

## 8. 限界

- 各セル 10 データで、正解 10/10 でも 95% CI の下限は 0.69 である。「必ず選べる」とは言えない。
- n = 150・d = 15・K_TRUE 5/7/9・MCEM 10 反復・L = 10 の 1 条件だけである。条件を外れた一般化はできない。
- family の構成（G5/B5/P5、列の順序）は 1 通りだけで、family は正しく事前指定した。
- K_TRUE と K_0 の一致（K の識別可能性）は未証明である（UNRESOLVED）。
- 単一 X との比較は、生成器と family 構成が違うので記述的な比較にとどまる。
- lineage E は prototype である。C_Q は Schwarz BIC ではない。C_Lap は近似で、評価の 2/600 は停留点に達しなかった。
- 人工データだけの結果で、実データでの有効性は示していない。

## 9. 今後の課題（研究者が判断すること。ここでは決めない）

- regime a と b の差を要因に分けるか。例：s と w を別々に変える、Y だけ・X だけ信号を変える。
- 同じ「全体の信号固定」の regime b で、何が K_TRUE = 9 の過小選択を生んだかを調べるか。family 項ごとの寄与は `term_steps_median.csv` にある。
- C_Lap の NOT_STATIONARY の扱い（grad_tol の近くで止まる評価）を、次の protocol で事前に規則化するか。
- 識別可能性（K_TRUE と K_0）の理論的検討。

## 10. 成果物

- 結果：`expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_regime_a_20261201/`（再実行手順と数式・実装の対応は同ディレクトリの `README.md`）
- 図（日本語ラベル）：
  - `analysis/figA_regime_a_CQ_vs_CLap.png`（**主図**：横軸 K_TRUE、縦軸 選択 K、y = x の線）
  - `figB_regime_a_vs_b_C_Q.png`、`figC_regime_a_vs_b_C_Lap.png`、`figD_selected_k_distribution.png`、`figE_criterion_curves.png`、`figF_outcome_breakdown.png`
  - 図 A〜C の下の注記は右端で切れている。注記の全文は次のとおり。凍結した code を変えないため、図は作り直していない。
    > 線＝選択が完了したデータでの平均選択K（n＝完了データ数）。白抜き円＝各データの選択K（円が大きいほど同じKのデータが多い）。未完了（INCOMPLETE）は平均に含めず件数を表示。
  - 図の読み方の注意：
    - 図 A〜C では、系列を ±0.12 だけ横にずらして描いた。そのため y = x の線から上下にずれて見えるが、regime a の選択値はすべて K_TRUE と一致している。
    - 図 F の題の「母数10」は「分母10」の意味である。x ラベルの「K=5」などは K_TRUE を指す。
    - スライドなど図を単独で使う場合は、作図し直す必要がある（凍結した runner は変えず、解析 CSV を読む別スクリプトで新しい出力先に作る）。
- 独立集計：`independent_tally/tally_checks.json`（36/36）
- 独立監査：`reports/k_selection_exp2_generalization/mixedx_regime_a_independent_audit_20261201.md`
- 事前登録：`reports/k_selection_exp2_generalization/mixedx_regime_a_preregistered_protocol_20261201.md`
