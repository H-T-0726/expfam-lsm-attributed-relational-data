# C 系列（fixed）と E 系列（objective-consistent）の対応確認（2026-12-03）

- 種類：AUDIT（read-only ＋ 軽量検証）。**新しい MCEM・fit はしていない。** 実行したのは既存テスト 2 本と、生成器で真の η の範囲を数えるスクリプト（MCEM なし）だけ。
- branch：`audit/thesis-direction-20261203`（base `origin/main` = `eb6f4c8`）。
- ラベル：FACT / DERIVED / OBSERVED / INTERPRETATION / JUDGMENT。

## 0. 結論

1. **数学的には同じ推定量である**〔FACT：コード、DERIVED〕。E 系列（`DualExpFamLSMConsistent`）は C 系列（`DualExpFamLSMFixed`）を継承し、変えたのは次の 2 点だけ。
   - pair mask（全ペア観測なら作用しない）。
   - Bernoulli・Poisson の平均・曲率・対数尤度の数値計算（η の clip と曲率の下限をやめ、目的関数と score・曲率を厳密に一致させた）。Gaussian の経路は変更なし。
2. **同じデータ・同じ分布なら、η が legacy の clip の内側にある限り、計算は同じになる**〔FACT：既存テスト PASS〕〔OBSERVED：fixed_official の生成条件では真の η は clip の内側〕。
3. **推定条件の違いは系列ではなく実験ごとの設定にある**（生成器、L、反復数、Z の点推定、RMSE の定義）〔FACT〕。C 系列の結果と E 系列の結果を並べるときに注意が要るのは、この設定の違いである。
4. **既存結果で整合性を説明できる。** 橋渡しのための新しい実験は提案しない〔JUDGMENT〕。残る不確かさは 1 点（fixed_official が NaN 時のリトライを記録していないこと、§4）。これは本文に一文書けば足りる。
5. **前回の総合監査の記述を訂正する。** PR #160〜#162 が比べたのは「旧 0.5 推定器（OLD）と E 系列」で、C 系列は含まない。また、Z 以外のパラメータの RMSE（F・Σ・μ_Y・μ_X・w0・w）は、0.5 系列のシナリオ実験（`exp_scenario_lib.py` の `METRICS`）で記録されている（前回は「未確認」と書いた）。

## 1. 数学的な違い〔FACT〕

| 項目 | C：`model_dual_expfam_fixed.py` | E：`experimental/model_dual_expfam_consistent.py` |
|---|---|---|
| 継承 | `DualExpFamLSM`（Y 側の 0.5 を除去） | `DualExpFamLSMMasked` → `DualExpFamLSMFixed` |
| E-step の Y 側（勾配・精度） | extra 1/2 なし | 同じ（mask=None なら Fixed と数値的に同一、`test_masked_full_equals_fixed` PASS） |
| Bernoulli の平均 | `1/(1+exp(−clip(η, ±500)))` | 符号で分けた安定な sigmoid（数学的に同じ） |
| Bernoulli の曲率 | `clip(s(1−s), 1e-8, ·)` | `s(1−s)`（下限なし） |
| Poisson の平均・曲率 | `exp(clip(η, −20, 10))`、曲率の下限 1e-8 | `exp(η)`、オーバーフローは明示的なエラー |
| 目的関数（strict-Q） | clip した値で評価（clip の外で score と不一致：PC-001・PC-002、KI-015） | 正準形のまま評価（`logaddexp` など） |
| Gaussian の X・Y | — | **継承して変更なし**（回帰テストで一致） |
| 失敗時 | NaN なら Z を前回値に置き換え、Newton の α を半分にしてリトライ | `failure_policy='fail_fast'` なら即停止（G はリトライ・置き換え・seed rescue 0 を記録） |

**DERIVED**：差が出るのは、(a) Poisson の η が [−20, 10] の外に出る、(b) Bernoulli の |η| が約 18.4 を超える（s(1−s) < 1e-8）場合だけである。(b) は下限 1e-8 と真の値（< 1e-8）の差がもともと 1e-8 未満なので、精度行列への影響は無視できる大きさである。実質的な差は (a) の Poisson の裾だけ。

## 2. 同じデータ・同じ分布での差〔FACT・OBSERVED〕

- 既存テスト（本監査で実行、すべて PASS）：
  - `expfam/src/experimental/test_experimental_models.py`：`test_masked_full_equals_fixed` を含む全件（"ALL TESTS PASSED"）。
  - `expfam/src/experimental/test_objective_consistent_numerics.py`：9/9。clip の内側では legacy と consistent が一致すること、Gaussian の尤度・勾配・精度・F 更新・Σ 更新・σ_Y² 更新の回帰一致、clip の外での legacy の不一致（PC-001：η=11.5、x=3 で score −22023 と目的関数の勾配 0）を確認する。
- 軽量検証（MCEM なし）：fixed_official の Exp1・Exp4 の生成規則（`generate_dual_data`、n=150、d=15、K=3、seed = base + 100·trial、各シナリオ 10 データ）で真の η を数えた。スクリプトは保存していない（scratchpad で実行）。

| シナリオ | 真の X / Y | max \|η_X\| | max \|η_Y\| | clip・下限の外に出たセル |
|---|---|---|---|---|
| A | Poisson / Bernoulli | 3.85 | 18.03 | X 0、Y 0 |
| B | Gaussian / Poisson | 3.15 | 5.78 | X 0、Y 0 |
| C | Bernoulli / Gaussian | 3.91 | 5.58 | X 0、Y 0 |

**OBSERVED**：真値では legacy の clip に一度も当たらない。A の Y の最大 18.03 は Bernoulli の下限の境界（約 18.4）に近いが、(b) の理由で影響は無視できる。推定の途中の η（初期値・反復中の値）は記録がないので数えていない。ただし informed init は非 Gaussian の F を 0.2 倍に縮めるので、clip の外に出る方向ではない（INTERPRETATION）。

**既存の直接比較は存在しない**〔FACT〕：同じデータで C と E を両方 fit した成果物は registry・reports にない（`objective_consistency_fix_20260821.md`：「過去結果は再計算していない」）。

## 3. MCEM の推定条件の違い〔FACT〕

| 項目 | C：fixed_official（Exp1〜4） | E：K-exp2・G・H | E：M1・E1・#168・AF |
|---|---|---|---|
| EM ループ | 各 run スクリプト内の独自ループ | `em_runner.run_em_experimental`（docstring：`run_em_dual` と同じ構造） | 同左 |
| 初期化 | `initialize_params(true_params=…)`。true_params が使われるのは `var_f` の記録値だけで、推定には使われない（`reproduction/src/model.py` L.101–129） | `true_params=None`。Z・F 乱数、w0・w・F の informed init は同じ規則 | 同左 |
| L / 反復 | 5 / 8 | 10 / 10 | 5 / 8 |
| Newton | 最大 10 回、α=0.5（NaN で半分） | 同じ（fail_fast） | AF9 は trust-exact |
| scale_Z | あり | あり | あり |
| 生成器 | `data_generator_expfam.generate_dual_data`（historical、KI-021） | `data_generator_canonical`（regime a/b） | `data_generator_canonical_mixed` ほか |
| Z の点推定 | 最後の標本 Z_last | C_Q は E-step 標本、C_Lap は同時 mode | joint posterior mode が主、last・mean5 が副 |
| RMSE(Z) | Procrustes（`procrustes_rotation`） | K 選択では RMSE は主指標でない | 回転だけの Procrustes |

## 4. C_Q と目的関数の違い〔FACT〕

- 罰則は同じ：`calc_bic_dual`（C）と `calc_bic_exp`（E）はどちらも p_K = Kd − K(K−1)/2 + d（Gaussian-X）+ 1（Gaussian-Y）。混合 X では Gaussian 列の数。
- Q_strict：C は `calc_Q_dual` に Poisson の −Σln x!・−Σln y! を加える。E の `calc_Q_dual_strict_exp` は同じ定数を観測（mask）上三角ペアに限って加え、尤度は consistent 版で評価する。全ペア観測・clip の内側なら同じ値になる（DERIVED）。
- 残る不確かさ：fixed_official の CSV には NaN 時の置き換え・リトライの回数を記録する列がない（`fixed_exp2_n_sweep_summary.csv` の列は `success`・`error_message` まで）。そのため「実際の run が legacy のリトライ経路を一度も通らなかった」ことは成果物から確認できない。

## 5. 判定：既存結果で説明できるか

| 問い | 判定 | 根拠 |
|---|---|---|
| 同じ推定量か | **説明できる** | §1（継承関係とコード）、既存テスト |
| 同じデータで同じ値か | **clip の内側では説明できる**（実際の run の経路は直接確認していない） | §2、§4 |
| C の結果と E の結果を同じ表に置けるか | **置かない**（KI-002 は維持）。理由は系列ではなく、生成器・L・反復・点推定・RMSE の定義が違うこと | §3 |
| 本文での書き方 | 「E 系列は C 系列と同じ推定量で、Poisson・Bernoulli の裾の数値処理だけを目的関数と一致させたものである。fixed_official の生成条件では真の η は C 系列の clip の内側にある」 | — |

**橋渡し実験は提案しない**〔JUDGMENT〕。新しい fit をしても §3 の設定の違いは消えない。系列の同一性はコードとテストで示されている。

参考（実行しない）：査読などで実データでの一致を求められた場合の最小案。fixed_official Exp4 の oracle arm と従来モデル arm（3 シナリオ × 2 arm × 10 データ = 60 fit、L=5、8 反復、同じ seed）を `em_runner`（consistent、fail_fast）で再推定し、保存済みの試行ごとの RMSE(Z) と比べる（期待される差は丸め誤差の大きさ）。

## 6. PR #160〜#162 から分かること（OLD 0.5 推定器 vs E。C 系列ではない）

すべて E 系列の prototype の結果。OLD には KI-001 の注記が付く。

- #160：μ_x = 0・σ_z² = 1 のとき、元論文のモデルと ExpFam の Gaussian-X / Bernoulli-Y は同じモデル（数値差 0）。実装は Y 側の 1/2 だけが違う。n=150・全ペア観測では、OLD と E がともに C_Q で K_GEN を 8/8 選んだ（K_GEN=9 を含む）。
- #161：n=75（X の SNR 9）では両方 6/6、K̂ は全データで一致。
- #162：弱信号・n=75 では両方とも過小選択。K=5 での回復は E のほうが良かった。ZZᵀ の相関は 0.83〜0.86（OLD 0.74〜0.79）、ŵ は真値の 86〜96%（OLD 54〜65%）。E-step の共分散の比 OLD/E は 1.39〜1.43。1/2 だけの効果とは断定していない（推定予算などが交絡）。
- 意味（INTERPRETATION）：元論文の式（1/2 あり）と採用式（1/2 なし）の違いは、関係の情報が多い条件で w の過小推定と事後分散の過大として現れうる。ただし 1 条件・4 データの観察である。
