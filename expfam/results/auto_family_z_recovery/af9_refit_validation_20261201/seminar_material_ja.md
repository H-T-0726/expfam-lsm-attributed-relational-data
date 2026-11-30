# ゼミ資料：AF9 Q スコアによる分布自動選択の改善実験

> 系列：lineage E ＋ PR #129 の generic model ＋ AF9 の X mask（**prototype で、本文には採用できない**）。合成データのみ。
> 共通の条件：n=75、K=3、d=9（Gaussian×3 / Poisson×3 / CMP(ν=2)×3）、Y は Bernoulli。新しいデータ 40 個 × dense（Y 観測 100%）/ sparse（10%）。
> 統計の単位：データセット（regime ごとに 40）。95% CI は percentile bootstrap（10000 回）。
> 失敗：EM の失敗 0/1962。mode の不良 2 件で、D の列選択 7 件が FAILED になり、不正解として数えた。
> protocol は `cff5a37` でデータ生成前に凍結した。結果のパスは `expfam/results/auto_family_z_recovery/af9_refit_validation_20261201/`。

## 1. 目的

| 問い | 内容 | 主要指標 | 結果 |
|---|---|---|---|
| RQ1 | Hard-Q の誤選択は、MC サンプル（L=5）の揺れで説明できるか | 同じ状態で独立な連鎖を 20 本走らせたときの誤選択率と、系統的な誤りの数 | **CMP2 の取りこぼし（51 列）は説明できない**（開始状態で 45 列が系統的）。Poisson の誤り（14 列）は 9 列が MC で不安定 |
| RQ2 | 候補ごとに refit し held-out X で選ぶ方法（D）は、Hard-Q（C）より正しく選べるか | P1：sparse での正解列数の差 D − C | **−0.775 [−1.225, −0.325]**、支持されない（逆向き） |
| RQ3 | D の最終モデルは予測・Z の回復・Y で良くなるか | P2：sparse での test X の予測対数尤度の差 D − C | **−3.716 [−9.475, −0.322]**、支持されない（逆向き） |

## 2. 背景：AF3 で分かった問題

![AF3](main/figures/fig1_af3_problem.png)

- 条件：AF2 の 20 データ、各分布 60 列。出典は AF3 の `full/analysis/arm_summary.csv`（@f71c04d）。
- 同じ Q スコアでも、Z を Oracle（真の分布）で推定すると CMP2 列は全問正解になる。Support-only（全部 Poisson）で推定すると、sparse での CMP2 正解率は 0.53 まで下がる。
- つまり Q は「Z を作ったときの仮定」に引っ張られる（incumbent bias）。AF3 では MC の誤差は評価していなかった。

## 3. 方法の比較：選択正解率

![accuracy](main/figures/fig2_accuracy_by_method.png)

- 出典：`main/accuracy_by_family.csv`。各分布 3 列 × 40 データで、分母は 120 列。FAILED は不正解として数えた（sparse の D で Poisson 3 件、CMP2 4 件）。
- D は、真 Poisson 列でも真 CMP2 列でも C を下回った。
- sparse で D と C の一方だけが正解した列：D だけ正解（訂正）は 15 列、C だけ正解（副作用）は 46 列（`main/corrections_side_effects.csv`）。

## 4. 最終モデルの比較（RMSE と held-out）

![contrasts](main/figures/fig3_rq3_contrasts.png)

出典は `main/statistical_analysis.csv`。データセットごとの差の平均で、両方 OK のデータは 40/40。

| sparse の対比 | test X の lpd（count 列合計、+ が良い） | RMSE(Z)（− が良い） | held-out Y の平均対数スコア（+ が良い） |
|---|---|---|---|
| D − C | −3.72 [−9.48, −0.32] | +0.002 [−0.006, 0.013] | +0.003 [−0.002, 0.007] |
| C − B | +5.48 [0.78, 13.64] | −0.009 [−0.020, −0.001] | +0.003 [−0.001, 0.007] |
| D − B | +1.76 [−0.34, 4.85] | −0.007 [−0.014, −0.001] | +0.006 [−0.000, 0.012] |
| C − A | −1.47 [−5.66, 1.78] | +0.001 [−0.010, 0.010] | −0.004 [−0.008, 0.002] |

- RMSE(Z) の手法平均は sparse で A 0.502 / B 0.512 / C 0.503 / D 0.505、dense ではどれも 0.30 前後。
- Y の AUC と AP の差は、どの対比でも 0.01 未満。

## 5. RQ1：MC の揺れか、系統的な誤りか

![rq1](main/figures/fig4_rq1_mc_error.png)

- 出典：`main/rq1_summary.csv` と `main/rq1_hardq_error_linkage_summary.csv`。各状態で 120 列（40 データ × 3 列）。
- CMP2 列では、L を 5 から 100（20 本の併合）に増やしても誤選択率は下がらない。例：sparse Support-only で 0.43 → 0.46。Poisson 列では少し下がる（0.035 → 0.017）。
- 同じ CMP2 列でも、状態によって誤選択率が大きく違う（sparse の L=100 で Support-only 0.46、Hard-Q refit 0.33、Oracle 0.03）。
- Hard-Q の誤りを開始状態（Support-only）で分類すると（探索的、`main/exploratory/hardq_errors_on_support_only_state_summary.csv`）：
  - CMP2 → Poisson の 51 列は、系統的 45 / MC で不安定 6。
  - Poisson → CMP2 の 14 列は、MC で不安定 9 / 系統的 3 / 安定して正解 2。

## 6. 分かったこと

1. （OBSERVED）Hard-Q の誤りの大半を占める CMP2 の取りこぼしは、MC ノイズではなく系統的で、状態（incumbent）によって誤選択率が大きく変わる。（INTERPRETATION）AF3 の incumbent bias と整合する。Poisson の誤りには、MC の揺れが関わっている可能性がある。
2. （OBSERVED）今回の候補 refit + held-out X 検証（D）は、Hard-Q を改善せず悪化させた。しかも計算量は約 11 倍。
3. （OBSERVED、副次的な対比）分布を選ぶこと自体（C と B の差）は、test X の予測を改善している。ただし CI の幅は広い（sparse で +5.48 [0.78, 13.64]）。
4. （INTERPRETATION、探索的）真 CMP2 列で、CMP2 と Poisson の検証 lpd の差は 1 要素あたり 0.007 nats（sparse）と小さく、検証データで見分けるには情報が足りないと考えられる。

## 7. 言えないこと

- held-out による選択一般が無効だとは言えない（試した設計は 1 種類）。
- 実データでの効果、本文の主張には使えない。
- X の 20% を隠しているので、AF2/AF3/AF6 の数値とは直接比べられない。

## 8. 今後の課題（候補。決定はゼミで）

- ほかの列を Hard-Q の結果に固定した D（Poisson に固定したことによる偏りを切り分ける）。
- 検証データを増やした設定で、検出力の不足を確かめる。
- incumbent bias に直接働きかける方法（候補ごとの Z の平均、Oracle に近い Z へ反復で近づける など）。
