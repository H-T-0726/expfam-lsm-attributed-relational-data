# AF9: Q スコアによる分布自動選択の改善実験（候補ごとの refit と held-out X 検証）

- **系列**：lineage E（per-column）＋ PR #129 の generic model（`DualExpFamLSMGeneric`、COM-Poisson 族）＋ AF9 で加えた X の要素単位 mask（`expfam/src/experimental/af9_xmask.py`）。**prototype であり、本文には採用できない。** 採用式に従い、余分な 1/2 はない。
- **設定**：n=75、K=3（真の K も推定時の K も 3）、d=9。X は Gaussian×3 / Poisson×3 / CMP(ν=2)×3、Y は Bernoulli（w0=−1, w=1）。dense（Y の train 対を 100% 観測）と sparse（10% 観測）の 2 regime。MCEM は L=5、8 反復、Newton α=0.5、trust-exact。
- **データ**：新しいデータ 40 個（main）と pilot 3 個。seed は AF1–AF8 のどの成果物とも重ならない（`seed_disjointness.json`）。
- **commit**：
  - コード・test・protocol の凍結は `cff5a37`。**データを生成する前に commit した。** protocol の sha256 は `b8a75d0d…6d81`。
  - pilot（技術面の判定 PASS）は `be93787`。
  - main の runinfo 6 shard はすべて git_head `be93787` で、tracked の変更はない。
  - 事後に追加した script：`7f7ec83`。監査対応の script 修正：`cf37b04`。
  - 結果の commit：この README と同じ commit。
- **統計の単位**：データセット（regime ごとに 40）。CI は percentile bootstrap（10000 回、seed 20261201）。

## 0. 主要な結果（OBSERVED）

- **事前登録した主要評価項目 P1・P2 は、どちらも支持されなかった。** 差の向きは仮説の逆で、CI も 0 をまたがない。
  - P1（sparse）：データセットごとの正解 count 列数の差 D − C の平均は **−0.775、95% CI [−1.225, −0.325]**。データ数は 改善 8 / 同数 12 / 悪化 20。
  - P2（sparse）：test X の予測対数尤度（count 列合計）の差 D − C の平均は **−3.716、95% CI [−9.475, −0.322]**。データ数は 改善 13 / 同数 6 / 悪化 21。
- 正解率は D のほうが C より低い。
  - dense の真 CMP2 列：D 0.817、C 0.917。
  - sparse の真 CMP2 列：D 0.542、C 0.658。
  - sparse の真 Poisson 列：D 0.783、C 0.925。
- RQ1：誤りの種類によって結果が分かれた。「系統的」とは、独立な E-step 連鎖 20 本を併合した L=100 でも誤りのままで、かつ |Δ| > 2·jackknife SE であることを指す。
  - **真 CMP2 列を Poisson と誤った 51 列**は、選択が始まる状態（Support-only、incumbent は Poisson）で採点しても、**45 列が系統的**だった（MC で不安定は 6 列）。
  - **真 Poisson 列を CMP2 と誤った 14 列**は、同じ状態で **9 列が MC で不安定**だった（0<e5<1）。系統的は 3 列、安定して正解が 2 列。
  - 出典は探索的な `main/exploratory/hardq_errors_on_support_only_state_summary.csv`（監査 W1 を受けて事後に追加）。
  - CMP2 列では、L を 5 から 100 に増やしても誤選択率は下がらなかった。Poisson 列では少し下がった（例：sparse Support-only で 0.035 → 0.017）。
  - Hard-Q refit の状態で分類すると 65 列中 62 列が系統的になる（事前登録した表）。ただし、この状態ではすでに誤った分布が incumbent なので、何が誤りのきっかけだったかは区別できない。
  - loading の最適化誤差は小さい（候補 loading の勾配の最大値 ≤ 4.8e-5）。
- 技術面の妥当性：
  - EM は 1962 回走り、失敗 0。
  - joint mode は 1962 個中 2 個が使えなかった（いずれも sparse の D の fold）。
  - そのため D の列選択 7 件が FAILED になり、事前の規則どおり「不正解」として数えた。7 件を除外した感度分析でも D − C は負のまま。
  - stop rule は S1–S7 のどれにも該当しなかった。

## 1. 目的と、AF3 との違い

AF3 で分かったことは次のとおり。

- Q スコアは「どの分布を仮定して推定した Z か」に引っ張られる（incumbent bias）。
- Oracle Z では CMP2 列が 60/60 正解だが、Support-only Z では dense 0.783 / sparse 0.533 にとどまる。
- MC の誤差（SE）は推定していなかった。

AF9 では AF3 の真の Z とノイズ入り Z の比較をやり直さず、次の 2 点を新しく調べた。

1. **RQ1**：Hard-Q の誤選択は、選択器の L=5 の MC 誤差で説明できるか。approximate posterior を固定し、独立な連鎖で調べる。
2. **RQ2/RQ3**：AF3 §7 の「S1 候補 2」（候補の分布ごとに refit し、held-out X で比べる方法）は、Hard-Q より正しく選べるか。最終モデルの予測と Z の回復は良くなるか。

**この方法は AF4–AF8・CORA-SH1・PR #180 のどれでも実施されていない**（実施前に確認した）。

## 2. 手法（protocol.json の `methods` で固定）

| 手法 | 内容 |
|---|---|
| A Oracle | 真の分布で fit する（比較用。手法としては使えない） |
| B Support-only | count 列はすべて Poisson |
| C Hard-Q | AF2 の hybrid。Q で分布を更新しながら探索し、その後に分布を固定して refit する。Q は観測した要素だけで計算する |
| D 候補 refit + 検証 | count 列ごとに、その列だけを Poisson にした fit と CMP2 にした fit を比べる（ほかの列は Support-only のまま）。3 fold の検証 X について、Laplace で近似した周辺予測の対数尤度を合計し、大きいほうを選ぶ（同点なら Poisson）。選んだ割り当てで、test 以外の要素すべてを使って refit する |

X の分割は次のとおり。

- 列ごとに 75 行のうち 15 行を **test** にする。test はどの fit からも見えない。
- count 列は残りの 60 行を 20 行ずつ 3 fold に分ける。
- 欠損扱いの要素は尤度から外す（0 で埋めない）。

検証と test の予測量は次の式で、joint mode で計算する。

```
log (1/S) Σ_s p(x | f_lᵀ z_i^(s)),   z_i^(s) ~ N(ẑ_i, [H⁻¹]_ii),   S = 500
```

- ẑ と H は X の mask を反映した log joint の mode と Hessian、θ̂ は plug-in。
- 同じ split で評価する model には共通の乱数を使う。

この予測量は同じ台の上の正規化された確率なので、proper scoring rule として Poisson と CMP2 の値を直接比べられる。ただし θ̂ は plug-in で、Laplace 近似の精度は分布によって違いうる（近似としての限界）。**別々に推定した Q スコアを周辺尤度のように比べることはしていない。**

## 3. 結果

出典は `main/results_tables.md`、`main/statistical_analysis.csv`、`main/accuracy_by_family.csv`、`main/corrections_side_effects.csv`、`main/rq1_summary.csv`、`main/rq1_hardq_error_linkage_summary.csv`。

### 3.1 選択正解率（count 列。分母は regime × 真の分布ごとに 120 列。FAILED は不正解として数えた）

| regime | 真の分布 | A Oracle | B Support-only | C Hard-Q | D refit+検証 |
|---|---|---|---|---|---|
| dense | Poisson | 1.000 | 1.000 | 0.958 | 0.942 |
| dense | CMP2 | 1.000 | 0.000 | 0.917 | 0.817 |
| sparse | Poisson | 1.000 | 1.000 | 0.925 | 0.783（FAILED 3） |
| sparse | CMP2 | 1.000 | 0.000 | 0.658 | 0.542（FAILED 4） |

D と C のどちらか一方だけが正解した列の数（`corrections_side_effects.csv`）は次のとおり。

| regime | 真の分布 | D だけ正解（訂正） | C だけ正解（副作用） |
|---|---|---|---|
| sparse | Poisson | 4 | 21 |
| sparse | CMP2 | 11 | 25 |
| dense | Poisson | 2 | 4 |
| dense | CMP2 | 2 | 14 |

### 3.2 主要評価と RQ3（データセットごとの差の平均と 95% CI）

| regime | 対比 | 平均 [95% CI] | 改善/同数/悪化 |
|---|---|---|---|
| sparse | **P1：正解列数 D − C** | **−0.775 [−1.225, −0.325]** | 8/12/20 |
| sparse | **P2：test X の lpd（count 列合計）D − C** | **−3.716 [−9.475, −0.322]** | 13/6/21 |
| sparse | P1 の感度分析：FAILED を除いた正解率 D − C | −0.109 [−0.175, −0.042]（n=39） | |
| sparse | P1 の感度分析：plug-in で選んだ場合 | −1.175 [−1.600, −0.800] | |
| sparse | P1 の感度分析：全 count 列の検証 lpd で選んだ場合 | −0.950 [−1.425, −0.500] | |
| sparse | test X の lpd C − B | +5.479 [0.775, 13.639] | 27/0/13 |
| sparse | test X の lpd D − B | +1.763 [−0.335, 4.847] | |
| sparse | RMSE(Z) D − C | +0.002 [−0.006, 0.013] | |
| sparse | held-out Y の平均対数スコア D − C | +0.003 [−0.002, 0.007] | |
| sparse | held-out Y の AUC D − C | 0.000 [−0.003, 0.003] | |
| dense | 正解列数 D − C | −0.350 [−0.600, −0.125] | 3/23/14 |
| dense | test X の lpd D − C | −0.600 [−1.556, 0.143] | |

- RMSE(Z) の手法平均は sparse で A 0.502 / B 0.512 / C 0.503 / D 0.505。
- Y の指標の差は、どの対比でも 0.01 未満だった。

### 3.3 RQ1（MC 誤差）

設計は次のとおり。

- 固定した状態（Support-only、Hard-Q refit、Oracle）ごとに、θ̂ と開始 Z を固定する。
- そこから独立な E-step 連鎖を 20 本（各 L=5）走らせ、scale_Z を行う。
- 各連鎖の Z で、両方の候補を Q で採点する。

| regime | 状態 | 真の分布 | 誤選択率（L=5） | 誤選択率（20 本併合の L=100） | 系統的な誤り（列） |
|---|---|---|---|---|---|
| sparse | Support-only | CMP2 | 0.433 | 0.458 | 48 |
| sparse | Hard-Q refit | CMP2 | 0.314 | 0.333 | 39 |
| sparse | Oracle | CMP2 | 0.024 | 0.025 | 1 |
| sparse | Support-only | Poisson | 0.035 | 0.017 | 2 |
| dense | Support-only | CMP2 | 0.177 | 0.192 | 16 |
| dense | Hard-Q refit | CMP2 | 0.075 | 0.083 | 9 |
| dense | Oracle | CMP2 | 0.002 | 0.000 | 0 |

- 候補は 2 つなので、incumbent が誤った分布であれば、誤って選んだ側は必ず incumbent になる。そのため「誤りが incumbent 側を選ぶ」こと自体は証拠にならない（`results_tables.md` の該当列）。
- incumbent bias の証拠になるのは、**同じ列でも状態によって誤選択率が違う**ことである。例：sparse の CMP2 列で、Support-only 0.458、Hard-Q refit 0.333、Oracle 0.025。

Hard-Q が実際に誤った列を、事前登録どおり Hard-Q refit の状態で分類した結果（`rq1_hardq_error_linkage_summary.csv`）：

- sparse CMP2：誤り 41 列。系統的 39、MC で不安定だが併合すると正しい 1、併合でも誤りだが 2SE 以内 1。
- dense CMP2：誤り 10 列。系統的 9、2SE 以内 1。
- Poisson：誤り 5 + 9 列。すべて系統的。

ただし Hard-Q refit の状態では、誤った分布がすでに incumbent になっている。そこで（監査 W1 を受けて、事後・探索的に）同じ列を、選択が始まる Support-only の状態で分類し直した（`main/exploratory/hardq_errors_on_support_only_state_summary.csv`）。

| regime | 誤りの向き | 誤り列 | 系統的 | MC で不安定 | 安定して正解 |
|---|---|---|---|---|---|
| dense | CMP2 → Poisson | 10 | 9 | 1 | 0 |
| sparse | CMP2 → Poisson | 41 | 36 | 5 | 0 |
| dense | Poisson → CMP2 | 5 | 1 | 4 | 0 |
| sparse | Poisson → CMP2 | 9 | 2 | 5 | 2 |

- 真 CMP2 列の誤り（51 列）は、Hard-Q の探索中に一度も Poisson から切り替わっていない（n_changes=0）。
- 真 Poisson 列の誤り（14 列）は、すべて探索中に 1 回だけ CMP2 へ切り替わっていた（n_changes=1）。

### 3.4 失敗と計算時間

- EM：1962 回走り、失敗 0。D の最終 fit 38 個は、割り当てが A/B/C のどれかと同じだったので再利用した。
- joint mode：HESSIAN_NOT_PD 1 件、NOT_STATIONARY 1 件。どちらも sparse の D の fold で、記録は `failure_registry.csv`。
- 計算時間：
  - 1 セルあたり平均 908 s で、6 並列で約 3.5 時間かかった。
  - EM の回数は C が 1 セル 2 回、D が 22 回。
  - EM の合計時間は、D の fold fit が 44,843 s（1680 回）、D の最終 fit が 1,226 s（42 回）、C（探索と refit）が 4,535 s。
  - runtime の集計には、D_final を fold fit に含めてしまうバグがあった。監査 W3 を受けて修正し、`runtime_summary.csv` を再生成した。ほかの出力は変わっていない（ハッシュで確認）。

### 3.5 探索的な診断（事前登録していない。主張には使わない）

`expfam/src/experimental/explore_af9_validation_power.py` が出力した `main/exploratory/` から、真 CMP2 列について次の値を得た。

| | 「CMP2 の検証 lpd − Poisson の検証 lpd」の 1 要素あたり中央値 |
|---|---|
| sparse | 0.007 nats |
| dense | 0.052 nats |

- 真 Poisson 列では、CMP2 で予測したときの検証 lpd の裾が重い。fold 単位で 1 要素あたりの平均を取ると、その最小値は −167 だった（要素単位の値ではない）。
- この差が正の列の割合は、D がその符号で選んでいるので、D の正解率と定義上一致する。新しい情報ではない。

## 4. 解釈と限界（INTERPRETATION / HYPOTHESIS）

- INTERPRETATION：この設定（1 列あたり検証 60 要素、Laplace 周辺予測、ほかの列は Poisson に固定、8 反復）では、held-out X の予測から得られる Poisson と CMP2 の差は、Q の in-sample の差より情報が少なく、選択を改善しなかった。
- HYPOTHESIS（未検証）：CMP2（ν=2）と Poisson の予測分布の差は 1 要素あたり小さい。そのため 60 要素の検証では検出力が足りない可能性がある。ほかの列を Poisson に固定したことで Z が Poisson 寄りになり、その影響も残っている可能性がある。
- RQ1（OBSERVED、この設定）：
  - CMP2 → Poisson の誤り（Hard-Q の誤りの大部分）は、選択の開始状態でも大半が系統的で、L を増やしても減らなかった。
  - Poisson → CMP2 の誤り（14 列）は、開始状態では MC で不安定な列が多い（9/14）。
- INTERPRETATION：
  - CMP2 列の取りこぼしは MC 誤差では説明できない。状態（incumbent）によって誤選択率が大きく変わるので、AF3 の incumbent bias と整合する。
  - Poisson 列の誤りは、MC の揺れで CMP2 に切り替わり、その後 refit で固定された可能性がある（HYPOTHESIS、未検証）。
  - RQ1 の「systematic」には、θ̂ の誤差と Q 基準そのものの偏りが混ざっている。「loading の最適化誤差」は候補ごとの loading の収束だけを指し、M-step の F の誤差は分離していない。
  - RQ1 の採点はゼロの loading から始めるが（protocol どおり）、selector は現在の F から始める。
- 限界：
  - 合成データのみ。K=3 で、真の K を使っている。
  - test として X の 20% を隠しているので、AF2/AF3/AF6 の数値とは**直接比べられない**。
  - D の設計の変種（ほかの列を Hard-Q の結果で固定する、fold や反復を増やす、検証を全列にする）は、全列検証の感度分析を除いて試していない。

## 5. ファイル

| 指示書の名前 | 実際のファイル |
|---|---|
| protocol.json / manifest.csv | `protocol.json`、`manifest.csv`、`seed_manifest.csv`、`seed_disjointness.json` |
| fit_results.csv | `main/fit_results.csv`（EM 1 回ごと） |
| candidate_scores.csv | `main/candidate_scores.csv`（Hard-Q の Q と、D の 3 fold 合計の検証 lpd）。fold 別は `main/candidate_scores_validation.csv` |
| family_selection.csv | `main/family_selection.csv` |
| z_recovery.csv | `main/z_recovery.csv`（`final_models.csv` から作成） |
| heldout_prediction.csv | `main/heldout_prediction.csv`（`final_models.csv` から作成）。列別は `main/heldout_x_by_column.csv` |
| statistical_analysis.csv | `main/statistical_analysis.csv`、`main/results_tables.md` |
| failure_registry.csv | `main/failure_registry.csv`、`main/failure_summary.csv` |
| runinfo.json | `main/runinfo.json`（6 shard の統合と CSV の sha256）、`main/runinfo_shard*of6.json` |
| RQ1 | `main/rq1_mc_replicates.csv`、`rq1_column_summary.csv`、`rq1_summary.csv`、`rq1_hardq_error_linkage*.csv` |
| 図 | `main/figures/fig1–fig4*.png` |
| independent_audit.md / experiment_report.md / ゼミ資料 | `independent_audit.md`、`experiment_report.md`、`seminar_material_ja.md` |
| セルごとの記録 | `main/cells/*.json`、`main/attempts_*.jsonl`、`main/shard_*.log` |
| fit の状態（repo の外） | `D:/tento/kennkyu_artifacts/af9_refit_validation_20261201`（npz と、要素単位の予測 csv.gz。sha256 は cells JSON に記録） |

## 6. 再現手順

```
python expfam/src/experimental/test_af9_xmask.py            # 15 tests
python expfam/src/experimental/run_af9_refit_validation.py --write-protocol --seed-check
python expfam/src/experimental/run_af9_refit_validation.py --run pilot --shard i/6   # i=0..5
python expfam/src/experimental/run_af9_refit_validation.py --collect pilot
python expfam/src/experimental/analyze_af9_refit_validation.py --pilot-gate
python expfam/src/experimental/run_af9_refit_validation.py --run main --shard i/6    # OMP_NUM_THREADS=2
python expfam/src/experimental/run_af9_refit_validation.py --collect main
python expfam/src/experimental/analyze_af9_refit_validation.py --analyze main
python expfam/src/experimental/analyze_af9_refit_validation.py --figures main
python expfam/src/experimental/export_af9_deliverables.py
python expfam/src/experimental/explore_af9_validation_power.py    # exploratory
```

## 7. 逸脱と、事後に行った変更

- 図 1 と図 2 は、凡例が棒に重なっていたので、凡例の位置だけを変えて再生成した。数値の処理は変えていない。
- 独立監査の指摘を受けて、次の 2 点を変えた。
  - W3：runtime 集計の分類のバグを修正し、`runtime_summary.csv` と `results_tables.md` の runtime 表だけを変えた。
  - W1：探索的な分類（`hardq_errors_on_support_only_state*.csv`）を追加し、RQ1 の記述を改めた。
- 事後に追加した script は 2 つ。
  - `export_af9_deliverables.py`：既存の CSV の形を変えるだけ。
  - `explore_af9_validation_power.py`：探索的な診断。
- 事前登録した解析の閾値、比較、指標、seed は変えていない。
- pilot は技術面の判定だけに使い、正解率は見ていない。pilot と main のデータは併合していない。
