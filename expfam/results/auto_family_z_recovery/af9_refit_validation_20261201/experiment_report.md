# AF9 実験報告：Q スコアによる分布自動選択は、候補ごとの refit と held-out X 検証で改善するか

- 系列：lineage E（per-column）＋ PR #129 の generic model ＋ AF9 の X 要素 mask。**prototype で、本文には採用できない。** 余分な 1/2 はない。
- commit：
  - protocol の凍結：`cff5a37`（sha256 `b8a75d0d…6d81`）
  - pilot：`be93787`。main の実行も同じ head で、tracked の変更はない。
  - 事後に追加した script：`7f7ec83`。監査対応の修正：`cf37b04`
- 一次資料：
  - `main/statistical_analysis.csv`、`main/accuracy_by_family.csv`、`main/corrections_side_effects.csv`、`main/rq1_*.csv`、`main/final_models.csv`、`main/failure_registry.csv`、`main/runinfo.json`
  - 独立な再集計：`main/independent_tally/tally_checks.json`（43/43 PASS）
- 表記：FACT / DERIVED / OBSERVED / INTERPRETATION / HYPOTHESIS で区別する。

## 0. 結論：Q スコアによる分布選択の問題は、今回どこまで解決できたか

- **解決できなかった（OBSERVED）。**
- 事前登録した改善案 D（候補ごとの refit と、held-out X の予測対数尤度による選択）は、Hard-Q（C）より正解率も test X の予測も**悪かった**。
  - sparse の P1：D − C = −0.775 [−1.225, −0.325]
  - sparse の P2：D − C = −3.716 [−9.475, −0.322]
- RQ1 では、誤りの向きによって結果が分かれた。
  - **真 CMP2 列の取りこぼし（51 列）は、L=5 の MC 誤差では説明できない。** 選択が始まる状態でも 45 列が系統的で、L=100 でも減らなかった。
  - **真 Poisson 列の誤り（14 列）は、開始状態では 9 列が MC で不安定**で、MC の揺れがきっかけになった可能性は否定できない。
- これで AF3 の問題のうち、CMP2 の取りこぼしについては「MC の誤差」という説明が外れた。「この形の候補 refit 検証」という対策も、この設定では効かなかった。どちらも否定的な結果だが、valid run なので研究結果として有効である。
- **incumbent bias そのものは残っている。**

## 1. 目的と設計（FACT）

- AF3 で分かったこと：Q は「どの分布を仮定して推定した Z か」に引っ張られる。Support-only Z での CMP2 正解率は sparse で 0.533 だった。ただし MC SE は推定していない。
- AF9 では AF3 の Z を差し替える比較をやり直さず、次の 3 つを問う。
  - RQ1：誤りは MC 誤差か。
  - RQ2：D は C より正しく選べるか。
  - RQ3：最終モデルは良くなるか。
- データ：新しい 40 データ × dense / sparse。統計の単位はデータセット。
- X の分割：
  - 列ごとに 15 行を test とし、どの fit も見ない。
  - count 列の残り 60 行を 3 fold に分ける。
  - 隠した要素は尤度から外す。
- 正しさの確認（FACT）：
  - test 15 件が PASS した。中身は次のとおり。
    - 全要素を観測扱いにすると、既存モデルと AF2 Hard-Q にビット単位で一致する。
    - held-out の値を書き換えても結果が変わらない。
    - 勾配と Hessian が有限差分と一致する。
    - 予測分布が正規化されている。
  - fit ごとの観測要素数の確認（final 540 / fold 420）と、cell 内で X・Y・Z のハッシュが一致することを、独立な再集計で確かめた。

## 2. RQ1：誤選択は MC 誤差で説明できるか

**観測（OBSERVED、`rq1_summary.csv`、`rq1_hardq_error_linkage_summary.csv`）**

- 状態（θ̂ と開始 Z）を固定し、独立な E-step 連鎖を 20 本（各 L=5）走らせた。
- 誤選択率は、L=5 の 1 本ごとの値と、20 本を併合した L=100 の値でほぼ同じだった。
  - sparse の Support-only、CMP2 列：0.433 → 0.458
  - sparse の Hard-Q refit、CMP2 列：0.314 → 0.333
  - dense の Support-only、CMP2 列：0.177 → 0.192
- 事前登録した分類（Hard-Q refit の状態）では、Hard-Q が誤った 65 列のうち 62 列が系統的な誤りだった。系統的とは、併合後も誤りで、かつ |Δ| > 2·jackknife SE であることを指す。
  - ただし、この状態ではすでに誤った分布が incumbent なので、何がきっかけで誤ったかは区別できない（監査 W1）。
- 同じ列を、選択が始まる Support-only の状態で分類し直した（事後・探索的、`main/exploratory/hardq_errors_on_support_only_state_summary.csv`）。
  - CMP2 → Poisson の誤り 51 列：系統的 45、MC で不安定 6。どれも探索中に一度も切り替わっていない（n_changes=0）。
  - Poisson → CMP2 の誤り 14 列：MC で不安定 9、系統的 3、安定して正解 2。どれも探索中に 1 回だけ CMP2 へ切り替わっていた（n_changes=1）。
- 同じ CMP2 列の誤選択率は、状態によって大きく違った（sparse の L=100 で Support-only 0.458、Hard-Q refit 0.333、Oracle 0.025）。
  - 候補は 2 つなので、「誤りが incumbent 側を選ぶ」こと自体は定義上当然で、証拠にはならない。証拠になるのはこの状態間の差である。
- Poisson 列の誤選択率は、L=100 にすると少し下がった（sparse Support-only で 0.035 → 0.017）。
- loading の最適化誤差：勾配の ∞ ノルムの最大値は 4.8e-5 以下。
- 不確かさ：
  - 「MC で不安定な列」（0 < e5 < 1）は少なくない。sparse Support-only CMP2 で 48/120 列。
  - つまり 1 回ごとの判定は揺れるが、平均を取っても誤りの率は変わらない。

**解釈（INTERPRETATION）**

- CMP2 列の取りこぼしの主な源は MC ノイズではない。Z と θ̂ を推定したときの仮定（incumbent）にある。AF3 の観察と整合する。
- Poisson 列の誤りは、MC の揺れで CMP2 に切り替わり、その後 refit で固定された可能性がある（HYPOTHESIS、未検証）。
- 「systematic」には、θ̂ の誤差と Q 基準そのものの偏りが混ざっている。「loading の最適化誤差」は候補ごとの loading の収束だけを指し、M-step の F の誤差は分離していない。RQ1 の採点はゼロの loading から始めるが（protocol どおり）、selector は現在の F から始める。
- AF3 の「誤りのうち |ΔQ|<2 は 12%」は別データ（X をすべて観測）の値なので、AF9 の判断には使わない。

## 3. RQ2：D は C より正しく選べるか

**観測（OBSERVED、`accuracy_by_family.csv`、`statistical_analysis.csv`）**

正解率（FAILED は不正解として数えた）：

| regime | 真の分布 | C Hard-Q | D refit+検証 |
|---|---|---|---|
| dense | Poisson | 0.958 | 0.942 |
| dense | CMP2 | 0.917 | 0.817 |
| sparse | Poisson | 0.925 | 0.783 |
| sparse | CMP2 | 0.658 | 0.542 |

- P1（sparse、正解列数の差 D − C）：**−0.775 [−1.225, −0.325]**。データ数は 改善 8 / 同数 12 / 悪化 20。支持されない。
- D と C の一方だけが正解した列（sparse）：
  - D だけ正解（訂正）：Poisson 4、CMP2 11
  - C だけ正解（副作用）：Poisson 21、CMP2 25
- 感度分析はどれも D − C が負だった。
  - FAILED を除く：−0.109 [−0.175, −0.042]
  - plug-in 予測で選ぶ：−1.175
  - 全 count 列の検証 lpd で選ぶ：−0.950
- dense でも負：−0.350 [−0.600, −0.125]。

**AF6 との違い**

- AF6 の Laplace 選択は、sparse で +0.225 [−0.075, 0.525] で、CMP2 が増え Poisson が減る trade-off だった。
- AF9 の D は、Poisson と CMP2 の**両方**で C を下回った。
- ただし AF9 は X の 20% を test として隠しているので、数値は直接比べられない。

**予想外の点と説明の候補**

- 予想外：D は incumbent bias を避ける設計だった（候補ごとに Z を推定し直す）のに、CMP2 列の正解率が C より低い。
- 探索的な診断（`main/exploratory/`。事前登録しておらず、主張には使わない）：
  - 真 CMP2 列で「CMP2 と Poisson の検証 lpd の差」は、1 要素あたり中央値 **0.007 nats**（sparse）/ 0.052（dense）。この差が正の列の割合は、D がその符号で選ぶので、D の正解率と定義上一致する。
  - 真 Poisson 列では、CMP2 側の予測の裾が重い（fold 単位で 1 要素あたりの平均を取ると、最小 −167）。
- HYPOTHESIS（未検証）：
  - (a) 1 列あたり検証 60 要素では、ν=2 と ν=1 の予測の差を見分ける検出力が足りない。
  - (b) ほかの count 列を Poisson に固定して Z を推定したため、検証の Z も incumbent の影響を受けている。
  - (c) 8 反復の MCEM と Laplace の周辺化による近似誤差。
  - どれも今回は切り分けていない。

## 4. RQ3：最終モデルへの効果

**観測（OBSERVED、`statistical_analysis.csv`。両方 OK のデータで 40/40）**

- P2（sparse、test X の lpd、count 列合計の差 D − C）：**−3.716 [−9.475, −0.322]**。支持されない。
  - dense は −0.600 [−1.556, 0.143]。
- 参考：C − B（Hard-Q と Support-only の差）は sparse で +5.479 [0.775, 13.639]。分布を選ぶこと自体は、test X の予測を良くしている。
- RMSE(Z)（joint mode、Procrustes）の差 D − C：sparse +0.002 [−0.006, 0.013]、dense −0.000。
  - 手法平均は sparse で 0.50 前後、dense で 0.30 前後。
  - 手法の違いによる差は 0.01 程度で小さい。
- held-out Y の指標（平均対数スコア、AUC、AP）の差は、どの対比でも 0.01 未満で、実質的な差はない。
- 計算量：EM の回数は D が C の 11 倍（1 セルあたり 22 回と 2 回）。D の fold fit の合計 44,843 s と最終 fit 1,226 s に対し、C は 4,535 s。runtime の集計バグは監査 W3 を受けて修正した。

## 5. 技術面の妥当性（FACT）

- 80/80 セルが完了した。EM は 1962 回で失敗 0（再利用 38）。
- held-out 予測量は同じ台の上の正規化された pmf で、proper scoring rule として比べられる。ただし θ̂ は plug-in で、Laplace 近似の精度は分布によって違いうる。
- 予測に使えない mode が 2 件あった。どちらも sparse の D の fold で、HESSIAN_NOT_PD と NOT_STATIONARY。
  - protocol どおり、D の列選択 7 件を FAILED とし、不正解として数えた。
  - retry、seed の変更、除外は行っていない。
- 最終モデル 320 個は、すべて mode が OK だった。
- stop rule S1–S7 には一つも該当しなかった。main の wall time は約 3.5 h。
- 独立な再集計（runner と analyzer を import しない）で、43/43 項目が一致した。対象は P1・P2 の平均・CI・符号の件数、正解率の表、seed、ハッシュ、AF1–AF8 の成果物が変わっていないこと。

## 6. 言えること / 言えないこと

- 言える（この設定、synthetic、prototype の系列で）：
  - 「真 CMP2 列の取りこぼしは、L=5 の MC 誤差では説明できない」（Poisson 列の誤りについては言えない）
  - 「事前登録した候補 refit と held-out X 検証は、Hard-Q を改善せず、悪化させた」
- 言えない：
  - held-out による選択一般が無効であること。今回は設計の変種を 1 つしか試していない。
  - 実データでの挙動。
  - AF2/AF3/AF6 の数値との直接比較。
  - 本文に採用できる証拠。

## 7. 今後の実験の候補（決定は人間が行う）

1. ほかの count 列を Poisson ではなく Hard-Q の結果に固定した D。上の (b) の切り分けになる。
2. 検証要素を増やした設定（n を大きくする、または fold を増やす）で、検出力の不足 (a) を確かめる。
3. incumbent bias に直接働きかける方法。たとえば候補ごとの Z の平均や、Oracle に近い Z を作る反復で、RQ1 の系統的な誤りが減るかを見る。
