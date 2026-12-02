# 06 実験 G：2,400 fit の本実行・凍結済み解析・独立監査の結果（2026-12-02）

- 凍結 protocol r2.1（SHA-256 `48004e8c1e5cf881aae9b1fc487715e42e82ccfea991a9bb097d248ee4425f3a`、凍結 commit `44aed7d`）に従った確認実験の記録。本実行の head は `6d28475`（pilot の記録）。条件・seed・閾値・解析規則は凍結後に変更していない。
- 一次記録：`expfam/results/k_selection/k_confirmation_G_main_20261202/`（`SHA256SUMS.txt`）。NPZ（2,400 状態、40 MB）は repo の外にある（`D:/tento/kennkyu_artifacts/k_confirm_g_20261202/main_run/states`）。
- 系列：lineage E（K-exp2 の `fit_one` → `run_em_experimental`、L = 10、10 反復、numerics consistent）。prototype であり、本文採用の手法ではない。
- 用語：C_Q は Q-based complete-data criterion（ICL 型）で、Schwarz BIC ではない。C_Lap は Laplace 近似で、厳密な周辺尤度ではない。
- 区分：〔FACT〕は一次記録で確認した事実、〔OBSERVED〕は実験結果、〔INTERPRETATION〕は解釈。**〔EXPLORATORY〕は事前に登録していない事後の解析**であり、確認の根拠にはしない。

## 1. preflight（head `6d28475`、clean）：PASS

- protocol は FROZEN で SHA-256 が一致し、問題なし。
- manifest：本実行 2,400 fit（SHA-256 `bfe22f0f…1b95`）、pilot 64 fit。本実行と pilot の seed の重複は 0。
- 評価器・推定器：Laplace の評価器は r3 と一致、K-exp2 のコード 12 ファイルも一致。
- Bernoulli の w0：凍結値との差は 0。
- seed：作業ツリーと git の全 ref に対して重複 0。
- 資源：空きメモリ約 8 GB、ディスク 833 GB。worker は 6 で、pilot と同じ。資源の変更はしていない。

## 2. 2,400 fit の完了

- **status COMPLETE**。stop_reason なし。2,400 / 2,400 を記録し、重複・余分・欠落は 0。
- seed・K・初期値は manifest と一致（不一致 0）。停止ゲートは一度も作動していない。
- fit FAILED は 0。retry・置き換え・seed rescue・NaN も 0。M-step での Q の減少も 0。
- G1 はすべて合格。fit と評価の間でデータの hash はすべて一致。NPZ は 2,400 個ですべて存在する。
- 経過時間は 31,261 秒（**8.68 時間**、見積もり 9.6 時間）、job の合計は 52.0 CPU 時間。
- 自分で独立に再確認した値：`check_protocol` と `check_manifest` に問題なし。数値が有限でないのは v1 の NOT_STATIONARY の 13 fit だけで、これは定義済みの失敗状態。`per_fit.csv` の SHA-256 は `9f1314a0…ce1f` で、run_summary と一致。

## 3. セルごとの選択（30 データ、2 初期値の平均 → argmin）〔OBSERVED〕

| セル | 基準 | 正解 | 過小 | 過大 | INCOMPLETE | K̂ の分布 |
|---|---|---|---|---|---|---|
| A-b-9（PRIMARY-1） | C_Q | **0** | 30 | 0 | 0 | 3:1, 4:7, 5:5, 6:16, 7:1 |
| | v1 | 24 | 3 | 0 | 3 | 8:3, 9:24 |
| | v2 | **26** | 4 | 0 | 0 | 8:4, 9:26 |
| B-b-9（PRIMARY-2） | C_Q | **22** | 8 | 0 | 0 | 1:6, 8:2, 9:22 |
| | v1 | 28 | 0 | 0 | 2 | 9:28 |
| | v2 | **30** | 0 | 0 | 0 | 9:30 |
| A-b-3（過大選択の対照） | C_Q | 30 | 0 | 0 | 0 | 3:30 |
| | v1 | 25 | 0 | 0 | 5 | 3:25 |
| | v2 | 30 | 0 | 0 | 0 | 3:30 |
| A-a-9（regime の対照） | C_Q | 30 | 0 | 0 | 0 | 9:30 |
| | v1 | 28 | 0 | 0 | 2 | 9:28 |
| | v2 | 30 | 0 | 0 | 0 | 9:30 |

- 正解率の Clopper–Pearson 95 % 区間：
  - A-b-9：C_Q 0 [0, 0.116]、v2 0.867 [0.693, 0.962]。
  - B-b-9：C_Q 0.733 [0.541, 0.877]、v2 1.000 [0.884, 1]。
- **v2 による過大選択はすべてのセルで 0/30**（片側 95 % 上限は 0.095）。C_Q が正解で v2 が過大選択だったデータも 0。
- 2 つの初期値で選ばれた K が一致した数（30 中）：
  - A-b-9：C_Q 21、v2 29。
  - B-b-9：C_Q 22、v2 30。
  - 対照の 2 セル：C_Q・v2 とも 30。
- 最良の K と 2 番目の K の差（最小 / 中央値）：

| セル | C_Q | v2 |
|---|---|---|
| A-b-9 | 1.50 / 19.7 | 1.80 / 21.0 |
| B-b-9 | 9.86 / 81.1 | 9.98 / 23.6 |
| A-b-3 | 226.9 / 330.8 | 74.6 / 102.0 |

- v1 → v2：
  - v1 の INCOMPLETE 12 データは、v2 では正解 11、過小 1（A-b-9 r26 → K̂ = 8）。
  - v1 で正解だったデータは、v2 でもすべて正解。

## 4. 主要な仮説 H1：A-b-9（v2 の正解率 > C_Q の正解率）〔OBSERVED〕

- 対応のある 2×2 表（n = 30）：a（両方正解）0、**b（v2 だけ正解）26、c（C_Q だけ正解）0**、d（両方不正解）4。
- 正確な片側 McNemar 検定：生の p = 2⁻²⁶ = **1.49 × 10⁻⁸**、Holm 補正後の p = **2.98 × 10⁻⁸**。
- Holm の第 1 段（有意水準 0.025）で**棄却**。**H1 は G で支持された。**
- complete-case の解析（INCOMPLETE なし）も同じ表になる。

## 5. 主要な仮説 H2：B-b-9（v2 の正解率 > C_Q の正解率）〔OBSERVED〕

- 対応のある 2×2 表（n = 30）：a 22、**b 8、c 0**、d 0。
- 正確な片側 McNemar 検定：生の p = 2⁻⁸ = **0.00391**、Holm 補正後の p = **0.00391**。
- Holm の第 2 段（有意水準 0.05）で判定し、生の p は第 1 段の 0.025 も下回る。**棄却**。**H2 は G で支持された。**
- complete-case の解析も同じ表になる。

## 6. 正解率の差と 95 % 区間〔OBSERVED〕

| セル | 差 Δ = v2 − C_Q | Newcombe method 10（主要な記述区間） | method 11（連続性補正、感度分析） |
|---|---|---|---|
| A-b-9 | **0.867**（26/30） | [0.668, 0.947] | [0.635, 0.956] |
| B-b-9 | **0.267**（8/30） | [0.098, 0.444] | [0.070, 0.462] |

- method 10 は、n = 30 で名目の 95 % を下回ることがある。正確な計算による被覆率の最小値は、格子全体で 0.786、計画のシナリオで 0.899（`05` §1）。このため、区間は名目より狭すぎる可能性がある。
- 保守的な method 11 でも、2 セルとも下限は 0 を上回る。判定には区間ではなく、Holm 補正した正確な McNemar 検定を使った。

### 検出力の前提と、実際の不一致の比較

| | 計画（K-exp2 の効果 / 半分の効果） | 実測 |
|---|---|---|
| A-b-9 | p10 = 0.6 / 0.3、p01 = 0 | b/n = 0.867、c = 0（K-exp2 の効果以上） |
| B-b-9 | p10 = 0.5 / 0.25、p01 = 0 | b/n = 0.267、c = 0（**半分の効果のシナリオとほぼ同じ**。そのシナリオでの検出力は 0.025 で 0.797、0.05 で 0.902） |

- 2 セルとも、逆方向の不一致（C_Q だけ正解）は 0 だった。検出力を大きく下げるとした逆方向の不一致は起きなかった。
- B-b-9 では、C_Q の正解率が K-exp2（5/10）より高く（22/30）、そのぶん差が小さくなった。

## 7. 対照のセル〔OBSERVED〕

- **A-b-3（過大選択）**：C_Q と v2 はともに 30/30 正解で、過大選択は 0 だった。v1 は 25 正解・5 INCOMPLETE。v2 の最良の K と 2 番目の K の差の最小値は 74.6。K_TRUE = 3 の条件では、v2 が K を大きく選ぶ傾向は見られなかった。
- **A-a-9（regime の対照）**：C_Q と v2 はともに 30/30 正解。
- **A-a-9 と A-b-9 の対応比較**（同じ Z・Q を共有する 30 組。独立なデータは 30 として数え、60 とはしない。記述のみ）：

| 基準 | 両方の regime で正解 | a でだけ正解 | b でだけ正解 | どちらも不正解 |
|---|---|---|---|---|
| C_Q | 0 | **30** | 0 | 0 |
| v2 | 26 | 4 | 0 | 0 |
| v1 | 22 | 6 | 2 | 0 |

- C_Q は、regime a から regime b に変わると、同じ潜在構造でも全データで過小選択になった。v2 では 4 データだけが K = 8 に変わった。

## 8. MCEM と Laplace の失敗・診断〔OBSERVED〕

- **MCEM**：FAILED 0/2,400。M-step での Q の減少 0。
- **C_Lap v2**：OK 2,400/2,400。収束はすべて Newton 減少量の基準。ERROR 率 0 %（基準は 1 % 以下）。証明書の最大は 3.3 × 10⁻⁷。
- **C_Lap v1**：NOT_STATIONARY 13 fit。これにより 12 データ（A-b-9 3、B-b-9 2、A-b-3 5、A-a-9 2）が INCOMPLETE。13 fit とも v2 は OK。
- **v2 の 2 開始点**：
  - 峰が異なった状態は 27（A-b-3 24、他のセル各 1）。
  - 2 開始点で K の順位が変わる可能性がある状態（rank_disagree）は 16。そのうち 14 は A-b-3 の K = 7〜10 で、K̂ = 3 から遠い。
  - 多峰性の flag も 27。
- **曲率の flag**（K − K_TRUE 別）：
  - weak curvature と非 2 次性は、主に K > K_TRUE で立つ（過大な K）。
  - saddle を通過した flag は、K = K_TRUE では A-b-9 の 60 fit すべてで立ち、K > K_TRUE ではすべての fit で立った。
- **〔EXPLORATORY〕**：v2 の C_Lap の代わりに、診断用の列 `C_Lap_logsumexp_diag`（峰ごとの近似を合算した値）で選んでも、120 データすべてで K̂ は変わらなかった。
- **失敗したデータで何が起きたか**：
  - v2 が過小選択した A-b-9 の 4 データ（r13・r14・r26・r29）は、2 初期値とも K̂ = 8 で、C_Q は 5〜6 を選んだ。K = 8 と 9 の差は 1.8〜10.9。
  - C_Q が過小選択した B-b-9 の 8 データのうち 6 は、K̂ = 1。
- **時間とメモリ**：
  - fit の平均は 70.9 秒（セル別 60.0〜75.3 秒、最大 133.6 秒）。v1 + v2 の平均は 5.4〜10.5 秒（最大 85.6 秒）。job の平均は 78.0 秒、最大は 205.5 秒。
  - メモリ（5,664 回測定）：空きメモリの最小 6,847 MB（停止の閾値 1,500 MB を下回った回数 0）、RSS の合計の最大 1,016 MB、1 プロセスの最大 217 MB、v2 の traced peak の最大 104 MB。

## 9. 独立監査（main モード、`--rehash --repro 20`）：PASS

| 項目 | 結果 |
|---|---|
| B1：fit の集合と seed が manifest と一致 | 一致 |
| B2：seed の役割の分離、本実行と pilot の分離 | 重複なし。共有は A-a-9 と A-b-9 の設計上の対応だけ |
| B3：各 fit が 1 回だけ、停止ゲートの独立な再判定 | 違反 0 |
| B4：NPZ の再 hash | 不一致 0 |
| B5：C_Q と C_Lap の式の再計算 | 最大相対誤差 0 |
| B6：データセット内でデータが同じ | 一致 |
| B7：120 データの選択を独立に再計算 | 不一致 0 |
| B8：McNemar・Holm・Newcombe 10 / 11・Clopper–Pearson を標準ライブラリで再実装 | 一致 |
| B9：解析コードが本実行の前に commit されていたか | commit されていた |
| B10：20 fit の再実行 | ビット単位で一致 |

重大な不一致は 0 件。結果を確定する。

## 10. 言えること・言えないこと

**言えること**（凍結した 4 セル、lineage E、n = 150、L = 10、10 反復、各セル 30 データという条件に限る）：

1. 〔OBSERVED〕数値計算は完了した。MCEM の失敗 0、v2 の失敗 0、v1 の失敗 13 fit。
2. 〔OBSERVED〕事前に登録した 2 つの仮説は、どちらも Holm 補正のもとで棄却された。A-b-9 と B-b-9 で、同じ fit の状態から計算した v2 の C_Lap は、C_Q より生成時の K を正しく選んだ割合が高かった。
3. 〔OBSERVED〕対照のセルでは、v2 による過大選択・正解率の低下は見られなかった（A-b-3 30/30、A-a-9 30/30）。
4. 〔OBSERVED〕K-exp2 で見られた向きは、新しい seed の独立なデータで再現した。

**言えないこと**：

- **Laplace 近似の精度（真の周辺尤度にどれだけ近いか）は検証していない。** 正解率が高いことは、近似が正確であることを意味しない。
- G のセルは K-exp2 の結果を見た後に選んだ。そのため G が示すのは、**この 4 条件での有限標本の性質**であり、他の family・n・K_TRUE・regime・実データへの一般化ではない。
- 反復回数・L・MC の誤差に対する頑健性は、G では調べていない。
- v2 を修論の正式な手法として採用することは決めていない（Human Gate）。
- B-b-9 の差の区間 [0.07, 0.46] は広い。効果の大きさは精度よく決まっていない。

## 11. K-exp2 との比較

| セル | K-exp2（10 データ、探索的）C_Q / v2 | G（30 データ、確認）C_Q / v2 |
|---|---|---|
| A-b-9 | 0 / 6（v2 の過小 4） | 0 / 26（v2 の過小 4） |
| B-b-9 | 5 / 10 | 22 / 30 |
| A-b-3 | 10 / 10（v1 9 + INCOMPLETE 1） | 30 / 30（v1 25 + INCOMPLETE 5） |
| A-a-9 | 10 / 10 | 30 / 30 |

- 向きはすべてのセルで同じだった。
- A-b-9 の v2 の正解率は、K-exp2（0.6）より G（0.87）の方が高い。
- B-b-9 の C_Q の正解率も、G（0.73）の方が K-exp2（0.5）より高い。
- どちらも、K-exp2 の 10 データの推定値の誤差の範囲内である。K-exp2 の 10 データでの Clopper–Pearson 区間は、0.6 → [0.26, 0.88]、0.5 → [0.19, 0.81]。

## 12. 修論の結論にどう効くか〔INTERPRETATION、採用は研究者の判断〕

- 「regime b の高い K（9）では、C_Q は過小選択しやすい。同じ fit の状態から計算した Laplace の C_Lap（v2）は、この条件で生成時の K をより高い割合で選ぶ」という主張は、K-exp2 の探索的な観察から、**事前に登録した確認実験 G で支持された観察**に格上げできる。適用範囲は G の 4 条件に限る。
- 書き方の例：
  - 「事前登録した確認実験（各 30 データ）で、A-b-9 では C_Q 0/30 に対して C_Lap 26/30、B-b-9 では 22/30 に対して 30/30（正確な片側 McNemar 検定、Holm 補正後 p < 0.01）」。
  - 対照の 2 条件では、過大選択がなかったことを併記する。
- 書いてはいけないこと：「C_Lap は周辺尤度を正確に近似する」「一般に C_Q より優れる」「実データでも有効」。
- 採用する場合は、v2 が prototype の lineage E の上にあること、C_Lap は厳密な周辺尤度ではないことを明記する。

## 13. 次の実験の候補（決定は研究者）

1. Laplace 近似の精度の直接の検証：小さい n で、重点サンプリングなどによる周辺尤度の参照値と比較する。
2. G の条件の外への一般化：別の n、K_TRUE（5・7）、混合 X、regime の中間点。新しい事前登録が必要。
3. 反復回数・L に対する頑健性（例えば 40 反復）：v2 の優位が fit の未収束によるものかを確かめる。
4. A-b-9 で v2 が K = 8 を選んだ 4 データの診断：K = 8 と 9 の差が小さい理由。探索的な解析として行う。

## 14. ファイル・commit・SHA-256

| 対象 | 値 |
|---|---|
| 凍結 protocol | `protocol_G_FROZEN.json`、SHA-256 `48004e8c1e5cf881aae9b1fc487715e42e82ccfea991a9bb097d248ee4425f3a`（commit `44aed7d`） |
| manifest | SHA-256 `bfe22f0fdfe65185400339ecba233b246b0aef7db3918a232a96ec0612d71b95` |
| 本実行の head | `6d2847564f65351676511417b93dabd1e974fa81` |
| `run/per_fit.csv` | `9f1314a07f2b1161edad07c371e9d4b1318f5f13317bae50e1edb4a12adbce1f` |
| `run/fits.jsonl` | `9247b54083c7fd4f87e8c1ca7b468ae8c3624ccf58ddccfa4b3c0ec1430411ed` |
| `analysis/primary.json` | `46eca1d42a7fa87d4afe8c4900437e50ec80ef5335f71fd83070f2a2b10eaae0` |
| `analysis/analysis.json` | `2a1a6a1416d8d4cf30ddf7b73dde7b0df897ddc13b61e79cc3e802b8ab51bb51` |
| `analysis/selection_by_dataset.csv` | `876e743733643f51d34ccecdf956d476b6d6e8d5915a6f462ed95d7df663ef3e` |
| `audit/audit.json` | `f7069690bbc9243eb4166cccbb7a389a4f68ae236d7961ed6516132599347ba0` |
| `SHA256SUMS.txt` | 13 ファイル（`ce56393c…c3ae`。実行ログは `.log` が gitignore されるため `*_stdout.txt` として保存） |

再現：

```
python tools/research_audit/run_k_confirm_g.py preflight ...   # 同じ head で PASS が必要
python tools/research_audit/run_k_confirm_g.py run --protocol reports/k_selection_confirmation_G_20261202/protocol_G_FROZEN.json \
  --preflight <preflight.json> --out <新しい出力先> --workers 6
python tools/research_audit/analyze_k_confirm_g.py --run <run> --protocol <frozen> --out <analysis>
python tools/research_audit/audit_k_confirm_g_independent.py --run <run> --analysis <analysis> --phase main \
  --protocol <frozen> --out <audit.json> --rehash --repro 20 --repo-root .
```
