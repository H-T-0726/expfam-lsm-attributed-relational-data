# 10. 正式モデル（μ_x あり）の人工データ実験の整理と、修論・指導教員への報告の準備（2026-12-11）

- 状態：整理。新しい fit・解析・評価基準の変更はない。数値はすべて、下に挙げる一次 CSV・凍結 protocol・既存の報告書からの転記である。
- 対象：正式モデル（lineage E の intercept 推定器 `formal_model.fit_formal`、μ_x 推定、採用式 = 1/2 なし）。正式採用は 2026-12-07（RESEARCH_MASTER §24）。
- 置き場所：Draft PR #203（`experiment/formal-r1-r3-design-20261207`）。#201・#202 の内容を含み、**main 未採用**である。
- 表記：FACT / DERIVED / OBSERVED / INTERPRETATION / HYPOTHESIS。
  - 「確認的」は、事前登録した検定または読み方の規則による判定を指す。
  - 「事前規定の記述」は、事前に決めた CI・符号の数による記述を指す。
  - 「探索的」は、結果を見た後に加えた解析を指す。
- 共通の制約：
  - 反復回数は固定で、収束は判定していない（KI-024）。
  - C_Q は Q 関数に基づく complete-data 型の基準で、Schwarz BIC ではない（KI-010）。
  - 統計の単位はデータセットで、2 初期値はデータ内で平均した。

## 1. モデルと実験の区分（混同しないため）

| 区分 | 定義 | 該当する実験 | 修論での扱い |
|---|---|---|---|
| 制限モデル | μ_x = 0 に固定。2026-12 以前の実験はすべてこれで、人工データも真の μ = 0 で生成した（KI-023） | fixed Exp1〜4、学会予稿（0.5 系列）、K-exp2・G・H、MISSPEC-K、FAIR-X、AF、per-column、実データ（Wine・Cora・MovieLens・CORA-SH1） | 正式モデルの結果と同じ表・図に混ぜない。経緯・比較対象として別に書く |
| μ_x の試験実装（正式採用の根拠） | 同じ intercept 推定器だが、当時は prototype（Human Gate 前） | MUX・MUX-R2・MUX-HET（2026-12-05）、MUX-EXT（12-05）、KSEL-C（12-06、確認実験） | 「μ_x を採用した理由」の証拠。正式採用後の性能評価とは分ける |
| 正式モデル（採用後） | 2026-12-07 以降、`fit_formal` | FORMAL-MAIN、FORMAL-ROBUST、R1B pilot P80、R1A、R3、R1B v2（§2） | 本整理の対象 |

なお、正式モデルの実験の中でも、制限モデル（μ = 0）・YO（Y だけ）・Gaussian-X（FG）は **比較用の腕** として使っている。これらの腕の数値は「正式モデルの性能」ではない。

## 2. 正式採用後の人工データ実験（本番 10,404 fit ＋ pilot 141 fit）

### 2.1 一覧

| 実験 | 日付 | fit | 研究目的との対応 | 実験の目的 | 主な条件 | protocol SHA-256（`APPROVAL.txt`） | 一次資料 | 報告書 |
|---|---|---|---|---|---|---|---|---|
| FORMAL-MAIN | 12-07 | 3,600 ＋ pilot 15 | ① 指数型分布族への拡張、② 異種属性、③ K 選択 | 正式モデルでの主要実験の再構成 | A1（X 分布指定 × 切片、40 反復）、C2（K 選択 1〜10、誤指定 × μ、10 反復）、C1（G の高 K）、B1（d = 30 異種）、A2（Y 分布）。n = 150 | 各 `formal_main_20261207/<exp>/protocol/APPROVAL.txt` | `expfam/results/formal_main_20261207/<a1,c2,c1,b1,a2>/run/per_fit.csv` | `reports/formal_main_20261207/01_results.md` |
| FORMAL-ROBUST | 12-07 | 904 ＋ pilot 14 | ②・③、n 依存 | MAIN の弱かった 3 点の補強 | B2（情報量をそろえた混合 X）、C2-R（K 選択を 80 反復まで）、DIAG（1 件の事後診断）、N-SENS（n = 75・300） | 各 `formal_robust_20261207/<exp>/protocol/APPROVAL.txt` | `expfam/results/formal_robust_20261207/{b2,c2r,diag,ns}/run/per_fit.csv` | `reports/formal_robust_20261207/00〜05` |
| R1B pilot P80 | 12-07 | 112（pilot） | ③（反復数の決定） | R1B の反復数を 20 か 40 か決める | K_TRUE 5・9 × 2 データ、80 反復 | pilot `8404c974…` | `expfam/results/formal_r1r3_20261207/r1b_pilot_p80/` | `05_r1b_pilot_p80_result.md` |
| R1A | 12-07〜08 | 1,080 | ①・K の大きさ | K を既知としたときの Z の推定精度の K_TRUE 依存 | K_TRUE 1〜9、n = 150、d = 15、regime I（方向あたりの情報量一定）・T（全体の情報量一定）、40 反復 | `d0ebbfb2953a8ffe8735ac51f5e4c8f96091cf31eeb917483ed0f6e884ae3d04` | `r1a/run/per_fit.csv`（`05da9502…6d3fbe`） | `06_R1A_result.md` |
| R3 | 12-08〜09 | 1,880（＋ R1A から 200 再利用） | ②・属性数 | 属性数 d と推定精度。列の数と情報量を分ける | K_TRUE 3・7、d = 5〜60、mode A（列あたりの情報量一定）・B（全体一定）、40 反復 | `087132efc161dca9b750b45175c24a95d7ca1e89595c5b32b51c5501b4c061eb` | `r3/run/per_fit.csv`（`37d69108…4078d1`） | `08_R3_result.md` |
| R1B v2 | 12-09〜11 | 2,940 | ③ K 選択 | K 未知での K の選択（K_TRUE 1〜9） | 候補 K_TRUE ± 3、40 反復（10・20 も評価）、regime I・T | `2c2878e4011b256735257612444d0a552718dbf24f397d963900497e5bf2a438` | `r1b_v2/run/per_fit.csv`（`a510c3f7…53dd9a6`） | `09_R1B_v2_result.md` |

R1B v1（20 反復、`8ded5a9b…`）は、pilot P80 の判定により実行していない。

すべての実験で失敗した fit は 0 件で、NaN は 0、NPZ の SHA 照合は全件一致した（各報告書の QA 表）。M-step での Q の減少は、FORMAL-MAIN の B1・A2 と FORMAL-ROBUST の B2・N-SENS、および R1A で、いずれも YO の腕にだけ微小に出た。C2-R では 2 件が 40 反復目以降に出ている。

### 2.2 結果・考察・限界の対応

| 実験 | 結果（OBSERVED） | 確認的 / 記述 / 探索的 | 考察（INTERPRETATION） | 限界 |
|---|---|---|---|---|
| FORMAL-MAIN A1 | Poisson-X を Gaussian として扱うと、4 セルすべてで Z の RMSE が悪化した（+0.023〜+0.090）。Bernoulli-X では差が検出されなかった。Gaussian-X で真の μ ≠ 0 のとき μ を 0 に固定すると、+0.37・+0.17 悪化した | 事前規定の記述（t の 95% CI） | 正しい分布の指定の価値は、列あたりの情報量が大きい分布（Poisson）で現れる | n = 150、各セル 10 データ |
| FORMAL-MAIN C2 | 誤指定での K + 1 の過大選択は、μ なしでは 40/40、正式モデルでは C_Q 1/40・C_Lap 0/20 だった | 事前規定の記述（10 反復）。ずれの統計量は探索的 | 過去の「誤指定で K を過大に選ぶ」は、主に切片の欠落による | 10 反復のみ（C2-R で 8 データについて補強） |
| FORMAL-MAIN C1 | C_Q は過小選択し、C_Lap は 30/30 正解した。正式モデルでも変わらなかった | 事前規定の記述 | — | G の A-b-9・B-b-9 の条件のみ |
| FORMAL-MAIN B1・A2 | B1：同じ列数で P10 < G10 < M10 < B10 の順で、列数を増やすと改善した。A2：同じ Y の中では A1 と同じ方向で、Y の分布の間の差は検出されなかった | 事前規定の記述。Y 間の比較と情報量の予測は探索的 | 列の情報量が主に効く（B2 で確認） | B1 は列の情報量がそろっていない |
| FORMAL-ROBUST B2 | 情報量をそろえると、混合と単一分布の差は −0.007〜+0.004 で、分布の多様さの効果は検出されなかった。混合を全部 Gaussian として扱うと、K7 で悪化した（+0.004〜+0.006） | 事前に固定した読み方の規則による判定 | 価値は「多様さ」ではなく、各列を正しい尤度で使うことと列の情報量 | κ・混合の比率は 1 水準 |
| FORMAL-ROBUST C2-R | 選択は 10・40・80 反復で変わらなかった（正式モデルは正解、μ なしの誤指定は K + 1） | 事前規定の記述（8 データ） | C2 の結論は 10 反復の打ち切りによるものではない | 8 データ。誤指定の腕の gap は反復とともに縮む |
| FORMAL-ROBUST N-SENS | X を加える効果は n = 75 で +0.06〜+0.11、n = 300 で +0.006〜+0.011。Poisson の誤指定の損失は n = 75・K7 で +0.029 | 事前規定の記述 | X の寄与は X と Y の情報量の比に従う | K 選択の n 依存は未確認 |
| R1A | regime I で、P-COR の「観測 − 予測」の K への傾きは 0 と区別できなかった（H1a 支持）。初期値の差は K とともに増えなかった（H1b 不支持）。P-FG − P-COR は K ≥ 4 で正（+0.004〜+0.014、H1c 部分支持）。regime T では RMSE が 0.161 → 0.453 と上がった（H1d 支持） | 事前登録の仮説の判定 | K の大きさの影響は、方向あたりの情報量でほぼ説明できる | n = 150・d = 15・Bernoulli-Y |
| R3 | mode A では RMSE が d とともに下がった（P-COR K3 0.267 → 0.220、K7 0.274 → 0.220）。mode B では 0.254〜0.264 で、傾きは 0 と区別できなかった。FG − COR は mode A で d とともに増え、mode B では d が小さいほど大きかった。YO − COR は mode A で 0.006〜0.010 から 0.054〜0.065 へ広がった | 事前登録の仮説（H3a・b・d 支持、H3c 部分支持） | 属性を増やす利点は、X の情報量の合計の増加で説明できる | mode B では d とともに 1 列の分布の形も変わる。ランク不足は 1 条件だけ |
| R1B v2 | (i) C_Lap 80 対 C_Q 76（Holm p = 0.25）。(ii) P-COR 76 対 P-FG 76（Holm p = 1.0、打ち切りに依存するため主張しない）。regime I では K_TRUE ≤ 7 で全件正解。C_Q は K_TRUE 8・9 で過小 1・3、過大は 0。regime T・K_TRUE 9 では C_Q 0/10（候補の下端）、C_Lap 2/10 | 確認的な検定は 2 つで、どちらも有意でない。他は記述 | K 選択の難しさも方向あたりの情報量に従う | 各セル 10 データ。候補範囲の下端に張り付いた。40 反復 |

## 3. 修士論文で主張できること・まだ主張できないこと

### 3.1 主張できること（条件付き。数値は各報告書の表を正とする。main 採用後に限る）

すべてに「人工データ、n = 150（N-SENS は 75・300）、各セル 8〜10 データセット、反復回数を固定した時点の値」という条件を付ける。

1. **μ_x の必要性**（KSEL-C の確認的な検定、FORMAL-MAIN A1・C2）
   - 真の μ ≠ 0 のとき、μ を 0 に固定すると、Z の推定が悪化し、K を過大に選ぶ。
   - μ を推定するモデルではこれが起きない。
   - 真の μ = 0 のとき、μ を推定しても損失は検出されなかった。
2. **X の分布の正しい指定の価値**（A1、B2、N-SENS、R1A、R3）
   - Poisson の属性を Gaussian として扱うと Z の推定が悪化する。大きさは n・K・d・情報量の配分によって変わる。
   - Bernoulli の属性では差が検出されない。
3. **異種属性の価値は「多様さ」ではなく列の情報量**（B2 の事前の読み方の規則）
   - 情報量をそろえると、混合と単一分布の差は検出されなかった。
4. **K と d の影響は情報量で整理できる**（R1A の H1a、R3 の mode A と B）
   - 方向あたりの情報量を一定にすると、Z の推定精度は K_TRUE によらずほぼ予測どおりだった。
   - X の情報量の合計を一定にすると、d を変えても精度は変わらなかった。
5. **K 選択**（R1B v2 の記述、C2・C2-R）
   - 方向あたりの情報量が十分なら、K_TRUE ≤ 7 で正しい K を選んだ。
   - K_TRUE が大きい・情報量が薄いと過小選択が起こり、C_Q でより多かった。
   - 正式モデルでは、分布の誤指定があっても K + 1 の過大選択は起きなかった（C2：10 反復、C2-R：80 反復の 8 データ）。

### 3.2 まだ主張できないこと（`KNOWN_ISSUES.md` の禁止事項と、各報告書の「書いてはいけないこと」による）

| 主張 | 理由 |
|---|---|
| 正式モデルは実データで有効 | 正式モデルの実データ実験はない（KI-025）。過去の実データの結果はすべて制限モデル |
| C_Lap は C_Q より（有意に）優れる | R1B v2 の確認的な検定 (i) は有意でない（Holm p = 0.25） |
| 分布の誤指定は K の選択に影響しない | 検定 (ii) は有意でなく、打ち切りにも依存する |
| EM が収束した／推定量の一致性 | 反復回数は固定（KI-024）。候補 K が大きいと、40 反復でも C_Q が下がり続ける |
| BIC（Schwarz）で K を選んだ | C_Q は Q に基づく基準（KI-010） |
| 分布族を自動選択できる | {0,1} の列では Bernoulli と Poisson は尤度で識別できない（`reports/formal_main_20261207/00` §3、DERIVED） |
| 属性は多いほどよい／属性数は精度に影響しない | R3 で効くのは情報量の合計で、属性数だけの効果は「ない」とも断定していない |
| 結果は n・d・Y の family・密度によらない | ほとんどの条件は n = 150・Bernoulli-Y・密度 0.2 |
| regime T・K_TRUE 9 の過小は 3 だけ | 候補範囲の下端に張り付いた |
| 制限モデルの過去の結果（学会予稿を含む）を、正式モデルの結果として書く | KI-023。学会予稿は 0.5 系列（KI-001） |
| 元論文と同じ推定法 | 1/2 の有無、M-step（Adam）、μ_x の扱いが異なる（AGENTS §2、KI-025） |

## 4. 指導教員に相談すべき論点

1. **正式モデルの結果の main への採用**
   - PR #201 → #202 → #203 の merge は研究者が行う。
   - 採用前の結果は、修論で「未採用」と扱うことになる。
2. **修論での制限モデルの結果の位置づけ**
   - 学会予稿（0.5 系列、μ = 0）からの変更点、つまり μ_x の追加と 1/2 の除去をどう説明するか。
   - 過去の結果を、経緯として載せるか、比較として載せるか。
3. **K 選択の基準**
   - C_Q と C_Lap のどちらを主に示すか。
   - 確認的な差はない。C_Lap は記述上は正解が多いが、Gaussian-Y には未対応である。
4. **収束を判定しない（反復数固定）という限界の書き方**
   - pilot P80 と C2-R で選択が反復に依存しないことを部分的に示したが、収束は主張しない。
5. **人工データの範囲**
   - K 選択の n 依存（`formal_robust/04` の案 R2）と、Y が Bernoulli 以外の場合は未確認である。
   - 追加の人工データ実験を行わずに限界として書くかを決める。今回は追加しない方針（研究者の指示、2026-12-11）。
6. **分布の自動選択**
   - {0,1} の列では退化する（DERIVED）。研究課題から外すか、問いを狭めるか。
7. **実データ実験の対象・評価指標・K の決め方**（§5）

## 5. 残りの実データ実験の候補（未承認・未実行。いずれも新しい protocol と承認が必要）

前提（FACT）：
- これまでの実データの結果（Wine・Cora・MovieLens、CORA-SH1）は、すべて制限モデル（μ = 0）の prototype によるものである（KI-023）。
- CORA-SH1 は、未 merge のブランチ `docs/thesis-adoption-20261124`・`experiment/cora-strict-heldout-family` にある。
- 正式モデルの実データ実験は 1 件もない。

| 候補 | 内容 | 既存の準備 | 規模の目安（既存の計画） | 開始前に人間が決めること |
|---|---|---|---|---|
| E-1 Lazega | 法律事務所 71 人の関係（cowork・advice・friendship）と属性。列ごとの family ＋ μ、Gaussian ＋ μ、Y のみ、μ なしの比較、K 1〜6 | 仕様案 `reports/mu_x_ksel_confirm_20261206/04_lazega_spec_draft.md`。データは未取得 | ≤ 288 fit、1 時間未満（`reports/mu_x_formal_transition_20261206/03`） | 利用条件の確認（ページに記載なし）、有向関係の対称化の規則、カテゴリ属性の family の割り当て、主要指標 |
| E-2 Cora（strict held-out） | CORA-SH1 と同じ split・seed で、正式モデル（BX ＋ μ、GX ＋ μ）、K = 6（主）と 3 | CORA-SH1 の凍結 protocol と split。既存の腕は制限モデル | 60 fit、3 並列で約 11 時間 | CORA-SH1 の扱い（未 merge）。K = 6 が過去の結果から選ばれている点（独立した確認ではない） |
| 過去の実データの正式モデルでの再評価（Wine・MovieLens） | 過去の制限モデルでの結果の比較対象 | 過去の実装とデータの記録 | 未見積もり | 修論に必要かどうか。必要な場合は対象と指標 |

実データでは真の K がない。そのため「正しい K を選べた」とは書けず、held-out の予測性能などの記述になる（RESEARCH_MASTER の K* の議論）。

## 6. 成果物の保管（外部バックアップが必要なもの）

git で GitHub に push 済みのもの：protocol・manifest・per_fit.csv・解析 CSV・QA・図・報告書。NPZ と実行ログは git の外にあり、次のとおりである（2026-12-11 に確認）。

| 実験 | 置き場所（この PC） | NPZ | 容量 | ログ | 同じ PC 内の複製 |
|---|---|---|---|---|---|
| MUX・MUX-R2・MUX-HET | `D:/tento/kennkyu-mux/expfam/results/mu_x_intercept_20261204/` | 580 | 38 MB | — | なし |
| MUX-EXT | `D:/tento/kennkyu-muxext/expfam/results/mu_x_extended_20261205/` | 226 | 16 MB | — | `C:/Users/tento/research_backups/npz_mux_ext_20261205/`（16 MB） |
| KSEL-C | `D:/tento/kennkyu-ksel/expfam/results/mu_x_ksel_confirm_20261206/` | 480 | 32 MB | — | `C:/Users/tento/research_backups/npz_ksel_confirm_20261206/`（32 MB） |
| FORMAL-MAIN | `D:/tento/kennkyu-fmain/expfam/results/formal_main_20261207/` | 3,600 | 257 MB | — | `C:/Users/tento/research_backups/npz_formal_main_20261207/`（258 MB） |
| FORMAL-ROBUST | `D:/tento/kennkyu-robust/expfam/results/formal_robust_20261207/` | 904 | 100 MB | `run_{B2,C2R,DIAG,NS}.log`（41 KB） | `C:/Users/tento/research_backups/formal_robust_20261207/`（100 MB） |
| R1A | `D:/tento/kennkyu-r1r3/expfam/results/formal_r1r3_20261207/r1a/run/states/` | 1,080 | 71 MB | `r1a/run_R1A.log`（48 KB） | なし |
| R3 | 同 `r3/run/states/` | 1,880 | 124 MB | `r3/run_R3.log`（92 KB） | なし |
| R1B pilot P80 | 同 `r1b_pilot_p80/` | 112 | 37 MB | `run_P80.log`（6 KB） | なし |
| R1B v2 | 同 `r1b_v2/run/states/` | 2,940 | 599 MB | `r1b_v2/run_R1B2.log`（149 KB。中断と再開の唯一の一次記録） | なし |
| 合計（μ_x 系） | — | 11,802 | 約 1.27 GB | 約 0.34 MB | 一部だけ C: にある |

- **外部バックアップは 1 つもない。** C: の `research_backups` は同じ PC の中の複製で、外部バックアップではない。C: の空きは約 24 GB。
- NPZ の SHA-256 は各 `per_fit.csv` の `state_sha256` 列にある。複製した後は、この列と照合すれば完全性を確認できる。
- 制限モデルの実験（MISSPEC-K、FAIR-X、CORA-SH1 など）の NPZ は、この表に含めていない。C: の `research_backups` には MISSPEC-K（162 MB）と FAIR-X（47 MB）の複製がある。

## 7. 追記（2026-12-14）：DENS / BAL の結果、人工データ実験の実施状況、バックアップ対象

本節は 2026-12-14 の追記である。§1〜§6 は 2026-12-11 時点の記録として書き換えていない。置き場所は Draft PR #207（`experiment/formal-density-balance-design-20261212`、#205 の上）で、**main には未採用**である。

### 7.1 FORMAL DENS / BAL（2026-12-12〜14、正式モデル、事前登録）

| 項目 | 内容 |
|---|---|
| 目的 | Y の密度と、X と Y の情報バランスが、Z の推定精度と K 選択に与える影響 |
| 条件 | n = 150、d = 15、Bernoulli-Y、K_TRUE 3・7・9 × 10 データ、40 反復 |
| 水準 | 密度 0.02〜0.5（w は固定）、平均 I_Y 8 での密度 0.05・0.5、Y 情報 2・8 × X λ 0.5・2・8 |
| データ | R1 と共有している（案 S）。そのため R1 から独立した再現ではない |
| fit | 新規 4,340 件。ほかに、K 選択 fit から Z 推定への流用 300 件、R1A 300 件・R1B v2 400 件の再利用 |
| protocol | `868ae12d882b9778919bd5985089800166e7f0ecac42fbd3fd9f0600430d2fa7`（研究者の承認ファイルあり） |
| 一次資料 | `expfam/results/formal_dens_bal_20261212/run/per_fit.csv`（LF SHA `632e7636…69eacb02`） |
| 報告書 | `reports/formal_density_balance_design_20261212/03_result.md` |

- **技術的な妥当性**：4,340 / 4,340 件が OK。NaN 0、NPZ はすべてハッシュが一致。C_Lap は 2,000 / 2,000 件で OK だった。
  - 2026-12-13 に Windows Update の自動再起動で 1 回中断し、再開した。
  - M-step での Q の減少は 70 回で、すべて YO だった。
- **結果（OBSERVED、事前規定の記述）**：
  - Z の推定（P-COR、K_TRUE 9）：
    - 密度 0.02 → 0.5 で、RMSE は 0.535 → 0.246。
    - YO と P-COR の差は 0.271 → 0.027。
    - 平均 I_Y 8 でも、密度 0.05 では 0.426（密度 0.2 では 0.353）。
    - P-FG と P-COR の差は、X λ 8 で 0.04〜0.15。X λ 0.5 では 0 と区別できない。
  - K 選択：
    - C_Lap は全条件で 9/10 以上が正解した。
    - C_Q は密度 0.02 で 0/30（すべて過小選択）だった。過大選択は 0 件。
- **考察（INTERPRETATION）**：
  - Y が疎または弱いほど、X が Z の推定に寄与する余地が大きい。
  - 誤指定の損失は、X の情報が多いときに現れる。
  - C_Q は Y の情報が少ないと過小選択に偏る。
- **限界**：
  - DENS-M の差は w と w0 も一緒に変わるので、密度だけの効果ではない。
  - 各セル 10 データの記述的な比較である。
  - 40 反復の時点の値である。
  - 予測 RMSE は厳密な下限ではない。
- **事後の探索的解析**（`reports/formal_density_balance_design_20261212/04_cq_underselection_analysis.md`）：
  - C_Q が K_TRUE − 1 の方を好んだ 82 件のうち 70 件で、Q_strict 自体が K_TRUE の方が低かった。罰則や反復数が主な原因ではない。
  - C_Q と C_Lap の差は罰則ではなく、Q_strict と ℓ_Lap の差（≈ Z の事後エントロピー）だけから生じる（DERIVED）。
  - この差は、情報量と強く連動していた（Spearman |ρ| ≈ 0.9）。
  - 原因の直接の確認（ℓ_Lap の内訳）は保存されておらず、未解明である。

### 7.2 正式モデルの人工データ実験の実施状況（2026-12-14 時点）

| 実験 | 状態 | fit | protocol SHA-256 | 置き場所 |
|---|---|---|---|---|
| FORMAL-MAIN・FORMAL-ROBUST・R1B pilot P80・R1A・R3・R1B v2 | 完了 | §2 の表のとおり | §2 の表のとおり | Draft PR #203（main 未採用） |
| FORMAL DENS / BAL | 完了・解析済み | 4,340 | `868ae12d…2fa7` | Draft PR #207（main 未採用） |
| C_Q 過小選択・YO の Q 減少の事後解析 | 完了（探索的、保存値のみ） | 0 | — | PR #207 のブランチ |
| FORMAL R2-K・R3-K（n・d と K 選択） | **protocol v3 を凍結、未承認・未実行**。v1・v2 は未実行のまま v3 に置き換え | 2,400（予定） | v3 `9141b253ba122b669b07a134551b5bf48f25728b681a58e40938585e623c0328` | Draft PR #205 |
| FORMAL DENS-M の K 選択（M005） | **protocol を凍結、未承認・未実行** | 400（予定） | `732ad534c8526b86ad26aacad551d38ca2f6211b392bc9fa85cdee18f00ba053` | ブランチ `experiment/formal-dens-m-k-20261214`（PR なし） |
| DENS-M の M050 の K 選択 | 計画に含めない（費用だけを提示） | 400（約 5 時間） | — | DENS-M の protocol の `not_in_plan` |

- 再開処理の不具合（2026-12-13 に発見）は、`formal_run_session_v3.py` で直した。R2-K・R3-K v3 と DENS-M はこの修正版を使う。
- DENS / BAL のコードと結果は変更していない。

### 7.3 バックアップ対象（2026-12-14 に確認。§6 の表への追加）

| 実験 | 置き場所（この PC） | NPZ | 容量 | ログ | 同じ PC 内の複製 |
|---|---|---|---|---|---|
| FORMAL DENS / BAL | `D:/tento/kennkyu-dbal/expfam/results/formal_dens_bal_20261212/run/states/` | 4,340 | 653 MB | `formal_dens_bal_20261212/logs/`（再開後の実行ログ 138 KB、解析ログ、pilot ログ。一時フォルダから 2026-12-14 にコピー） | なし |
| R2-K・R3-K の pilot | `D:/tento/kennkyu-r2k3k/expfam/results/formal_r2k_r3k_20261211/` | なし | — | `logs/`（smoke 2 件） | なし |
| 合計（μ_x 系） | — | 16,142 | 約 1.92 GB | — | 一部だけ C: にある |

- **一次記録として失えないもの**（git にないもの）：
  - 各実験の NPZ（NPZ の SHA-256 は per_fit.csv の `state_sha256` 列で照合できる）
  - 実行ログ
- DENS / BAL の最初の実行セッション（2026-12-12 09:15〜12-13 04:29）は、研究者のターミナルで実行された。そのため標準出力のログはなく、記録は `run/runinfo.json` と per_fit.csv だけである。
- **git と GitHub にあるもの**：protocol、manifest、per_fit.csv、解析 CSV、報告書。
- **外部バックアップは、今も 1 つもない。** C: の空きは約 32 GB で、同じ PC 内の複製は外部バックアップの代わりにならない。
- 外部に複製する優先順位：
  1. DENS / BAL（653 MB）・R1B v2（599 MB）・R3（124 MB）・R1A（71 MB）・R1B pilot P80（37 MB）の NPZ とログ。どれも複製がない。合計約 1.5 GB。
  2. その他（C: に複製がある MAIN・ROBUST・KSEL-C・MUX-EXT）。
