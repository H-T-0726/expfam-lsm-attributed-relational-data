# 正式モデルの主実験 R1・R3：設計と実行準備（2026-12-07、計画のみ・未実行）

> **追補（2026-12-07、実行前の監査）**：`04_pre_execution_audit.md` を先に読むこと。R1B は 40 反復の v2 に改訂した（下の表の R1B の 20 反復・約 17 時間・SHA `8ded5a9b…` は v1 のもので、実行しない）。合計の時間は約 70〜80 時間になる。「GitHub の状態」と Y-only を除外する理由も 04 で訂正・確認した。以下の本文は当時の記録として変えていない。

- **この文書は計画である。R1・R3 の研究用の fit は 1 件も実行していない。** 実行したのは、fit を伴わない設計の検査と、pilot seed による 17 件の技術的な smoke test（3 反復、結果ではない）だけである。
- 対象は、μ_x を最初から含む正式モデル（`formal_model.fit_formal`、lineage E の intercept 推定器、0.5 なし）。全ての腕で μ を推定し、μ なしの比較は含めない（Y だけを使う腕 YO は X を使わないので μ がない）。
- `reports/formal_robust_20261207/04_five_areas_inventory_and_plan.md` §2 の R1・R3 の案は、この文書で置き換える（あちらは案の段階で、条件が異なる）。
- 実行は Human Gate：runner は、研究者が書いた承認ファイルがなければ止まる（§6）。
- 表記：FACT / DERIVED / OBSERVED / INTERPRETATION / HYPOTHESIS。モデル選択基準は C_Q（Q-based、Schwarz BIC ではない、KI-010）と C_Lap v2。反復回数は固定で、収束は主張しない（KI-024）。

| 文書 | 内容 |
|---|---|
| この文書 | 既存実験の対応表、不足条件、R2・R4・R5 の評価、fit 数と時間、実行順、修論との対応、事前 QA |
| `01_R1_protocol.md` | R1（K_TRUE 1〜9）の protocol と仮説 |
| `02_R3_protocol.md` | R3（d 5〜60）の protocol と仮説 |
| `03_advisor_explanation.md` | 指導教員向けの全体説明 |

凍結済みの protocol（`expfam/results/formal_r1r3_20261207/<exp>/protocol/`、git head e8d3d11）：

| 実験 | fit 数 | 上限 | protocol.json の SHA-256 |
|---|---|---|---|
| R1A | 1,080 | 1,100 | `d0ebbfb2953a8ffe8735ac51f5e4c8f96091cf31eeb917483ed0f6e884ae3d04` |
| R1B | 2,940 | 3,000 | `8ded5a9b09e1366750f16613fc5cb1c482e564c338e4a1f79e167a986f6ce227` |
| R3 | 1,880 | 1,950 | `087132efc161dca9b750b45175c24a95d7ca1e89595c5b32b51c5501b4c061eb` |

## 1. 既存実験の対応表（FACT、registry と各 protocol）

「正式」= μ を推定する推定器。「制限」= μ = 0 固定（2026-12-04 より前の大部分）。制限モデルの結果は正式モデルの証拠に数えない。

| 軸 | 正式モデルで実施済み | 制限モデル（参考のみ） |
|---|---|---|
| n | 150（全実験）、75・300（NS、Z の精度だけ） | 50〜150（clean n-sweep、R2 旧）、75・150・300（H） |
| d | 10（B2・NS）、15（A1・A2・C1・C2）、30（B1、混合） | 15・30・60（d-sweep、n 75、K_TRUE 5） |
| K_TRUE（Z の精度） | 3・7 | 1・3・5・7・9（K-exp2） |
| K_TRUE（K 選択） | 3・7（C2、K 1〜10）、9（C1、K 5〜10） | 1・3・5・7・9（K-exp2）、1・2・4・5（Phase 8b） |
| X / Y の組（Z の精度） | 3 × 3 の 9 通り（A1・A2） | fixed 版 Exp4 |
| X / Y の組（K 選択） | P/B・B/G（C2）、P/B・G/P（C1） | K-exp2 の 4 系列、MISSPEC-K |
| 混合 X | B1（d 30、情報量はそろえていない）、B2（J_X = 2I）、NS | MUX-HET・MUX-EXT、mixed-X high-K |

fit 数：FORMAL-MAIN 3,600、FORMAL-ROBUST 904（どちらも PR 未 merge：#201・#202）。

## 2. n・d・K の不足条件（FACT）

| 不足 | R1・R3 で埋まるか |
|---|---|
| K_TRUE 1・2・4・5・6・8 の Z の精度（正式） | R1-A で埋まる |
| K_TRUE 9 の Z の精度（正式） | R1-A で埋まる |
| K_TRUE 1・2・4・5・6・8 の K 選択（正式） | R1-B で埋まる |
| 真の μ ≠ 0 での広い候補の K 選択（C2 は真の μ = 0） | R1-B で埋まる（全データで μ ≠ 0） |
| K_TRUE と情報量を分けた比較 | R1 の regime I と T で埋まる |
| 混合 X の K 選択（正式） | R1-B の M-COR（K_TRUE 2・5・8）で一部埋まる |
| d = 5・60（正式）、列の数と情報量を分けた比較 | R3 で埋まる |
| d < K（d 5、K_TRUE 7） | R3 で 1 条件だけ入る（別扱いで報告） |
| d による K 選択の変化 | **埋まらない**（R3 は K 既知だけ） |
| K 選択の n 依存（正式、n ≠ 150） | **埋まらない**（R2） |
| n ≤ 50、n ≥ 500 | **埋まらない** |
| Y = Poisson・Gaussian での K_TRUE・d の掃引 | **埋まらない**（R1・R3 は Y = Bernoulli だけ） |
| Gaussian-Y の C_Lap | **埋まらない**（推定器の拡張が先。数式の変更を伴うので Human Gate） |

## 3. R2・R4・R5 の重なりと必要性（INTERPRETATION、決定は研究者）

| 案 | 内容 | R1・R3 との重なり | 評価 |
|---|---|---|---|
| R2 | K 選択の n 依存 | 重ならない。ただし、どの K_TRUE と基準で n を振るかは R1-B の結果を見ないと決めにくい | 必要性は高い。**R1-B の後に設計する**。結果を見て条件を選ぶことになるので、R1-B の解析を出す前に「R2 で使う K_TRUE の選び方」を先に書いておく（例：K_TRUE 3・7 を固定で使う）のが安全 |
| R4 | 残りの X / Y の組の K 選択 | 重ならない（R1-B は Y = Bernoulli だけ） | 優先度は低い。Gaussian-Y は C_Q だけになる。Z の精度は 9 通りそろっている |
| R5 | 混合 X の K 選択と情報量の水準 | 大きく重なる。混合 X の K 選択は R1-B の M-COR、情報量の水準は R1 の regime T と R3 の A / B で見られる | **単独の実験としては不要になる見込み**。R1・R3 の後に、足りない点だけを小さく足す |

## 4. fit 数と時間（見積もり）

実測の根拠：FORMAL-MAIN・FORMAL-ROBUST の 8 worker での処理量（n 150 の 40 反復の fit 約 90 件/時、10 反復の fit 約 400 件/時）と、今回の smoke test。
K が大きい fit と C_Lap の評価は重い（smoke test で K = 12 の候補は 3 反復＋C_Lap で 123 秒）ので、**時間は ±50% 程度の幅で見る**。

| 実験 | 内容 | データ | fit 数 | 反復 | 時間（目安） |
|---|---|---|---|---|---|
| R1A | K 既知、K_TRUE 1〜9 | 90（＋regime T 30） | 1,080 | 40 | 約 13 時間 |
| R1B | K 未知、候補 K_TRUE ± 3 | R1A と同じデータ | 2,940 | 20（10 で状態を保存） | 約 17 時間 |
| R3 | d 5〜60 | 20 の (K_TRUE, rep) × d × 集合 | 1,880（＋R1A から 200 を再利用） | 40 | 約 23 時間 |
| 合計 | | | **5,900** | | **約 53 時間** |

- ディスク：FORMAL-ROBUST の実測（1 fit あたり約 0.07〜0.2 MB）から、全体で 1〜2 GB の見込み。空きは 829 GB。NPZ は gitignore のまま、SHA-256 を per_fit.csv に記録する。
- 実行後のバックアップ：同じ PC 内の複製は外部バックアップではない。外部の保存先は研究者が決める。

## 5. 実行順（提案）

1. **R1A**（約 13 時間）。R3 の d = 15 の 200 件はこの結果を読むので、R3 より先に必要。
2. **R1B**（約 17 時間）。R1A と同じデータを使うが、fit は独立。
3. **R3**（約 23 時間）。mode A・B は同じ run に入っている。
- 各実験は、終了後に `analyze_formal_r1r3.py`（凍結済み、SHA を protocol に記録）で解析する。途中の結果を見て、後の実験の条件を変えない。
- 停止条件（protocol に記録）：データの hash の不一致、コード・protocol の変更、上限、空き 5 GB 未満、最初の 80 件で失敗が 10% を超える、承認がない。失敗した fit は記録し、再実行も除外もしない。

## 6. 実行の承認（Human Gate）

`python tools/research_audit/run_formal_r1r3.py execute <EXP>` は、`expfam/results/formal_r1r3_20261207/<exp>/protocol/APPROVAL.txt` に
その protocol の SHA-256 と `APPROVED-BY-RESEARCHER` の行がなければ止まる（3 実験とも、止まることを確認した）。このファイルは研究者が書く。agent は書かない。

## 7. 実行前の QA（実施したこと、FACT / OBSERVED）

| 項目 | 方法 | 結果 |
|---|---|---|
| 数式と実装 | 推定器は `fit_formal` を変更なしで使う。採用式（1/2 なし）。新しい分布族は足していない | 変更なし |
| 生成器 | `test_formal_r1r3.py`（32 件）：Y の密度と方向あたりの情報量、X の J_X、rank、μ の層化、対応する乱数、台の検査 | 32 passed |
| Y の較正 | 2 つの独立な求積（Laguerre × Hermite と台形）の一致 | 密度の差 ≤ 1e-6、情報量の相対差 ≤ 1e-5 |
| 情報量の表 | 凍結時に真のパラメータから計算（`information_pre_fit.csv`） | regime I で母集団の J_X = 2I（K_TRUE 1〜9）。標本の J_X の固有値は、データ平均で 1.78〜2.19 |
| seed | 新しい範囲（80,261,208,000 台）。FORMAL-MAIN・FORMAL-ROBUST・K-exp2 と重なり 0。pilot は rep 100・101 | 重なり 0 |
| データの hash | 延べ 870 の (データ, X 集合) を凍結（R1A 210、R1B 140、R3 520。R1B は R1A と同じデータ）。fit ごとに再検査 | 定数の列 0、有限、Y は対称 |
| 公平性 | 腕は同じデータ・同じ init seed・同じ MC seed・同じ反復数。候補 K の間でも seed は同じ | manifest で確認 |
| 解析 | `test_analyze_formal_r1r3.py`（5 件、答えを埋め込んだ人工の表） | 5 passed |
| snapshot | 混合 X で、3 反復の fit の 2 反復目の複製 = 2 反復の fit（bit 一致） | 一致 |
| 技術的な実行 | smoke test 16 件（K = 12 の候補、d = 60、d = 5 で K_TRUE = 7、混合 X の C_Lap、regime T の K_TRUE = 1） | 16 / 16 OK、C_Lap を評価した 5 件の状態はすべて OK、M-step の Q の減少 0 |

QA で分かった注意点（結果の読み方に関わる）：

- **regime I でも、予測 RMSE は K_TRUE とともに少し上がる**（0.234 → 0.246、K_TRUE 1 → 9。真のパラメータからの予測）。母集団の情報量はそろっているが、n = 150 では標本の Z の共分散のゆらぎが K とともに大きくなるためである。
  このため、R1-A の「K への依存」は、RMSE そのものではなく「観測 − 予測」の傾きで読む（protocol に記録）。
- R3 の mode B の d = 5・K_TRUE = 7 は、列あたりの情報量が大きく、混合集合の loading のノルムが 7.39（上限 8）になる。極端な条件として読む。
- smoke test は 3 反復で、RMSE の値は結果ではない。
- pytest の全体は実行していない（今回の変更は新しいファイルだけ。既知の main の失敗は `reports/formal_robust_20261207/00_integrated_report.md` §8）。

## 8. 修論の実験章との対応（案、章立ては研究者が決める）

| 節（案） | 問い | 使う実験 |
|---|---|---|
| 基本条件での推定精度 | 正しい分布の指定は Z の推定を良くするか | FORMAL-MAIN A1・A2 |
| 潜在次元の影響（K 既知） | K_TRUE が増えると推定はどう変わるか。情報量の効果と分けられるか | **R1-A** |
| 潜在次元の選択（K 未知） | C_Q・C_Lap は K_TRUE 1〜9 を選べるか。誤指定でどう変わるか | **R1-B**、FORMAL-MAIN C1・C2、FORMAL-ROBUST C2-R |
| 属性の数の影響 | 列を増やす効果は情報量の効果か、列の数の効果か | **R3** |
| 異種の属性 | 混合 X で正式モデルは働くか | FORMAL-ROBUST B2、R1-A・R3 の M の腕 |
| ノード数の影響 | n による変化 | FORMAL-ROBUST NS（K 選択は R2、未計画） |
| 限界 | 収束、Gaussian-Y の C_Lap、実データ | KI-024 ほか |

異なる生成規則の結果は、同じ表・同じ対応比較に入れない。FORMAL-MAIN・FORMAL-ROBUST の値は、R1・R3 の参考として別の表で示す。
