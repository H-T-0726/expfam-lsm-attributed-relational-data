# FORMAL Y-MISSPEC 本実験の報告（2026-12-17）

関係側（Y）の分布誤指定の実験。属性側 X は正しい分布（Poisson + μ）で当てはめたまま、関係側を生成分布（Poisson / Bernoulli）ではなく
Gaussian で当てはめたとき、潜在構造 Z の推定精度がどう変わるかを、凍結済みのプロトコルに従って検証した。
系列は正式モデル（μ_x あり）、lineage E intercept 推定器で、人工データだけを使う。R2-K/R3-K v4 は実行していない。

## 結論の要約（詳細は 09）
- 80/80 fit が OK（attempt 02）。attempt 01 はデータ生成時の MemoryError で中断し、一度限りの例外として再実行した（逸脱記録あり）
- YM-B（Bernoulli）: Gaussian-Y の方が悪く、K3 で +0.017（平均 RMSE の比で +6.5 %）、K7 で +0.034（+13.1 %）（20/20 のデータセット）
- YM-P（Poisson、弱い信号）: 差は検出されなかった（同等性は示していない）
- 凍結解析と独立照合は 1e−16 の差で一致した

## 改訂履歴
- v1（2026-12-17 01:47）: 初版。ZIP `formal_y_misspec_review_20261217.zip`
- v2（2026-12-17）: 研究者のレビューに基づき報告書を修正（08 §3b の 6 点）。悪化率を平均 RMSE の比で統一（6.5 %、13.1 %）、06 §5・§7 の情報源に関する断定を仮説に変更、YM-P の表現を「差は検出されなかった」に統一、初期値間のばらつきとの比較を記述に限定、初期化・固定 40 反復・収束速度の限界を明記。図表は `figures_v2/`・`tables_v2/` に再生成した（v1 の `figures/`・`tables/` も残してある）。ハッシュは `HASHES_v2.txt`（`HASHES.txt` は v1 時点の記録）。ZIP `formal_y_misspec_review_20261217_v2.zip`。一次結果・凍結解析・研究コードは無変更
- 研究者の決定（2026-12-17）: Y-MISSPEC を修士論文の実験 1 に採用する方針

## 構成
| ファイル | 内容 |
|---|---|
| 00_README.md | 本書（構成・再現手順） |
| 01_PREFLIGHT_AND_PROTOCOL_CHECK.md | 実行前確認、プロトコルの照合、設計の一覧 |
| 02_PILOT_VERIFICATION.md | 技術的パイロット（再利用）の検証 |
| 03_EXECUTION_REPORT.md | attempt 01 の中断と attempt 02 の実行記録、資源の監視 |
| 04_EXPERIMENT_RESULTS.md | fit 数、主指標・副指標、図表の一覧 |
| 05_STATISTICAL_ANALYSIS.md | 事前指定の解析、補足の検定、同等性との区別、参考比較 |
| 06_RESEARCH_DISCUSSION.md | 考察（8 つの問い、言えること・言えないこと） |
| 07_THESIS_ADOPTION_RECOMMENDATION.md | 修論への反映案（提案） |
| 08_INDEPENDENT_VERIFICATION.md | 一次データからの独立照合と、独立レビュー担当エージェントの所見 |
| 09_FINAL_REPORT.md | 最終報告 |
| PROGRESS.md | 進行記録 |
| PROTOCOL_DEVIATION_20261217_MEMORYERROR.md | 逸脱記録のコピー（原本は `expfam/results/formal_y_misspec_20261216/`） |
| HASHES_v2.txt | Git commit SHA と全成果物の SHA-256（v2） |
| HASHES.txt | 同上（v1 時点の記録。その後に修正したファイルの値は v2 を参照） |
| attempt01/ | attempt 01 のログと報告（無変更） |
| logs/ | attempt 02 の execute.log、resource_monitor.csv、monitor.ps1、analyze.log、independent_verify.log、開始・終了時刻 |
| data/primary_run/ | 一次結果 per_fit.csv、runinfo.json、finished.json（`run/` のコピー。バイト単位で一致を確認） |
| data/analysis_frozen/ | 凍結解析の出力（集計 CSV、integrity.json） |
| data/protocol/, data/pilot/, data/attempt01_aborted/ | プロトコル、パイロット、中断 run の記録のコピー |
| verification/ | 独立照合の CSV と verification.json |
| figures_v2/, tables_v2/ | 修論用の図（PNG・PDF）と表（CSV・MD）、v2（最新） |
| figures/, tables/ | v1 の図表（記録として残す） |
| tools/ | independent_verify.py、make_figures_tables.py |

一次の所在（正本）: `expfam/results/formal_y_misspec_20261216/{protocol,pilot,run,analysis,run_aborted_memoryerror_20261217_attempt01}/`。
状態ファイル（NPZ 80 個）は `run/states/` にだけ置き、コピーしていない。

## 再現手順（リポジトリの root、branch `experiment/thesis-v4-ym-20261216`、HEAD `e37e944`、Python 3.13.14）
1. `python tools/research_audit/run_formal_y_misspec.py check`（凍結時の照合。何も書き込まない）
2. `python tools/research_audit/run_formal_y_misspec.py execute`（`run/` が存在しないこと、APPROVAL・パイロットが揃っていることが前提。
   **空き commit が 6 GB 以上あることを事前に確認する**。8 worker で YM-B のデータ生成が同時に走ると、1 プロセスあたり約 650 MB を使う）
3. `python tools/research_audit/run_formal_y_misspec.py analyze`（凍結解析。出力は write-once）
4. `python reports/formal_y_misspec_run_20261217/tools/independent_verify.py`（独立照合。YM-B のデータ再生成を含むので単一プロセスで実行）
5. `python reports/formal_y_misspec_run_20261217/tools/make_figures_tables.py`（図表。現在のスクリプトは `figures_v2/`・`tables_v2/` に出力し、既にあれば停止する）
各 fit は data_seed・init_seed・mc_seed で決まる。再実行すると同じ値になるはずである（パイロットで既存 fit 2 件のビット単位の再現を確認した）。
