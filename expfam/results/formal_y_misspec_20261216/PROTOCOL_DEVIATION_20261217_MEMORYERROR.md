# PROTOCOL DEVIATION — FORMAL Y-MISSPEC、2026-12-17、MemoryError（一度限りの例外）

凍結済みのプロトコル（`protocol/protocol.json`、SHA-256 `28390e52e511087c4529d9472d9d5de9ddeef0c91ed1f9c43f78ebb78a904949`）と
`protocol/APPROVAL.txt` は変更していない。本書はそれらとは独立した逸脱記録である。

## 1. 発生日時
- 実行開始 2026-12-17T00:13:20+0900（`runinfo.json` の started）
- FAILED 7 行の記録 00:13:31 ごろ – 00:13:37（per_fit.csv の最終更新は 00:13:36.95）
- agent による停止 2026-12-17T00:14:26+09:00
- git HEAD `e37e9449462199d185aa031d636260147d7f9a39`、workers 8、session `run-session-v3 (resume fix 2026-12-14)`

## 2. 対象実験
FORMAL Y-MISSPEC（design formal-y-misspec-v1、protocol y-misspec-v1）、新規 80 fit、
`python tools/research_audit/run_formal_y_misspec.py execute`

## 3. 失敗した 7 fit（すべて YM-B、真の Y = Bernoulli、K_TRUE = K = 7、arm P-COR-GY）
| 記録順 | fit_id | runtime_s |
|---|---|---|
| 1 | YMB-R1A-I-KT7-r3-P-COR-t1 | 11.06 |
| 2 | YMB-R1A-I-KT7-r2-P-COR-t1 | 11.21 |
| 3 | YMB-R1A-I-KT7-r0-P-COR-t0 | 11.44 |
| 4 | YMB-R1A-I-KT7-r1-P-COR-t1 | 11.97 |
| 5 | YMB-R1A-I-KT7-r1-P-COR-t0 | 12.11 |
| 6 | YMB-R1A-I-KT7-r2-P-COR-t0 | 12.06 |
| 7 | YMB-R1A-I-KT7-r3-P-COR-t0 | 12.04 |

failure_reason（7 件とも同じ）: `MemoryError: Unable to allocate 110. MiB for an array with shape (8001, 1801) and data type float64`

## 4. 失敗原因
- 割り当て元は `expfam/src/experimental/formal_r1r3_design.py:107-121` の `_y_moments_grid`。R1 の Y キャリブレーションを独立に数値検査する関数で、
  shape (8001, 1801) の float64 中間配列を複数確保する。
- この関数は、fit の前のデータ生成 `r3d.job_data` の中で、worker プロセスごとに 1 回呼ばれる（lru_cache）。
- runner は job を (−n·k, fit_id) の順に並べるため、最初に投入される 8 job はすべて YM-B K=7 になる。この 8 件が同時にこの検査に入った。

## 5. メモリ不足の根拠（実測）
- YM-B のデータ生成 1 件のピークは約 550 MB（tracemalloc、単一プロセス、所要約 20 s）。YM-P は約 1 MB。
- 8 worker が同時に実行すると約 4.4 GB が必要になる。
- 停止後の空き commit（Win32_OperatingSystem.FreeVirtualMemory）は約 3.5 GB、commit 上限（TotalVirtualMemorySize）は約 18.4 GB、
  空き物理メモリは約 5.3 GB だった。Windows の commit 上限による確保失敗と判断する。
- 技術的パイロット（2026-12-16）では YM-B の同時実行が 2 件だけだったため、この問題は表に出なかった。

## 6. データ生成段階での失敗であること
- 7 行とも x_hash・y_hash・fit_family_x・Q_strict・rmse_c_mean・state_file が空。`run_formal_r1r3.fit_one` の try 内で最初に実行される
  `r3d.job_data(job)`（`run_formal_r1r3.py:135`）が、ハッシュ計算（同 138 行）より前に例外を出したことを示す。
- 推定処理（`_fit`、同 144 行）は 1 件も始まっていない。NPZ の状態ファイルは 0 件。

## 7. 成功 fit は 0 件
記録 7 行はすべて FAILED、OK は 0 件。rmse_c_mean などの研究上の値は 1 件も得られておらず、誰も見ていない。

## 8. 本来の凍結規約
- 「a failed fit is a result (recorded, never retried, never dropped)」（runner の docstring）
- 「a failed fit is reported; a dataset with a failed fit in either arm is listed and excluded from that contrast only; nothing is imputed or re-run」
  （protocol.json の analysis_plan.failures）
- `--resume` は記録済みの行を再試行しない。

## 9. 承認された例外措置
- 研究者が 2026-12-17 に案 B を承認した。今回の技術的な実行失敗に限り、初回の run を削除せずに保存したうえで、凍結済みの 80 fit を
  `--resume` を使わず最初から新しい `run/` で再実行する。
- 研究者の承認文（要旨）:「研究者として、今回の技術的な実行失敗に限り、中断したrunを保存したうえで、凍結済みのY-MISSPEC本実験80 fitを
  最初から再実行することを承認します。今回の失敗はデータ生成時のMemoryErrorであり、研究結果は1件も得られていません。
  結果に基づく実験条件の変更ではありません。」
- **一度限りの例外である。** 今後の FAILED を自由に再試行することは承認されていない。再実行（attempt 02）で何らかの FAILED が出た場合は、
  凍結規約どおり結果として記録・報告し、再試行しない。3 回目の実行は行わない。

## 10. A（そのまま resume）ではなく B を採用した理由
- A では FAILED 7 行が残り、YM-B K=7 の主対比からデータセット r0–r3 の 4 件が除外される（n 10 → 6、df 9 → 5）。
  しかしこの失敗は推定の性質とは関係のない、推定前のメモリ確保失敗である。
- 各 fit は data_seed・init_seed・mc_seed で決まる決定的な計算で、worker 数や実行順に依存しない。
  したがって、十分なメモリのもとで再実行すれば、中断のない実行と同じ結果になるはずである。
- 失敗の時点で研究上の値は 1 件も得られていない。このため、再実行を結果に基づく選択として行う余地はない。

## 11. 中断記録の保存先
- `expfam/results/formal_y_misspec_20261216/run_aborted_memoryerror_20261217_attempt01/`（旧 `run/` を改名。per_fit.csv、runinfo.json、
  空の states/、空の tmp/<fit_id>/ 8 個）。移動の前後でファイル一覧・サイズ・SHA-256 が一致することを確認した
  （per_fit.csv `22e2ee4dbd0bccd68807f6ff9603b2407abd1f286edfd462affb349350134c39`、runinfo.json `b6ae31c190e9ce12e013ac371a5fd24e60885c89e8ad979939415b607d736c6f`）。
- 初回のログと報告: `reports/formal_y_misspec_run_20261217/attempt01/`（execute.log、resource_monitor.csv、sha256_at_stop.txt、PROGRESS.md、
  03_EXECUTION_REPORT.md。内容は無変更で、文中の `run/` は改名前のパスを指す）。

## 12. 変更しないもの
研究コード、凍結済み実験コード、protocol.json、manifest、pair_map、expected_hashes、APPROVAL.txt、worker 数（8）、乱数シード、
データ生成条件、推定条件（40 iterations、L 10）、評価指標（rmse_c_mean）、統計解析（凍結済み analyze）、停止条件は、すべてそのまま使う。
再実行の前に空き commit を実測し、十分な余裕があることを確認する（研究者の暫定目安は 6 GB 以上）。

## 13. 再実行後の結果の扱い
- 正式な結果は再実行（attempt 02）の `run/` だけで、凍結済みの `analyze` で集計する。
- attempt 01 の行は集計に含めず、混ぜない。逸脱として報告する。
- attempt 02 の結果は、良し悪しにかかわらず 80 件すべてを報告する。
- すべての報告書に、この逸脱と「correct arm の結果を知った後に計画した実験である」ことを明記する。
