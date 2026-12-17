# 03 実行報告 — FORMAL Y-MISSPEC（attempt 01 の中断と、attempt 02 による正式な実行）

## 1. 経緯
| 段階 | 日時（+0900） | 内容 |
|---|---|---|
| attempt 01 | 2026-12-17 00:13:20 開始 → 00:14:26 に agent が停止 | 最初の 8 job（すべて YM-B K=7）のうち 7 件が、データ生成時の MemoryError で FAILED。成功 0 件。8 worker の同時起動で、R1 キャリブレーション検査（`formal_r1r3_design.py:107-121`）が 1 プロセスあたり約 650 MB を確保し、空き commit（約 3.5 GB）を超えた |
| 保存 | 同日 | `run/` → `run_aborted_memoryerror_20261217_attempt01/`（ファイル一覧・サイズ・SHA の一致を確認）。初回のログと報告は `attempt01/` に移した |
| 例外の承認 | 同日 | 研究者が案 B（中断 run を保存したうえで、80 fit を最初から再実行する一度限りの例外）を承認。`PROTOCOL_DEVIATION_20261217_MEMORYERROR.md` |
| メモリの確認 | 同日 | 1 回目の測定は空き commit 4,874 MB で不足 → 研究者がアプリを閉じた → 7,818 MB で目安（6 GB）を満たした |
| attempt 02 | 00:56:44 開始 → 01:40:20 終了 | 凍結済みの `execute`（`--resume` なし、workers 8）で 80/80 件 OK |
| 解析 | 終了後に 1 回 | 凍結済みの `analyze` → `analysis/`（除外 0） |

attempt 01 の行は、どの集計にも含めていない。凍結済みの analyze は `run/per_fit.csv` だけを読む。

## 2. attempt 02 の実行記録（FACT）
- コマンド: `python -u tools/research_audit/run_formal_y_misspec.py execute`（リポジトリの root から。出力は `logs/execute.log`）
- runinfo: protocol SHA `28390e52…4949`、git HEAD `e37e944…`、git_dirty なし、Python 3.13.14、numpy 2.3.5、workers 8、session v3
- finished.json: recorded_total 80、failed_fits_total 0、missing []、終了時刻 2026-12-17T01:40:19+0900
- 所要時間: 実時間 43 分 36 秒（protocol の見積もり 0.75–1.25 h の範囲内）。fit の runtime の中央値 255.9 s、最大 296.4 s、合計 20,791 s（約 5.8 CPU 時間、見積もり 5–7 h）
- 停止条件: 1 件も発動しなかった（STOP_DATA_HASH 0、失敗 0、disk の空き 825 GB、fit 外の例外 0）
- 状態ファイル（NPZ）: `run/states/` に 80 個、`tmp/` は空
- 数値の健全性: nan_count・retry・replacement・seed_rescue はすべて 0、M-step の Q 減少は 0（両 arm とも）

## 3. 資源の監視（`logs/resource_monitor.csv`、15 秒間隔、171 点）
- 空き commit: 開始前 7,818 MB → 実行中の最小 5,268 MB
- python 1 プロセスの commit の最大は 1,028 MB（観測値。15 秒間隔なので、短時間のピークは捉えていない可能性がある）
- Pages/sec の最大は 83（瞬間的な値）。中央値は 0 で、継続的な過度のページングはなかった
- MemoryError の再発: なし。最初の 8 job（attempt 01 で失敗した YM-B K=7）は 283–296 s ですべて OK

## 4. 遵守事項の確認
- 凍結コード・protocol・manifest・pair_map・APPROVAL・worker 数・seed・条件・指標・解析・停止条件は、いずれも変更していない（`verify_frozen` は開始前と analyze 時とも []）
- 結果を見て条件を変えていない。除外もしていない（80/80 件を報告する）
- R2-K/R3-K v4 は実行していない
- 3 回目の実行は行っていない
