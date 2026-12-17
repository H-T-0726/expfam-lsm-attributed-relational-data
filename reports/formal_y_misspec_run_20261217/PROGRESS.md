# FORMAL Y-MISSPEC — 進行記録（2026-12-17）

状態: **完了**（attempt 02：80/80 OK、凍結解析と独立照合が一致、報告書を作成済み）。R2-K/R3-K v4 は実行していない。commit はしていない。

| 時刻（+0900） | 事項 |
|---|---|
| 00:13:20 | attempt 01 開始（workers 8） |
| 00:13:31–37 | YM-B K=7 の 7 件が MemoryError で FAILED（データ生成段階、成功 0 件） |
| 00:14:26 | agent が停止 → 研究者に報告（`attempt01/`） |
| 研究者の判断 | 案 B を承認（一度限りの例外） |
| 00:2x | Phase 0 の再確認を通過。`run/` → `run_aborted_memoryerror_20261217_attempt01/`（SHA の一致を確認）、ログを `attempt01/` へ |
| 00:30 | `PROTOCOL_DEVIATION_20261217_MEMORYERROR.md` を作成 |
| — | メモリの測定 1 回目: 空き commit 4,874 MB で不足 → 研究者に報告 |
| 研究者 | アプリを閉じた |
| 00:56 | 測定 2 回目: 空き commit 7,818 MB で目安を満たす。verify_frozen は []、test 10 passed |
| 00:56:44 | attempt 02 開始（`execute`、`--resume` なし） |
| 01:02 | 最初の 8 件（YM-B K=7）すべて OK、MemoryError の再発なし |
| 01:40:20 | 80/80 OK で終了、失敗 0 |
| 01:40:36 | 凍結済みの analyze を 1 回実行（除外 0） |
| その後 | 独立照合（最大差 1.2e−16）、図表、research-auditor によるレビュー（BLOCKER 0、MAJOR 1 → 解釈を仮説に格下げ）、報告書、ZIP |

メモリの測定の詳細（attempt 02 の前）: 物理メモリ 16,231 MB、ページファイルはシステム管理（1,024 MB）、1 プロセスあたりの commit ピークは YM-B で 652 MB、YM-P で 104 MB、
8 worker の推定ピークは約 5.4 GB。実行中の空き commit の最小は 5,268 MB。
