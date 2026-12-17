# FORMAL Y-MISSPEC 本実験 — 進行記録（2026-12-17）

状態: **BLOCKED（研究者の判断待ち）**。本実験は開始直後に技術的失敗で停止。結果は存在しない。R2-K/R3-K v4 は実行していない。

## Phase 0–2（通過）
- worktree `D:/tento/kennkyu-thesis-experiments`、branch `experiment/thesis-v4-ym-20261216`、HEAD `e37e9449462199d185aa031d636260147d7f9a39`
- `protocol/protocol.json` SHA-256 = `28390e52e511087c4529d9472d9d5de9ddeef0c91ed1f9c43f78ebb78a904949`（記録値・APPROVAL.txt と一致）
- APPROVAL.txt: 上記 SHA + `APPROVED-BY-RESEARCHER`（CRLF）。`_approved()` 通過
- `verify_frozen()` = []（code 27 件・analysis code・support 4 件・再利用 per_fit 2 件・manifest SHA すべて一致）
- manifest 80 件 = manifest.csv 80 行（全 JOB_FIELDS 一致）、pair_map 80 件 1 対 1、YM-P/YM-B × K 3/7 各 20、データセット 40、expected_hashes 80
- pilot（2026-12-16T05:12、同じ HEAD）: 4 fit OK、再現 2 fit の x/y hash・rmse_c_mean・Q_strict・w_hat 完全一致、all_ok = true → 再利用（再実行なし）
- `test_formal_y_misspec.py` 10 passed
- 実行前: run/・analysis/ なし、python プロセスなし、Python 3.13.14 / numpy 2.3.5 / scipy 1.16.3、12 論理 CPU、RAM 16 GB（空き約 4.7 GB）、D: 空き 825 GB

## Phase 3（停止）
- 2026-12-17T00:13:20 `run_formal_y_misspec.py execute`（workers 8、承認値）開始
- 最初に投入された 8 job はすべて YM-B K=7（runner の並び順 -n·k, fit_id）。うち 7 件が約 11–12 s で
  `MemoryError: Unable to allocate 110. MiB for an array with shape (8001, 1801)` → status FAILED として per_fit.csv に記録
- 全 fit が同じ理由で失敗に向かう状態と判断し、agent が自分の起動した実行（task）を停止。残存 python プロセスなし
- 停止時の状態: `run/per_fit.csv`（ヘッダ + FAILED 7 行）、`run/runinfo.json`、空の `run/states/`、空の `run/tmp/<fit_id>/` 8 個。何も削除・移動していない
- ハッシュ: `logs/sha256_at_stop.txt`

## 原因（DIAGNOSTIC、実測）
- 割り当て元: `expfam/src/experimental/formal_r1r3_design.py:107-121` `_y_moments_grid`（R1 の Y キャリブレーションの独立数値検査、8001×1801 float64 の中間配列を複数確保）。fit の前のデータ生成（`r3d.job_data`）で、worker プロセスごとに 1 回実行される（lru_cache）
- 単一プロセス実測: YM-B データ生成のピーク約 550 MB（tracemalloc）、所要約 20 s。YM-P は約 1 MB
- 8 worker 同時起動で約 4.4 GB 必要。停止後の空き commit（FreeVirtualMemory）約 3.5 GB → Windows の commit 上限で MemoryError
- pilot は YM-B 2 件のみの同時実行だったため顕在化しなかった
- 推定器・数式・データの問題ではなく実行環境のメモリ余裕の問題（INTERPRETATION）。ただし凍結規約上、fit 内の例外は FAILED 結果として記録され、再試行されない

## 次に研究者が判断すること
`03_EXECUTION_REPORT.md` 参照。
