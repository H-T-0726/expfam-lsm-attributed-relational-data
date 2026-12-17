# 04 P1 負荷試験の条件と合格基準（実行前に記録、2026-12-17 02:2x）

P1 は本実験とは独立した**技術パイロット**で、研究結果ではない。修論の結果には混ぜない。研究者の承認（2026-12-17）に基づく。

## 1. 条件
- 対象: manifest で最も負荷の高い条件を `p1_stress.py` が実行時に確かめる（n·K が最大、同点なら d が大きいもの）。
  予定は R2-K、n = 300、d = 15、K_TRUE = 9、K_fit = 12（protocol_v4 の manifest には 20 fit が該当）
- データ: パイロット専用の rep 200〜207（8 データセット、t = 0）。データシードは `NEW_BASE + 10000 + 9000 + rep` で、
  本実験の rep 0〜9、先行パイロットの rep 100 とは重ならない。研究用のシードと重ならないことをスクリプトで確認してから開始する
- 経路: 本実験と同じ。`run_formal_r2k_r3k_v4.fit_job` → `run_formal_r2k_r3k.fit_job` → `run_formal_r1r3.fit_one`
  → `formal_model.fit_formal`。40 反復、L = 10、状態 10 / 20 / 40 で C_Q と C_Lap v2 を計算
- 起動方法: `formal_run_session_v3.run_session`（本実験の `cmd_execute` と同じ関数）、ProcessPoolExecutor、8 worker、
  投入数の上限あり、NPZ → CSV の順で確定。BLAS のスレッド数は `run_formal_r2k_r3k` の import 時に 1 に設定される
  （OMP / OPENBLAS / MKL / NUMEXPR、子プロセスに継承される）
- 出力: `p1_results/run_p1/` だけ（正式な run ディレクトリ `expfam/results/formal_r2k_r3k_20261211/run/` には書かない）
- 凍結コードは変更しない。ハーネス `tools/p1_stress.py` は技術パイロット専用として分けてある

## 2. 計測（`tools/monitor_and_watch.py`、2 秒間隔。`launch_monitored.py` が起動）
- システム全体: commit total / limit / 空き（GetPerformanceInfo）、利用可能な物理メモリ、CPU 使用率、D: の空き容量
- プロセスごと（親と worker を区別）: private bytes（= commit charge）とそのピーク（PeakPagefileUsage）、working set とそのピーク、CPU 使用率
- ページング: typeperf で `\Memory\Pages/sec`、`\Memory\Pages Input/sec`、`\Paging File(_Total)\% Usage`（5 秒間隔）
- working set と commit は別の列に記録し、混同しない
- fit の行には、本実験と同じく `peak_mem_mb`（psutil の working set のピーク）が入る

## 3. 監視と停止
- per_fit.csv の status、failure_reason、すべての C_Lap_status* 列と、stderr のログを 2 秒ごとに確認する
- MemoryError がどこかに出た場合、または空き commit が 500 MB を下回った場合は、起動したプロセスツリーを止め、`alerts.jsonl` に記録する
  （1,500 MB 未満は警告だけ）。再試行・除外・補完はしない
- C_Lap_status の「ERROR MemoryError」は技術的失敗として、数値的な NO_OK_START とは別に記録する（凍結解析の定義は変えない）

## 4. 合格基準（事前に固定）
| 項目 | 基準 |
|---|---|
| fit | 8/8 が status OK |
| C_Lap | 状態 10 / 20 / 40 のすべての C_Lap_status に ERROR がない（NO_OK_START などの数値的な status は合否に含めず、件数を報告する） |
| 技術的失敗 | MemoryError、worker の異常終了、Traceback がない |
| 同時実行 | 8 worker が同時に動いていたことを、モニタで確認できる |
| 空き commit | 実行中の最小値が 1,500 MB 以上 |
| ページング | Pages Input/sec が持続的に高い状態にならない（記述として報告する） |
| Laplace の重なり | 判定には使わず報告する。worker の private bytes が Laplace 評価の水準（ヘッセ行列 1 枚が約 104 MB）を同時に超えていた worker 数の最大値を推定する。8 worker の重なりが観測されなかった場合は「最悪時は未検証」と明記する |

## 5. 開始条件
- P0 が合格していること
- 開始前の空き commit が 10 GB 以上（研究者の暫定目標）

## 6. 追記（2026-12-17 03:0x、P0 の実行中・P1 の開始前）
- 環境: 研究者が C: のページファイルを 8192 / 8192 MB（SSD）に変更して再起動した。有効なのは C: だけで、D: は設定されているが OS に使われていない。
  commit 上限は 24,423 MB、開始前の空き commit は 16,882 MB（`env/memory_preflight_after_pagefile_c8192.txt`）
- Laplace 評価の時間帯の判定規則（P1 の結果を見る前に固定、`tools/summarize_monitor.py`）: worker の private bytes が、その worker の EM 中の水準
  （生存期間の中央半分での中央値）を 100 MB より大きく上回っている間を「Laplace 評価中」とみなす。C_Lap は fit の後に状態 10 / 20 / 40 の順で計算される
  （`run_formal_r1r3.py:174-182`）ので、各 fit の最後の時間帯がこれにあたる。この規則は記述のためのもので、合否の判定には使わない
- ページングの評価: typeperf の Pages Input/sec（ハードフォールト）とページファイルの使用率を、時系列と平均・95 パーセンタイル・最大で報告する
