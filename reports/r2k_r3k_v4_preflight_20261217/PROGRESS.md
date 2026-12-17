# R2-K/R3-K v4 実行前監査と技術パイロット — 進行記録（2026-12-17）

状態: **完了（04:2x）: P0・P1 とも合格、推奨は CONDITIONAL GO**。本実験 1,600 fit は開始していない（研究者の次の承認待ち）。

## Phase 0（通過）
- branch `experiment/thesis-v4-ym-20261216`、HEAD `e37e9449462199d185aa031d636260147d7f9a39`、追跡済みファイルの差分なし
- 凍結コミット 3b453e9: protocol.json の SHA-256 `07ab6998…9c50`（記録値と一致）、manifest.csv も凍結コミットの内容と一致
- APPROVAL.txt: 上記の SHA と `APPROVED-BY-RESEARCHER`。`_verify_and_approved` 通過
- `verify_frozen(protocol_v4)` = []。jobs は 1,600 件（R2K n75 / n300、R3K A / B の d60 が各 400）
- テスト: `test_formal_r2k_r3k_v4.py` と `test_formal_run_session_v3.py` で 12 passed
- `run/` と `pilot_v4/` はない。python プロセスは 0
- Y-MISSPEC の成果物は HASHES_v2 と全件一致（変更なし）
- preflight.json の raw SHA `07c8b3c8…` が記録値（LF 正規化後 `48978b12…`）と違うのは CRLF のためで、凍結規約は LF 正規化後の値で照合する（verify_frozen で一致）

## Phase 1（完了）
- requirements.txt の `psutil==7.2.2` を、ハッシュ検証つき（`--require-hashes --no-deps`）で導入した
- パッケージの差分は psutil の追加だけ（`env/pip_freeze_before.txt` と `after`）。numpy 2.3.5、scipy 1.16.3 は変化なし。`pip check` は正常
- 外部モニタと監視（`tools/monitor_and_watch.py`、`launch_monitored.py`）を作成し、ダミーの負荷で自己テストした
  （commit と working set を別々に記録できること、C_Lap_status の MemoryError を検知して 0.3 秒で停止できることを確認）
- P1 のハーネス `tools/p1_stress.py` と、条件・合格基準（`04_P1_STRESS_TEST_PROTOCOL.md`）を作成した

## Phase 2（不足）
- 02:20 の実測: 物理メモリ 16,231 MB、利用可能 8,377 MB、commit 9,459 / 上限 17,255 MB、**空き commit 7,797 MB**（目標 10 GB）
- ページファイル: C:\pagefile.sys、システム管理、現在の割り当て 1,024 MB
- ディスクの空き: C: 24.4 GB、D: 824.1 GB
- BLAS: scipy-openblas（OpenBLAS 0.3.30、MAX_THREADS = 24）。runner の import 時に OMP / OPENBLAS / MKL / NUMEXPR のスレッド数が 1 に設定される
- → 研究者の対応を待つ（アプリの終了やページファイルの変更は agent からは行わない）

## 再開（2026-12-17 02:38、研究者が D: に 16384 MB 固定のページファイルを追加し再起動した後）
- 再確認: branch と HEAD は変わらず、追跡済みファイルの差分なし。protocol.json と manifest の SHA は凍結値と一致、APPROVAL は有効、verify_frozen = []、
  テスト 12 passed、`run/` と `pilot_v4/` はない、python プロセス 0。Y-MISSPEC は HASHES_v2 の 172 件すべて OK（FAILED 0）。pip 一覧は前回の after と同じ
- 監視ツールの自己テストを再実行して正常（worker の commit の記録、C_Lap_status の MemoryError で 0.3 秒以内に停止）
- メモリ（`env/memory_preflight_after_pagefile.txt`）: 起動 02:33:50、物理 16,231 MB、利用可能 8,851 MB、commit 7,552 / 上限 **17,255 MB**、
  **空き 9,703 MB**（GetPerformanceInfo では 9,789 MB）
- ページファイル: レジストリの PagingFiles は `c:\pagefile.sys 0 0`（システム管理）と `d:\pagefile.sys 16384 16384`。ExistingPageFiles には C: と D: の両方がある。
  D:\pagefile.sys は 16 GiB（更新 02:32:40、再起動の前）。ただし Win32_PageFileUsage とパフォーマンスカウンタ `\Paging File(*)` に出るのは
  **C: だけ**（割り当て 1,024 MB）で、commit 上限は前回と同じ（物理 16,231 + 1,024 MB）。→ **D: のページファイルは OS に使われていない**
- 起動後の System ログに、ページファイルに関するエラーはない。D: は内蔵 SATA の HDD（ST1000LM048）、NTFS、Fixed、Healthy
- ディスクの空き: C: 29.9 GB、D: 809.6 GB
- 判断: 開始条件（空き commit 10 GB 以上）を満たさないので P0 を開始しない。ページファイルや OS の設定は agent からは変更しない → 研究者に報告

## 再開（2026-12-17 02:56、研究者が C: のページファイルを 8192 MB 固定にして再起動した後）
- 起動 02:53:51。有効なページファイルは C:\pagefile.sys 8,192 MB だけ（D: は引き続き使われていない）。commit 上限 24,423 MB、**空き 16,882 MB** → 開始条件を満たす
- 凍結状態をもう一度確認: HEAD と差分 0、protocol SHA、verify_frozen = []、テスト 12 passed、Y-MISSPEC 172 件 OK、`pilot_v4/` と `run/` なし
- P0: 02:58:23〜03:03:40、2/2 が OK、C_Lap 6/6 が OK、worker の commit のピーク 651 MB、空き commit の最小 15,939 MB → 合格
- P1: 03:04:20〜04:09:12、8/8 が OK、C_Lap 24/24 が OK、MemoryError なし、空き commit の最小 11,162 MB、8 worker の合計の最大 5,306 MB
  - 事前に決めた Laplace 時間帯の判定規則は P1 では働かなかった（EM と Laplace 評価がほぼ同じ長さだった）。事後の規則（>300 MB）では、8 worker 同時の時間が 1,552 秒
  - 03 の「Laplace 評価中は最大 431 MB」は同じ規則の誤りによるもので、訂正した（正しくは最大 256 MB）
- 独立照合: all_checks_pass = true。所要時間の見積もりは 44〜57 時間（8 worker）
- 報告書 00〜09、HASHES、ZIP を作成
