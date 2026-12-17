# 02 実行環境と計測環境（Phase 1・2）

## Python とパッケージ
- Python 3.13（Microsoft Store 版、`PythonSoftwareFoundation.Python.3.13_3.13.3824.0`）、pip 26.1.2
- numpy 2.3.5、scipy 1.16.3、pandas 2.3.3、matplotlib 3.10.7
- BLAS: scipy-openblas（OpenBLAS 0.3.30、DYNAMIC_ARCH、Haswell、MAX_THREADS = 24）。`run_formal_r2k_r3k` を import した時点で
  OMP / OPENBLAS / MKL / NUMEXPR のスレッド数が 1 に設定され、worker プロセスに継承される（P0・P1 とも、この import の経路で起動した）
- psutil: requirements.txt の `psutil==7.2.2`（ハッシュ指定あり）を、`--require-hashes --no-deps` で導入した（`env/pip_install_psutil.log`）
  - 導入の前後で `pip freeze` の差は `psutil==7.2.2` の追加 1 行だけ（`env/pip_freeze_before.txt` と `after`）。研究計算に使う依存関係は変わっていない。`pip check` は正常
  - 再起動の後も、パッケージ一覧は導入直後と同じだった

## ハードウェアとメモリ（実測）
- CPU: Intel Core i7-8750H、6 コア / 12 論理プロセッサ。物理メモリ 16,231 MB
- ディスク: C: は SSD（ASU800NS38、238 GB）、D: は HDD（ST1000LM048、932 GB）

| 時刻 | ページファイル（実際に有効なもの） | commit 上限 | 使用中 | 空き commit | 利用可能な物理メモリ |
|---|---|---|---|---|---|
| 02:20 | C: システム管理 1,024 MB | 17,255 MB | 9,459 MB | 7,797 MB | 8,377 MB |
| 02:38（D: に 16 GB を追加して再起動した後） | **C: 1,024 MB だけ**（D: は設定されているが使われていない） | 17,255 MB | 7,552 MB | 9,703 MB | 8,851 MB |
| 02:57（C: を 8,192 MB 固定にして再起動した後） | **C: 8,192 MB だけ**（D: は引き続き使われていない） | **24,423 MB** | 7,542 MB | **16,882 MB** | 8,880 MB |

- 02:57 の時点で、D:\pagefile.sys は設定（16384 / 16384）にもあり ExistingPageFiles にも載っているが、Win32_PageFileUsage と
  パフォーマンスカウンタ `\Paging File(*)` には出てこない。commit 上限は 物理 16,231 + C: 8,192 = 24,423 MB で、D: の分は入っていない。
  → **実際にページングに使われるのは C: の SSD だけで、HDD 上のページファイルは使われていない**
- ディスクの空き（02:57）: C: 22.5 GB、D: 825.6 GB
- 開始条件「空き commit 10 GB 以上」（研究者の暫定目標）: 02:57 に 16,882 MB で満たした。P1 の直前は 16,657 MB

## 外部計測（`tools/monitor_and_watch.py`、`launch_monitored.py`）
- システム全体: GetPerformanceInfo の CommitTotal / CommitLimit / 空き / PhysicalAvailable、psutil の CPU 使用率、ディスクの空き（2 秒間隔）
- プロセスごと: psutil の `memory_info()` から private（= Private Bytes = commit charge）、peak_pagefile（OS が記録する commit のピーク）、
  rss（working set）、peak_wset、CPU 使用率。親と worker を区別する
- ページング: typeperf で `\Memory\Pages/sec`、`\Memory\Pages Input/sec`、`\Paging File(_Total)\% Usage`（5 秒間隔）
- fit の行の `peak_mem_mb` は、本実験のコードが記録する working set のピークで、commit とは別のもの
- 自己テスト（02:22 と 02:39、scratchpad 上でダミーの負荷を使用）: worker の private bytes を正しく記録できた。偽の per_fit 行の
  `C_Lap_status_40 = "ERROR MemoryError"` を検知して、0.3 秒以内にプロセスツリーを停止できた
