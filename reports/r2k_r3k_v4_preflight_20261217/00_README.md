# R2-K/R3-K v4 実行前監査と技術パイロット（2026-12-17）

研究者の承認（2026-12-17）による技術パイロット P0・P1 と実行前監査の記録。**研究結果ではなく、修論の結果には混ぜない**。
本実験 1,600 fit は開始していない。凍結済みの研究コード、プロトコル、worker 数、Y-MISSPEC の成果物は変更していない。commit・push・merge はしていない。

## 結論
- P0: 2/2 が OK、C_Lap は 6/6 が OK。P1（n300 K12、8 worker）: 8/8 が OK、C_Lap は 24/24 が OK。MemoryError なし
- 8 worker 同時の commit の増加は最大 5.4 GB、空き commit の最小は 11.2 GB（上限 24.4 GB）。ページングによる速度低下はなし
- 本実験の実時間の見積もりは約 44〜57 時間（プロトコルの見込みは 28〜37 時間）
- 推奨: **CONDITIONAL GO**（09）

## ファイル
| ファイル | 内容 |
|---|---|
| 01_PREFLIGHT.md | 凍結状態の確認 |
| 02_ENVIRONMENT_VERIFICATION.md | Python・psutil の導入・メモリ・ページファイル・ディスク・計測方法 |
| 03_P0_PILOT_REPORT.md | P0（凍結済み pilot、d60 の 2 fit） |
| 04_P1_STRESS_TEST_PROTOCOL.md | P1 の条件と合格基準（実行前に記録。§6 は P0 中・P1 前の追記） |
| 05_P1_STRESS_TEST_RESULTS.md | P1 の結果と独立照合 |
| 06_MEMORY_ANALYSIS.md | 局面ごとのメモリ、最悪時の見積もり、安全余裕 |
| 07_RUNTIME_ESTIMATION.md | 1,600 fit の所要時間とディスク容量の見積もり |
| 08_PRODUCTION_MONITORING_PLAN.md | 本実験の監視・停止・再開の手順（案） |
| 09_GO_NO_GO_RECOMMENDATION.md | 推奨、条件、残存リスク、worker 数を変える場合の整理 |
| PROGRESS.md | 作業の経過（中断と再開を含む） |
| HASHES.txt | この一式の SHA-256 |
| env/ | パッケージ一覧（導入前後）、psutil の導入ログ、メモリの実測（3 回） |
| logs/ | P0・P1 の stdout / stderr |
| monitor/P0, monitor/P1 | 外部モニタの記録（system.csv、procs.csv、paging.csv、alerts.jsonl、launch.json、monitor_summary.json） |
| p1_results/run_p1/ | P1 の per_fit.csv、runinfo.json、states/*.npz（技術パイロット） |
| p1_results/*.json, *.csv | P0・P1 の集計、独立照合、所要時間の見積もり |
| data/pilot_v4/ | P0 の出力（`expfam/results/formal_r2k_r3k_20261211/pilot_v4/`）のコピー |
| figures/ | メモリの推移、CPU とページング（P0・P1） |
| tools/ | p1_stress.py、monitor_and_watch.py、launch_monitored.py、summarize_monitor.py、independent_check_p1.py、estimate_runtime.py |

## 再現手順（repository root から）
```
# 0. 状態の確認
git rev-parse HEAD        # e37e9449462199d185aa031d636260147d7f9a39
python -m pytest -q tools/research_audit/test_formal_r2k_r3k_v4.py tools/research_audit/test_formal_run_session_v3.py
# 1. psutil（requirements.txt のハッシュ指定どおり）
python -m pip install --no-deps --require-hashes -r reports/r2k_r3k_v4_preflight_20261217/env/psutil_requirement_with_hashes.txt
# 2. P0（pilot_v4/ が既にあると凍結コードが拒否する）
python reports/r2k_r3k_v4_preflight_20261217/tools/launch_monitored.py --name P0 \
  --per-fit expfam/results/formal_r2k_r3k_20261211/pilot_v4/pilot.csv -- python tools/research_audit/run_formal_r2k_r3k_v4.py pilot
# 3. P1（p1_results/run_p1/ と monitor/P1/ が既にあると拒否する。再実行するときは REP を別のディレクトリにする）
python reports/r2k_r3k_v4_preflight_20261217/tools/launch_monitored.py --name P1 \
  --per-fit reports/r2k_r3k_v4_preflight_20261217/p1_results/run_p1/per_fit.csv -- python reports/r2k_r3k_v4_preflight_20261217/tools/p1_stress.py
# 4. 集計・照合・見積もり
python reports/r2k_r3k_v4_preflight_20261217/tools/summarize_monitor.py P0 expfam/results/formal_r2k_r3k_20261211/pilot_v4/pilot.csv
python reports/r2k_r3k_v4_preflight_20261217/tools/summarize_monitor.py P1 reports/r2k_r3k_v4_preflight_20261217/p1_results/run_p1/per_fit.csv
python reports/r2k_r3k_v4_preflight_20261217/tools/independent_check_p1.py
python reports/r2k_r3k_v4_preflight_20261217/tools/estimate_runtime.py
```
- fit の数値（C_Q、C_Lap、状態ファイル）は、シードと BLAS 1 スレッドにより同じ環境で再現される設計。ただし Laplace 評価の時間制限は実時間なので、負荷が違うと C_Lap_status が変わりうる（09 R1）
- メモリ・CPU・時間の計測値は、その時の OS の状態に依存するので、完全には再現しない

## 計測環境の変更（研究者が実施）
- D: に 16,384 MB 固定のページファイルを追加して再起動（02:33）→ OS には使われなかった
- C: のページファイルを 8,192 MB 固定に変更して再起動（02:53）→ 有効。commit 上限が 17,255 → 24,423 MB
- psutil 7.2.2 の導入（agent が承認に基づいて実施）
