# 05 P1（最大負荷・8 worker 同時実行の技術パイロット）の結果

区分: OBSERVED（技術パイロット。研究結果ではなく、修論の結果には混ぜない。研究用のデータシードと重ならないことを確認済み）。
条件と合格基準は、実行前に `04_P1_STRESS_TEST_PROTOCOL.md` に記録した。

## 実行
- 条件: R2K、n = 300、d = 15、K_TRUE = 9、K_fit = 12、40 反復、L = 10、C_Lap v2 を状態 10 / 20 / 40 で計算。rep 200〜207（data_seed 90261230200〜207）
- manifest で最も負荷の高い条件（n·K が最大）であることを、実行時に `p1_stress.py` が確認した。manifest には同じ条件の fit が 20 件ある
- 起動: `formal_run_session_v3.run_session`（本実験と同じ関数）、8 worker。開始 03:04:20、終了 04:09:12（実時間 3,892.9 s）、終了コード 0、stderr は空
- 出力: `p1_results/run_p1/`（per_fit.csv、runinfo.json、states/*.npz）。正式な run ディレクトリには書いていない

## 合格基準との照合
| 項目 | 基準 | 結果 | 判定 |
|---|---|---|---|
| fit | 8/8 が OK | **8/8 が OK** | 合格 |
| C_Lap | すべての C_Lap_status に ERROR がない | 状態 10 / 20 / 40 × 8 = **24/24 が OK**。値はすべて有限 | 合格 |
| 技術的失敗 | MemoryError、worker の異常終了、Traceback がない | なし（行、stdout、stderr、監視の alerts.jsonl のいずれにも出ていない） | 合格 |
| 同時実行 | 8 worker が同時に動いていた | 8 worker が 3,618 秒間同時に生存（monitor） | 合格 |
| 空き commit | 最小値が 1,500 MB 以上 | **最小 11,162 MB**（開始時 16,538 MB） | 合格 |
| ページング | Pages Input/sec が持続的に高い状態にならない | ページファイルの使用率は最大 0.43%（8,192 MB のうち約 35 MB）。Pages Input/sec は中央値 0、平均 87、95 パーセンタイル 100 で、散発的な山だけ | 合格（記述） |
| Laplace の重なり | 報告する | 事前に決めた規則では最大 3 worker。ただしこの規則は P1 では働かなかった（下記）。事後の規則では **8 worker 同時が 1,552 秒** | 最悪時の重なりは**検証できた**（事後の判定による） |

## 数値計算の診断（技術的な確認）
- nan_count、retry_count、M-step 内の Q の減少（mstep_q_decreases）は、8 fit とも 0
- runtime_s: 中央値 3,643.9（最小 3,356.4、最大 3,885.3）
- 行の `peak_mem_mb`（psutil の working set のピーク）: 737.4〜738.0 MB
- 反復をまたいだ `q_after` は 8 fit とも単調ではない（E-step の MC 再サンプリングによる。KI-024 の範囲で、合否には使わない）

## Laplace 評価の時間帯
- 事前に決めた規則（private が、その worker の生存期間の中央半分の中央値より 100 MB 以上多い）は、**P1 では働かなかった**。
  EM（約 27 分）と Laplace 評価（約 29〜38 分）がほぼ同じ長さで、中央値が Laplace 評価中の水準（500〜600 MB）に乗ったためである。
  この規則で得た「最大 3 worker」という値は、重なりの指標として使えない（記録として `P1_summary.json` の `workers` に残している）
- 事後の規則（P1 の結果を見た後に決めた。起動から 120 秒より後で private が 300 MB を超える）: EM 中の private は 100〜223 MB、Laplace 評価中は 400〜705 MB で、
  明確に分かれていた（`figures/P1_memory_timeline.png` の 2 段目）。各 worker が Laplace 評価に入ったのは 1,610〜1,634 秒で、
  **8 worker が同時に Laplace 評価中だった時間は 1,552 秒、6 worker 以上は 1,766 秒**
- 解釈（INTERPRETATION）: 同じ大きさの fit が同時に始まるので、Laplace 評価もほぼ同時に始まる。本実験の序盤（n300 K12 が 20 件、K11 が 20 件、n·K の大きい順）でも同じことが起こると考えられる。
  P1 は、Laplace 評価が 8 worker で重なる最悪の状況を実際に含んでいた

## メモリ（commit と working set は別に記録）
| 局面 | worker 1 つの private（commit） | 8 worker の合計 | システム |
|---|---|---|---|
| 起動直後のデータ生成（0〜60 秒） | OS のピーク 651.3〜651.6 MB | 最大 5,212 MB | commit 最大 12,869 MB、空き最小 11,554 MB |
| EM（約 2〜27 分） | 100〜111 MB（一時的に最大 223 MB） | 約 830〜850 MB | commit 約 8.6 GB |
| Laplace 評価（約 27〜65 分） | 400〜705 MB（OS のピークは最大 705.8 MB） | **最大 5,306 MB** | **commit 最大 13,262 MB、空き最小 11,162 MB（1,895 秒）** |

- 親プロセスの private は最大 102 MB。8 worker の OS ピークの合計は 5,643 MB（各 worker のピークは同時に起きたわけではないので、これは上限の目安）
- commit の増加は、開始前（7,885 MB）から最大 5,377 MB
- 利用可能な物理メモリの最小は 4,649 MB。working set のピークは worker あたり最大 703.8 MB（commit とほぼ同じで、ページファイルへの退避はほとんどない）

## CPU とページング
- CPU: 8 worker の生存中、全体の平均 73.8%（12 論理プロセッサに対する割合）。worker 1 つは EM 中に論理プロセッサ 1 つの約 98% を使っていた → 計算が律速
- ページング: 上の表のとおり、ページファイルはほとんど使われていない。D:（HDD）のページファイルは OS に使われていないので、HDD 上のページングは起こりえない状態だった。
  Pages Input/sec の散発的な山（最大 17,122/s、5〜10 分と 50 分の頃）はページファイルの使用率が 0% のときにも出ており、ファイルの読み込みなどによるものと考える（INTERPRETATION）
- **ページングによる速度低下は観測されなかった**（ページファイルの使用率は最大 0.43%、CPU は計算律速）

## 実行時間
- P1 の中央値 3,644 s は、12 月 11 日の先行パイロットの同じ条件（n300 KT9 K12、1,694 s）の **2.15 倍**だった。先行パイロットは軽い fit と混ぜて最大 12 fit を
  8 worker に流したもので、この n300 K12 は終盤ほぼ単独で動いていたと考えられる。6 物理コア / 12 論理プロセッサに重い fit 8 本を載せると、
  1 本あたりの速度はこの程度下がる（INTERPRETATION）
- Laplace 評価の時間（事後の規則による）: 1 fit あたり 1,728〜2,271 s。これは 3 状態 × 2 開始点 = 6 回の信頼領域最大化の合計で、1 回あたり平均約 290〜380 s。
  信頼領域法の時間制限 600 s（実時間で計る、`trust_region_mode.py:186`）まで約 1.6〜2 倍の余裕しかない（09 の残存リスクを参照）

## 独立照合（`tools/independent_check_p1.py` → `p1_results/independent_check_p1.json`）
- 8 行、fit_id は重複なしでジョブ一覧と一致、研究用のデータシードとの重なりなし
- 各行について: 3 種のシードが一致、データのハッシュ（x_hash / y_hash）をセッションとは別に設計関数から作り直して一致、NPZ があり SHA-256 が一致、形（Z_samples 300×12×L、F 15×12、q 40 個）が正しく、すべて有限
- **all_checks_pass = true**

図: `figures/P1_memory_timeline.png`、`figures/P1_cpu_paging.png`。集計: `p1_results/P1_summary.json`、`P1_worker_peaks.csv`
