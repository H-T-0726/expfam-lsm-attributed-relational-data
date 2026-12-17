# 03 P0（凍結済みの技術パイロット、2 fit）の結果

区分: OBSERVED（技術パイロット。研究結果ではなく、修論の結果には混ぜない）。

## 実行
- コマンド: `python tools/research_audit/run_formal_r2k_r3k_v4.py pilot`（凍結済み、変更なし）。`tools/launch_monitored.py` の外部モニタの下で実行
- 期間: 2026-12-17 02:58:23 から 03:03:40（実時間 317 s）。終了コード 0
- 出力: `expfam/results/formal_r2k_r3k_20261211/pilot_v4/pilot.csv` と `pilot_info.json`（凍結コードが書いたもの）。
  コピーは `data/pilot_v4/`、ログは `logs/P0_stdout.log` と `P0_stderr.log`（stderr は空）、モニタの記録は `monitor/P0/`
- `pilot_info.json`: protocol_sha256 `07ab6998…`、git_head `e37e944…`、n_fits 2、**all_ok true**

## 確認項目
| 項目 | R3K-A d60 KT9 K12 | R3K-B d60 KT9 K12 |
|---|---|---|
| データ生成 | 正常（x_hash / y_hash が記録されている） | 正常 |
| 推定 | status OK、40 反復を完了 | OK、40 反復 |
| C_Q（状態 10 / 20 / 40） | すべて有限 | すべて有限 |
| C_Lap（状態 10 / 20 / 40） | すべて有限。C_Lap_status は OK / OK / OK | OK / OK / OK |
| nan_count / retry / M-step の Q 減少 | 0 / 0 / 0 | 0 / 0 / 0 |
| NaN・Inf・MemoryError | なし（行、stderr、監視の記録のいずれにも出ていない） | なし |
| runtime_s | 309.5 | 308.3 |
| peak_mem_mb（行。working set のピーク） | 676.2 | 676.5 |
| 状態ファイル | なし（凍結 pilot は state_dir=None の仕様。NPZ の整合性は P1 で確認する） | なし |

## メモリ（外部モニタ。commit と working set は別に記録）
- worker の commit のピーク（OS の PeakPagefileUsage）: 651.3 MB と 651.1 MB。どちらも起動直後のデータ生成
  （Y キャリブレーションの格子 8001×1801 の float64）で記録されたもの。起動から 120 秒より後の private は 101〜256 MB
  （EM 中は約 102 MB、最大の 256 MB は fit の最後の Laplace 評価中。nK = 1800 のヘッセ行列は 1 枚約 26 MB）。
  ※ 初版で「Laplace 評価中は最大 431 MB」としていたのは、起動直後のデータ生成中の値を事前の判定規則が誤って拾ったもので、訂正した（03:5x 版）
- 親プロセスの private: 最大 102.6 MB
- システム: 開始時の空き commit 17,031 MB、最小 15,939 MB（commit の増加は最大 1,093 MB）、利用可能な物理メモリの最小 8,311 MB
- ページング: ページファイルの使用率の最大は 0.0%。Pages Input/sec は平均 276、最大 5,706 で散発的（データ生成と Laplace 評価の始まりの頃）。
  ページファイルが使われていないので、これはファイルの読み込みなど、ページファイル以外のハードフォールトである（INTERPRETATION）
- CPU: 2 worker の実行中の平均 26.5%（12 論理プロセッサの合計に対する割合）
- ディスク: D: の空きは 825.61 GB で変化なし

## 判定
事前に決めた「P0 が合格したら P1 に進む」の条件を満たした: 2/2 が OK、C_Lap は 6/6 が OK、技術的失敗はなし。

図: `figures/P0_memory_timeline.png`、`figures/P0_cpu_paging.png`
