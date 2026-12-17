# 02 技術的パイロットの検証（再利用、再実行なし）

対象: `expfam/results/formal_y_misspec_20261216/pilot/`（pilot.csv SHA-256 は 08 で記録、pilot_info.json）。
実行時刻は 2026-12-16T05:12:36+0900（APPROVAL.txt の作成 05:06 の後）、HEAD `e37e944`（本実験と同じ）、protocol SHA `28390e52…4949`。
パイロットは技術的な確認であり、研究結果ではない。

| fit_id | 種類 | データ | status | runtime_s | 確認 |
|---|---|---|---|---|---|
| A2-P-XP-KT7-r0-F1-t0 | 既存の correct fit の再現（Poisson-Y） | 研究データ（既存 fit と同じ job） | OK | 186.4 | x/y hash・rmse_c_mean（0.36538651571…）・Q_strict・w_hat が凍結 per_fit の値と**完全一致** |
| R1A-I-KT7-r0-P-COR-t0 | 既存の correct fit の再現（Bernoulli-Y） | 同上 | OK | 206.8 | 同上（rmse 0.26745162324…）で完全一致 |
| PILOT-YMP-KT7-r100-t0 | Gaussian-Y の技術 fit | パイロット専用データ rep 100（研究データではない） | OK | 157.1 | σ̂_Y 0.984、ŵ 0.124、値は有限 |
| PILOT-YMB-KT7-r100-t0 | Gaussian-Y の技術 fit | パイロット専用データ rep 100 | OK | 162.4 | σ̂_Y 0.312、ŵ 0.0890、値は有限 |

- 正しい指定の再現性: 現在のコードで既存の correct fit 2 件がビット単位で再現した → 既存の correct arm と比較してよい
- データセット・シード・マスクの対応: 再現 fit の x/y hash が一致。80 件全体の対応は freeze 時の照合（data_hash_mismatch [] と mask_mismatch []）と、
  本実験後の独立照合（08）で確認する
- 公平性: 新規 arm は family_y 以外は同一の job（pair rule）。初期の Z・F・μ・σ は family_y に依存しない
- NaN・Inf・異常終了: なし。4 件とも status OK（`nan_count` などの列は pilot.csv に記録）
- 実行時間: 157–207 s（4 件の同時実行）
- メモリ: パイロットは記録していなかった。attempt 01 の失敗の後、パイロット用データで実測した（YM-B 652 MB、YM-P 104 MB、commit ピーク）
- 限界: パイロットは YM-B を 2 件までしか同時に実行しなかったため、8 worker 同時起動時のメモリピーク（attempt 01 の MemoryError）は検出できなかった

判定: all_ok = true で、再現も完全に一致した → 再利用した（凍結規約上、execute は all_ok を要求する）。
