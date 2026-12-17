# 06 メモリの分析

区分: OBSERVED（P0・P1・Y-MISSPEC の監視記録）と DERIVED（配列サイズからの計算）。commit（private bytes）と working set は区別して扱う。

## 1. 局面ごとのピーク（worker 1 つあたりの commit）
| 局面 | P0（n150 d60 K12） | P1（n300 d15 K12） | 原因（DERIVED） |
|---|---|---|---|
| データ生成（起動直後） | 651.3 MB | 651.6 MB | Y キャリブレーションの格子検査 `_y_moments_grid`（8001×1801 の float64 は 1 枚 110 MB で、一時配列が複数できる）。K_TRUE ごとに worker 1 つで 1 回（lru_cache） |
| 推定（EM） | 約 102 MB | 100〜111 MB（一時的に最大 223 MB） | n×K の配列だけなので小さい |
| Laplace 評価 | 最大 256 MB | **400〜705.8 MB** | nK×nK の密なヘッセ行列（n300 K12 では 3600² で 1 枚 104 MB）とそのコピー・固有値分解。nK = 1800 では 1 枚 26 MB |

- 本実験で最も重いのは、データ生成では全条件が同じ（約 652 MB）、Laplace 評価では n300 K12（nK = 3600）。manifest にこれより nK が大きい条件はない（R3K は n150 で nK ≤ 1800、R2K n75 は nK ≤ 900）
- 1 fit の中では、データ生成と Laplace 評価が同時に起こることはない

## 2. 8 worker 同時の実測（P1）
- 8 worker の private の合計の最大: データ生成 5,212 MB、Laplace 評価 **5,306 MB**。親プロセスは 102 MB
- システム全体の commit の増加: 最大 5,377 MB（開始前 7,885 MB → 最大 13,262 MB）。commit 上限は 24,423 MB で、**空きの最小は 11,162 MB**
- 利用可能な物理メモリの最小は 4,649 MB。ページファイルの使用率は最大 0.43%（約 35 MB）

## 3. 本実験での最悪値（DERIVED、上限の見積もり）
- 8 worker × OS ピークの最大（705.8 MB）+ 親（102 MB）= **約 5.75 GB**。データ生成のピーク（651.6 MB × 8 = 5.2 GB）と Laplace 評価のピークが別の worker で
  重なったとしても、worker あたりの最大が 705.8 MB なので、この上限を超えない
- 本実験では worker を入れ替えないので（`ProcessPoolExecutor(8)`、max_tasks_per_child なし）、1 worker が約 200 fit を続けて処理する。
  Y-MISSPEC の本実行（1 worker 約 10 fit、44 分）では、worker の commit は fit ごとに約 103 MB に戻り、積み上がりはなかった
  （`reports/formal_y_misspec_run_20261217/logs/resource_monitor.csv`）。**約 200 fit を続けたときの積み上がりは未検証**
- 親プロセスは 1,600 行の結果を持つが、1 行あたり数 KB なので無視できる（INTERPRETATION）

## 4. 安全余裕（今の環境: commit 上限 24,423 MB）
- 他のアプリを今の状態にしたまま本実験を始めた場合の見積もり: 開始前の commit 約 7.9 GB + 5.75 GB = 約 13.6 GB。上限まで **約 10.8 GB の余裕**
- 開始時の空き commit の推奨値: 最悪時の増加 5.75 GB に、他のアプリの増減や未検証の積み上がりの余裕として約 5 GB を足して、**11 GB 以上**。
  これは今の実測値に基づく運用上の目安で、科学的な閾値ではない
- 以前の環境（commit 上限 17,255 MB、空き 7.8 GB）だったら、余裕は約 2 GB しかなかった。Y-MISSPEC の初回 MemoryError（データ生成の局面で発生）と整合する（INTERPRETATION）

## 5. 未検証のこと
- 1 worker が約 200 fit を続けたときのメモリの積み上がり（P1 は 1 worker 1 fit、Y-MISSPEC は約 10 fit）
- 28 時間を超える長時間、他のアプリが動いている状態（ブラウザなど）でのシステム全体の commit の変動
- n300 K12 以外の条件を 8 worker で同時に動かしたときのメモリ（配列サイズの計算からは n300 K12 より小さい。d60 は P0 で 2 worker 同時のみ実測）
