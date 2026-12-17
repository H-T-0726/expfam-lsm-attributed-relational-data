# 05 実行計画（研究者が承認した後に使う。**現在は BLOCKED_PENDING_APPROVAL**）

## 1. 優先順位（事前に決めておく）

1. **R2-K/R3-K 案 B（v4）**：n300 → n075 → d60-A → d60-B の順に 1 つの session で実行する。
   - 投入順は runner に任せ、変えない。同じ session を使った DENS-M では、大きい K の fit から先に投入された。
2. Y の誤指定（`08`）：設計だけ。実装と protocol の凍結は、研究者の判断の後に行う。
3. 実データ：実施しない（`10`）。

## 2. pilot（v4 を凍結した後、本実験の前に）

- v3 の pilot（smoke 8 件、timing 4 件、データは rep 100 で研究データではない）は、すでに `pilot/smoke.csv` にある。
  - 案 B の条件では、すべて OK だった。
  - C_Lap の失敗は d5 だけだった。
- 不足しているのは、**d60 の 40 反復の timing**（1〜2 fit、rep 100）である。実時間の見積もりの幅を縮めるため、v4 の pilot として追加することを勧める。
- pilot で確かめること：
  - 推定値と基準の値が有限であること
  - C_Lap の状態
  - CSV の列
  - NPZ の保存
  - `--resume` で重複がないこと（中断してから再開する）
  - 実行時間
  - メモリ
- pilot の結果を見て条件を変えない。

## 3. 本実験

| 項目 | 内容 |
|---|---|
| コマンド | `D:\tento\kennkyu\.venv\Scripts\python.exe tools\research_audit\run_formal_r2k_r3k_v4.py execute`（v4 を採用・凍結した後のファイル名） |
| 並列 | 8 worker（v3 と同じ） |
| 時間 | CPU 222〜292 h、実時間 28〜37 h |
| メモリ | 約 6 GB |
| ディスク | 1 GB 未満 |
| 中断したとき | 同じコマンドに `--resume` を付ける |
| 解析 | 全 fit が終わった後に、凍結した v4 の解析を 1 回だけ実行する |

- **実行前に必要なこと**：Windows Update の一時停止（DENS/BAL で自動再起動が起きた）と、ほかの研究プロセスがないことの確認。
- 実行中に記録されるもの（v3 の runner がすでに出力する）：
  - runinfo：開始時刻、git head、環境
  - per_fit.csv：fit ごとの条件・seed・状態・Q_strict・C_Q・C_Lap・C_Lap の状態・実行時間・ピークメモリ・M-step での Q の減少回数・失敗の理由
  - NPZ と、その SHA-256
  - finished.json と stop_*.json

## 4. 中断したとき

- 進み具合は `run/per_fit.csv` の行数で確かめる。
- 再開は `execute --resume` で行う。研究者が承認した protocol の範囲内なので、再承認は要らない。
- stop_*.json があるときは、その理由を確かめてから再開する（停止条件に当たった場合は、研究者が判断する）。
