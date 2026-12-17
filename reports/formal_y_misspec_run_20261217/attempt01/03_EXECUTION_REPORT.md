# 03 実行報告 — FORMAL Y-MISSPEC 本実験（2026-12-17、BLOCKED）

事実関係・ハッシュ・原因の実測は `PROGRESS.md` に記録した。本書は判断に必要な選択肢だけを書く。
結果（RMSE・対比）は存在しないため、04–09 の報告書・図表・レビュー用 ZIP は作成していない。

## 現状（FACT）
- 予定 80 fit のうち記録 7 行、7 行とも FAILED（MemoryError、データ生成段階、fit 本体は未開始）、OK 0
- FAILED の 7 件: YM-B K=7 の r0-t0, r1-t0, r1-t1, r2-t0, r2-t1, r3-t0, r3-t1
- 未記録 73 件（r0-t1 を含む）。凍結 runner の `--resume` はこれらだけを実行し、FAILED 7 行は再試行しない
- 凍結規約: 「a failed fit is a result (recorded, never retried, never dropped)」「a dataset with a failed fit in either arm is ... excluded from that contrast only」
- session の停止条件「first 80 行で 9 件以上失敗」は 80 行目でしか判定されないため、今回のような環境起因の連続失敗を途中で止めない

## 影響
- このまま `--resume` すると、YM-B K=7 の主対比はデータセット r0–r3 の 4 件が除外され n = 10 → 6 になる（df 9 → 5）
- 失敗は data_seed / init_seed で決まる決定的計算の前段で起きたメモリ確保失敗で、推定結果の性質とは無関係（INTERPRETATION）。
  同じ job を十分なメモリで再実行すれば、中断のない実行と同じ結果になるはず（seed 固定、worker 数に依存しない設計）

## 選択肢（研究者が決める）
| 案 | 内容 | 長所 | 短所 |
|---|---|---|---|
| A | メモリを空けて（ブラウザ・VS Code 等を閉じる、または pagefile 拡大）凍結コマンドのまま `execute --resume` | 承認範囲内、コード・規約の変更なし | 7 件は FAILED のまま、YM-B K=7 は n = 6 |
| B | 現 `run/` を中断記録として保存（例: `run_aborted_memoryerror_20261217/` に改名、削除しない）し、メモリを空けて `execute` を新規実行。逸脱を記録 | 80 fit 全件が揃う見込み、結果は決定的 | 「never retried」からの逸脱。研究者の明示承認と逸脱記録（APPROVAL の追記など）が必要。既存成果物の移動を含む |
| C | worker 数削減やキャッシュ変更などコードを直して再実行 | メモリ余裕が確実 | 凍結コード変更 → verify_frozen 不一致、再凍結・再承認が必要。推奨しない |

A・B ともに、再開前に空き commit（`FreeVirtualMemory`）が少なくとも約 6 GB（YM-B 8 worker × 約 550 MB + fit 本体 + 余裕）あることを確認する必要がある。
停止時点の空き commit は約 3.5 GB。

agent は A・B・C のいずれも実行していない。
