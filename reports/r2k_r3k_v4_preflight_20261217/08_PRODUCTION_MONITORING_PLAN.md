# 08 本実験（1,600 fit）の監視方法・停止手順・再開方法（案）

本実験は研究者の次の承認まで開始しない。この文書は、承認された場合の運用案で、凍結コード・プロトコル・停止条件は変えない。

## 1. 開始前
1. `git rev-parse HEAD` が `e37e944…` であること（または研究者が指定した HEAD）、追跡済みファイルの差分 0、`verify_frozen` = []、凍結テストの pass、
   `expfam/results/formal_r2k_r3k_20261211/run/` がないことを確認する
2. 空き commit が **11 GB 以上**であることを確認する（根拠は 06 §4）。ページファイルが C: の 8,192 MB で有効になっていることを確認する
3. Windows Update の一時停止、スリープと休止状態の無効化、AC 電源への接続（研究者が行う。agent は OS の設定を変えない）
4. 他の重いアプリ（ブラウザ、VS Code の複数ウィンドウ、他の Claude Code セッション）を閉じる

## 2. 起動（凍結コマンド、外部モニタつき）
```
python reports/r2k_r3k_v4_preflight_20261217/tools/launch_monitored.py --name MAIN01 \
  --per-fit expfam/results/formal_r2k_r3k_20261211/run/per_fit.csv -- \
  python tools/research_audit/run_formal_r2k_r3k_v4.py execute
```
- monitor と watcher は研究コードの外にあり、凍結ファイルには書き込まない（記録先は `reports/` の下）
- 本実験の記録には、P1 とは別の新しい報告ディレクトリを使う（`launch_monitored.py` の REP は、承認時に本実験用のディレクトリへ複製する）

## 3. 監視の対象と停止
| 対象 | 方法 | 対応 |
|---|---|---|
| fit の status / failure_reason | per_fit.csv の新しい行を 2 秒ごとに読む | FAILED が出たら記録する。MemoryError を含むならすぐ停止する |
| C_Lap_status_10 / 20 / 40 | 同上 | `ERROR MemoryError` は技術的失敗として別に記録し、すぐ停止する。それ以外の `ERROR …` は記録する（停止するかは研究者の事前判断による。下の §6） |
| stdout / stderr | ログを 2 秒ごとに読む | `MemoryError` が出たら停止する。`Traceback` は記録して確認する |
| worker の異常終了 | worker 数の推移と BrokenProcessPool | セッションの例外で親が終了したら、記録を保存して停止する |
| 空き commit | GetPerformanceInfo（2 秒） | 1,500 MB 未満は警告、500 MB 未満は停止 |
| ページング | typeperf（5 秒）のページファイル使用率と Pages Input/sec | 記述として記録する。ページファイルの使用率が持続的に上がったら警告する |
| 進み具合 | 行数 / 1,600、行の実行時間 | 07 の見積もりから大きく外れたら研究者に報告する |

- 停止は、監視が起動したプロセスツリーだけに対して行う（terminate、15 秒後に kill）。停止の時点で per_fit.csv、states、runinfo、ログ、モニタの記録をそのまま保存する
- **技術的失敗が起きても、再試行・除外・補完・コード修正は行わない**。再開するかどうかは研究者が判断する
- 凍結されている停止規則（80 行目の時点で FAILED が 9 件以上など）は、session のコードがそのまま適用する。監視による停止は、それとは独立した技術的な安全装置である

## 4. 序盤に重点的に見るところ
- job は n·K の大きい順に投入される（`run_formal_r2k_r3k.py:599`）。最初の 20 件は R2K n300 K12、続く 20 件が n300 K11 で、
  データ生成（各 worker で約 651 MB）と Laplace 評価が 8 worker で同時に起こる。メモリのピークは最初の約 2 時間に来る見込み
- 開始から最初の 8 行が記録されるまでの間は、特に注意して監視する

## 5. 中断時の再開
- `python tools/research_audit/run_formal_r2k_r3k_v4.py execute --resume`（session v3: 行は一度しか書かれず、確定した行は飛ばし、
  CSV に行がない孤立した NPZ は隔離する）。凍結時に試験済み（`test_formal_run_session_v3.py`）
- 再起動などで中断した場合も、研究者の承認を得てから `--resume` で再開する。FAILED の行は確定した結果として残り、再試行されない（凍結の仕様）
- 再開の前に、HEAD、`verify_frozen`、空き commit をもう一度確認する

## 6. 研究者が事前に決めること
- `C_Lap_status = "ERROR MemoryError…"` は技術的失敗とする（研究者の指示どおり）。凍結解析では、その fit は「C_Lap が得られなかった」として数えられる。
  このような行が出た場合に、本実験全体を技術的に無効として扱い直すか、記録して報告するだけにするかを、開始前に決めておく
