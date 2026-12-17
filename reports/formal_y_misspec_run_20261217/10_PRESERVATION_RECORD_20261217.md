# 10 保存記録 — FORMAL Y-MISSPEC（2026-12-17）

- 作成：2026-12-17、Claude Code（研究者の承認による保存作業）。
- 目的：実行用の worktree `D:/tento/kennkyu-thesis-experiments` にしか無かった Y-MISSPEC の一次結果と報告を Git に保存し、
  実行時のコード・凍結 protocol・承認・結果・解析・報告の対応関係を 1 か所に記録する。
- **一次結果・凍結 protocol・解析出力・研究コードは無変更**。この保存で追加したのは、この文書・`10_PRESERVATION_MANIFEST_20261217.csv`・
  `.gitattributes` の 4 行・`EXPERIMENT_REGISTRY.md` の追記行だけ。新しい fit・再集計の結果ファイルは作っていない。

## 1. 保存の方法
- ブランチ `experiment/formal-y-misspec-results-20261217`（`experiment/thesis-v4-ym-20261216` の head `e37e9449462199d185aa031d636260147d7f9a39` から作成）。
- 実行用の worktree で untracked だった 84 ファイル（`expfam/results/formal_y_misspec_20261216/` と `reports/formal_y_misspec_run_20261217/` の下）を
  tar でコピーし、コピー元とコピー先の SHA-256 が 84/84 で一致することを確認した（`10_PRESERVATION_MANIFEST_20261217.csv`）。コピー元は移動・削除していない。
- `core.autocrlf=true` の環境で checkout してもバイトが変わらないよう、`.gitattributes` に次の 2 行を追加した（既存の protocol ディレクトリと同じ方式）。
  - `expfam/results/formal_y_misspec_20261216/** -text`
  - `reports/formal_y_misspec_run_20261217/** -text`
- `reports/formal_y_misspec_run_20261217/HASHES_v2.txt`（2026-12-17 02:09 の記録）の 172 ファイルが、保存前に現物と一致することを確認した。

## 2. 対応関係
| 役割 | 内容 | 識別子 |
|---|---|---|
| 実行時の commit | runinfo.json の `git_head`、`git_dirty` は空 | `e37e9449462199d185aa031d636260147d7f9a39` |
| 設計・runner・凍結解析・test | `expfam/src/experimental/formal_y_misspec_design.py`、`tools/research_audit/run_formal_y_misspec.py`、`tools/research_audit/analyze_formal_y_misspec.py`、`tools/research_audit/test_formal_y_misspec.py`、`reports/formal_y_misspec_design_20261216/01_design.md` | commit `c179fd200740431fc9f447923b2cb0041bd7b920` |
| protocol の凍結 | `expfam/results/formal_y_misspec_20261216/protocol/`（protocol.json・manifest.csv・pair_map.csv・correspondence.json・expected_hashes.json） | commit `c2e3519ea3020fe314ad8972bc66b62d7bdcf0d1`、protocol.json SHA-256 `28390e52e511087c4529d9472d9d5de9ddeef0c91ed1f9c43f78ebb78a904949` |
| 承認 | `protocol/APPROVAL.txt`（1 行目が上の SHA、2 行目 `APPROVED-BY-RESEARCHER`） | raw SHA-256 `fe59a91a…5ff4` |
| 一次結果 | `run/per_fit.csv`（80 行・全 OK・fit_id 重複 0）、`run/runinfo.json`、`run/finished.json` | per_fit.csv SHA-256 `eff484d5ee6be8127a036ae7b454d161cffc5820385d54ef0a86e0b09d9f16f8` |
| 正しい Y の比較対象（correct arm、再利用） | YM-P：`expfam/results/formal_main_20261207/a2/run/per_fit.csv`（Draft PR #201）／YM-B：`expfam/results/formal_r1r3_20261207/r1a/run/per_fit.csv`（Draft PR #203） | LF 正規化 SHA-256 `94c1b8da…`／`05da9502…`（元の実行 worktree と一致） |
| 凍結解析の出力 | `analysis/`（contrasts・descriptive・per_dataset・per_fit_paired・integrity・excluded） | contrasts.csv SHA-256 `5a21868d…d67d` |
| 報告 | `reports/formal_y_misspec_run_20261217/00〜09`（v2）、`figures_v2/`・`tables_v2/`（v1 の `figures/`・`tables/` も残す）、`08_INDEPENDENT_VERIFICATION.md`、`09_FINAL_REPORT.md` | 09 の SHA-256 `ac864e47…ae04` |
| 実行環境 | Python 3.13.14、numpy 2.3.5、workers 8、session `run-session-v3 (resume fix 2026-12-14)` | runinfo.json |

## 3. 初回の失敗・再実行の承認・protocol からの逸脱
- 初回（attempt 01、2026-12-17 00:13）：YM-B・K_TRUE = K = 7 の 7 fit が、**データ生成の段階で** `MemoryError`（8 worker が同時に R1 の Y キャリブレーション検査の大きな中間配列を確保）。推定は 1 件も始まっておらず、研究上の値は 0 件。
- 研究者が 2026-12-17 に案 B を承認した：初回の run を削除せずに保存したうえで、凍結済みの 80 fit を `--resume` を使わず最初から再実行する。**一度限りの例外**。
- 初回の記録：`expfam/results/formal_y_misspec_20261216/run_aborted_memoryerror_20261217_attempt01/`（per_fit.csv SHA-256 `22e2ee4dbd0bccd68807f6ff9603b2407abd1f286edfd462affb349350134c39`）と `reports/formal_y_misspec_run_20261217/attempt01/`。
- 逸脱記録の正本：`expfam/results/formal_y_misspec_20261216/PROTOCOL_DEVIATION_20261217_MEMORYERROR.md`（SHA-256 `8f6bd6c7…67bb3a`）。
- 再実行（attempt 02、00:56〜01:40）：80/80 OK、FAILED 0。正式な結果はこの `run/` だけで、attempt 01 の行は集計に含めていない。

## 4. 比較の位置づけ
- Y-MISSPEC は、**正しい Y で推定した結果（A2・R1A）を知った後に計画した比較**である。`analysis/integrity.json` の `planned_after_correct_results_known: true`。
- 比較しているのは family だけではない（リンク・平均構造・分散関数を含む：integrity.json の `contrast_note`）。

## 5. 13.1 % と 13.2 %（YM-B、K_TRUE = 7）の集計定義
| 定義 | 値（丸める前） | 丸め | 使用箇所 |
|---|---|---|---|
| 平均 RMSE の比 − 1（Gaussian-Y の平均 RMSE ÷ 正しい Y の平均 RMSE − 1） | 0.2942395383 ÷ 0.2600696624 − 1 = **13.1387397 %** | 13.1 % | v2 の報告（04・05・06・07・09）で採用 |
| データセットごとの相対変化の平均 | **13.1646717 %** | 13.2 % | v1 の報告 |
- 2026-12-17 の監査（`reports/repo_integration_audit_20261217/`、監査ブランチ）で、run/per_fit.csv と correct arm から独立に再計算し、両方の値と凍結解析の contrasts.csv が一致した。
- K_TRUE = 3 は 6.5407317 %（比）／6.5444285 %（平均）。値は書き換えていない。修論では定義を明記して前者を使う。

## 6. Git の外に置いたもの
| ファイル | 理由 | 保存先 |
|---|---|---|
| `run/states/*.npz`（80） | `*.npz` は gitignore 対象 | `D:/tento/research_backups/formal_model_backup_20261217/`（SHA-256 manifest 付き） |
| `run/tmp/`、`run_aborted_…_attempt01/tmp/<fit_id>/`（空のディレクトリ） | Git は空のディレクトリを保存しない。逸脱記録 §11 の「空の tmp/<fit_id>/ 8 個」はこれ | 同上（ディレクトリ一覧を manifest に記録） |
| `reports/formal_y_misspec_run_20261217/logs/{execute,analyze,independent_verify}.log`、`attempt01/logs/execute.log` | `*.log` は gitignore 対象 | 同上 |
