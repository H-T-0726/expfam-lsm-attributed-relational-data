# 10 保存記録 — R2-K / R3-K protocol v4 の設計記録（2026-12-17）

- 作成：2026-12-17、Claude Code（研究者の承認による保存作業）。**設計記録としての保存であり、本実験の実行や修論への採用を決めるものではない。**
- 状態：protocol v4 の承認記録（`expfam/results/formal_r2k_r3k_20261211/protocol_v4/APPROVAL.txt`、SHA-256 `07ab6998ef50f7a3224596f0e7cc047730f3ed647eb4bc03bd94959eba079c50`、`APPROVED-BY-RESEARCHER`）はあるが、
  **本実験（1,600 fit）は実行していない。研究者の判断（2026-12-17）で、指導教員との相談後まで保留**。`run/` ディレクトリは存在しない。
- P0（凍結 pilot、d60 の 2 fit）と P1（n300 K12、8 worker の負荷試験）は**技術パイロットであり、研究結果ではない**（`pilot_v4/pilot_info.json` の note、`00_README.md`）。修論の結果に混ぜない。
- protocol v1〜v3（`protocol/`・`protocol_v2/`・`protocol_v3/`）は superseded で、いずれも未実行。

## 保存した内容
実行用の worktree `D:/tento/kennkyu-thesis-experiments`（`experiment/thesis-v4-ym-20261216`、HEAD `e37e9449462199d185aa031d636260147d7f9a39`）で untracked だった 75 ファイル。
コピー元とコピー先の SHA-256 が 75/75 で一致（`10_PRESERVATION_MANIFEST_20261217.csv`）。コピー元は移動・削除していない。
- `expfam/results/formal_r2k_r3k_20261211/protocol_v4/APPROVAL.txt`、`pilot_v4/`（P0 の出力）
- `reports/r2k_r3k_v4_preflight_20261217/`（実行前監査、P0・P1 の報告、環境、外部モニタの記録、見積もり、GO/NO-GO の推奨、`HASHES.txt`）
- `reports/thesis_additional_experiments_20261216/`（2026-12-16 の追加実験の計画・監査・設計、v4 の草案）
- `.gitattributes`：上の 3 ディレクトリに `-text`（checkout でバイトが変わらないように）。protocol_v4/ は既に `-text`。

## Git の外（`D:/tento/research_backups/formal_model_backup_20261217/data/kennkyu-thesis-experiments/` に SHA-256 manifest 付きで保存済み）
- `reports/r2k_r3k_v4_preflight_20261217/p1_results/run_p1/states/*.npz`（8）と `logs/*.log`（gitignore 対象）

## 読み方の注意
- `reports/thesis_additional_experiments_20261216/07_R2K_R3K_RESULTS.md` などの名前は計画時のもの。本実験の結果は存在しない。
- 所要時間の見積もりは 2 種類ある：protocol の見込み 28〜37 時間、P1 の実測にもとづく 44〜57 時間（`07_RUNTIME_ESTIMATION.md`）。
