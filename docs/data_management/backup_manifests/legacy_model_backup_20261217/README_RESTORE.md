# legacy_model_backup_20261217 — 正式モデル以外（制限モデル μ=0・旧系列・経緯）の Git 管理外ファイルのバックアップ

- 作成：2026-12-17、Claude Code（研究者の承認による）。
- **正式モデル（μ_x）の結果は含まない**。それは `../formal_model_backup_20261217/`。このアーカイブは、修論では付録 E・F（任意）か経緯の扱いになるものの保存用。
- 対象：`D:/tento` の worktree のうち、正式モデル・μ_x 試験実装・修論資料（`kennkyu-thesis-planning`）・監査／保存用の worktree を除くすべてについて、
  `git status --ignored --untracked-files=all` に出る Git 管理外ファイル（`__pycache__`・`.pytest_cache`・`.venv`・`.claude/settings.local.json` は除く）と、
  worktree ではない `D:/tento/kennkyu-kexp2-logs/`（K-exp2 の実行ログ）。
- **コピー元は移動・削除・変更していない**（コピー後にコピー元を再ハッシュして全件一致）。

## 構成・検証・復元
`../formal_model_backup_20261217/README_RESTORE.md` §1・§3〜§5 と同じ（`MANIFEST.csv`・`SHA256SUMS.txt`・`SUMMARY_BY_SOURCE.csv`・`EMPTY_DIRS.csv`・`data/<worktree>/<path>`・`tools/`）。
```
python tools/verify_backup.py <このフォルダ> [--sources]
```
- 2026-12-17 の結果：**14,347 ファイル、378,601,811 バイト（約 0.35 GiB）**。SHA-256・サイズの不一致 0、欠落 0、余分 0、コピー元の変化 0。
- 管理ファイルの SHA-256：`MANIFEST.csv` `0b18fa9bff3a6a2dea66762f570106a917ee0eb42f21870029bb1800b4e8bcb8`、
  `SHA256SUMS.txt` `5e07a5bea82544bb7dac8fdbff3076c00d19d25a9bbcbab848798750ea3a9fcc`、`SUMMARY_BY_SOURCE.csv` `2f0da96beb040359c74513084741d1145db7318537e8fcf062e41f606c633f08`

## 主な内容（`SUMMARY_BY_SOURCE.csv`）
| worktree（ブランチ） | 内容 | ファイル | NPZ |
|---|---|---|---|
| kennkyu-kexp2（experiment/k-selection-exp2-generalization-20261125） | K-exp2（μ=0）の状態 | 9,300 | 9,300 |
| kennkyu-misspec-k-run（experiment/misspec-k-main-run-20261203） | MISSPEC-K | 1,612 | 1,612 |
| kennkyu（docs/thesis-adoption-20261124、primary worktree） | 分布の自動選択（family_selection、#129 系）、実データ（CORA-SH1 等）、movielens pilot の data、research_scope の未保存報告など | 1,186 | 1,163 |
| kennkyu-twogaps（audit/two-gaps-diagnostics-correction-20261127） | two-gaps 診断 | 802 | 800 |
| kennkyu-fairx（experiment/fair-gaussian-x-20261204） | FAIR-X | 724 | 724 |
| kennkyu-mixedx-a（experiment/mixedx-kexp2-regime-a-20261201） | mixed-X regime a | 684 | 684 |
| kennkyu-142-e2c・kennkyu-af9・kennkyu-canonical-gy-k-20260907・kennkyu-92-is・kennkyu-kaudit・kennkyu-percolumn-mixed-20260907・kennkyu-ai-phase2 | E2c の未保存結果、AF9 のログ、2026-09 の小さな記録、ai-phase2 の untracked AGENTS.md | 34 | 1 |
| kennkyu-kexp2-logs（worktree ではない） | K-exp2 の実行ログ | 5 | 0 |

## extras/
- `kennkyu-ai-phase2_uncommitted.diff`（SHA-256 `e093180e…295cb`）：`D:/tento/kennkyu-ai-phase2`（`maintenance/ai-instructions-phase2`、HEAD は `.info.txt`）の**未コミットの変更**（8 ファイル）を `git diff --binary` で保存したもの。untracked の `AGENTS.md` は `data/kennkyu-ai-phase2/AGENTS.md`。
  復元：その HEAD を checkout して `git apply extras/kennkyu-ai-phase2_uncommitted.diff`。

## 既存の別アーカイブとの関係
- `D:/tento/research_backups/k_exp2_generalization_20261125/`（K-exp2 の状態の zip、2026-11-25）と `D:/tento/research_backups/cora_sh1_20261124/`（CORA-SH1 の状態の tar）、
  `D:/tento/kennkyu_artifacts/`（2026-09〜12 の旧実験のログ・状態）は、それぞれ独立に存在する。内容の一部はこのアーカイブと重複する（重複の照合はしていない）。
