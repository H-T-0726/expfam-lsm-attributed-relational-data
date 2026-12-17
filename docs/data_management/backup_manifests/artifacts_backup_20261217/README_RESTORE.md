# artifacts_backup_20261217 — `D:/tento/kennkyu_artifacts`（正式モデル以前の実験の状態・ログ）のバックアップ

- 作成：2026-12-17、Claude Code（研究者の承認による）。**正式モデル（μ_x）の結果は含まない**（`../formal_model_backup_20261217/`）。
- 内容：
  - `data/kennkyu_artifacts/`：`D:/tento/kennkyu_artifacts/` の全 9,730 ファイル（2026-09〜12 の制限モデル期の実験：AF1・AF2・AF6・AF9、K-confirm G、K-nd H、Laplace v2、criterion impact、MCEM、n75、paper Fig.3 条件など、の推定状態とコンソールログ）。
  - `data/research_backups/`：既存アーカイブ `k_exp2_generalization_20261125/` と `cora_sh1_20261124/` の**zip・tar 以外**の付属ファイル（ARCHIVE_INFO・PRESERVATION_INFO・RESTORE.md・manifest・保存スクリプト・sealed smoke の CSV）7 件。
- コピー元は移動・削除・変更していない（コピー後にコピー元を再ハッシュして全件一致）。

## 既存アーカイブとの重複（2026-12-17 に SHA-256 で照合）
| 既存のもの | 照合結果 | 扱い |
|---|---|---|
| `k_exp2_main_states_20261125.zip`（8,001 メンバー） | 8,000 が `legacy_model_backup_20261217` の NPZ とバイト一致。残る 1 は zip 内の `states_sha256_manifest.csv` | zip 自体は OneDrive に複製しない（中身は legacy にある） |
| `k_exp2_convsens_states_20261126.zip`（600）・`k_exp2_mixedx_states_20261126.zip`（680） | 全メンバーが legacy とバイト一致 | 同上 |
| `cora_sh1_main_20261124_states.tar`（105） | 全メンバーが legacy（`kennkyu/expfam/results/real_data/…`）とバイト一致 | 同上 |
| `kennkyu_artifacts/`（9,730） | formal・legacy にあるのは 12 だけ | **全体をこのアーカイブに保存** |

- zip・tar の原本は `D:/tento/research_backups/` に残っている。

## 検証・復元
- `python tools/verify_backup.py <このフォルダ> [--sources]`。2026-12-17：**9,737 ファイル、486,367,868 バイト**、不一致 0・欠落 0・コピー元の変化 0。
- 管理ファイルの SHA-256：`MANIFEST.csv` `5dffd82fb332ee42ffc8c55171370ce712302364f06647f0641b0bb60103e51f`、`SHA256SUMS.txt` `985ec4f20d752c031fc11163d023fbcd4865deb509c6dcdd23431a9dd61165bf`、`SUMMARY_BY_SOURCE.csv` `7b0cc76d974ad8d51d53fbb0628a627e499bac9033c44c7508e655850706229c`
- 復元：`data/kennkyu_artifacts/` の中身を `D:/tento/kennkyu_artifacts/` に戻す（このディレクトリを参照するスクリプトはこの絶対パスを前提にしている）。
