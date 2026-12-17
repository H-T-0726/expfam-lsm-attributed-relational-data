# 研究データの管理（GitHub と OneDrive の併用）

- 採用：2026-12-17（研究者の判断）。この文書は保存場所と追跡の方法を記録するもので、研究内容・研究方針（案 D）・実験の採否は変えない。
- この文書の一式：
  - `experiment_storage_map.csv`：実験・結果ディレクトリごとに、GitHub の commit（実行時の commit と main への merge commit）と OneDrive の保存場所を対応付けた表。
  - `thesis_experiment_map.csv`：修論で使う 16 実験（と関連する実験群）と、章・節、モデル（正式・試験実装・制限）、確認的・探索的、採用・保留、結果ファイル、protocol、承認記録の対応表。
  - `integration_record_20261218.md`：正式モデルの 7 件の PR の main への統合記録（merge commit SHA・検証結果）。
  - `backup_manifests/<アーカイブ名>/`：各バックアップの `README_RESTORE.md`（構成・復元手順）、`MANIFEST.csv`、`SHA256SUMS.txt`、`SUMMARY_BY_SOURCE.csv`、`EMPTY_DIRS.csv`、`tools/`（コピー・検証スクリプト）。
    OneDrive 上の同名ファイルとバイト一致（2026-12-18 に照合）。`-text` を指定しているので、checkout でもバイトは変わらない。

## 1. 役割の分担
| 置き場所 | 管理するもの |
|---|---|
| **GitHub**（このリポジトリ） | モデルの実装コード、実験の実行コード、protocol、承認記録・逸脱記録、実験条件・seed（protocol・manifest・runinfo）、分析コード、集計 CSV（per_fit.csv・analysis/）、図表・報告書、実験管理台帳（`EXPERIMENT_REGISTRY.md`）、修論の LaTeX、バックアップの manifest と復元手順（この `docs/data_management/`） |
| **OneDrive**（研究者の個人用 OneDrive の `research_backups/`） | NPZ などの大容量の実験結果（推定状態）、Git 管理外の実行ログ、生の実験結果、研究バックアップ一式 |

- OneDrive は**バックアップの保管場所**として使う。Git リポジトリや作業用 worktree を OneDrive の上に置かない。
- OneDrive のアカウントは研究者の個人用 Microsoft アカウントで、研究データの保存は研究者が確認済み（2026-12-17）。
  フォルダは非共有のまま（共有設定・アクセス権は変えていない）。
- 実験を実行した worktree（`D:/tento/kennkyu-*`）と `D:/tento/research_backups/` にある原本・ローカルの写しは、移動も削除もしていない。

## 2. OneDrive 上のアーカイブ
| アーカイブ | 区分 | 内容 | データのファイル数 | データの容量 |
|---|---|---|---|---|
| `formal_model_backup_20261217/` | **正式モデル** | 正式モデル（μ_x）の 16 実験、μ_x 試験実装（MUX・MUX-EXT）の NPZ・ログ、Y-MISSPEC の実行ログ、R2-K/R3-K v4 の記録（P1 の NPZ を含む） | 16,816 | 2,107,464,937 バイト |
| `legacy_model_backup_20261217/` | 正式モデル以外 | 制限モデル（μ = 0）：K-exp2・MISSPEC-K・FAIR-X・mixed-X・two-gaps、分布の自動選択、実データ（CORA-SH1 など）、2026-09 の記録など。各 worktree の Git 管理外ファイル | 14,347 | 378,601,811 バイト |
| `artifacts_backup_20261217/` | 正式モデル以外 | `D:/tento/kennkyu_artifacts/`（AF1・AF2・AF6・AF9、K-confirm G、K-nd H、Laplace v2、criterion impact、MCEM など）と、既存アーカイブ（k_exp2・cora_sh1）の付属ファイル | 9,737 | 486,367,868 バイト |

- 3 つのアーカイブは目的が違うので混ぜない。正式モデルの結果は `formal_model_backup_20261217` にだけある。
- 既存の `D:/tento/research_backups/k_exp2_generalization_20261125/*.zip`（3 つ）と `cora_sh1_20261124/*.tar` は OneDrive に複製していない。
  中身を SHA-256 で照合し、zip 内の manifest 1 件を除いて全メンバーが `legacy_model_backup_20261217` とバイト一致したため（`backup_manifests/artifacts_backup_20261217/README_RESTORE.md`）。
- 保存の記録（2026-12-17〜18）：
  - **ローカルの OneDrive フォルダへのコピー**：3 アーカイブとも、コピー前後の全ファイルの SHA-256 が一致した。各アーカイブの `verify_backup.py` で manifest と照合し、不一致 0・欠落 0。
  - **クラウドへのアップロード**：OneDrive クライアントの同期状態が「同期済み」になった（formal・legacy は 2026-12-17 20:26、artifacts は 21:12）。
    `research_backups/` 以下の全フォルダが同期済みで、無作為に選んだ 200 ファイルも同期済みだった。OneDrive の Web 画面での確認はしていない。

## 3. 追跡の方法（第三者向け）
1. `thesis_experiment_map.csv` か `experiment_storage_map.csv` で実験の行を引く。
2. `run_git_head` は、その実験を実行したときの commit。`git merge-base --is-ancestor <run_git_head> origin/main` で main の履歴にあることを確認できる（merge commit で統合したため、2026-12-18 に 16 実験すべてで確認済み）。
   `merge_commit_on_main` は、その結果を main に入れた merge commit。
3. `git_result_dir` は、protocol・承認記録・per_fit.csv・runinfo.json・分析出力・図表の場所（GitHub）。
   `protocol_sha256` は、Windows の checkout（`core.autocrlf=true`、CRLF）での protocol.json の SHA-256 で、承認記録と runinfo.json に同じ値が書かれている。
   ただし KSEL-C の protocol.json には `-text` の指定がないので、LF で checkout した環境では SHA-256 が変わる（`KNOWN_ISSUES.md` KI-026）。
4. `onedrive_path` は、NPZ と実行ログの場所。`backup_manifests/<アーカイブ>/MANIFEST.csv` の `sha256_source` で、個々のファイルを照合できる。
5. NPZ から再計算するときは、`backup_manifests/<アーカイブ>/README_RESTORE.md` §5 の手順で、元の worktree の名前のまま `D:/tento/` に戻す。解析コードの一部が、兄弟 worktree のパスを参照するため。

## 4. 検証の方法
```
python <アーカイブ>/tools/verify_backup.py <アーカイブ>            # manifest に対して全ファイルを照合する（読み取りのみ）
python <アーカイブ>/tools/verify_backup.py <アーカイブ> --sources  # 元の場所（D:/tento/...）のファイルも照合する
```
- exit code 0 は「全件一致」を意味する。

## 5. 今後の実験での手順
- 実行前：protocol・承認記録・実行コードを commit・push しておく（`runinfo.json` の `git_head` が GitHub 上にある状態にする）。
- 実行後：per_fit.csv・runinfo・分析出力・報告書を commit・push する。NPZ・ログは、manifest（パス・サイズ・SHA-256）を付けて OneDrive の新しいアーカイブにコピーし、照合してから同期の完了を確認する。
- 結果を main に入れるときは merge commit で統合する（squash・rebase は実行時の commit を main の履歴から外すので使わない）。
- この文書の対応表に行を追記し、既存の行は書き換えない。
