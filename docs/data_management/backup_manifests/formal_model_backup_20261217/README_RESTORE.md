# formal_model_backup_20261217 — 正式モデル実験の Git 管理外ファイルのバックアップ

- 作成：2026-12-17、Claude Code（研究者の承認による）。
- 内容：正式モデル（μ_x）と μ_x 試験実装の実験について、実行した各 worktree にしか無かった **Git 管理外のファイル**のコピー。
  主に NPZ の推定状態（`*.npz`、gitignore 対象）、実行ログ（`*.log`）、untracked の結果・報告。
- **コピー元は移動・削除・変更していない**（コピーの後に、コピー元を再ハッシュして全件一致を確認した）。
- Git で管理されているファイル（per_fit.csv・protocol・解析 CSV・報告など）は含めていない。それらは GitHub の各 PR ブランチにある。
  例外として、`kennkyu-thesis-experiments` の untracked ファイルは全部含めた（そのうち Y-MISSPEC の 84 ファイルは Draft PR #209 で Git にも保存済み）。

## 1. 構成
```
formal_model_backup_20261217/
├ README_RESTORE.md        この文書
├ MANIFEST.csv             1 ファイル 1 行：worktree, branch, head_at_copy, path, bytes, sha256_source, sha256_copy, result
├ SHA256SUMS.txt           sha256sum -c 形式（パスは data/<worktree>/<path>）
├ SUMMARY_BY_SOURCE.csv    コピー元ディレクトリごとのファイル数・容量・NPZ 数・ログ数
├ EMPTY_DIRS.csv           空のディレクトリ（Git は保存しない。Y-MISSPEC の tmp/<fit_id>/ など）
├ data/<worktree>/<元の worktree からの相対パス>
└ tools/
   ├ source_list.tsv       コピー対象の一覧（git status --ignored --untracked-files=all から。__pycache__ 等は除外）
   ├ backup_copy.py        コピーに使ったスクリプト（上書きを拒否する）
   └ verify_backup.py      検証スクリプト（読み取りのみ）
```

## 2. 内容（`SUMMARY_BY_SOURCE.csv`）
| worktree（コピー時のブランチ／HEAD） | 実験 | ファイル | NPZ | 容量 | Git 側（PR） |
|---|---|---|---|---|---|
| kennkyu-fmain（experiment/mu-x-formal-main-20261207／ea81eb89） | FORMAL-MAIN A1・A2・B1・C1・C2 | 3,600 | 3,600 | 261 MB | #201 |
| kennkyu-ksel（experiment/mu-x-ksel-confirm-20261206） | KSEL-C | 480 | 480 | 32 MB | #201（#197） |
| kennkyu-robust（experiment/formal-robustness-20261207） | FORMAL-ROBUST B2・C2-R・N-SENS・DIAG | 908 | 904 | 102 MB | #202 |
| kennkyu-r1r3（experiment/formal-r1-r3-design-20261207） | R1A・R3・R1B v2（10・20 反復の状態を含む）・R1B pilot | 6,016 | 6,012 | 859 MB | #203 |
| kennkyu-dbal（experiment/formal-density-balance-design-20261212） | DENS/BAL | 4,345 | 4,340 | 685 MB | #207 |
| kennkyu-densm（experiment/formal-dens-m-k-20261214） | DENS-M | 403 | 400 | 98 MB | #208 |
| kennkyu-r2k3k（experiment/formal-r2k-r3k-20261211） | R2-K/R3-K（設計時のログのみ） | 2 | 0 | 1 KB | #205 |
| kennkyu-thesis-experiments（experiment/thesis-v4-ym-20261216／e37e9449） | Y-MISSPEC（NPZ 80、ログ 4、結果・報告）、R2-K/R3-K v4（APPROVAL・pilot_v4・実行前監査、P1 の NPZ 8）、追加実験の計画報告 | 256 | 88 | 16 MB | #209（Y-MISSPEC）／v4 の untracked は Git 未保存 |
| kennkyu-mux（experiment/mu-x-intercept-20261204） | MUX・MUX-R2・MUX-HET（μ_x 試験実装） | 580 | 580 | 38 MB | #195（main） |
| kennkyu-muxext（experiment/mu-x-extended-20261205） | MUX-EXT | 226 | 226 | 16 MB | #196 |
| **合計** | | **16,816** | | **2,107,464,937 バイト（約 2.1 GB）** | |

- 空のディレクトリ 13 個は `EMPTY_DIRS.csv` に記録し、`data/` の下にも作ってある。
- 含めていないもの：制限モデル（μ=0）期の NPZ（`kennkyu`・`kennkyu-kexp2`・`kennkyu-misspec-k-run`・`kennkyu-fairx`・`kennkyu-mixedx-a`・`kennkyu-twogaps` など）、
  別セッションが使用中の可能性がある `kennkyu-thesis-planning`（`docs/thesis_planning/`・`thesis/`）と `D:/tento/thesis_sources`。

## 3. 完全性の検証
```
python verify_backup.py D:/tento/research_backups/formal_model_backup_20261217 --sources   # コピー元も照合（D:/tento にある間だけ）
python verify_backup.py <外部媒体上のこのフォルダ>                                          # コピーだけを照合
# または（Git Bash など）
cd <このフォルダ> && sha256sum -c SHA256SUMS.txt
```
- 2026-12-17 の結果：16,816 件すべてで、コピー元・コピー直後・再読み込みの SHA-256 とサイズが一致。欠落 0、余分 0、空ディレクトリの欠落 0。コピー元の変化 0。exit 0。
- 管理ファイル自体の SHA-256（2026-12-17）：
  - `MANIFEST.csv` `ccf83359ebebf4bc1e5ea61b7bdea5d9133346c715b52178187d7bee9390724a`
  - `SHA256SUMS.txt` `94e98cbfd64866c50116cd29846b2bc42bfb97bad9899699189fcb6ed0d4c443`
  - `EMPTY_DIRS.csv` `8e872cdec0710e4c8a8a2b55a0f7378bad6d0b045088dee8990efb5f861ab75b`
  - `SUMMARY_BY_SOURCE.csv` `10463e9efb589ad617fbbc7fc651f086458276ba9ffbf39e9dffba6c81d4d243`

## 4. 外部媒体への複製
1. このフォルダ全体（`formal_model_backup_20261217/`）をそのまま外部媒体へコピーする（約 2.1 GB、16,816＋管理ファイル）。
   ZIP にまとめる場合も、展開後に §3 で照合する。ZIP 自体の SHA-256 は別に記録する。
2. 外部媒体の上で `python verify_backup.py <外部媒体上のパス>` を実行し、exit 0 を確認する。
3. 媒体の名前・日付・照合結果をこの文書の末尾か研究ノートに記録する。
- NTFS 以外（FAT32 など）の媒体では、パスの長さやファイル名の制約で失敗することがある。exFAT か NTFS を推奨する。

## 5. 復元
- ファイルは元の worktree の相対パスのまま `data/<worktree>/` の下にある。
- 復元するには、該当するブランチを checkout した worktree の root に、`data/<worktree>/` の中身をコピーする。
  ```
  # 例：DENS/BAL の NPZ を新しい worktree に戻す
  git worktree add D:/tento/kennkyu-dbal-restore experiment/formal-density-balance-design-20261212
  cp -r data/kennkyu-dbal/expfam D:/tento/kennkyu-dbal-restore/
  ```
- 解析コードの一部は、兄弟 worktree のパス（`ROOT.parent / "kennkyu-r1r3"` など）でも NPZ を探す（C_Q 過小選択解析の YO 部分、DENS-M の z_twins、R2-K/R3-K の照合など）。
  元の worktree 名（`kennkyu-fmain`・`kennkyu-r1r3`・`kennkyu-dbal`・`kennkyu-densm` など）で `D:/tento/` に戻すと、そのまま動く。
- 復元した後は、`MANIFEST.csv` の `sha256_source` で照合する。

## 6. 注意
- このバックアップは D ドライブ（コピー元と同じ物理ディスク）にある。**ディスク障害への備えにはならない**ので、§4 の外部媒体への複製が必要。
