# 00 Preflight（2026-12-16）

- 作業の範囲：既存資料の読み取り、実験設計、草案の作成、fit を伴わない検査まで。
- **新しい研究用の fit は 0 件。承認ファイルは作っていない。commit・push・PR・merge もしていない。**

## 1. Git と worktree（FACT）

| 項目 | 内容 |
|---|---|
| 今回の専用 worktree | `D:/tento/kennkyu-thesis-experiments`（新規作成） |
| 今回のブランチ | `experiment/thesis-additional-validation-20261216`（新規作成、**commit なし**） |
| 起点 | `aa260f2`（2026-12-15、DENS-M の結果報告。正式モデル・主要実験・DENS/BAL・DENS-M を含む） |
| 同名の worktree・ブランチ | どちらも作成前には存在しなかった |
| 執筆用 worktree | `D:/tento/kennkyu-thesis-planning`（`aa260f2`、`docs/thesis-planning-20261215`）。読み取りだけ。未追跡の項目 1 件（設計書のフォルダ）はそのまま |
| 既存の worktree | 51 個。どれにも書き込んでいない。R2-K の worktree（`D:/tento/kennkyu-r2k3k`）は、作業の前後とも git status が 0 件 |

### 指定された 4 つの SHA の確認（FACT）

| SHA | 実在 | 内容 | `aa260f2` の祖先か |
|---|---|---|---|
| `aa260f2` | ○ | DENS-M の結果報告と registry への追記 | — |
| `293348c` | ○ | C_Q の過小選択の報告と、統合報告書 §7 | **いいえ**（PR #207 のブランチ。`aa260f2` は 1 つ前の `f355eea` から分岐した） |
| `c2807d4` | ○ | R2-K/R3-K protocol v3 の凍結 | **いいえ**（#205 のブランチ。v3 の実行コード `run_formal_r2k_r3k_v3.py` と `protocol_v3/` は `aa260f2` にない） |
| `274c48f` | ○ | main への PR #195 の merge（制限モデル・旧実験） | はい |

- 4 つすべてを含むコミットはない。そこで、正式モデルと最新の実験を優先して `aa260f2` を起点にした。
- `293348c` と `c2807d4` は、既存の worktree（`kennkyu-dbal`、`kennkyu-r2k3k`）から読み取りだけで参照した。merge・cherry-pick・rebase はしていない。

## 2. 研究管理の規則（どの版を使ったか）

- 使った規則：起点 `aa260f2` の `AGENTS.md`・`CLAUDE.md`。現在の主 worktree（`docs/thesis-adoption-20261124`）にあるものと同じ内容。
- 正式モデルの定義：`RESEARCH_MASTER.md` §24・§24.1（2026-12-07 の forward update）。
- 正式モデルの入口：`expfam/src/experimental/formal_model.py`（`fit_formal`）。推定器は lineage E の intercept 推定器で、凍結されている。
  - ファイルが `experimental/` にあるのは、コードの置き場所が昇格していないためである（§24 の「未完了」）。研究上の正式モデルであることとは別の問題で、prototype ではない。
- Laplace 評価器 v2（`laplace_k_criterion_v2.py`）：
  - docstring には「DRAFT, not adopted」と書かれている。
  - 一方、正式モデルの K 選択実験はすべて v2 を使い、各 protocol は研究者が承認している。
  - この食い違いは、執筆設計書 `17` の R-03 で研究者の判断待ちになっている。今回は「本研究で用いた評価器 v2」として扱い、正式採用とは書かない。

## 3. 実験の状態（2026-12-16 時点、FACT）

| 実験 | 状態 |
|---|---|
| R2-K/R3-K protocol v3（`9141b253…0328`） | 凍結済み。**APPROVAL なし、run ディレクトリなし（未実行）** |
| DENS/BAL（PR #207） | 完了。4,340 fit |
| DENS-M の K 選択（PR #208） | 完了（2026-12-15）。400 / 400 fit |
| 正式モデルでの Y 分布の誤指定 | なし（A2 の fit では、Y の family は常に正しい） |
| 正式モデルでの実データ | なし（KI-025） |

## 4. 環境と計算資源（FACT、作業開始時）

- Python 3.13.14（`D:\tento\kennkyu\.venv`）。numpy 2.3.5、psutil あり。
  - Store 版の python には psutil がないので使わない。
  - Bash ツールは起動時の設定が長すぎて使えない。PowerShell を使った。
- CPU：i7-8750H、6 コア / 12 スレッド。RAM 15.9 GB（空き 8.0 GB）。
- ディスクの空き：C: 26.4 GB、D: 826 GB。
- **研究用の python プロセスは動いていない**（作業開始時に確認）。
- 既存の正式実験は 8 worker で実行されている。ピークメモリは 1 worker あたり 675〜738 MB（n300・K12 は 738 MB）。

## 5. 中断と再開

- session は `formal_run_session_v3`（R2-K v3 と DENS-M で使用）。
- `--resume` の動作：
  - 記録済みの fit は再実行しない。
  - CSV に記録がない fit は再実行する。
  - ファイルの残った一時フォルダは隔離し、空の一時フォルダは削除する。
- DENS-M では 400 / 400 件が中断なく完了した。
- 再起動からの再開（v3 で直した経路）は、模擬 fit のテストで確認しただけである。実際の再起動で試したことはない。

## 6. 承認の記録（FACT）

- R2-K の `protocol_v2/`・`protocol_v3/` に APPROVAL.txt はない。
- 今回のメッセージは、次のことを承認している：
  - protocol 草案の作成
  - 実験の準備
  - fit を伴わない検査
- 今回のメッセージは、新しい研究用の fit（pilot を含む）を承認していない。
  - 既存の規則では、実行には研究者が書いた APPROVAL.txt が必要である。
  - **したがって Phase 4（pilot・本実験）は BLOCKED_PENDING_APPROVAL である。**

## 7. 参考資料（FACT）

- `D:/tento/thesis_sources/` にあるもの：
  - `thesis_planning_20261216_v3.zip`
  - `K_selection_progress_20261215_submission_final.pdf`
  - `2026_MasterThesis.zip`
  - 計画書 v1・v2 の zip
- v3 の内容は、執筆用 worktree の `docs/thesis_planning/` を読んだ。zip は展開していない。
- 執筆用 worktree の 23 文書がすべてそろっていることを確認した。
- 不足している資料：指導教員の指摘の正確な記録（`17` R-16。研究者から口頭で伝えられただけで、repo に記録がない）。
