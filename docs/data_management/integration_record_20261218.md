# 正式モデルの結果の main への統合記録（2026-12-17〜18）

- 研究者の承認（2026-12-17）に基づく統合。merge は研究者自身が GitHub 上で「Create a merge commit」で行った。
  agent（Claude Code）は、事前検証、base の付け替え、#207 の競合解消、Ready への変更、merge 後の照合を担当した。
- 研究結果・凍結 protocol・承認記録・逸脱記録は変えていない。新しい実験・再学習はしていない。
- 統合前の main：`274c48fa7fdbee5abba1100ce07ac4ac472629dc`（PR #195 の merge）。

## 1. merge commit（first-parent の順）
| 順 | PR | 内容 | merge commit | 第 2 親（PR の head） | main の tree（事前検証と一致） |
|---|---|---|---|---|---|
| 1 | #201 | FORMAL-MAIN（A1・A2・B1・C1・C2）、KSEL-C、MUX-EXT | `17f3dd3e3cbaa0607613ea6d174fcd3a11e1186e` | `b730b6c` | `45cc431ee81e1c77a11cc7db661a76afc700d8ee` |
| 2 | #202 | FORMAL-ROBUST（B2・C2-R・N-SENS・DIAG） | `6d22413852cb87926fbca294fe0c5d209fa25da5` | `bc251e7` | `86b813901e0b62c18d18c25ebe409943125870d9` |
| 3 | #203 | R1A・R3・R1B v2 | `1453a9bfae09720c8ccb3b1df5eb18ff82ebaa9d` | `4777b36` | `5c9287440aaf0821f46c1ef573a37a9a8ff778ef` |
| 4 | #205 | R2-K/R3-K の設計記録（**未実行・保留**、研究用 fit 0 件） | `ee317928e233aa2e28aea38157c42edf2a08e9cf` | `c2807d4` | `f8cb22c9871b6906c6f2d059a1121d69d4877ae1` |
| 5 | #209 | Y-MISSPEC（結果の保存、2026-12-17） | `9962774f92afa8d15f4dd5143238dff9ae8c60f6` | `ce7cd9e` | `343758dae9937d0482ef6ffead8b2c737714a36b` |
| 6 | #207 | DENS/BAL と C_Q 過小選択の追加解析（探索的） | `4efe166912e775ed4c33e45bd7c34e19ec5df748` | `2382ab7`（競合解消の merge） | `bb5de1d2190051a61586da0caba584a22117cc56` |
| 7 | #208 | DENS-M | `fed34adb70cc652e265f298fa5ad7482e5626aa1` | `aa260f2` | `0b0a1b2f7f4cf0cd771a7fc692bb40adf64bcc57` |

- 事前検証：統合前に、専用の worktree で同じ順に `git merge --no-ff` を行い、各段階の tree を記録した。実際の各 merge の後の main の tree は、7 段階すべてで事前検証と一致した。
- base の付け替え：#205・#209・#207・#208 は、前の PR が merge された後に base を main に変更した。
- **#207 の競合解消**：`.gitattributes` と `EXPERIMENT_REGISTRY.md` の追記同士の競合（Y-MISSPEC 側と DENS/BAL 側）。
  - 専用 worktree で main を #207 のブランチに merge し、両側の行をすべて残して（main 側を先に）、通常の push をした（commit `2382ab7d16029fa40222329be088d8fbdbd44513`）。force push はしていない。
  - #207 の実行用 worktree（`kennkyu-dbal`）は変更していない。
  - `04_cq_underselection_analysis.md` と、§7 の追記を含む `10_formal_synthetic_consolidation.md` は、#207 の `293348c` とバイト一致のまま main に入った。

## 2. 統合後の検証（main `fed34ad` の clean checkout、2026-12-18）
| 項目 | 結果 |
|---|---|
| merge の方式 | 7 件すべてが 2 つの親を持つ merge commit（squash・rebase なし） |
| 実行時の commit | 16 実験すべての `runinfo.json` の `git_head` が main の履歴にある |
| per_fit | 16 実験すべてで全行 OK、fit_id の重複 0。finished.json あり |
| protocol と承認記録 | 16 実験すべてで、protocol.json の SHA-256 が承認記録に書かれた値と一致 |
| 逸脱記録 | Y-MISSPEC の `PROTOCOL_DEVIATION_20261217_MEMORYERROR.md` と、初回の中断 run（attempt01）が保持されている |
| Y-MISSPEC の保存ファイル | 保存 manifest の 84 件が一致。HASHES_v2 の 172 件のうち、88 件は Git 内のファイル、NPZ 80 件とログ 4 件はバックアップ内のファイルとそれぞれ一致 |
| 数値の照合 | 2026-12-16 のレビューの照合スクリプトの出力が、統合前の模擬統合のものと同一。19 出力のうち 17 がバイト一致で、R1A・R3 の arm means の 2 つは浮動小数点の加算順序による差（最大 1.1e-16）。Y-MISSPEC の再計算（K=7 の YM-B は平均の比 13.1387397%、データセットごとの比の平均 13.1646717%）も統合前と同一 |
| CI（GitHub Actions、Light checks） | 7 件の merge のたびに main で success |
| validator・registry-links | self-test 330/330 PASS、registry の TRUE_BROKEN 0、compileall OK |
| NPZ の数 | 16 実験すべてで、元の worktree・バックアップ・OneDrive の数が一致 |
| pytest（ファイルごとに別プロセス、77 ファイル） | 失敗・エラーのあるファイルは 8 件で、統合前の main（`274c48f`、62 ファイル）の 8 件と同じファイル・同じ件数。**統合による新しい失敗はない**。統合前の branch でだけ失敗していた `test_family_selection.py::test_only_the_authorised_existing_file_is_modified`（main との差分を検出するガード）は、main では通る。既存の失敗の内容は `KNOWN_ISSUES.md` KI-026 |

## 3. 統合しなかったもの
- #204（CORA-SH1 ほか）、#182（AF9）、Draft #210（R2-K/R3-K v4 の記録）：研究者の指示で、今回の統合対象外。
- #201〜#209 の PR ブランチと、実行用の worktree は削除していない（NPZ の原本が worktree にあるため）。
