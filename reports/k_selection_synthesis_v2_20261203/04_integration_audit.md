# GitHub 統合の最終監査：PR スタック・CI・凍結ファイルのハッシュ・registry-links（2026-12-03）

- 種類：読み取り監査。新しい MCEM・実験・評価なし。凍結済みの protocol・manifest・一次結果は変更していない。
- 監査ツール（commit 済み、読み取り専用）：
  - `tools/research_audit/verify_frozen_manifests_20261203.py` → `expfam/results/k_selection/k_selection_synthesis_v2_20261203/integration_audit/frozen_manifest_verification.json`
  - `tools/research_audit/audit_registry_links_fix_20261203.py` → `…/integration_audit/registry_links_audit.json`
- 時点：2026-12-03 01:30 UTC 頃の GitHub の状態。

## 1. PR スタックの状態

```
main ← #184 ← #183 ← #185 ← #186 ← #187 ← #188 ← #189 ← #190
```

| PR | 内容 | base | head | 差分（追加 / 削除 / ファイル） | mergeable | CI（現在の head） | レビュー |
|---|---|---|---|---|---|---|---|
| #184 | K-exp2 | `main` | `9d12dc4` | 193,502 / 0 / 179 | MERGEABLE | **未実行** | なし（Draft） |
| #183 | 混合 X regime a | `experiment/k-selection-exp2-generalization-20261125`（#184） | `bb7c5b2` | 5,462 / 0 / 42 | MERGEABLE | 11-30 の run：syntax・self-test success、**registry-links failure**（既知の 6 件） | なし（Draft） |
| #185 | 監査・Laplace v2 | `experiment/mixedx-kexp2-regime-a-20261201`（#183） | `177731c` | 45,412 / 0 / 84 | MERGEABLE | **未実行** | なし（Draft） |
| #186 | 実験 G | `audit/laplace-v2-design-20261202`（#185） | `4fc4480` | 16,600 / 0 / 48 | MERGEABLE | **未実行** | なし（Draft） |
| #187 | 統合レポート初版 | `experiment/k-confirmation-g-design-20261202`（#186） | `2e51b68` | 2,100 / 3 / 28 | MERGEABLE | **未実行** | なし（Draft） |
| #188 | registry-links の前方訂正 | `docs/k-selection-synthesis-20261203`（#187） | `985aa27` | 185 / 1 / 3 | MERGEABLE | success（3 job） | なし（Draft） |
| #189 | 実験 H | `maintenance/ci-registry-links-20261203`（#188） | `76fd8a7` | 10,253 / 0 / 57 | MERGEABLE | success（3 job） | なし（Draft） |
| #190 | 統合改訂版・本監査 | `experiment/k-nd-sensitivity-H-20261203`（#189） | 本 PR の最新 commit | — | MERGEABLE | success（`ead65da`。以後の push で再実行） | なし（Draft） |

- 削除のある PR：#187 の 3 行は、依頼に基づく G の 06 報告書の文言の訂正（「仮説を棄却」→「帰無仮説を棄却」）。#188 の 1 行は validator の self-test の期待値 1 か所。凍結済み成果物の削除はない（§3）。
- **`mergeStateStatus` が CLEAN でも検証済みではない。** このリポジトリ（private、無料プラン）では branch protection・ruleset が使えない（API が 403「Upgrade to GitHub Pro」）。必須のチェックが設定できないので、CI 未実行・CI 失敗の PR も GitHub 上ではマージできてしまう。**#184〜#187 は CI 未実行、#183 は CI 失敗、全 PR がレビュー未完了（Draft）であり、いずれも検証済みとして扱わない。**

### 1.1 GitHub のネイティブなスタック機能・マージキュー

- `gh` 2.100.0 に stack 系のコマンドはない（`gh help` で確認）。
- マージキューは ruleset（branch protection）が前提で、このリポジトリでは ruleset の API が使えない（403）。**一括マージの機能は、このリポジトリの現在のプランでは使えないと判断した**。GitHub の Web 画面に別の stack 機能が表示される場合は、その要件（必須チェック・レビュー・マージ方式）を研究者が画面で確認してから使うこと。agent は確認できていない。
- リポジトリの設定：merge commit・squash・rebase のすべて許可、`delete_branch_on_merge = false`、auto-merge 無効。

## 2. CI 未実行（#184〜#187）

- 再確認（01:30 UTC 頃）：4 PR とも check・run は 0 件。2026-12-03 に作られた run は #188〜#190 の branch だけ。
- 原因：4 PR は GitHub Actions の障害（incident `121bhnw0ptrb`、12-02 16:26〜20:51 UTC）の間に作成され、`pull_request` イベントから run が作られなかった。障害後もイベントは再送されていない。
- 正規の再実行方法の確認：
  - workflow に `workflow_dispatch` がない → 手動実行はできない。
  - 「Re-run」は既存の run が必要 → run がないので使えない。
  - check suite の再要求は既存の check suite が必要（作成は GitHub App の権限が必要）→ 使えない。
  - 残る方法は、`pull_request` の既定のイベント（opened・synchronize・reopened）を起こすこと：**close → reopen**、または新しい commit の push。新しい commit は、記録に引用している head の SHA（`4fc4480` など）を変えるので勧めない。
- agent による close → reopen は権限の設定で拒否された。**再試行による回避はしていない。**

### 2.1 研究者が行う手順

1. 影響の確認：4 PR ともレビュー 0・コメント 0。close → reopen は git の内容を変えない。Draft と base は保たれる（reopen 後に下の確認で検証する）。タイムラインに closed / reopened が記録され、購読者（本人）に通知が届く。
2. 実行（1 PR ずつ）：

```
gh pr close 184 && gh pr reopen 184
gh pr view 184 --json state,isDraft,baseRefName,headRefOid --jq '[.state,.isDraft,.baseRefName,.headRefOid]'
#   期待：["OPEN", true, "main", "9d12dc4…"]
```

   185・186・187 も同じ（期待する base と head は §1 の表）。

3. CI の確認：`gh pr checks 184`（数分後）。
4. 期待される結果：syntax・validator-self-test は success。registry-links は、その PR の範囲にある既知の不備（§4 の 6 件のうち、その branch に含まれるもの）で failure の見込み。**既知の 6 件以外の TRUE_BROKEN が出た場合や、syntax・self-test が失敗した場合は、マージを止める。**
5. CI の結果が出るまで、4 PR をマージ可能と判断しない。

## 3. 凍結ファイルのハッシュと改行コード

### 3.1 照合の方法（明記）

`verify_frozen_manifests_20261203.py` は、git の object（作業ツリーではない）から、SHA256SUMS・FROZEN_SHA256 の全エントリを次のどれかに分類する。**どれにも当たらない場合は不一致として扱い、改行の違いを無条件に同一とはみなさない。**

| 分類 | 判定 | 意味 |
|---|---|---|
| BLOB_EXACT | sha256(git の blob) = 記録値 | git に保存されたバイト列そのものが、ハッシュの対象 |
| CRLF_FORM | blob に `\r` がなく、sha256(blob の `\n` を `\r\n` に置換) = 記録値 | 記録値は Windows の作業ツリー（core.autocrlf = true で CRLF に変換された形）で計算された。blob に `\r` がないので変換は一対一で、**違いは改行コードだけ** |
| GZ_CONTENT | パスが git になく、`<パス>.gz` が git にあり、sha256(gunzip(.gz の blob)) = 記録値 | 記録されたファイルのバイト列が、commit 済みの .gz の中に完全に保存されている |

### 3.2 結果

| ref（PR の head） | BLOB_EXACT | CRLF_FORM | GZ_CONTENT | 不一致・欠落 |
|---|---|---|---|---|
| #184・#183 | （manifest なし） | — | — | — |
| #185 `177731c` | 11 | 2 | 1 | 0 |
| #186 `4fc4480` | 31 | 3 | 1 | 0 |
| #187 `2e51b68` | 49 | 3 | 1 | 0 |
| #188 `985aa27` | 49 | 3 | 1 | 0 |
| #189 `76fd8a7` | 89 | 5 | 1 | 0 |
| #190 | 131 | 5 | 1 | 0 |

- **CRLF_FORM の 5 ファイル**：`protocol_v2_FROZEN.json`・`03_preregistration_protocol_DRAFT.md`（Laplace v2 r3）、`protocol_G_FROZEN.json`、`protocol_H_FROZEN.json`・`protocol_H_FROZEN_r1.1.json`。いずれも `reports/` の下で `.gitattributes` の指定がなく（text: unspecified）、git は LF で保存し、Windows では CRLF で checkout される。
- **Windows の作業ツリーと git の比較**（manifest に載っている 117 ファイル）：IDENTICAL 112、EOL_ONLY 5（上の 5 ファイル。作業ツリーの `\r\n` を `\n` にすると blob と完全に一致し、単独の `\r` はない）、DIFFERENT 0。**改行コード以外の違いはない。**
- **凍結時の SHA-256 の対象**：protocol は runner が `Path(protocol).read_bytes()` を直接ハッシュしており、凍結時の Windows の作業ツリーのバイト列（CRLF）が対象。結果ファイル（CSV・JSON・PNG 等）は `-text` 属性の下にあり、git の blob と同じバイト列（BLOB_EXACT）。
- **.gz の検証**：`laplace_v2_main_20261202/run/state_results.jsonl` は git になく、manifest には「`.gz` の中身」として記録されている。同一と判定しているのは、**commit 済みの `.gz` を展開したバイト列の SHA-256 が、記録値と一致すること**（展開後のバイト列は CRLF を含み、変換なしで一致）。`.gz` 自体の SHA-256 も別のエントリとして BLOB_EXACT で一致。

### 3.3 コードのハッシュ（protocol の中の `code_sha256`）

| protocol | 照合の方式 | git の blob に対する分類 |
|---|---|---|
| Laplace v2 r3 | 作業ツリーの生のバイト列 | 13 ファイル中 CRLF_FORM 9、LF 4 |
| 実験 G | 作業ツリーの生のバイト列（＋ r3 の照合） | 23 ファイル中 CRLF_FORM 20、LF 3 |
| 実験 H r1.1 | 改行を LF に正規化したバイト列（＋ G 経由で r3 の照合） | 23 ファイル中 LF 一致 22、**不一致 1** |

- r3・G の記録値は、凍結時の作業ツリーで、ファイルごとに改行が混在した状態（git から checkout されたファイルは CRLF、agent が書いてまだ checkout されていないファイルは LF）で計算された。
- **H の不一致 1 件**：`tools/research_audit/audit_k_nd_h_independent.py`。H の本実験の後、監査の 1 回目の C9 の失敗を受けて、監査ツールに BLAS のスレッド数の固定を加えた（commit `c1a3c94`）。**このファイルは H の protocol r1.1 の凍結コードに含まれていた。** 凍結時の版は `86bdcdc` にあり、その SHA-256 は記録値と一致する。本実験・解析・生成器のコードは凍結時と同一。影響：HEAD で `run_k_nd_h.py` の preflight・run を実行すると、protocol の照合で拒否される（安全側に止まる）。本実験の結果・監査の結果には影響しない。**監査ツールの修正の記録としては正しいが、凍結コードの変更であることを本書で明記する。**

### 3.4 Linux で同じ監査を行う手順

1. clone（Linux の既定は改行を変換しない）。
2. 凍結ファイルの照合：`python tools/research_audit/verify_frozen_manifests_20261203.py --refs HEAD --out /tmp/verify.json`（git の object を読むので、OS・改行の設定によらず同じ結果になる）。分類ごとの件数が §3.2 と一致すること。
3. 結果の再計算（G・H の選択・図表）：`python tools/research_audit/k_selection_synthesis_v2_figs_20261203.py --out /tmp/figs`。結果ファイルは `-text` で同じバイト列なので、選択は同じになる。
4. runner の再実行（G・H の fit を再現する場合だけ）：Linux の checkout では、protocol の SHA-256（CRLF の値）と r3・G のコードの照合（CRLF_FORM のファイル）が一致せず、runner は**実行を拒否する**。再現するには、使い捨ての worktree で、`frozen_manifest_verification.json` と §3.3 で CRLF_FORM と分類されたファイルだけを CRLF に変換し、SHA-256 が記録値と一致することを確かめてから実行する（変換したファイルは commit しない）。H は `86bdcdc` を checkout して実行する（監査ツールの不一致を避ける）。

### 3.5 既存の数値実験の再現性への影響

- **数値への影響はない**と判断する：Python はソースを読むときに改行を正規化する（文字列リテラルを含む）ので、`\r\n` と `\n` で計算は変わらない。結果ファイルは `-text` で全環境で同じバイト列。データの生成は seed と凍結した設定だけで決まる（H の 50 データは本監査で再生成し、記録と一致、`signal_check/`）。
- **影響があるのは provenance のゲートだけ**：新しい checkout（Linux、または Windows の新しい worktree）で runner が凍結の照合に失敗し、実行を拒否する。これは誤った結果を出す方向ではなく、止まる方向の問題。実際に、H と本改訂版の Windows の新しい worktree では `laplace_v2_main_core.py`（r3 では LF で記録）が CRLF で checkout されて照合が失敗し、そのファイルだけ LF で checkout し直して解消した（内容は同一）。
- 今後の規約の案（実施していない）：凍結時のハッシュを「LF に正規化したバイト列」で記録し、protocol・コードに `.gitattributes` で改行を固定する。既存の記録値は変えない。

## 4. registry-links（#188）の監査

`audit_registry_links_fix_20261203.py`：**PASS**（R1〜R5）。

| 項目 | 結果 |
|---|---|
| R1 元のリンク | 6 件とも registry に元の表記のまま残っており、表記どおりではどれも解決しない。**元のリンクは依然として誤っている** |
| R2 訂正表の参照先 | 6 件とも、その行の実験ディレクトリの下の git 管理のファイルに解決：図 3・4・3・2・6 枚、`main/states/` は状態ファイル 8,000 件の SHA-256 manifest（`states_sha256_manifest.csv`、状態ファイル自体は git 外） |
| R3 例外の範囲 | #188 で追加された waiver は 6 件だけ（削除 0）。validator は 6 つの (文書, 表記) の組を KNOWN_NOTATION_DEFECT とし（元の行と訂正表の引用の 2 か所ずつ）、TRUE_BROKEN 0。ほかの KNOWN_NOTATION_DEFECT は既存の 1 組だけ |
| R4 新しいリンク切れの検出 | 一時ファイル（監査後に削除）で、存在しないパスは TRUE_BROKEN と判定。waiver の表記を別の文書に書くと TRUE_BROKEN（waiver は文書と表記の完全一致でだけ働く） |
| R5 科学的記録の不変 | #188 の差分は registry の追記 13 行（削除 0）、validator、CI の記録の 3 ファイルだけ。`expfam/results/` の変更なし |

- **状態の区別**：これは「**修正済み**」ではなく、「**既知の表記の不備として、訂正先が実在する間だけ例外として扱っている**」状態。registry は追記のみなので、元の行は直せない。
- 限界：waiver は (EXPERIMENT_REGISTRY.md, 表記) の完全一致なので、将来 registry に同じ誤った表記をもう一度書くと検出されない。validator の self-test は、訂正先が消えたときに waiver が外れることを検査している（既存の仕組み）。

## 5. 統合（マージ）計画：下位から順に（研究者が実行。agent はマージしない）

### 5.1 共通の方針

- **マージ方式は「Create a merge commit」**：squash・rebase は新しい commit を作るので、記録に引用している commit の SHA（`4fc4480`・`86bdcdc`・`c1a3c94` など）が main の履歴から辿れなくなる。merge commit なら全 SHA が main に残る。
- `delete_branch_on_merge` は false。マージ後に head の branch を削除すると、GitHub はその branch を base にしていた次の PR の base を自動で変更する仕様がある（画面で確認すること）。削除しない場合は `gh pr edit <次の PR> --base main` で base を変える。
- **base を変えても CI は自動で再実行されない**（`edited` は対象のイベントに入っていない）。base を変えたら §2.1 の close → reopen で CI を起動し直し、新しい base での結果を確認する。
- 各 PR は Draft を解除する前に、研究者が差分を読む（本人のレビュー）。

### 5.2 各段階のゲート（すべて満たすまでマージしない）

1. 現在の head と現在の base で CI が実行されている。
2. syntax・validator-self-test が success。registry-links は success、または failure の内容が §4 の既知の 6 件のうちその branch に含まれるものだけ（ログの TRUE_BROKEN の一覧で確認）。
3. `verify_frozen_manifests_20261203.py --refs <head>` が PASS（不一致・欠落 0）。
4. 差分が §1 の表のファイル数・削除行と一致し、想定外の変更がない。
5. 研究者が内容を確認した。

### 5.3 順序

| 段階 | 操作 | 注意 |
|---|---|---|
| 1 | #184 を main へ | CI 未実行 → §2.1 で起動。registry-links は既知の不備（K-exp2 の行の 5 件）で failure の見込み。**既知の不備を含んだまま main に入ることを研究者が受け入れるかを判断する**（受け入れない場合は §5.4） |
| 2 | #183 の base を main に → CI 起動 → main へ | 11-30 の run は古い base での結果なので使わない |
| 3 | #185 → #186 → #187 の順に同じ | #186 は G、#187 は統合初版 |
| 4 | #188 を main へ | ここで registry-links の既知の不備が例外扱いになり、main の CI（push）が通る見込み |
| 5 | #189 → #190 | |

### 5.4 既知の不備を main に一時的にも入れたくない場合

- 上から順に base へ取り込む（#190 → #189 → #188 → #187 → … → #184）と、registry 修正が各 branch に入ってから最後に #184 が main に入る。各段階で CI を起動し直す必要がある。
- どちらの順序でも、マージ前のゲート（§5.2）は同じ。
