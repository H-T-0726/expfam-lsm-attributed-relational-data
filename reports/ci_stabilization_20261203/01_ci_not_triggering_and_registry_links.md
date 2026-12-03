# CI が起動しない原因と registry-links の修正（2026-12-03）

- 対象：Draft PR #183〜#188、workflow `.github/workflows/light-checks.yml`（"Light checks"、id 339087248）。
- 種類：調査と最小限の修正。main へのマージ・force push・既存の履歴の書き換え・外部サービスの設定変更はしていない。

## 1. CI が起動しない原因（A1）

### 1.1 確認した事実（FACT、2026-12-02 18:08 UTC 時点）

| 確認項目 | 結果 | 根拠 |
|---|---|---|
| `pull_request` の branches 指定 | **なし**（全ての base で起動する）。`push` は main だけ | workflow の `on:` |
| `paths` 指定 | なし | 同上 |
| PR の base と head | #183 → K-exp2、#184 → main、#185 → #183、#186 → #185、#187 → #186、#188 → #187。いずれも MERGEABLE（#183 は CI 失敗で UNSTABLE、他は CLEAN） | `gh pr view` |
| Draft の扱い | workflow に Draft を除外する条件はない。過去の Draft PR（#177〜#183）では起動している | 過去の run 一覧 |
| workflow ファイルの存在 | 全 head（9d12dc4・bb7c5b2・177731c・4fc4480・2e51b68）と main に同じ blob（最終変更 `62fd35e`） | `git ls-tree` |
| PR 作成時の認証 | `gh` CLI のユーザー OAuth トークン（scopes: repo, workflow, read:org, gist）。GITHUB_TOKEN による作成ではないので、イベントの抑制は起きない | `gh auth status` |
| Actions の権限 | enabled、allowed_actions = all、default_workflow_permissions = read | `GET /actions/permissions` |
| workflow の状態 | active | `gh workflow list` |
| run の作成 | 全 253 run のうち最新は **2026-11-30 22:18:09 UTC**（#183 の作成時）。#184〜#187（12-02 17:16 UTC 作成）・#188（17:51 UTC 作成）では **run も check suite も作られていない**（10 分間待って 0） | `GET /actions/runs`、`GET /commits/{sha}/check-suites` |
| 11-30 22:18 から 12-02 16:26 までの PR イベント | なし（リポジトリのイベント一覧で最後の PullRequestEvent は #183） | `GET /events` |
| 課金（Actions の利用時間） | **確認できなかった**（API に `user` scope が必要。scope の変更は外部設定の変更にあたるので行っていない） | — |

### 1.2 原因（根拠付き）

**GitHub 側の障害**：githubstatus.com に "Incident with Webhooks and Actions"（incident `121bhnw0ptrb`）が掲載されている。

- 2026-12-02 16:26 UTC 開始。Actions は Major Outage、Webhooks・Pull Requests は Degraded Performance。
- 17:02 UTC の更新で「一部の Actions の workflow run が遅延する、または開始しない」。17:38 UTC に修正を展開中。取得時点では未解決。
- PR #184〜#188 は、すべてこの障害の開始後に作成された。リポジトリ側の設定（branches・paths・Draft・権限・workflow の状態）に、起動を妨げる要因は見つからなかった。

**判断**：run も check suite も作られていないこと、時刻の一致、リポジトリ側の設定に問題がないことから、障害によって `pull_request` イベントから workflow run が作られなかった可能性が最も高い（INTERPRETATION）。課金による停止は否定できていないが、課金の場合は通常、run は作られて失敗として記録されるので、run がないことと合わない。

**対処**：リポジトリ側の修正は不要。障害の解消後に、PR へ新しい commit を push する（synchronize イベント）か、研究者が Actions 画面から再実行する。

## 2. registry-links の失敗（A2）

- 原因：K-exp2 の registry 行（`k_exp2_generalization_20261125`〜`k_exp2_mixedx_regime_a_20261201`）の「図」列などにある、実験ディレクトリからの相対パス 6 件。表のセルに基点がないので、validator が TRUE_BROKEN と判定していた。#183 以降のすべての PR に共通する既存の問題。
- 元の成果物の確認：
  - 図 5 件：すべて git 管理下に実在する（3・4・3・2・6 件）。**相対パスの書き方の問題だけ。**
  - `main/states/`：K-exp2 の状態ファイル（.npz、132 MB）で、元の行に「git 外」と明記されている。repo にはなく、SHA-256 の manifest（`main/states_sha256_manifest.csv`）だけが git 管理下にある。
- 修正（PR #188、`maintenance/ci-registry-links-20261203`）：
  - registry の既存行は書き換えず、前方訂正の節を末尾に追記。
  - validator の既存の仕組み `KNOWN_NOTATION_DEFECTS` に、(文書, 元の表記) の完全一致で 6 件を登録。訂正先が実在する間だけ非ブロッキング。
  - `main/states/` は、ディレクトリが設計上 LOCAL_ONLY_ARTIFACT に登録できないので、訂正先を manifest にした。状態ファイルが存在するとは主張しない。
  - self-test の 1 か所：訂正先が 1 ファイルの場合は EXISTS_LITERAL を要求するようにした。
  - 存在しない図の作成や空ファイルの追加はしていない。
- 置き場所：スタックの最上部（#187 の上）。下の branch に置くと、上の各 PR が registry の末尾に追記した行と衝突するため。
- ローカルでの確認：syntax OK、validator-self-test 300/300、registry-links TRUE_BROKEN 0（修正前 6）。

## 3. CI の状態（A3）

- GitHub 上の CI は、#184〜#188 で**一度も実行されていない**（障害のため）。ローカルの同じコマンドの結果は §2 のとおりだが、**GitHub の CI が PASS したわけではない。**
- #183 の既存の run（11-30）は registry-links が失敗、syntax・validator-self-test は成功。
- 最新の状況は、本書の後の追記または最終報告に記録する。

## 4. 追記：GitHub 上の CI の結果（2026-12-02 19:24 UTC 時点、FACT）

| PR | head | run | 結果 |
|---|---|---|---|
| #188 | `fdb9c92` | 46936183863（18:10:27Z 作成、障害中に遅れて起動） | **success**（syntax・validator-self-test・registry-links の 3 job） |
| #188 | `89f95b3` | 18:29:06Z 作成 | **success** |
| #184〜#187 | `9d12dc4`・`177731c`・`4fc4480`・`2e51b68` | なし（check も 0 件） | **未実行**（PASS ではない） |

- githubstatus.com の incident `121bhnw0ptrb` は 19:24 UTC 時点で monitoring（復旧の監視中）。障害中に失われた `pull_request` イベントは、GitHub 側で再送されていない。
- workflow に `workflow_dispatch` はなく、run のない PR は Actions 画面から再実行できない。**再起動の方法**（研究者が実行）：PR を一度 close して reopen する（`reopened` イベント）、または各 branch に新しい commit を push する。agent は PR の close と、内容を変える push を行っていない。
- #183〜#187 は、再起動しても registry-links は既存の 6 件で失敗する見込み（INTERPRETATION）。#188 を下へ順にマージした後で、各 PR の CI が通る。

## 5. 追記：障害の解消後（2026-12-03 00:10 UTC 時点、FACT）

- incident `121bhnw0ptrb` は 2026-12-02 20:51 UTC に resolved。
- 障害の解消後に作成した Draft PR #189（実験 H、base #187）では、作成時に run 47000263163 が通常どおり起動した：syntax・validator-self-test は success、registry-links は**既存の 6 件だけ**で failure（#188 を含まないため、予想どおり）。**CI が起動しなかった原因が GitHub 側の障害だったことと整合する。**
- #184〜#187 には、障害の解消後も run・check が作られていない。失われたイベントは再送されない。再起動の方法は §4 のとおり（研究者が実行）。
