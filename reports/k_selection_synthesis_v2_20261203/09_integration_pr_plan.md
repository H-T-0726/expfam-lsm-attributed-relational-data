# main への統合：統合用 PR #191 と統合方法の比較（2026-12-03）

- 統合用 Draft PR：**#191**（`integration/k-selection-stack-20261203` → `main`）。head は #190 の head と同じ commit。新しい commit を含まない（#190 に commit を足したら fast-forward で同じ commit に進める）。
- **main へのマージは行っていない。既存の PR は close していない。** 最終判断は研究者。

## 1. 事前確認（#191 作成時、head `afb6cc8`）

| 項目 | 結果 |
|---|---|
| #190 の head | `afb6cc87169966ec9e3f8a6d723a3c2348b55de4`（GitHub の PR の値と一致） |
| #184〜#189 の head を含むか | 7 つの head（`9d12dc4`・`bb7c5b2`・`177731c`・`4fc4480`・`2e51b68`・`985aa27`・`76fd8a7`）はすべて `afb6cc8` の祖先 |
| #188 の registry 修正 | 含む（`985aa27` が祖先。#189 で merge commit `76fd8a7` により取り込み） |
| main との関係 | main（`1b5030b`）は head の祖先。main 側に新しい commit なし → 競合なし |
| main との差分 | 485 ファイル（追加 482・変更 3）、+282,230 / −1 行、51 commit。変更 3 = `.gitattributes`（追記のみ）、`EXPERIMENT_REGISTRY.md`（追記のみ）、`tools/validate_registry_paths.py`（waiver 6 件の追加と self-test の期待値 1 行）。`expfam/src` は新しいファイル 3 つだけ |
| 機密情報 | トークン・鍵・パスワード・メールアドレスのパターンに該当なし。NPZ・`.env`・鍵ファイルなし。最大 11 MB |
| 凍結成果物 | `verify_frozen_manifests_20261203.py --refs afb6cc8`：149 エントリ一致（BLOB_EXACT 143・CRLF_FORM 5・GZ_CONTENT 1）、不一致 0。凍結 protocol 4 ファイルはいずれも凍結の commit 1 つでだけ変更されている |

## 2. #191 の CI（GitHub Actions）

| run | head | event | syntax | validator-self-test | registry-links |
|---|---|---|---|---|---|
| 47016753623 | `afb6cc8` | pull_request | success | success | success |

- `pull_request` の run は、head を main にマージした状態（merge ref）で実行される。**main に統合した後の状態で、3 ジョブが成功した。** registry-links は #188 の例外処理を含む状態での結果で、既存行の誤った表記（6 件）は例外として扱われている（修正済みではない）。
- この CI は統合後の最終状態の検証であり、**#184〜#187 の各 PR の差分を単独で検証したものではない**。

## 3. 統合方法の比較

| 観点 | A：既存の 8 件を下から順にマージ | B：#191 をレビューして 1 回の merge commit |
|---|---|---|
| 科学的成果物の保全 | 最終的な内容は B と同じ。ただし 8 回の操作（base の変更・CI の起動・マージ方式の選択）のどこかで squash・誤った base を選ぶと、記録と違う commit が main に入る危険がある | 内容は #190 の head と同じ tree。凍結ファイルの照合を 1 つの head で済ませた |
| commit SHA の保持 | merge commit を選べば保持。8 回とも正しい方式を選ぶ必要がある | 1 回の merge commit で 51 commit すべてが main の履歴に入る（SHA は保持） |
| CI で検証される範囲 | 各段階の「main + その PR」。ただし #184〜#187 は CI 未実行で、各段階で close → reopen が必要 | 最終状態「main + 全変更」だけ。途中の状態は main に現れないので検証の必要がない |
| registry-links の既知エラー | **#184〜#187 を main に入れた時点で、main の CI（push）が registry-links で失敗する状態が #188 まで続く** | main に失敗する状態は一度も現れない（#191 の CI で success） |
| レビューのしやすさ | PR ごとに差分が小さい（ただし #184 だけで 193,502 行） | 1 つの PR の差分は大きい（485 ファイル）。ただし既存の 8 PR は open のまま残るので、**PR ごとの差分はそれぞれの PR の画面で読める**。#191 では最終状態と main との差分を確認する |
| GitHub 上の追跡 | 8 PR がそれぞれ merged と表示される | #191 が merged、#184 も自動で merged（head が main に入るため）。#183・#185〜#190 は open のまま残るので、「#191 で統合」と書いて研究者が close する。commit の履歴（各 PR の commit）は main に残る |
| マージ後の後処理 | base の変更 7 回、CI の起動 8 回、merge 8 回 | #183・#185〜#190 の close（7 件、コメント付き）。main の push CI の確認 |
| 操作の回数・誤りの危険 | 多い | 少ない |

### 推奨：**B**（#191 を merge commit で統合）

理由：(1) main に registry-links が失敗する中間状態を作らない、(2) 操作が 1 回で、squash・誤った base による SHA の喪失の危険が小さい、(3) 最終状態の CI がすでに 3 ジョブとも成功している、(4) PR ごとの差分は既存の PR の画面でレビューできる。A の利点（各 PR が個別に merged と表示される）は追跡の見た目の違いで、commit の履歴は B でも同じく残る。

## 4. B の手順（研究者が実行）

1. #190 に新しい commit がないことを確認し、#191 の head が #190 の head と同じであることを確認：
   ```
   gh pr view 190 --json headRefOid --jq .headRefOid
   gh pr view 191 --json headRefOid --jq .headRefOid
   ```
2. レビュー：既存の各 PR の差分（#184 → … → #190）と、#191 の main との差分を確認。
3. 凍結ファイルの照合（任意の環境）：`python tools/research_audit/verify_frozen_manifests_20261203.py --refs origin/integration/k-selection-stack-20261203 --out verify.json` が PASS。
4. #191 の CI が最新の head で 3 ジョブとも success であることを確認：`gh pr checks 191`。
5. Draft を解除し、**「Create a merge commit」でマージ**（squash・rebase は選ばない）。
6. マージ後：
   - main の push の CI（Light checks）が成功したことを確認。
   - #184 が merged と表示されることを確認。
   - #183・#185・#186・#187・#188・#189・#190 を「#191 で main に統合済み（merge commit `<SHA>`）」とコメントして close。
   - branch は少なくとも当面は削除しない（PR の画面から commit を辿れるように）。
7. マージしない場合は、#191 を Draft のまま置いておけばよい（既存の PR に影響しない）。

## 5. マージ前に残る課題

| 課題 | 重要度 | B での扱い |
|---|---|---|
| 研究者のレビュー（全 PR が Draft・レビュー 0） | 高 | 必須。#191 のマージ前に行う |
| #184〜#187 の CI 未実行 | 中（B では統合後の状態を #191 で検証済み） | B では必須ではない。各 PR を単独でも確認したい場合は close → reopen で起動（`08` §4.2） |
| registry の誤った表記 6 件（例外処理） | 低 | 記録として残る。重複トークンの改善案は別 PR |
| Linux の新規 checkout で runner が起動しない | 中（再現性） | 制限事項として記録済み。復元手順あり |
| H の監査ツールの凍結版と修正版の違い | 中（記録の整合性） | 記録済み（`08` §1）。再実行は `86bdcdc` |
