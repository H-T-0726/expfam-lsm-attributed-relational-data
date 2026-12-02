# 02 GitHub の統合方針と EXPERIMENT_REGISTRY への登録案（2026-12-02、提案のみ）

push・PR の作成・registry への追記・マージは**行っていない**。以下は研究者が判断するための案である。

## 1. 現状の依存関係（FACT、2026-12-02 の `git fetch` 後）

```
origin/main 1b5030b
 └ experiment/k-selection-exp2-generalization-20261125  9d12dc4  (push 済み、main より 17 commit 先、PR なし)
    ├ experiment/misspec-k-p0-2-impl-20261130           (Draft PR #181 → kexp2)
    └ experiment/mixedx-kexp2-regime-a-20261201         bb7c5b2  (push 済み、Draft PR #183 → kexp2)
       └ audit/k-selection-completion-audit-20261201    4c81c05  (local のみ、1 commit)
          └ audit/laplace-v2-design-20261202            177731c  (local のみ、9 commit：v2 の設計・実装・pilot・凍結・本評価)
             └ experiment/k-confirmation-g-design-20261202     (local のみ：本設計)
```

- K-exp2 の branch は main に統合されておらず、PR もない。#181・#183 はこの branch を base にしている。
- v2 の成果（`177731c`）は #183（混合 X regime a）の結果を前提にしている（混合 X a の状態を評価対象に含む）。
- 凍結済みの成果物（K-exp2 protocol `14757d4a…`、混合 X a protocol `df45ff94…`、v2 protocol `268f83dc…`、各一次結果）は、どの案でも変更しない。

## 2. Draft PR の構成とマージ順序（提案）

| 順 | PR | head → base | 内容 | 状態 |
|---|---|---|---|---|
| 1 | 新規 Draft | `experiment/k-selection-exp2-generalization-20261125` → `main` | K-exp2（8,000 fit）、収束感度、C_Lap v1 比較、追跡 A/B、混合 X b | 作成が必要 |
| 2 | #183（既存） | `experiment/mixedx-kexp2-regime-a-20261201` → K-exp2 | 混合 X regime a | そのまま |
| 3 | 新規 Draft | `audit/laplace-v2-design-20261202` → `experiment/mixedx-kexp2-regime-a-20261201` | 12-01 監査（`4c81c05`）＋ v2 の設計・実装・pilot・凍結・本評価。**v1 を置き換えない。v2 は独立した評価器の実験** | push と作成が必要 |
| 4 | 新規 Draft（任意） | `experiment/k-confirmation-g-design-20261202` → `audit/laplace-v2-design-20261202` | 実験 G の設計（実行なし） | 研究者の判断後 |

- 12-01 監査は 1 commit なので、独立した PR にせず 3 に含める案を推奨する（PR の数を減らせ、レビューの順序も自然になる）。
- マージは研究者自身が下から順に行う（1 → 2 → 3 → 4）。下の PR がマージされて branch が削除されると、GitHub は上の PR の base を自動で付け替える。削除しない場合は、研究者が base を `main` に変更する。
- PR の本文には次を明記する：「Review only / Do not merge（研究者が判断するまで）」、lineage E の prototype であって本文採用は未決定、C_Q は Schwarz BIC ではない、C_Lap は厳密な周辺尤度ではない、v1 が公式記録。

## 3. 安全な push・PR 作成の手順（研究者の承認後に実行する）

```
# 0. 状態の確認（各 worktree で）
git status --porcelain                      # 空であること
git log --oneline origin/experiment/mixedx-kexp2-regime-a-20261201..audit/laplace-v2-design-20261202
                                            # 10 commit（4c81c05 と v2 の 9 commit）だけであること
git ls-files -s | awk '{print $4}' | xargs -I{} stat -c "%s {}" {} | sort -n | tail -3
                                            # 最大 9.9 MB（per_state.csv）。100 MB 未満
# 1. 通常の push（force なし）
git push -u origin audit/laplace-v2-design-20261202
# 2. Draft PR
gh pr create --draft --base experiment/mixedx-kexp2-regime-a-20261201 \
  --head audit/laplace-v2-design-20261202 --title "audit: K-selection audit + Laplace evaluator v2 (frozen r3, 7,800 states) — review only" \
  --body-file <本文>
# 3. K-exp2 → main の Draft PR（PR 1）も同様に作成
```

- 確認済み：NPZ（状態ファイル）は repo の外にあり、commit されていない。秘密情報を含むファイルはない。`.gitattributes` に、v2 の結果ディレクトリの改行を変換しない設定（`-text`）を 1 行追加している（SHA-256 の一致を保つため）。
- force push・履歴の書き換え・main への直接の変更・マージは、agent は行わない。

## 4. EXPERIMENT_REGISTRY への登録案（未追記）

追記先：`audit/laplace-v2-design-20261202` の `EXPERIMENT_REGISTRY.md` の末尾に、新しい節として追記する（既存の行は変更しない）。

```
## 追記：Laplace 評価器 v2 の本評価（K-exp2 の保存済み状態、2026-12-02、lineage E、MCEM 0、append-only）

v1（`k_exp2_clap_comparison_20261126`・混合 X の per_fit の C_Lap）を置き換えない。v2 は別の評価器による独立した事後評価の記録。C_Lap は厳密な周辺尤度ではない。C_Q は Schwarz BIC ではない。**独立な確認ではない**（v2 は同じデータと v1 の失敗の解析から設計した）。

| 実験ID | 内容 | 実装/スクリプト | 結果 | 図 | 状態 | 原稿採用 | 注意 |
|---|---|---|---|---|---|---|---|
| laplace_v2_main_20261202 | K-exp2 main10（系列 O・A・B）・conv40・混合 X a/b の保存済み状態 7,800（一意 7,200）に C_Lap v2（信頼領域 Newton、開始点 Z_last・Z_mean、Φ が最大の OK の峰）を評価。v1 も同時に再計算（公式記録とビット単位で一致）。protocol r3 SHA-256 `268f83dc…a54b`、凍結 commit `a39398d`、記録 commit `177731c`。6 worker、12,338 s | `expfam/src/experimental/laplace_k_criterion_v2.py`、`expfam/src/experimental/trust_region_mode.py`、`tools/research_audit/run_laplace_v2_main.py`、`tools/research_audit/analyze_laplace_v2_main.py`、`tools/research_audit/audit_laplace_v2_main_independent.py` | `expfam/results/k_selection/laplace_v2_main_20261202/`、`reports/laplace_v2_design_20261202/09_main_results.md` | なし | current_support | ✗ | v2 OK 7,800/7,800（v1 の失敗 63 はすべて回復）。選択 exact / under / over / INCOMPLETE：C_Q 339/51/0/0、v1 325/9/0/56、v2 381/9/0/0（一意 351/9/0/0）。v2 による新しい過大選択 0。v1 の方が Φ の高い点を見つけた状態 27。独立監査 PASS |
```

- 状態は `current_support`（探索的な根拠）とし、`confirmatory` にはしない。原稿採用は ✗（Human Gate 未通過）。

## 5. 追記（r2、2026-12-02）：実験 G の registry 登録の方針

- 実験 G は、本実行と独立監査（B1〜B10 が PASS）が完了した後に、正式な記録として `EXPERIMENT_REGISTRY.md` の末尾に 1 行を追記する。設計・実装・pilot の段階では追記しない。
- v2 本評価については、上の §4 の登録案（v1 を置き換えない、独立した事後評価の記録、`current_support`、原稿採用 ✗）を維持する。
- 依存関係は 2026-12-02 に再確認した（`origin/main 1b5030b`、K-exp2 `9d12dc4`、#183 `bb7c5b2` OPEN Draft、変化なし）。G の実装は `experiment/k-confirmation-g-design-20261202` にあり、Draft PR を作る場合の base は `audit/laplace-v2-design-20261202`。
