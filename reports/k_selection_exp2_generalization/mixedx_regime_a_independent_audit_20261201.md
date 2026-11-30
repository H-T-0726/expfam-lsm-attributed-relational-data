# 混合分布 X・regime a の K 選択実験：独立監査の記録（2026-12-01）

- 監査者：subagent `research-auditor`。読み取り専用（Read・Grep・Glob のみ）で、実験を実行したセッションとは別のコンテキストで実施した。
- 対象：branch `experiment/mixedx-kexp2-regime-a-20261201` の作業ツリー（protocol 凍結 commit `d07f147`、本実験 run、解析、独立集計、結果レポート、README、registry 行）。
- 監査者はファイルを変更していない。git 履歴の確認は監査者のツールではできないため、§2 で親セッションが実行して記録した。
- P = `expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_regime_a_20261201`。

## 総合判定：**PASS（warnings あり、BLOCKER 0）**

監査者の判定は「PASS with warnings」だった。WARNING 3 件はすべて、結果の commit の前に文書を修正して解消した（§3）。

## 1. 項目別の判定

| # | 項目 | 判定 | 根拠ファイル |
|---|---|---|---|
| 1 | regime a の条件（f_scale = √(d/6)、w = 1.0、protocol_v2 の a-K の w0、Σ_X 0.1、G5/B5/P5、Bernoulli Y、n = 150、d = 15） | PASS | `P/protocol/protocol.json` L12-51、`k_exp2_generalization_20261125/protocol_v2/protocol.json` L51・61・71、`run_k_exp2_mixedx_regime_a.py` L100-114、`k_exp2_design.py` L90-104、`P/run/per_fit.csv`（600 行）、`P/tech_check/tech_check.json` L36-66 |
| 2 | seed の規則が regime b と同一。pilot の seed は重ならない。Z・Q は共有、Bernoulli/Poisson X と Y は非共有 | PASS | runner L105-106・131-132、`P/pilot/per_fit.csv`、`P/tech_check/tech_check.json` L88-96、`data_generator_canonical_mixed.py` L178-221 |
| 3 | 推定に真の Z・F・K_TRUE を渡していない。consistent・fail_fast・L = 10・10 反復 | PASS | runner L157-161、`em_runner.py` L102、`per_fit.csv` の retry_count・replacement_count |
| 4 | 本実験の前に protocol を凍結。事後に code を変えていない | PASS | `P/protocol/protocol.json`（frozen_at 04:50:59）、`P/run/run_events.jsonl`（start 04:51:11、HEAD d07f147）、`P/run/runinfo.json`、runner L615-618、§2 の git 確認 |
| 5 | 600 fit・全組合せ・retry 0。C_Q の p 式。C_Lap の設定。max_iter 400 は NOT_STATIONARY の 2 評価にだけ 1 回 | PASS | `P/analysis/checks.json`、`P/independent_tally/tally_checks.json`、`run_k_exp2_clap_comparison.py` L89-92、runner L204-210、`per_fit.csv` の lap400 列 |
| 6 | 選択規則。INCOMPLETE を補完しない。分母 10 | PASS | `run_k_exp2_mixedx_highk.py` L569-661、`P/analysis/selected_k_stats_a_and_b.csv`、`summary_by_cell.csv`、`selection_by_dataset.csv`、`figF_outcome_breakdown.png` |
| 7 | a/b を (K_TRUE, rep) で対応させている。regime b の artifact は変わっていない | PASS | runner L642-660、`tally_checks.json`（paired_*、b_*_sha256_unchanged）、`mixedx_highk_20261126/run/runinfo.json` L3、§2 の git 確認 |
| 8 | 文書の数値と表現 | PASS（WARNING 3 件 → 修正済み） | 結果レポート、README、`P/analysis/adjacent_gaps.csv` ほか |
| 9 | 図：日本語のラベル。図 A は横軸 K_TRUE・縦軸 選択 K・y = x の線 | PASS（DIAGNOSTIC あり） | `P/analysis/figA_regime_a_CQ_vs_CLap.png`、`figB_*`、`figC_*`、`figF_*` |
| 10 | EXPERIMENT_REGISTRY.md は追記だけ | PASS | §2 の git 確認（`+` 1 行、`-` 0 行） |

監査者が一次 CSV と照合し一致を確認した数値：
- 主表と CI
- McNemar の p（0.125・0.00195・0.6875）
- NOT_STATIONARY の値
- Y の密度、Poisson X の最大値
- 初期値間の一致 30/30・28/28
- regime b の参照値

## 2. 親セッションが git で確認した結果（監査者が UNVERIFIED とした項目）

| 確認 | 結果 |
|---|---|
| commit の順序 | `79186ea`（04:25:40、runner と tech check）→ `d07f147`（04:51:00、凍結）→ 本実験の開始 04:51:11 |
| `d07f147` の中身 | pilot/・protocol/（protocol.json、manifest.csv）・事前登録 MD・tally スクリプトだけで、run/ は含まない |
| code の不変性 | `git diff 79186ea d07f147 -- tools/ expfam/src/` は tally スクリプトの追加だけで、runner と model は変わっていない。`git diff d07f147 -- tools/ expfam/src/` は空 |
| tech check の code | tech check は `9d12dc4` の上で、未 commit の runner で 04:25:21 に実行した。runner は 04:25:40 の `79186ea` で commit された。tech check の時点の runner の SHA-256 は記録していない（DIAGNOSTIC D4、残る） |
| regime b | `git diff --name-only 9d12dc4` に `mixedx_highk_20261126/` は含まれない（0 件） |
| registry | `git diff 9d12dc4 -- EXPERIMENT_REGISTRY.md` は `+` 1 行、`-` 0 行 |
| protocol.json の SHA-256 | 作業ファイル（CRLF）は `df45ff94…1797` で、runinfo・凍結 commit のメッセージと一致する。git の blob は LF に正規化されていて `971a810a…` になる。改行を正規化すると内容は一致する（`git diff d07f147 -- protocol.json` は空） |
| AF9 | AF9 の結果 commit `c62a90a` は 04:40:35 で、本実験の開始より前。AF9 の worktree には未 commit の変更がない。Draft PR #182 は OPEN |

## 3. 指摘と対応

| ID | 重要度 | 指摘 | 対応 |
|---|---|---|---|
| W1 | WARNING | 「最も小さい差は C_Q の 108.3」が、表全体での最小（C_Lap の +1 側 53.1）と食い違う | 修正。「C_Q の中で最小」と限定し、両基準を通した最小 53.1 を追記した |
| W2 | WARNING | 「regime b の信号配分の方が整合的」が、単一要因への帰属に近い | 修正。OBSERVED（データ対で regime a では過小選択が起きなかった）と、「混合 X であることだけでは生じなかった」に限った。原因の帰属は UNRESOLVED とした |
| W3 | WARNING | 参照先の監査ファイルが存在しない | 本書を作成した |
| D1 | DIAGNOSTIC | 「184〜428」の上端は 427.46 | 「184〜427」に修正 |
| D2 | DIAGNOSTIC | 「K に関係なく … 0.5K/3」は文として矛盾する | 「1 方向あたりの信号は K によらず一定」と書き直した |
| D3 | DIAGNOSTIC | AF9 のプロセスが終わったことを示す artifact がない | 結果 commit の時刻（§2）を記載した。プロセスの確認は作業セッションでの確認であり、artifact がないことを明記した |
| D4 | DIAGNOSTIC | tech check は runner の commit 前に実行され、code の SHA-256 が記録されていない | 未対応（記録として残す）。pilot 以降は `79186ea` の code と同じであることを git で確認した |
| D5 | DIAGNOSTIC | 独立集計の独立性は部分的（evaluator・生成器を import）。git の確認範囲は `d07f147` まで | 記録として残す。結果 commit の範囲は §2 の git 確認で補った |
| D6 | DIAGNOSTIC | `states_sha256_manifest.csv` は commit されたスクリプトで作っていない | 作成時に `per_fit.csv` と照合した結果（pilot 80/80、本実験 600/600 が一致）を README に記録した。監査者も 4 件を抜き取って一致を確認した |
| D7 | DIAGNOSTIC | 図 A〜C の注記が右端で切れている。±0.12 の横ずれで、y = x から外れて見える | 凍結した runner は変えない。注記の全文と読み方の注意を結果レポート §10 に記載した。図を単独で使う場合は、別スクリプトで作図し直す（研究者が判断） |
| D8 | DIAGNOSTIC | 図 F の題の「母数10」（意味は分母 10）。x ラベルの「K=5」が K_TRUE か候補 K か紛らわしい。凡例が棒に重なる | D7 と同じ扱い |
