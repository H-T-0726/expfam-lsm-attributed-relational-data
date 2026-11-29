# 14c 研究記録の最終整理（2026-11-30）

[14 章](14_experiment_conditions_and_reproducibility.md)・[14a 章](14a_critical_records_followup_20261129.md)・[14b 章](14b_records_preservation_and_requalification_20261129.md)への追補です。
14〜14b 章とその CSV は、当時の記録として変更しません。

新しい fit・データ生成・最適化はしていません。既存の結果 CSV・NPZ・runinfo・凍結 protocol も変更していません。
根拠は Git の固定 SHA（`1b5030b`、`bada1d2`、`8a66894`、`7c3040f`）で読みました。

## 0. 結論

- **KI-022 の重要度を「高」に変更しました**（`KNOWN_ISSUES.md` に日付入りで追記。2026-11-29 の「中（暫定）」の記述は残しています）。
  - 評価する状態・BIC の尤度項・NaN 時の処理の 3 つの違いは、どれも一次コードで確認できました。
  - 修論で主張を限定すべき箇所は 17 か所です（§1.3）。
- **14 章の不足台帳の訂正版（v2）を作りました。**
  - v1 の MISSING 296 行のうち 51 行が MISSING でなくなりました。内訳は 14b の訂正が 33 行、今回が 18 行です。
  - 旧版との差分は 1 行ずつ CSV に残しています。
  - スクリプトを実行すれば、旧版の CSV から同じ結果を再生成できます。
- **14b で未確認だった 23 項目**の内訳は次のとおりです。
  - VERIFIED 13
  - DOCUMENTED 5
  - MISSING のまま 5（同じディレクトリにあるだけの別実験の資料が 3、列名が同じだけで意味が違う列が 2）
- **記録品質（全 92 記録）**は、14 章の A 11 / B 64 / C 17 から、**A 14 / B 64 / C 14** になりました。
- **NPZ のバックアップは実施していません**（保管先が未指定）。
  - 669 件の manifest は変更していません。
  - 2026-11-30 に再計算した SHA-256 は 669/669 一致しました。

## 1. KI-022（先行研究モデルとの比較 `A-REPRO`）

### 1.1 再確認した事実

対象のコードは 2 ファイルです。

- `reproduction/src/experiment_compare_with_dual.py`
- `expfam/src/utils_expfam.py`

どちらも `7c3040f` から `1b5030b` まで差分がありません。

| 違い | Baseline（先行研究の再現実装） | Dual-ExpFam | 根拠 |
|---|---|---|---|
| RMSE を評価する状態 | 反復中に完全データ対数尤度が最大だった反復の状態 | 最終反復の最後の E-step サンプル | `experiment_compare_with_dual.py` L.162-201、`utils_expfam.py` L.543 |
| BIC の尤度項 | 最良状態 1 点の完全データ対数尤度 | `Q_strict`（Q 関数の MC 近似） | L.201・L.83-89、L.310-313 |
| NaN 時の処理 | なし | alpha を半減し、seed＋1000·retry で最大 2 回やり直す | `utils_expfam.py` L.433-438 |

データ・seed・L・反復数・n・d・K の候補・試行数は、両モデルで共通です（14b 章 §2）。

既存の CSV では、30 組のうち 15 組で RMSE(Z) がほぼ一致し（差は 1.4e-8 以下）、残り 15 組には 1.2e-3〜6.8e-2 の差があります。
差の原因が状態の選び方なのか、ほかの違いなのかは、新しい計算をしないと分けられません。差の大きさと、どちらに有利かも分かりません。

### 1.2 重要度を「高」にした理由

- 指示された条件（3 つの違いが確認できること）を満たしています。
- この比較は「同じ条件で比べた」ことを前提に、canonical docs で強い主張として置かれています。
  - `RESEARCH_MASTER.md` §11「強く言えること」
  - §14 Claim Ledger「ALLOWED」
  - 修論の構成案「ALLOWED」
- 違いは RMSE(Z) と BIC の両方の比較に関わります。

既存の数値（K=3 の平均 RMSE(Z) の差 0.00054 など）は、CSV の値としては正しいです。
限定が必要なのは、それを「同条件の比較」「同等の性能」と解釈する部分です。

### 1.3 修論で主張を限定する必要がある箇所

どのファイルも変更していません。修論の本文に引用するときは、§1.4 の限定を付けてください。

**main 系の canonical docs と修論の計画（`74cb322` の作業ツリーで確認）**

| # | ファイル・節・行 | 今の書き方 | 必要な限定 |
|---|---|---|---|
| 1 | `RESEARCH_MASTER.md` §9 L.300 | 「同条件比較で RMSE(Z) 差 < 0.001（5 試行）」 | 「同条件」を、データ・seed・L・反復数が同じという範囲に限る。評価状態と BIC の尤度項の違いを注記する |
| 2 | `RESEARCH_MASTER.md` §11「強く言えること」L.338 | 「同条件での結果が再現実装と一致する（差 < 0.001）」 | 「強く言えること」としては引用しない。#1 と同じ注記を付ける |
| 3 | `RESEARCH_MASTER.md` §14 Claim Ledger「ALLOWED」L.748 | 「再現実装と一致する（RMSE(Z) 差 < 0.001、5 試行）」 | 引用するときは KI-022 の注記を付ける。Ledger の行は書き換えない（分類の見直しは研究者が判断する） |
| 4 | `reports/thesis/thesis_detailed_outline_20260905.md` §2.2 L.45 | 「書ける主張: 同条件で RMSE(Z) 差 < 0.001（ALLOWED）」 | 修論 §2.2 では限定付きで書く |
| 5 | `reports/thesis/thesis_storyline_20260905.md` §A L.32 | 「同条件で RMSE(Z) 差 < 0.001（5 試行）」 | #4 と同じ |
| 6 | `docs/writing/revised_4_2_text.md` §4.2 L.27 | 「実質的に同等の推定精度を維持した（RMSE(Z) の差 < 0.001）」 | 修論に流用しない。「同等の推定精度」は KNOWN_ISSUES T 節で禁止 |
| 7 | `conference_submission_final_draft.md` L.85（表 2 の説明） | 「差は 0.001 未満であり…実質的に同等の推定精度を維持した」 | 予稿は変更しない。修論では同じ文を再利用しない |
| 8 | `docs/research_results/02_original_paper_and_reproduction.md` §8 L.63-64 | OBSERVED「ほぼ同じ RMSE(Z)」、INTERPRETATION「同じように動く」 | OBSERVED はそのまま使える。INTERPRETATION には評価状態の違いを注記する |
| 9 | 同 §10 L.75 | 「比較の評価：A（限定付き）。同じデータ・同じ条件で 2 つの実装を比べている」 | 「同じ条件」には、評価状態と BIC の尤度項が含まれない |
| 10 | `docs/research_results/10_all_results_summary.md` L.13 | 「再現実装との RMSE(Z) 差 < 0.001（VERIFIED）」 | VERIFIED なのは数値で、比較の公平性ではない |
| 11 | `docs/research_results/data/comparison_fairness_matrix.csv` FC-01、`claims_evidence_matrix.csv` CL-03 | 公平性 A、「同じ挙動をする」 | 引用するときは KI-022 を併記する |
| 12 | `EXPERIMENT_REGISTRY.md` L.34 | 「先行研究との同条件比較」 | registry は追記のみ。引用するときに注記する |
| 13 | `reports/claims_and_evidence.md` L.37、`reports/experiment_summary_table.md` L.27、`reports/slide_materials.md` L.207、`expfam/README.md` L.205 | 「同条件で差 < 0.001」「同等性」 | 修論・発表に流用するときに注記する |
| 14 | `reproduction/reports/comparison_summary.md` L.9-16・L.29・L.79、`comparison_summary_final.md` L.45 | 「same data, same L=5, same num_iter=8, same seeds」、差の原因の候補に評価状態が無い | 凍結した報告として読み、本文の根拠にするときは KI-022 を併記する |

**未 merge のブランチ `docs/thesis-adoption-20261124`（`8a66894`）上の修論採用資料**

main には入っていない資料です。

| # | ファイル・節・行 | 今の書き方 | 必要な限定 |
|---|---|---|---|
| 15 | `reports/thesis_adoption/claim_adoption_matrix.md`「採用判定表」L.61（SY-2）・L.95 | 区分 B（限定付き）。限定は「採用式の検証ではない」だけ | KI-022 の限定を加える必要がある |
| 16 | `reports/thesis_adoption/thesis_chapter_evidence_map.md` §3 L.52 | 4 章の表の候補「先行研究再現（SY-2）」 | 表の注に評価状態と BIC の尤度項の違いを書く |
| 17 | `reports/thesis_adoption/advisor_decision_brief.md` §2 L.20、`reports/research_synthesis_20261116/` の `evidence_matrix.md` L.28・`research_overview.md` L.106-109・`advisor_meeting_brief.md` L.55 | 「再現実装と一致」 | #15 と同じ |

`docs/presentation/seminar_notion_*.md` と `docs_for_notebooklm/` にも「実質同等」の記述があります。
これらは修論の根拠にしない資料なので、一覧には入れていません。

### 1.4 書ける範囲（KNOWN_ISSUES S 節の例と同じ）

- 「同じデータ・seed・L・反復数で両モデルを実行し、K=3 の平均 RMSE(Z) の差は 0.00054 だった（5 試行）。」
- 「ただし、評価に使う状態の選び方（Baseline は反復中の完全データ対数尤度が最大の状態、Dual は最終反復の状態）と、BIC の尤度項が両モデルで異なる。」

次のことは書けません。

- 「同条件で公平に比較された」
- 「同等性能が証明された」
- 「違いは結果に影響しない」
- 「どちらかが有利になっている」

## 2. 14 章の誤った MISSING 判定の訂正状況

### 2.1 作ったもの

| ファイル | 内容 |
|---|---|
| [`scripts/build_records_ledger_v2_20261130.py`](scripts/build_records_ledger_v2_20261130.py) | v2 を作るスクリプト（読み取り専用） |
| [`data/experiment_record_gaps_v2_20261130.csv`](data/experiment_record_gaps_v2_20261130.csv) | v1 の全 307 行に、訂正後の状態（`status_v2`）・訂正した章・根拠の SHA・ファイル・位置・理由の列を足したもの |
| [`data/experiment_record_gaps_v1_v2_diff_20261130.csv`](data/experiment_record_gaps_v1_v2_diff_20261130.csv) | 状態が変わった 51 行だけ（v1 と v2 の状態を並べたもの） |
| [`data/ch14_candidate_verification_20261130.csv`](data/ch14_candidate_verification_20261130.csv) | 23 項目の照合結果（§3） |
| [`data/experiment_quality_grade_v2_20261130.csv`](data/experiment_quality_grade_v2_20261130.csv) | 92 記録の A/B/C（14 章と v2 を並べたもの） |

v1 の [`experiment_record_gaps.csv`](data/experiment_record_gaps.csv)・[`experiment_conditions_audit.csv`](data/experiment_conditions_audit.csv)・[`experiment_provenance_map.csv`](data/experiment_provenance_map.csv) は変更していません。

### 2.2 作り方

- 14 章の抽出スクリプト（`build_experiment_records_audit.py`）は**修正していません**。
  - 列名の読み替え（`k`→K、`seed`→初期値 seed、`true_x`→生成側の分布族など）を全体に足すと、意味の違う列まで拾ってしまいます。
  - 実際に、`E-AF8` の列 `D` は手法 D のスコア、`F-9M-9O` の列 `k` は当てはめた候補 K でした。
- 訂正は、**実験 ID と項目の組ごと**に行いました。対象にしたのは、その実験の runner がその列に何を書くかを、コードの行で確かめられたものだけです。
- 根拠のうち機械的に確かめられる部分（列があるか、値、コードの行の文字列）は、スクリプトが実行のたびに `git show` で確かめます。合わなければ止まります。
- 記録品質の規則は、14 章のスクリプト（L.1131-1168）の規則をそのまま使いました。食い違いの判定も、同じ `MANUAL_GAPS` から作っています。
  - 最初に、v1 の状態で 92 記録すべての 14 章の等級が再現できることを確かめています。

### 2.3 v1 と v2 の違い

| 台帳の状態 | v1（14 章） | v2 |
|---|---:|---:|
| MISSING | 296 | 245 |
| VERIFIED | — | 30 |
| DOCUMENTED | — | 20 |
| NOT_APPLICABLE | — | 1 |
| CONFLICT | 7 | 7 |
| LINK_AMBIGUOUS | 4 | 4 |
| 合計 | 307 | 307 |

状態が変わった 51 行の内訳です。

- 14b の 33 行：VERIFIED 17、DOCUMENTED 15、NOT_APPLICABLE 1
- 今回の 18 行：VERIFIED 13、DOCUMENTED 5

14b で MISSING のままとした 11 行と、今回 MISSING のままとした 5 行は、v2 でも MISSING です。`changed_in` 列に、再確認して変更しなかったことを記録しています。

DOCUMENTED は、結果と同じ commit のコードから読める値です。実行時にそのコードが使われた証明ではありません。

## 3. 14b で未確認だった 23 項目

14b 章 §3.4 の 23 項目だけを調べました。新しい記録や項目は追加していません。

| 記録 | 項目 | 判定 | 根拠（固定 SHA・ファイル・列/行） | 理由 |
|---|---|---|---|---|
| `A-HALF` | family_x・family_y | **VERIFIED** | `1b5030b` `half_factor_check/full/half_factor_minimal_summary.csv`・`scenario_c_extra/half_factor_scenario_c_30trial_summary.csv` の列 `true_x`・`true_y` | runner（`run_half_factor_minimal_check.py` L.259・L.266-268）が、`generate_dual_data` に渡した分布族をそのまま書いた列 |
| `B-FIXED-GRID` | family_x・family_y | **VERIFIED** | `1b5030b` `distribution_mismatch_fixed/mismatch_fixed_all_trials.csv` の列 `true_x_dist`・`true_y_dist`（270 行） | 同じ runner（`run_mismatch_fixed.py` L.227-232・L.256-257）の fit ごとの出力。`comparison_quick.csv` は別 runner なので使わない |
| `B-OLD05-AUX` | n・d | DOCUMENTED | `run_exp1_full_metrics.py` L.24、`run_exp2_bic_v2.py` L.26（n=150、d=15） | 候補だった archive・phase9 の CSV は別実験の出力。値は runner の定数からだけ読める |
| `B-OLD05-AUX` | init_seed | DOCUMENTED | 同 L.43-44・L.47-48（モデル seed＝データ seed＋50） | NaN でやり直したかどうかは記録が無い |
| `B-OLD05-AUX` | runinfo | MISSING | archive の 15 本のログ | 出力の書式と条件（L=10 など）が、この記録の runner と合わない |
| `C-CORA-BFS` | init_seed | **VERIFIED** | `cora_subset_k_metrics.csv` の列 `seed`（3020/3030/3050） | runner L.571・L.612・L.278。3 行とも `nan_occurred=False` |
| `C-CORA-OLD` | d | MISSING | `cora_file_inventory.csv` | 要約スクリプトに手で書いた、他ディレクトリの run の説明で、fit の出力ではない |
| `C-ML-MIXED` | d | MISSING | `per_column_demo_runinfo.csv` など | 別 runner（人工データ、d=9）の runinfo。同じディレクトリにあるだけ |
| `C-OD-DIAG` | n・d | **VERIFIED** | `overdispersion/movielens_overdispersion_runinfo.csv`（n=100、d=19） | この記録の runner（L.326-337）が書いた runinfo |
| `C-OD-DIAG` | family_y | DOCUMENTED | runner L.280-281（Poisson を定数で渡す） | 候補の `movielens_strict_heldout_summary.csv` は別 runner。runinfo の git head `02311e7` にこの runner は無い |
| `C-OD-SYN` | family_y | DOCUMENTED | runner L.130-135（生成は NB2-Y）。列 `r_true`・`family_y_fit` | 生成側の分布族はコードからだけ読める。候補は別 runner の出力 |
| `C-RECON` | n・d | **VERIFIED** | `common_reconstruction_summary.csv` の列 `n`・`d`（wine 178/13、cora 280/50、movielens 100/19） | runner L.542-544 が trial ごとに書いた列 |
| `E-AF8` | d | MISSING | `8a66894` `pilot/candidate_scores.csv` の列 `D` | 列 D は次元ではなく、protocol の手法 D（prior MAP）のスコア |
| `F-158` | n | **VERIFIED** | `bada1d2` `historical_k_selection_recomputed.csv`・`signal_strength_comparison.csv` の列 `n` | 再解析した系列ごとの値（150/100/75/50）。元の結果と一致するかは照合していない |
| `F-159` | n・d | **VERIFIED** | `bada1d2` `criterion_scores.csv`・`full_k_selection.csv` の列 `n`・`d` | 保存状態ごとの値。`available_saved_states.csv` は手書きの一覧なので使わない |
| `F-164` | runinfo | **VERIFIED** | `bada1d2` `confirm_run_log.txt`（`head=676eb9f…`、`protocol=3742ffe808c2`） | runner（L.357-366）が、作業ツリーが clean であることを確かめてから書いた実行ログ。確認 phase だけで、環境の記録は無い |
| `F-9M-9O` | k_true | MISSING | `phase9m_20260928/protocol.json`（`k_scope=[2,3,4]`） | 列 k は当てはめた候補 K で、生成側の K ではない |

範囲外のため状態を変えなかった関連事項もあります。

- `C-OD-DIAG` の runinfo（14 章では MISSING）：`movielens_overdispersion_runinfo.csv` が該当しそうですが、23 項目に含まれないので変えていません。
- `C-OD-SYN` の family_x（14 章では MISSING）：runner に `bernoulli` という定数があります。これも 23 項目に含まれません。

## 4. 記録品質 A・B・C の最新状態（全 92 記録）

| | 14 章 | 14b（10 記録だけ再適用） | **v2（全 92 記録に再適用）** |
|---|---:|---:|---:|
| A | 11 | 14 | **14** |
| B | 64 | 62 | **64** |
| C | 17 | 16 | **14** |

等級が変わった記録は次の 6 件です。

| 記録 | 14 章 → v2 | 訂正した章 | 残っている主要な欠落 |
|---|---|---|---|
| `B-OLD05-EXP1-4` | B → A | 14b | なし（L・反復数・seed の大部分はコード由来。KI-001 の注記が必要） |
| `C-CORA-SH1` | B → A | 14b | なし（lineage E の prototype、main に無い） |
| `F-165` | B → A | 14b | なし（lineage E の prototype、main に無い） |
| `F-162` | C → B | 14b | なし（主要数値が未照合なので A にはならない） |
| `B-FIXED-GRID` | C → B | 14c | mcem_iters、data_generator |
| `F-159` | C → B | 14c | family_x、family_y |

ほかの記録（`A-HALF`、`B-OLD05-AUX`、`C-CORA-BFS`、`C-OD-DIAG`、`C-OD-SYN`、`C-RECON`、`F-158`、`F-164` など）は、欠落が減っても等級は変わりません。

この A/B/C は記録がそろっているかどうかの分類で、研究結果の良し悪しや修論への採用可否ではありません。
`A-REPRO` は B のままです。runinfo が見つかっても、KI-022 が解消するまでは A として扱いません。

## 5. NPZ の保全

- **バックアップは実施していません。** 保管先が指定されていないため、どこにもコピーしていません。
  - NPZ は今もこの PC の 1 台のディスク（`D:/tento/kennkyu_artifacts`）にだけあります。
- [`data/npz_preservation_manifest_20261129.csv`](data/npz_preservation_manifest_20261129.csv)（669 件）は変更していません。git blob は `1db14a0f` のままです。
- 2026-11-30 に、読み取りだけで SHA-256 を再計算しました。669/669 が manifest と一致し、合計は 92,108,352 bytes です。
- 複製と照合の手順は 14b 章 §1.3 にあります。669 件すべてが複製先でも一致したときだけ、「バックアップ済み」と書けます。

## 6. 残った問題

- **KI-022 は未解消です。** 差の大きさと向きを確かめるには新しい計算が必要で、Human Gate です。
- **不足台帳 v2 には MISSING が 245 行あります。** 今回は 14b の 23 項目だけを調べ、それ以外は再調査していません。
- **再現条件が欠けたままの主な記録**
  - `B-OLD05-EXP1-4`、`B-FIXED-EXP1`〜`EXP4`：runinfo（git head・環境）が無い
  - `A-REPRO`：runinfo・protocol・KI-022
  - `F-CLAP-REEVAL`：protocol が無い
  - `B-OLD05-AUX`：runinfo が無い
  - `C-OD-DIAG`・`C-OD-SYN`：実行時のコードが commit されていない
- **NPZ のバックアップ**は保管先の指定待ちです。

## 7. 再確認

repository root で、次のように実行します。

```bash
python docs/research_results/scripts/build_records_ledger_v2_20261130.py
git diff --stat -- docs/research_results/data/   # 出力 4 ファイルに差分が出なければ再現できている
python docs/research_results/scripts/check_links.py
```
