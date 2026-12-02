# K 選択研究：Laplace v2 の結果の確定と、独立確認実験 G の設計（2026-12-02）

- branch：`experiment/k-confirmation-g-design-20261202`（親 `177731c` = Laplace v2 本評価の記録）
- **2026-12-02 の第 3 段階で protocol を凍結し、64 fit の技術 pilot を実行した（`05`）。2,400 fit の本実行は行っていない。** それ以前の段階では、新しい MCEM・実験 G の実行・protocol の凍結・v2 の修論への正式採用・main へのマージ・push・PR の作成・registry への追記は、いずれも行っていない。**
- 行った計算：一次成果物の SHA-256 の再確認と、seed の重複検査・検出力の計算（`tools/research_audit/design_check_G_20261202.py`、fit なし・データの生成なし）。

| ファイル | 内容 |
|---|---|
| `01_v2_results_record.md` | v2 本評価の結果の確定記録（3 つの成果の区別、限界、v1 の方が Φ の高い 27 状態） |
| `02_github_integration_and_registry.md` | branch・PR の依存関係、Draft PR の構成とマージ順序、安全な push の手順、EXPERIMENT_REGISTRY への登録案（未追記） |
| `03_experiment_G_plan.md` | 実験 G の研究計画書（既存の確認の有無、セルの選択、各セルの 13 項目、検出力、独立性、停止ゲート、独立監査、資源、実装、優先順位、ロードマップ、研究者の判断、指導教員への説明） |
| `04_final_design_and_implementation.md` | **r2（2026-12-02）**：研究者の決定の反映、統計設計・実験条件・seed の独立性の最終監査、runner・解析・独立監査の実装、テスト 15 件、技術 pilot の計画、資源の再見積もり、次の手順（`03` と違う点は `04` が優先） |
| `05_freeze_and_pilot.md` | 凍結前の統計監査（Newcombe の正確な被覆率、検出力）、protocol の凍結（`44aed7d`）、凍結後の preflight、64 fit の技術 pilot と独立監査、実測の時間・メモリ |
| `protocol_G_DRAFT.json` | protocol 案 r2.1（r1 は `6e2c714`、r2 は `0eb3215`） |
| `protocol_G_FROZEN.json`・`FROZEN_SHA256_G.txt` | **凍結した protocol**（SHA-256 `48004e8c…5f3a`、commit `44aed7d`） |
| `expfam/results/k_selection/k_confirmation_G_design_20261202/` | `conditions_G_DRAFT.csv`（r2 の 4 セルの seed・fit 数）、`design_check_G.json`（seed の重複検査・検出力・CI の幅）、`power_independent_G.json`（検出力の別実装）、`seedscan_r2.json`（作業ツリーと git の全 ref に対する seed の重複検査、PASS） |

再現：

```
python tools/research_audit/design_check_G_20261202.py \
  --protocol reports/k_selection_confirmation_G_20261202/protocol_G_DRAFT.json \
  --out-dir expfam/results/k_selection/k_confirmation_G_design_20261202 \
  --roots <検査する作業ツリー ...>
```

## 追記（2026-12-02、第 4 段階）：本実行の完了

- 2,400 fit の本実行（head `6d28475`）・凍結済みの解析・独立監査（PASS）を行った。結果は `06_main_results.md`、一次記録は `expfam/results/k_selection/k_confirmation_G_main_20261202/`（`SHA256SUMS.txt`）。上の「本実行は行っていない」は第 3 段階の時点の記述である。
