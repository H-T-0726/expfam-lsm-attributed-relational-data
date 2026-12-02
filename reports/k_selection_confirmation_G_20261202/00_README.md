# K 選択研究：Laplace v2 の結果の確定と、独立確認実験 G の設計（2026-12-02）

- branch：`experiment/k-confirmation-g-design-20261202`（親 `177731c` = Laplace v2 本評価の記録）
- **新しい MCEM・実験 G の実行・protocol の凍結・v2 の修論への正式採用・main へのマージ・push・PR の作成・registry への追記は、いずれも行っていない。**
- 行った計算：一次成果物の SHA-256 の再確認と、seed の重複検査・検出力の計算（`tools/research_audit/design_check_G_20261202.py`、fit なし・データの生成なし）。

| ファイル | 内容 |
|---|---|
| `01_v2_results_record.md` | v2 本評価の結果の確定記録（3 つの成果の区別、限界、v1 の方が Φ の高い 27 状態） |
| `02_github_integration_and_registry.md` | branch・PR の依存関係、Draft PR の構成とマージ順序、安全な push の手順、EXPERIMENT_REGISTRY への登録案（未追記） |
| `03_experiment_G_plan.md` | 実験 G の研究計画書（既存の確認の有無、セルの選択、各セルの 13 項目、検出力、独立性、停止ゲート、独立監査、資源、実装、優先順位、ロードマップ、研究者の判断、指導教員への説明） |
| `protocol_G_DRAFT.json` | protocol 案 r1（未凍結） |
| `expfam/results/k_selection/k_confirmation_G_design_20261202/` | `conditions_G_DRAFT.csv`（全案のセル・seed・fit 数）、`design_check_G.json`（seed の重複検査 PASS、検出力、CI の幅） |

再現：

```
python tools/research_audit/design_check_G_20261202.py \
  --protocol reports/k_selection_confirmation_G_20261202/protocol_G_DRAFT.json \
  --out-dir expfam/results/k_selection/k_confirmation_G_design_20261202 \
  --roots <検査する作業ツリー ...>
```
