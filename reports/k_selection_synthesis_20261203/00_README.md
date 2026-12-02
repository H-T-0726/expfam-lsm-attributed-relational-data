# K 選択研究の統合（2026-12-03）

- branch：`docs/k-selection-synthesis-20261203`（親 `4fc4480` = 実験 G の本実行の記録）。
- **新しい MCEM・fit・評価は実行していない。** 一次成果物（K-exp2・混合 X・Laplace v2・実験 G）の再集計と、表・図の作成だけ。
- 既存の凍結 protocol・一次結果・NPZ・registry の既存行は変更していない。06 報告書の表現の訂正（「棄却」→「帰無仮説を棄却」）と、registry への注記の追記だけを行った。

| ファイル | 内容 |
|---|---|
| `01_K_selection_synthesis.md` | 統合レポート（背景、モデル、パラメータ数の導出、C_Q・C_Lap の数式と違い、v1 の問題と v2、K-exp2、混合 X、実験 G、総合比較、改善した条件、残る過小選択、多峰性と限界、主張できること、今後の課題）。付録 B に実験 G の最終確認 |
| `02_contributions_limits_and_next_steps.md` | 確認できたこと・未解決のこと、修論での 2 つの位置づけの比較、追加実験 A〜D の比較と推奨 |
| `03_advisor_explanation.md` | 指導教員への説明案（3〜5 分）と想定質問 |

成果物：`expfam/results/k_selection/k_selection_synthesis_20261203/`（`csv/T1〜T10`、`fig/F1〜F7`、`recheck_G.json`、`SHA256SUMS.txt`）。

再現：

```
python tools/research_audit/recheck_k_confirm_g_20261203.py --out expfam/results/k_selection/k_selection_synthesis_20261203/recheck_G.json
python tools/research_audit/k_selection_synthesis_tables_20261203.py --out expfam/results/k_selection/k_selection_synthesis_20261203
```
