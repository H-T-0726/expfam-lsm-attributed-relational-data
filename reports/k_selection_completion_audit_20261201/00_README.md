# K 選択研究の総合監査（2026-12-01）

- branch：`audit/k-selection-completion-audit-20261201`（親 `bb7c5b2` = PR #183 の head。K-exp2 系の未マージのブランチの上にある）
- 種類：AUDIT / PLANNING。**新しい MCEM・fit はしていない。** 保存済みの一次 CSV の再集計と、保存状態に対する凍結済み評価器の決定的な再診断だけを行った。
- 既存の結果・protocol・CSV・NPZ・`EXPERIMENT_REGISTRY.md` は変更していない。公式の status・選択・INCOMPLETE の判定は置き換えていない。
- lineage E（prototype）。本文採用は Human Gate 未通過。C_Q は Schwarz BIC ではなく、C_Lap は厳密な周辺尤度ではない。

## ファイル

| ファイル | 内容 |
|---|---|
| `01_evidence_inventory.md` | 既存の K 選択研究の一覧（main・未マージの区別）と、実験済み・部分的・未解決の分類 |
| `02_math_audit.md` | パラメータ数（分布ごと、K 依存部分）、C_Q・C_Lap の導出・仮定・実装との照合、実装上の指摘 |
| `03_numerical_failures_and_misselection.md` | Laplace 評価の失敗 63 件の全件分類と原因、MCEM 側の整理、残る誤選択の解析 |
| `04_additional_experiment_plan.md` | 優先順位付きの追加実験案（すべて未実行）とロードマップ |
| `05_thesis_and_advisor_outline.md` | 修論の章構成案と指導教員の質問への答え（下書き） |

## 再現

```
# Part A（CSV だけ、数秒）
python tools/research_audit/diag_k_completion_audit_20261201.py \
    --out expfam/results/k_selection/k_completion_audit_20261201/partA
# Part B（保存状態 NPZ が必要。gitignore のため別の作業ツリーから読む。6 worker で約 5 分）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python tools/research_audit/diag_k_completion_audit_20261201.py \
    --out expfam/results/k_selection/k_completion_audit_20261201/partB --reeval \
    --states-root <K-exp2 の作業ツリー> --states-root-mixA <混合 X regime a の作業ツリー> --workers 6
```

- 実行環境：Python 3.13.14（`.python-version`）、Windows 11。
- Part B は 126 評価（失敗 63 + 対照 63）すべてで、データの hash、status、max|∇Φ| が公式の記録とビット単位で一致した（`partB/summary.json`）。
- `partB/summary.json` の Part A 部分は、A6（事後の感度分析）を追加する前の実行のものである。A6 を含む最新の Part A は `partA/summary.json`。A1〜A5 の値は両者で一致し、Part B の実行が書いた A2・A4・A5 の CSV も `partA/` とバイト単位で同一だったので、重複を `partB/` から削除した。

## 新しく分かったこと（要点）

1. family によるパラメータ数の違いは、family を固定した K 選択に影響しない（数式と 0/390・0/334 で確認）。
2. K-exp2 でも C_Q ≈ C_Lap + 2H_Lap で、選択は 329/334 データで一致した。C_Q の過小選択は 2H_Lap（事後エントロピー）の K に対する増え方で説明できる。
3. Laplace 評価の失敗 63 件は 2 型に分かれる：**鞍点型 38 件はすべて K > K_TRUE** で、負の固有値がちょうど 1 個、その方向は Y の残差の主固有ベクトルとほぼ一致する。**正定値で停滞した 25 件**は勾配 ≤ 3.2×10⁻⁷ で、値の誤差は 10⁻¹⁰ 以下（記録上の失敗）。
4. INCOMPLETE 56 データのうち 35 データは鞍点型を含み、その余分な次元の候補で C_Lap の過大選択が隠れていないかは分からない。
5. A-b-9 で C_Lap でも残る 4 件の過小選択は、9 番目の方向の証拠が BIC 型罰則 1 段分と同程度の境界の状況で、θ̂ の反復数や mode の開始点は原因ではない。
