# Laplace 評価器 v2 の設計と、v1 の数値失敗の原因の確定（2026-12-02）

- branch：`audit/laplace-v2-design-20261202`（親 `4c81c05` = 2026-12-01 の K 選択監査）
- **新しい MCEM・7,800 状態の本評価・v2 の実装と採用は、いずれも行っていない。**
- 既存の CSV・NPZ・protocol・registry・v1 の評価器は変更していない。
- 行った計算：一次 CSV の再集計と、凍結済み v1 の同時 mode 探索のログ付き再生（54 状態、最終勾配が公式とビット単位で一致）。

| ファイル | 内容 |
|---|---|
| `01_audit_reverification.md` | 12-01 監査の再確認と訂正（「鞍点型」38 件の細分類、56/48・35/29、329/334 の意味、不一致 5 件） |
| `02_v2_design.md` | v2 の数学的な対象、リッジの区別、最適化手法の比較、収束判定と誤差保証、多峰性、Laplace 近似の不適切さの診断、v2 で解決できること・できないこと |
| `03_preregistration_protocol_DRAFT.md`・`protocol_v2_draft.json` | 事前登録の案（未凍結）。凍結前の判断事項 D-1〜D-7 |
| `04_tests_implementation_resources.md` | 単体テスト T1〜T11、実装段階、計算資源、Issue・PR との関係、研究者の判断事項 |

再現：

```
python tools/research_audit/verify_k_audit_20261202.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python tools/research_audit/trace_v1_failures_20261202.py \
    --out expfam/results/k_selection/laplace_v2_design_20261202/v1_trace \
    --states-root <K-exp2 の作業ツリー> --states-root-mixA <混合 X regime a の作業ツリー> --workers 6
```

**v2 で数値計算が改善しても、Laplace 近似そのものの誤差が減ったとは限らない。**
