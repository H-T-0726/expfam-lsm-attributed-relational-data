# Laplace 評価器 v2 の設計と、v1 の数値失敗の原因の確定（2026-12-02）

- branch：`audit/laplace-v2-design-20261202`（親 `4c81c05` = 2026-12-01 の K 選択監査）
- **新しい MCEM・7,800 状態の本評価・v2 の正式採用・protocol の凍結は、いずれも行っていない**（r2 で v2 の実装と単体テストまで進めた）。
- 既存の CSV・NPZ・protocol・registry・v1 の評価器は変更していない。
- 行った計算：一次 CSV の再集計と、凍結済み v1 の同時 mode 探索のログ付き再生（54 状態、最終勾配が公式とビット単位で一致）。

| ファイル | 内容 |
|---|---|
| `01_audit_reverification.md` | 12-01 監査の再確認と訂正（「鞍点型」38 件の細分類、56/48・35/29、329/334 の意味、不一致 5 件） |
| `02_v2_design.md` | v2 の数学的な対象、リッジの区別、最適化手法の比較、収束判定と誤差保証、多峰性、Laplace 近似の不適切さの診断、v2 で解決できること・できないこと |
| `03_preregistration_protocol_DRAFT.md`・`protocol_v2_draft.json` | 事前登録の案（未凍結）。凍結前の判断事項 D-1〜D-7 |
| `04_tests_implementation_resources.md` | 単体テスト T1〜T11、実装段階、計算資源、Issue・PR との関係、研究者の判断事項（r1。テストと資源の最新は `05`） |
| `05_math_and_implementation.md` | **r2（2026-12-02）**：数学的な再確認 7 項目、v2 の実装と v1 との差、単体テスト 23 件と技術検証の結果、計算負荷、未解決事項 |
| `06_pilot_protocol.md`・`pilot_protocol.json` | 100 状態の技術 pilot の protocol（本評価とは別） |
| `07_pilot_results.md` | 技術 pilot の結果（2026-12-02 承認・実行、全ゲート通過、protocol は未凍結） |
| `08_main_run_preparation.md` | 本評価の準備：pilot の確定、protocol r3（未凍結）、runner・解析・独立監査の実装、偽データのテスト、preflight（評価なし）、資源の見積もり |
| `protocol_v2_FROZEN.json`・`FROZEN_SHA256.txt` | 本評価の protocol r3（凍結、commit `a39398d`） |
| `09_main_results.md` | 凍結 protocol による 7,800 状態の本評価の結果、事前に決めた解析、独立監査、重点の記述解析（v2 は正式採用していない） |

**r2 での変更**：研究者の判断 D-1〜D-7 を `03`（r2 として全面改訂）と `protocol_v2_draft.json`（未凍結のまま）に反映し、`02` に数学的な訂正を加えた。v2 を実装した（`expfam/src/experimental/trust_region_mode.py`、`laplace_k_criterion_v2.py`）。v1 のファイルは変更していない。

再現：

```
python tools/research_audit/verify_k_audit_20261202.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python tools/research_audit/trace_v1_failures_20261202.py \
    --out expfam/results/k_selection/laplace_v2_design_20261202/v1_trace \
    --states-root <K-exp2 の作業ツリー> --states-root-mixA <混合 X regime a の作業ツリー> --workers 6
```

**v2 で数値計算が改善しても、Laplace 近似そのものの誤差が減ったとは限らない。**
