# 06 技術 pilot の protocol（100 状態、本評価とは別）

- **状態：実行可能（未実行）。実行には研究者の承認（Human Gate）が必要。**
- **本評価ではない。** 目的は技術的な確認（v1 との整合、決定性、時間・メモリの実測）だけで、**K の選択・正解数・データ単位の集計は計算しない**（100 状態は完全なデータの集まりではない）。
- pilot の結果を見て変えてよいのは、時間上限・worker 数・メモリ設定だけ。§4・§5 の数値（`03`）を変える必要が出た場合は、理由を記録し、本評価の protocol を凍結し直す。失敗状態の結果に合わせた調整はしない。
- runner：`tools/research_audit/run_laplace_v2_pilot.py`。設定の写し：`pilot_protocol.json`。

## 1. 対象の抽出（固定、v1 の status によらない）

- seed 20261202。source ごとに大きさに比例した件数：main10 76、conv40 8、混合 X b 8、混合 X a 8（計 100）。
- source の中では、状態を K ごとにシャッフルし、K の順番も source ごとにシャッフルして 1 件ずつ取る。
- v1 の失敗状態を意図的に含めることも除くこともしない（偶然入るのは可）。
- dry-run（状態のリストだけを作る）は実行済み：`expfam/results/k_selection/laplace_v2_design_20261202/pilot_dryrun/`（`pilot_manifest.csv`、`dry_run.json`）。main10 は K ごとに 7〜8 件、小さい source は K を 8 種ずつ。

## 2. 1 状態ごとに行うこと

1. データを再生成し、hash を照合する。
2. v1 を Z_last から計算し直し、公式の記録と status・C_Lap がビット単位で一致することを確認する（`v1_repro_bitwise`）。
3. v1 の証明書（v1 の点から Newton 1 ステップ後の \|ΔC_Lap\|）。
4. v2（開始点 Z_last・Z_mean、Φ 最大を主）。開始点ごとの status・収束の型・反復・δ²・λ_min・証明書・Φ、峰の数、印、時間、ピークメモリ。

## 3. 判定（事前に固定）

| ゲート | 内容 | 違反したとき |
|---|---|---|
| R | v1 の再計算が公式とビット単位で一致（100/100） | 停止（入力か環境の問題） |
| G1 | v1 で OK かつ v2（Z_last）が同じ峰なら \|ΔC\| ≤ max(10⁻⁶, 2 × v1 の証明書) | 停止（実装の誤り） |
| G2 | 別の峰に着いた件数と Φ・C_Lap の差の向き | 記録のみ |
| G3 | 最初の 10 状態を単一プロセスで再計算し、結果がビット単位で一致 | 停止 |
| V | v1 のファイルの SHA-256 が実行前後で不変 | 停止 |
| T | ERROR が 1% を超えない | 停止 |

## 4. 記録するもの

- `pilot_results.csv`（1 状態 1 行）、`pilot_summary.json`（ゲート、status の数、時間、メモリ）、`pilot_manifest.csv`。
- 時間：1 状態の v2 の時間の分布（K ごと）、最大値、合計。これから本評価の時間上限と全体の見積もりを提案する。

## 5. 実行方法

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python tools/research_audit/run_laplace_v2_pilot.py \
    --out expfam/results/k_selection/laplace_v2_pilot_<日付> \
    --states-root <K-exp2 の作業ツリー> --states-root-mixA <混合 X regime a の作業ツリー> --workers 6
```

- runner は作業ツリーが clean でなければ停止する。
- 見積もり：100 状態 × 平均 v1 + v2 ≈ 5〜10 s（K に依存）→ 6 worker で 2〜5 分程度。最悪（過大な K で反復が多い）でも 30 分以内の見込み。

## 6. pilot の後に研究者が判断すること

1. ゲートの結果を確認し、本評価の protocol（`03`）を凍結してよいか。
2. 時間上限（案 600 s）を実測から確定する。
3. 本評価（7,800 状態）の実行。
