# 09 Laplace 評価器 v2：凍結 protocol r3 による本評価の結果（2026-12-02）

- 系列：K-exp2（main10・conv40・混合 X regime a/b）の保存済み MCEM 状態に対する **事後評価だけ**。新しい MCEM・fit は実行していない。
- v1 は公式記録のまま。v2 は新しい評価器の比較であり、**正式採用ではない**。main へのマージ・修士論文本文への採用は行っていない。
- **独立な確認ではない**：v2 の設計（`02`・`05`）と pilot は同じ K-exp2 のデータと v1 の失敗の解析に基づいている。
- 一次結果：`expfam/results/k_selection/laplace_v2_main_20261202/`（`SHA256SUMS.txt`）。

## 1. 凍結と実行の記録（FACT）

| 項目 | 値 |
|---|---|
| 凍結 commit | `a39398d`（親 `93683d7`）、`protocol_v2_FROZEN.json` の SHA-256 `268f83dc432232e1f344c18d3abe65efae4034504c6003198e4489655c85a54b` |
| 凍結後の preflight | PASS（head `a39398d`、clean、protocol の problems なし、7,800 行・390 データ・一意 7,200・許可された重複 600 組、NPZ の不一致 0、データ再生成の不一致 0/390、F56 = 56/48・F35 = 35/29、v1 のコード不変、出力先は repo の外） |
| 本評価 | `run --workers 6`、head `a39398d`、clean。**COMPLETE**（7,200/7,200、stop_reason なし、ERROR 0）、経過 12,338 s（3.43 時間）、CPU：v1 再計算 2.30 h + v2 17.84 h |
| 実行中のゲート | R（v1 再計算が公式とビット単位で一致）7,800/7,800、G1（同じ峰で \|ΔC\| ≤ max(10⁻⁶, 2·v1 証明書)）7,800/7,800、T（ERROR 率）0 %、G3（最初の 20 状態の再計算がビット単位で一致）true |
| 事前に決めた解析 | `analyze_laplace_v2_main.py`（凍結対象のコード）→ `analysis/` |
| 独立監査 | `audit_laplace_v2_main_independent.py --repro 20` → `audit/audit.json`：A1–A8 すべて合格（件数・一意性・対象集合、NPZ 全数の再 hash、重複の同一性、式の再計算の最大相対誤差 0、選択の不一致 0、全数・一意の件数、v1 の対応、20 状態の再実行がビット単位で一致） |
| 重点の記述解析 | `focus_laplace_v2_main_20261202.py` → `focus/`（**本評価の後に依頼された記述解析**。事前に決めた解析ではない。主選択規則は変えていない） |

## 2. 数値計算（A、OBSERVED）

| | v1（公式記録の再計算） | v2 |
|---|---|---|
| 状態の OK | 7,737/7,800（NOT_STATIONARY 57、HESSIAN_NOT_PD 6 = 63 件、一意 54） | **7,800/7,800** |
| 開始点の OK | — | 15,599/15,600（1 件 CERTIFICATE_FAIL：main10 O-a-KT5-r0-k08-t1 の Z_last、証明書 3.67×10⁻⁶ > 10⁻⁶。Z_mean は OK） |
| 収束の種類 | — | すべて decrement（δ² ≤ 10⁻¹⁶）。PRECISION_FLOOR 0 |
| 証明書（OK の開始点） | — | 最大 3.73×10⁻⁷、中央値 約 10⁻¹¹ |
| 主峰の λ_min | — | 最小 1.07×10⁻³（K > K_TRUE だけ。WEAK_CURVATURE λ_min < 0.1 は 1,758 状態、すべて K > K_TRUE） |

- v1 の失敗 63 件はすべて v2 で OK（回復 63、新しい失敗 0）。
- v1 が OK の 7,737 状態：v2 の主峰の Φ が v1 と一致（\|ΔΦ\| ≤ 10⁻⁶）7,555、v2 の方が高い 155、**v2 の方が低い 27**。Φ が異なる 182 状態での ΔC_Lap（v2 − v1）は −20.17〜+11.28。これらはすべて K > K_TRUE。
- v2 の 2 開始点の関係：SAME 7,691、DIFFERENT 108（RANK_DISAGREE 60）、ONE_OK 1。DIFFERENT はすべて K > K_TRUE、峰の間の \|ΔC_Lap\| は中央値 1.50・最大 8.61。
- NONQUADRATIC 2,269（K ≤ K_TRUE は mixB MX-KT9-r7 の k = 9 の 2 状態だけ）、SADDLE_ENCOUNTERED 3,588（K ≤ K_TRUE 202）。

## 3. K の選択（B、OBSERVED）

| 基準 | 全数 390：exact / under / over / INCOMPLETE | 一意 360 |
|---|---|---|
| C_Q | 339 / 51 / 0 / 0 | 309 / 51 / 0 / 0 |
| C_Lap v1（公式） | 325 / 9 / 0 / 56 | 303 / 9 / 0 / 48 |
| C_Lap v2 | **381 / 9 / 0 / 0** | **351 / 9 / 0 / 0** |

- v1 → v2：INCOMPLETE → exact 56（一意 48）、exact → exact 325、under → under 9。**v1 で選択が完了していたデータで K̂ が変わったものは 0**。余裕（2 位との差）の変化は \|Δ\| ≤ 1.1×10⁻⁶。
- **主要な問い（v2 による新しい過大選択）：全数 0・一意 0。**

## 4. 重点（C）

1. **F35（v1 で過大選択の有無が未確定だった 35、一意 29）**：v2 では 35/35 が exact、過大選択 0。2 位との差は最小 30.6・中央値 83.2。
2. **F56（v1 で INCOMPLETE の 56、一意 48）**：v2 で 56/56 完了・すべて exact。2 位との差は最小 11.96。v1 が失敗した (データ, K) 61 組のうち、選ばれた K と一致するのは 5 組だけで、残りは選ばれた K より平均 C_Lap が 64.0 以上（中央値 444）大きい。
3. **残る過小選択 9 データ**（main10・conv40 の A-b-KT9-r0/r1/r3/r5、mixB MX-KT9-r5）：v1 と v2 で K̂ が同じ（8, 8, 8, 7 ×2 系、mixB は 8）、2 位との差も 10⁻⁷ の桁で一致。**v2 で変わらなかった**。この 9 データでは 2 開始点が異なる峰に分かれた状態はない。
4. 開始点の選び方の診断（主規則は変えない）：Z_last だけ・Z_mean だけ・峰の C_Lap の最小・最大・logsumexp のどれを使っても、390 データの K̂ は主規則と同じ（差 0）。

## 5. 解釈（INTERPRETATION）と限界

- **数値計算の改善**（v1 の失敗 63 件が証明書付きで収束）と、**K を正しく選ぶこと**（本データで exact 381/390）と、**Laplace 近似の精度**は別のことである。本評価が示すのは前の二つで、三つ目は評価していない。
- v2 の値は「2 開始点で見つかった Φ 最大の局所最大点のまわりの単峰 Laplace 近似」で、大域最大の保証でも、多峰の場合の周辺尤度の正確な近似でもない。v1 の方が Φ の高い点を見つけた 27 状態があり、2 開始点では大域最大を見逃すことが実際にある。
- 多峰性・弱い曲率・二次近似からのずれは K > K_TRUE に集中しており、選ばれる K の近くではほぼ現れない。そのため本データでは選択結果に影響しなかったが、これは本データでの観察である。
- 過小選択 9 データは数値計算の問題ではなく、基準そのもの（ペナルティ d_K ln N と Laplace 項）の性質と考えられる（v1・v2 で値が一致）。
- **主張してよいこと**：凍結 protocol のもとで、本データ（K-exp2 の 390 データ、n = 150）について、v2 は 7,800 状態すべてで証明書付きの局所最大を与え、v1 で未確定だった 56 データの選択を完了し、新しい過大選択を生まなかった。
- **主張してはいけないこと**：C_Lap の一般的な優位性・一致性、真の周辺尤度の正確な近似、大域最大の保証、他のデータ・n・family（系列 C の Gaussian-Y を含む）への一般化、独立な検証。

## 6. 成果物

`expfam/results/k_selection/laplace_v2_main_20261202/`：`run/`（per_state.csv、state_results.jsonl.gz、run_summary.json、run_events.jsonl）、`preflight/`（preflight.json、targets.csv、duplicates.csv）、`analysis/`（analysis.json、selection_by_dataset.csv、summary_by_cell.csv）、`audit/audit.json`、`focus/`（focus_analysis.json と CSV 4 件）、`SHA256SUMS.txt`。元の出力は repo の外（`D:/tento/kennkyu_artifacts/laplace_v2_main_20261202/`）にあり、コピーは SHA-256 で一致を確認した。
