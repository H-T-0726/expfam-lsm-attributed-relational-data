# MUX-EXT 結果報告：ブロック除外・Y 分布・K 選択・反復数（2026-12-05）

> **正誤表あり（2026-12-06 追記）**：Y 側の w0・w の M-step は Newton ではなく Adam である。Y のみのモデルで Q が減る原因の記述も訂正した。本文と数値は 2026-12-05 のまま変えていない。訂正は `00_errata_20261206.md` を参照。

- 種類：事前に protocol を凍結した**探索的**な人工データ実験。lineage E（`DualExpFamLSM...InterceptConsistent`、consistent numerics、fail_fast、L=10）。prototype で本文採用は Human Gate 未通過。
- branch `experiment/mu-x-extended-20261205`（PR #195 の head `4fa53bd` から分岐、main 未統合）。
- 承認：研究者の 2026-12-05 の指示（新規 fit 最大 240）。各 protocol の SHA-256 は `protocol/APPROVED_BY_RESEARCHER.txt` に記録。
- C_Q は Schwarz BIC ではない（Q 関数型・ICL 型、KI-010）。C_Lap v2 は厳密な周辺尤度ではない。
- **再計算（Phase 7）は同じ Claude Code が別のコード経路で行ったもので、独立した第三者レビューではない。**
- ラベル：FACT / DERIVED / OBSERVED / INTERPRETATION / HYPOTHESIS。

## 0. 実行した fit（FACT）

| Phase | 実験 | 計画 | 実行 | OK | 失敗 | 結果の場所（`expfam/results/mu_x_extended_20261205/`） |
|---|---|---|---|---|---|---|
| — | pilot（5 反復、結果として使わない） | ≤12 | 10 | 10 | 0 | `pilot/` |
| 1 | ABL：ブロック除外 M5〜M8 ＋ M5 held-out | 90 | 90 | 90 | 0 | `abl/` |
| 2 | YD：Gaussian-Y・Poisson-Y | 72 | 72 | 72 | 0 | `yd/` |
| 3 | KSEL：μ なし／あり の K 選択 | 48 | 48 | 48 | 0 | `ksel/` |
| 4 | ITER：80 反復 | 16 | 16 | 16 | 0 | `iter/` |
| 予備 | 失敗の診断用 | ≤2 | 0 | — | — | — |
| **計** | | ≤240 | **236** | 236 | 0 | |

- 過去の 592 fit と M1〜M4 は再実行していない。M1〜M4 は凍結済みの `mu_x_intercept_20261204/mux_het/` を読み取りだけで使った。
- 各実験は protocol・manifest・preflight（データ hash）を結果を見る前に凍結し、commit 後に実行した（freeze `d1cca25`）。runner は code hash・manifest hash・承認ファイルを確認し、240 fit の上限を超える実行を拒否する。
- pilot：Gaussian-Y の held-out 漏洩の確認（test ペアの Y を +7 しても推定値はビット単位で同一）と、40 反復目の状態の取り出しが計算を変えないこと（3/6 反復の取り出し＝3 反復の単独実行）を確認した。`pilot/pilot_summary.json`。
- 整合性：4 実験とも manifest と結果の fit_id が一致、重複 0、NPZ の SHA-256 不一致 0、runinfo の protocol hash 一致、git dirty なし。NPZ は git 管理外（`.gitignore`）で、`C:/Users/tento/research_backups/npz_mux_ext_20261205/` に複製した（同じ PC）。

共通：n=150、真の μ_x ≠ 0、評価は Z の中心化 Procrustes RMSE（回転のみ、MC 平均の Z、**小さいほど良い**）と held-out Y の平均対数スコア（20% のペア、**大きいほど良い**）。単位はデータセット（初期値 2 つは平均）。区間は bootstrap 95%（B=10000）と t 95% の両方。セルあたり n ≤ 5 なので、K 別のセルは t 区間で読む。

## 1. Phase 1：ブロック除外（ABL）

設計（FACT）：MUX-HET と同じ 10 データ（K_TRUE 3・7 × 5、X = Bernoulli 5・Poisson 5・Gaussian 5 列、Y Bernoulli）、同じ seed・mask。各モデルは列ごとに正しい分布＋μ で、使う列だけを変えた。

| モデル | 使う X | RMSE K3 | K7 | 全体 |
|---|---|---|---|---|
| M1（既存） | B+P+G | 0.248 | 0.276 | **0.262** |
| M7 | P+G（B を除外） | 0.251 | 0.277 | 0.264 |
| M5 | P のみ | 0.256 | 0.288 | 0.272 |
| M8 | B+P（G を除外） | 0.256 | 0.288 | 0.272 |
| M6 | B+G（P を除外） | 0.265 | 0.305 | 0.285 |
| M3（既存） | 全列 Gaussian＋μ | 0.266 | 0.322 | 0.294 |
| M4（既存） | Y のみ | 0.275 | 0.319 | 0.297 |
| M2（既存） | B+P+G、μ なし | 0.524 | 0.392 | 0.458 |

対比（全体 10 データ、D = 前 − 後、OBSERVED。`abl/analysis/paired_summary.csv`）：

| 対比 | 平均 D | 後が良い数 | t 95% | 読み |
|---|---|---|---|---|
| M5 − M1（P のみ vs 全部） | +0.0095（比 1.036） | 8/10 | [+0.0042, +0.0149] | M1 が良い（K3 単独では区間が 0 を含む） |
| M6 − M1（P を除外） | +0.0226（比 1.086） | 10/10 | [+0.0163, +0.0289] | M1 が良い |
| M7 − M1（B を除外） | +0.0015（比 1.006） | 6/10 | [−0.0011, +0.0041] | 差は不明確 |
| M8 − M1（G を除外） | +0.0095（比 1.036） | 10/10 | [+0.0053, +0.0137] | M1 が良い |
| M5 − M4（P のみ vs Y のみ） | −0.0248（比 0.916） | 0/10 | [−0.0315, −0.0181] | M5 が良い |
| held-out：M5 − M1 | −0.0042 | 9/10 で M1 | [−0.0062, −0.0023] | M1 が良い（差は小さい） |

- 推定の健全性：90/90 OK、M-step の Q 減少 0、M5〜M8 の初期値間の差は小さい（`init_spread.csv`）。
- DERIVED（記述的、生成時の真の値から計算、`preflight.json` の `info_share_true`）：Z についての X の Fisher 情報に占める割合は、Poisson ブロック 0.67（K3）／0.85（K7）、Gaussian 0.29／0.13、Bernoulli 0.05／0.02。**これは情報量の割合で、精度への寄与ではない。**
- INTERPRETATION：精度への寄与（除外による悪化）の順は Poisson > Gaussian > Bernoulli で、情報の割合の順と一致した。Bernoulli ブロックを除いても差は見えなかった。
- 限界：ブロックは「分布」と「信号の強さ・列数」が同時に違う。各ブロックは 5 列ずつだが情報量は大きく異なるため、**分布の多様性そのものの効果と、情報量・属性数の効果は分離できていない。**

## 2. Phase 2：Y 分布（YD）

設計（FACT）：X は MUX-HET と同じブロック設計（真の μ ≠ 0）。Y は既存の K-exp2 の規則をそのまま使った（調整なし）：Gaussian-Y は系列 C（w=1、w0=0、σ_Y=1）、Poisson-Y は系列 B（w=0.12、E[Y]=1 となる w0）。K_TRUE 3・7 × 3 データ × 3 モデル × 2 初期値。**全 fit を 80% の学習ペアで推定**し、同じ fit から RMSE と held-out を得た。σ_Y は既存の masked M-step の MLE。

| | Y1 列ごと正しい分布＋μ | Y2 全列 Gaussian＋μ | Y3 Y のみ |
|---|---|---|---|
| Gaussian-Y：RMSE K3 / K7 | 0.0992 / 0.0964 | 0.0992 / 0.0987 | 0.0995 / 0.0986 |
| Poisson-Y：RMSE K3 / K7 | **0.463 / 0.522** | 0.497 / 0.594 | 0.808 / 0.805 |
| Gaussian-Y：σ̂_Y（真 1） | 1.004 / 1.000 | 1.005 / 1.000 | 1.004 / 1.000 |

対比（各 Y 分布の全体 6 データ、OBSERVED。`yd/analysis/paired_summary.csv`）：

| Y | 対比 | 平均 D | 後が良い数 | t 95% | 読み |
|---|---|---|---|---|---|
| Gaussian | Y2 − Y1 | +0.0012 | 5/6 | [−0.0003, +0.0027] | 差は不明確（K7 だけ Y1 が良い、3/3） |
| Gaussian | Y3 − Y1 | +0.0013 | 5/6 | [−0.0003, +0.0029] | 差は不明確（K7 だけ Y1 が良い） |
| Gaussian | held-out Y1 − Y3 | +0.0023 | 6/6 で Y1 | [+0.0008, +0.0039] | Y1 が良い（差は小さい） |
| Poisson | Y2 − Y1 | +0.0531（比 1.108） | 6/6 | [+0.0139, +0.0922] | Y1 が良い（K 別のセルでは区間が 0 を含む） |
| Poisson | Y3 − Y1 | +0.3142（比 1.638） | 6/6 | [+0.2469, +0.3815] | Y1 が良い |
| Poisson | held-out Y1 − Y2 | +0.0050 | 5/6 で Y1 | [−0.0046, +0.0147] | 差は不明確 |
| Poisson | held-out Y1 − Y3 | +0.0165 | 6/6 で Y1 | [+0.0109, +0.0222] | Y1 が良い |

- held-out の対数スコアは Y 分布の間で比べない（Gaussian は密度、Poisson は確率）。
- Poisson-Y は関係の信号が弱い条件（w=0.12）で、Y1 の held-out −1.30 は定数モデル −1.31 をわずかに上回るだけ。Gaussian-Y は Y の信号が強く（Y だけで RMSE ≈ 0.10）、X を加えても改善の余地がほとんどない。
- 健全性：72/72 OK、held-out の漏洩なし（pilot と toy テスト）。**Y3（Y のみ、F=0 固定）でだけ M-step の Q 減少が 50 回**あった。相対の大きさは中央値 2×10⁻⁷ 程度、最大 1.6×10⁻⁵（`MYM-G-KT3-r1-Y3-t1`）。X 側の更新がない Y3 では、w0・w の座標ごとの Newton（打ち切り 50 回）の許容誤差がそのまま見えていると考えられる（HYPOTHESIS）。RMSE は Y1 とほぼ同じで、結果の解釈は変わらない。DIAGNOSTIC として記録した。
- Y 分布の評価式（held-out・σ_Y・w0 の初期値）に不整合は見つからなかった。held-out の式は scipy との一致を test で確認した。そのため YD は停止していない。

## 3. Phase 3：K 選択（KSEL、μ なし A／μ あり B）

設計（FACT）：MUX の PB（Poisson-X）・BB（Bernoulli-X）系列の生成規則（Y Bernoulli、真の μ ≠ 0）で新しい seed、K_TRUE 3（候補 2・3・4）と 7（候補 5・7・9）× 2 データ、初期値 1 つ。C_Q と C_Lap v2（開始点 Z_last・Z_mean）を同じ fit で評価した。C_Lap は 48/48 で status OK。

| 基準 | μ | 正解 | 過小 | 過大 |
|---|---|---|---|---|
| C_Q | なし（A） | 2/8 | 0 | **6** |
| C_Q | あり（B） | **7/8** | 1 | 0 |
| C_Lap | なし（A） | 1/8 | 0 | **7** |
| C_Lap | あり（B） | **8/8** | 0 | 0 |

- μ なしの過大選択は PB の 4 データすべて（K3→4、K7→9）と BB K3 の 2 データ（→4）。BB K7 では、μ なしでも C_Q は正解した（2/2）。
- C_Q と C_Lap の不一致は 2 件：BB-KT7-r0 の μ あり（C_Q 5／C_Lap 7）と BB-KT7-r1 の μ なし（C_Q 7／C_Lap 9）。両方を `ksel/analysis/selection.csv` に記録した。
- K = K_TRUE での RMSE（μ なし → あり）：PB 0.418 → 0.229（4/4 で μ ありが良い、t 区間は 0 を含まない）、BB 0.333 → 0.294（3/4、区間は 0 を含む）。
- DERIVED：μ の d 個のパラメータは K に依存しないので、罰則に加えても K の順位は変わらない（`C_Q_with_mu`・`C_Lap_with_mu` も記録した）。
- INTERPRETATION：μ がないと、属性の平均（切片）を潜在次元のどれかで表そうとし、余分な次元が選ばれる。HYPOTHESIS：その次元は、ほぼ一定方向にずれた z の成分として切片を近似している（未検証。保存した状態で調べられる）。
- **データは 1 条件あたり 2 つで、検定はしていない。性能の主張には使えない。**

## 4. Phase 4：反復数（ITER）

設計（FACT、事前の規則）：MUX P1・P2 の各系列（PB・BB）× K_TRUE（3・7）の rep 0、初期値 0、arm B（正しい分布＋μ）と D（Gaussian＋μ）を、同じ seed で 80 反復に延長した。40 反復目の状態を計算を変えずに取り出した。

- **40 反復目の再現**：16/16 で Z の RMSE（平均・最後の標本）・μ̂・w0・w が凍結済みの 40 反復の記録とビット単位で一致した。不一致として記録された 2 件は Q 診断値（q_rel_change）の最後の桁だけで、差は相対 4×10⁻¹⁶（`iter/analysis/iteration_check.csv`）。
- 40 → 80 反復の RMSE の変化：−0.0096 〜 +0.0074（16 fit）。μ̂ の変化は RMS 0.001〜0.071。80 反復目の Q の相対変化は 1×10⁻⁴〜2×10⁻³ で、**MC-EM の雑音の水準を超えて収束を示すものではない**。
- D − B（正しい分布の効果、各系列 4 データ）：PB は 40 反復で +0.093（4/4、比 1.41）、80 反復でも +0.093（4/4、比 1.40）。BB は 40 反復で −0.0002（差なし）、80 反復で −0.0032（4/4 で D がわずかに良い）。
- INTERPRETATION：P1・P2 の主な結論（Poisson では正しい分布が良い、Bernoulli では差が見えない）は、反復を 2 倍にしても変わらなかった。BB の 80 反復の小さい逆向きの差は 4 データで、意味づけしない。

## 5. 再計算（Phase 7、同じ作成者による別経路）

`tools/research_audit/recompute_mux_ext.py`（runner を import しない）。保存した NPZ と再生成した真の Z から、自前の SVD Procrustes で RMSE を、scipy で held-out スコアを、自前の argmin で K の選択を計算し直した。

| 実験 | 再計算した fit | RMSE の最大差 | held-out の最大差 | その他 |
|---|---|---|---|---|
| ABL | 90 | 0 | 3.3×10⁻¹⁶ | 対比の向きと区間は一致 |
| YD | 72 | 0 | 4.4×10⁻¹⁶ | 一致 |
| KSEL | 48 | 0 | — | 選んだ K が解析 CSV と全件一致 |
| ITER | 16 | 0 | — | 40 反復目の RMSE も一致 |

再計算の bootstrap は別の seed（7）なので、区間は小数第 4 位程度まで違う。読みの方向は変わらない。

## 6. 数式・実装上の注意

1. 凍結済みの MUX runner の `reading()` のラベルが逆だった問題（PR #195 で派生 CSV により対処済み）は、新しい runner では test で確認した正しい向きで書いた。
2. Y のみのモデルで、M-step の Q がわずかに減る（§2）。推定値への影響は見えないが、原因は未確定。
3. Bernoulli の μ̂ の誤差（RMSE 0.24〜0.30）は ABL・YD でも残った。まれな列で推定値が極端な側にずれる傾向は、PR #195 の訂正後の記述と同じ。
4. 40 反復で打ち切った比較の主な結論は、80 反復でも変わらなかった（§4）。ただし収束を示したわけではない。

## 7. 再現

```
python tools/research_audit/run_mux_ext.py freeze|execute|analyze {abl|yd|ksel|iter} expfam/results/mu_x_extended_20261205
python tools/research_audit/recompute_mux_ext.py expfam/results/mu_x_extended_20261205 abl yd ksel iter
python tools/research_audit/figures_mux_ext.py expfam/results/mu_x_extended_20261205
```

設計：`expfam/src/experimental/mu_x_ext_design.py`。テスト：`tools/research_audit/test_mux_ext.py`（10 件）。図：`figures/fig1_block_ablation.png`・`fig2_y_distribution.png`・`fig3_k_selection.png`。
