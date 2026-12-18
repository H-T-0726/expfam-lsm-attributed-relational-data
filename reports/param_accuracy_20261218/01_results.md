# 保存済み fit によるモデルパラメータ推定精度の追加集計（2026-12-18、新規 fit なし）

系列：**正式モデル（μ_x あり、`formal_model.fit_formal`、40 反復、L = 10）**。A1 の F0（μ = 0 固定）と A2・R1A の YO（X 不使用）は比較用の縮約モデルで、正式モデルの結果ではない。
コード：`tools/research_audit/param_accuracy_formal.py`（集計）、`tools/research_audit/summarize_param_accuracy.py`（表・図）。テスト `tests/test_param_accuracy_formal.py`（回転・正確回復で誤差 0、分布不一致で F・μ を算出しない）。
出力：`expfam/results/param_accuracy_20261218/<A1|A2|R1A|R3|YM>/{per_fit,per_dataset,by_condition,not_evaluable}.csv`・`runinfo.json`、`summary/`（表 3 つ・図 2 つ）。

## 1. 保存状態（FACT）

| 実験 | per_fit の OK 行 | 評価 | NPZ SHA-256 一致 | 再生成データの X/Y ハッシュ一致 | 保存 rmse_c_mean と再計算の一致 | NPZ の所在 |
|---|---:|---:|---:|---:|---:|---|
| A1 | 480 | 480 | 480 | 480 | 480 | `D:/tento/kennkyu-fmain/expfam/results/formal_main_20261207/a1/run/states/` |
| A2 | 800 | 800 | 800 | 800 | 800 | 同 `a2/run/states/` |
| R1A | 1080 | 1080 | 1080 | 1080 | 1080 | `D:/tento/kennkyu-r1r3/expfam/results/formal_r1r3_20261207/r1a/run/states/` |
| R3 | 1880 | 1880 | 1880 | 1880 | 1880 | 同 `r3/run/states/` |
| YM（Y-MISSPEC） | 80 | 80 | 80 | 80 | 80 | `D:/tento/kennkyu-thesis-experiments/expfam/results/formal_y_misspec_20261216/run/states/` |

- 保存変数：`Z_samples`（最終反復の MC 標本、n×K×10）、`Z_est`（推定器自身の点推定）、`F`、`mu`、`sigma`（Σ_X、**分散**の対角行列：A1-O の真値 0.1 に対し 0.098 で確認）、`w0`、`w`、`q_after`/`q_before`。A1/A2 のみ `sigma_y`（**標準偏差**）。R1A/R3/YM-B は σ_Y を NPZ に持たない（YM-B の σ̂_Y は per_fit の `sigma_y_hat`）。
- 真値は NPZ に保存されていない。凍結済みの生成コード（`formal_main_design` / `formal_r1r3_design`）を data_seed から再実行して再生成し、X・Y のハッシュが per_fit と全件一致した。学習 mask（A2）も `fair_x_design.test_mask(data_seed)` で再生成。
- 再推定は不要（全件算出可能、欠損 0、算出不能 0）。初期値の値は保存されていないが init_seed から再生成できる（今回の評価には不要）。

## 2. 評価方法（数学的な扱い）
- **Z**：中心化した直交 Procrustes 後の RMSE（既存の `rmse_c_mean` と同一。事後平均＝最終反復 10 標本の平均）。`Z_est` 版と、回転不変なグラム行列 ZZᵀ の相対誤差も算出。
- **F**：Procrustes 回転 R（Ẑ→Z）で F̂R と F を比較（z ≈ Rᵀẑ ⇒ Fz ≈ (F̂R)ẑ）。回転に依らない FF̂ᵀ の相対誤差とノルム比 ‖F̂‖/‖F‖ も算出。**推定分布が生成分布と同じ列だけ**（リンクの尺度が違う列は引き算に意味がない）。
- **μ**：生の RMSE と、Z の標本平均での切片 μ + F z̄ の RMSE。scale_Z は Z を中心化しないため、μ と F z̄ が交換しうる。
- **w, w0**：Y の推定分布が生成分布と同じときだけ ŵ − w、ŵ0 − w0（z_iᵀz_j は回転不変なので Procrustes 不要）。
- **条件付き平均**：観測値ではなく**真の条件付き平均** g⁻¹(μ + F z)・g⁻¹(w0 + w z_iᵀz_j) と、推定値の g⁻¹ を MC 標本で平均したものを比較（データ尺度なので分布の誤指定どうしでも比べられる）。nRMSE = RMSE / 真の条件付き平均の SD（分布ごと）。
- **初期値**：主はデータ内で 2 初期値の平均（初期値は独立データでない）。参考に「真値を使って良い方を選ぶ」**オラクル最小**と、真値を使わない **Q_strict 最大**の初期値も示す。元論文（Mikawa 2024 §4.1）の表は「10 試行×全反復の最小 RMSE」で、オラクル最小よりさらに楽観的な定義。

## 3. 主な結果（OBSERVED、10 データ平均。初期値 2 件を平均後）

### 3.1 正しく指定したとき（表 `summary/table_correct_spec.csv`）
| 量 | 典型値 | 条件による違い |
|---|---|---|
| Z RMSE | 0.10（A2 Gs：Y 情報大）〜0.74（A2 Gm/P の Bernoulli-X） | 情報量で決まる（既報） |
| F 相対誤差（Poisson・Gaussian 列） | 0.15–0.26（R3 mode B の d = 60 で 0.47） | ノルム比 0.98–1.05（ほぼ偏りなし） |
| **F 相対誤差（Bernoulli 列）** | **0.30–1.10** | **ノルム比 1.07–1.60：負荷を過大に推定**。K が大きく、Y の情報が少ないほど大（A2 P-bernoulli K7：1.60） |
| μ RMSE | Poisson・Gaussian 0.04–0.19、**Bernoulli 0.20–0.74** | Bernoulli は K とともに増大（R1A M-COR：K1 0.27 → K9 0.69） |
| w 相対誤差 | −6%〜+3%（K = 1 で −6%） | 系統的な偏りは小さい |
| w0 誤差 | ±0.03（K ≤ 6）、**−0.05〜−0.10（K 7–9）** | 大きい K で負方向 |
| Σ_X（Gaussian、分散） | 0.92–1.01（真値 1）、A1-O 0.09–0.10（真値 0.1） | K = 7 でやや過小（0.92–0.95） |
| σ_Y（Gaussian-Y、SD） | 0.994–1.004（真値 1） | 正確 |
| E[y|z] nRMSE | 0.13（Gs）〜0.90（Gm/P の Bernoulli-X） | Z の精度と連動 |

図：`summary/fig_r1a_vs_k.*`（K_TRUE 1–9）、`summary/fig_r3_vs_d.*`（d 5–60）。d を増やすと Z RMSE は 0.27 → 0.22 に下がる（mode A）が、Bernoulli 列の μ・FFᵀ の誤差は d とともに減らない。

### 3.2 誤指定・縮約モデル（データ尺度、表 `summary/table_misspec_datascale.csv`）
| 比較 | Z RMSE | E[x|z] nRMSE | E[y|z] nRMSE |
|---|---|---|---|
| A2 P-poisson K3：正（F1）／X Gaussian（FG）／X 不使用（YO） | 0.345 / 0.443 / 0.836 | 0.22 / 0.40 / — | 0.49 / 0.72 / 0.97 |
| A2 P-poisson K7：同上 | 0.368 / 0.533 / 0.799 | 0.19 / 0.53 / — | 0.55 / 0.75 / 0.92 |
| A1 PB K7（Y Bernoulli）：F1 / FG | 0.237 / 0.327 | 0.14 / 0.55 | 0.37 / 0.43 |
| A1 BB（Bernoulli-X）：F1 / FG | 同じ（0.271 / 0.271） | 同じ | 同じ |
| YM-B（Y を Gaussian）K3 / K7 と A（R1A P-COR） | 0.272 / 0.294 対 0.255 / 0.260 | 0.19 / 0.26 対 — | **0.53 / 0.58 対 0.375 / 0.396** |
| YM-P（Y を Gaussian）K3 / K7 と A（A2 F1） | 0.343 / 0.368 対 0.345 / 0.368 | 0.22 / 0.19 | **0.52 / 0.58 対 0.49 / 0.55** |
| A1-O：μ 固定 0（F0）／正式（F1） | 0.536 / 0.168（K3） | 0.28 / 0.09 | 0.58 / 0.26 |

- Poisson-X を Gaussian で推定すると、Z だけでなく**属性の条件付き平均の誤差が 2–3 倍**になる。Bernoulli-X では Gaussian で推定しても差がない（既報の Z の結果と同じ）。
- YM-P（真 Y Poisson）では Y を Gaussian にしても Z RMSE はほぼ変わらないが、**Y の条件付き平均の nRMSE は 0.49 → 0.52（K3）、0.55 → 0.58（K7）とわずかに悪化**した。Z の回復だけでは分布指定の影響を測りきれない例。

### 3.3 初期値の扱い（`summary/table_init_handling.csv`）
| 実験 | 初期値平均 | オラクル最小 | Q_strict 選択 | 2 初期値の差の平均（最大） |
|---|---:|---:|---:|---|
| A1 | 0.2652 | 0.2632 | 0.2652 | 0.004（0.055） |
| A2 | 0.5483 | 0.5409 | 0.5467 | 0.015（0.228） |
| R1A | 0.2757 | 0.2731 | 0.2753 | 0.005（0.032） |
| R3 | 0.2558 | 0.2537 | 0.2555 | 0.004（0.021） |
| YM | 0.3194 | 0.3169 | 0.3184 | 0.005（0.015） |

初期値による差は小さく（平均 0.004–0.015）、Q_strict での選択は初期値平均とほぼ同じ。オラクル最小は真値を使うので本文の主指標にしない。

## 4. 言えること・言えないこと
- 言える（OBSERVED）：正式モデルは、正しく分布を指定すれば w・w0・σ_Y・Σ_X と Poisson/Gaussian 列の F・μ を小さな偏りで回復した（本条件・40 反復の範囲）。Bernoulli 列の F は過大、μ の誤差は大きく、K が大きいほど悪い。大きい K で w0 は負に偏る。
- 解釈（HYPOTHESIS）：Bernoulli 列は 1 列あたりの情報が少なく、負荷の大きさの推定が不安定になる（分離に近い状況・固定予算 Adam の M-step、KI-024）。この原因は未検証。
- 言えない：40 反復で**収束した**とは言えない（固定反復まで計算できたことだけ）。条件付き平均の nRMSE は分布間で尺度が異なるため、分布をまたいだ大小比較はしない。A2 の Gs は 5 データ。

## 5. 再現方法
```
python tools/research_audit/param_accuracy_formal.py A1 A2 YM R1A R3 --workers 4
python tools/research_audit/summarize_param_accuracy.py
```
NPZ の場所は `--states-root` で変更できる（既定は上表のローカル原本。OneDrive の複製は `OneDrive/research_backups/formal_model_backup_20261217/data/<worktree>/...`）。実行環境：Python 3.13.14、NumPy 2.3.5（`runinfo.json`）。

## 6. 追記（2026-12-18）：Bernoulli 列の誤差の原因（既存データのみ、新しい fit なし）
コード：`tools/research_audit/bernoulli_column_diagnosis.py`。出力：`expfam/results/param_accuracy_20261218/bernoulli_diagnosis/{per_column.csv, summary.csv, runinfo.json}`（9,000 列×fit、NPZ・データハッシュ照合済み）。
対象：A1 BB（F1）、A2 P-bernoulli（F1）、R1A I（M-COR、同じ fit の Poisson・Gaussian 列と比較）。
参照計算：各 Bernoulli 列を**真の Z** に対してロジスティック回帰した最尤推定（切片あり、Newton）。研究モデルの fit ではなく、「Z を推定すること」の影響と「ロジスティック尤度そのものの小標本での性質」を分けるための計算。全列で収束した。

| 対象 | K | ‖F̂‖/‖F‖ の中央値：正式モデル | 同：真の Z でのロジスティック回帰 | μ の絶対誤差：モデル / 参照 | 2 初期値間の相関（log 比） |
|---|---|---|---|---|---|
| A1 BB | 3 / 7 | 1.15 / 1.21 | 1.11 / 1.18 | 0.16 / 0.16、0.22 / 0.21 | 0.99 / 0.98 |
| A2 P-bernoulli（Y の情報が少ない） | 3 / 7 | 1.34 / 1.43 | 1.19 / 1.21 | 0.24 / 0.19、0.38 / 0.23 | 0.94 / 0.95 |
| R1A I（M-COR） | 1–9 | 1.00–1.19 | 1.04–1.19 | 0.17–0.50 / 0.17–0.36 | 0.97–0.99 |
| 同じ R1A fit の Poisson 列 / Gaussian 列 | 1–9 | 0.99–1.04 / 1.02–1.04 | — | 0.05–0.07 / 0.06–0.09 | — |

- **OBSERVED**：真の Z を使っても、ロジスティック回帰の負荷はほぼ同じ程度に過大になる（A1・R1A ではモデルと参照の差は小さい）。過大推定の大部分は、1 列あたり n = 150 個の 0/1 から負荷を推定するときの最尤推定の偏り（0 から離れる方向）と整合する。
- **OBSERVED**：Z の推定が悪い A2 P-bernoulli（Z RMSE 約 0.72）では、モデルの比（1.34〜1.43）が参照（1.19〜1.21）を上回り、μ の誤差も大きい。Z の推定誤差が上乗せされていると読める。
- **OBSERVED**：2 初期値間の相関が 0.94〜0.99 と高く、初期値の偶然ではなくデータで決まる系統的な誤差。陽性率の偏った列・真の負荷が小さい列ほど比が大きい傾向（A1・A2）。
- **HYPOTHESIS（未検証）**：固定予算の Adam による M-step（KI-024）の寄与は、既存データからは分離できない。Firth 型の補正などの検証は新しい実験になるため行っていない。
- 修論での扱い（案）：Bernoulli 列の負荷と切片は「0/1 の 1 列から得られる情報が少ないため不確かで、大きさを過大に推定しやすい」と限界として書き、Z の回復や条件付き平均の評価を主にする。
