# 優先実験の研究仕様書（実装前、2026-11-30、r2）

- 状態：**DRAFT（未凍結・未承認）**。この文書は実験の設計で、凍結 protocol ではない。コード実装・pilot・本実験は、研究者の承認（Human Gate）まで始めない。
- **版**：r2（同日の設計レビューを反映）。r1 は commit `ecdeed2`。r1 からの変更点・理由・根拠は [`design_review_r2_20261130.md`](design_review_r2_20261130.md)（forward update の記録）。
- 対象：[`experiment_prioritization.md`](experiment_prioritization.md) で P0 にした 2 件。
  - **P0-1 MIX-K-INFO**：混合分布 X と、z についての期待 Fisher 情報行列をそろえた Gaussian-X で、C_Q の K 選択に差があるか。Y の観測率も変える。Q1・Q5 に答える。
  - **P0-2 MISSPEC-K**：X または Y の観測モデル（family）を誤指定すると、選ばれる K は正しい fit から変わるか。Q3 に答える。
- 数値・根拠の出典は [`experiment_gap_analysis.md`](experiment_gap_analysis.md) の F1〜F11 と D1〜D6、レビューで確認した事実 V1〜V12（[`design_review_r2_20261130.md`](design_review_r2_20261130.md) §1）。
- 推奨する実行順序：P0-2 → P0-1。

リンクはすべて固定 commit を指す。

---

## 1. P0-1 MIX-K-INFO

### 1.1 研究背景

- 混合 X（G5/B5/P5）の K 選択は、高い K_TRUE で C_Q が過小選択した（追加 C：K_TRUE=7 で 6/10、9 で 0/10。F8）。単一分布の系列（K-exp2）との比較は、生成器・seed・family の構成が違い、公平性は C（FC-17）。
- Z・F・Y を共有した単一分布と混合の比較は 2026-09 に行ったが、K_GEN=3・強い Gaussian-Y で全構成が 10/10 の天井だった（F4）。
- Exp B は、Fisher 情報の trace をそろえた Gaussian が Poisson と同じく過小選択することを示した。一致させたのは trace だけで、混合 X ではない。
- K 選択で Y の観測率を変えた実験はない（Q5）。

### 1.2 Research Question

全 X 列で Z と F を共有するとき、

- **RQ1-a**：混合 X（M-BGP）と、**真の F で z についての期待 Fisher 情報行列が一致する** Gaussian-X（G-INFO）で、臨界段の C_Q の差 G（1.9 節）は違うか。違うとすれば、その大きさは事前に決めた許容幅 δ を超えるか。
- **RQ1-b**：その差は、学習に使う Y の観測率 ρ で変わるか。
- 副次：同じ Z・F・Y の上で、単一分布の構成（H-G・H-P・H-B）と M-BGP の K 選択はどう違うか（記述的）。

この実験で答えられるのは「z についての期待 Fisher 情報行列を一致させた対照と、どれだけ違うか」までである。**「K 選択は情報量だけで説明できる」は、どの結果からも主張しない**（1.12 節の残る交絡）。

### 1.3 仮説（事前登録する。どの結果も報告する）

- **H1（同等性）**：$|\Delta_{\rm mix}(\rho)|<\delta$。z についての期待 Fisher 情報行列が同じなら、G の差は小さい。根拠は C_Q の列ごとの加法性（D5）と、Exp B で trace をそろえた GM と P の差が小さかったこと（GM−P の G の差：平均 +28.9、SD 63.4、10 データ。V9）。
- **H1'（差あり）**：$\Delta_{\rm mix}(\rho)\neq0$。z についての期待情報以外の要因（1.12 節）が G を変える。
- **H2（Y の観測率）**：ρ を下げると、すべての構成で G が下がる（Y の改善がおよそ ρ 倍になる。D6、V3）。
- 方向を決めない副次の問い：H-B（Bernoulli-X）は、天井でない条件で K 選択がどうなるか。

### 1.4 既存実験との違い

| 既存 | 違い |
|---|---|
| 2026-09 per-column mixed-X（`d610a8d`） | Gaussian-Y・K_GEN=3 の天井条件 → Bernoulli-Y・K_TRUE=7・regime b・ρ 因子。情報量をそろえた対照を追加 |
| 追加 C（`9d12dc4`） | 単一分布の対照がない → 同じ Z・F・Y で 5 構成を対応比較 |
| Exp B（`1ef9096`） | trace だけ一致・単一分布・K_TRUE=9 → z についての期待 Fisher 情報**行列**を一致・混合 X・K_TRUE=7・ρ 因子 |
| #27・#31 | Z の回復が指標 → K の選択が指標 |

### 1.5 モデルと実装上の基準（AGENTS.md §1 のモデル、変更しない）

$$
z_i\sim N(0,I_K),\quad
y_{ij}\sim\mathrm{Bernoulli}(\sigma(w_0+w\,z_i^\top z_j))\ (i<j),\quad
x_{il}\sim\mathrm{ExpFam}_{f(l)}(\eta=f_l^\top z_i)
$$

- モデルは `DualExpFamLSMPerColumnConsistent`（系列 E-3、**prototype・本文採用不可**）。H-* も同じクラスで fit し、実装クラスの違いを持ち込まない。
- **実装上の C_Q（コードで確認、V1〜V4）**：
  $$C_Q(K)=-2\Big[\tfrac1L\sum_{l}\big(\ln p(\tilde Z^{(l)})+\ln p(X\mid\tilde Z^{(l)},\hat F,\hat\Sigma)+\textstyle\sum_{(i,j)\in O,\,i<j}\ln p(y_{ij}\mid\tilde Z^{(l)},\hat w_0,\hat w)\big)+c\Big]+p_K\ln n$$
  - $\tilde Z^{(l)}$ は `scale_Z` で尺度をそろえた E-step のサンプル。尤度の項にも同じ $\tilde Z$ を使う。そのため $-2\ln p(\tilde Z)=nK(1+\ln2\pi)$ はデータによらない定数になる。
  - $O$ は学習の mask（`train_mask`）で観測したペア。test のペアと未観測のペアは、E-step・M-step・strict Q のどこにも入らない（R1 で数値確認する）。
  - $c$ は正規化定数（Poisson 列の $-\sum\ln x!$。Y の補正は $O$ の上だけ）。
  - $p_K=Kd-K(K-1)/2+(\text{Gaussian 列の数})$。$w_0,w$ は数えない。$n$ は**ノード数**で、ρ によらない。
- C_Q は Q ベースの完全データ型（ICL 型）で、**Schwarz BIC ではない**（KI-010）。Gaussian 列の数は K によらないので、G-INFO（15）と M-BGP（5）で p が違っても G には影響しない。

### 1.6 データ生成方法

- n=150、d=15、K_TRUE=7、regime b の信号：$F=sQ$（`build_full_rank_loadings`）、$s^2=0.5d/K$、$w=\sqrt{3/K}$、$w_0=-2.01409$（K-exp2 で凍結した regime b・K=7 の較正値、[preregistered_protocol §3](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/reports/k_selection_exp2_generalization/preregistered_protocol.md)）。
- 乱数の流れ（Exp B の方式、[frozen_protocol_B](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/1ef9096/expfam/results/k_selection/two_gaps_20261127/frozen_protocol_B.md)）：`default_rng(seed)` で Z と F、`[seed,11]` で Y、Gaussian の雑音 E は `[seed,22]`、Poisson は `[seed,33]`、Bernoulli は `[seed,44]`。**同じ replicate の 5 構成で Z・F・Y・w・w0 は同一で、X だけが違う。**
- X の構成（d=15）：

| 構成 | 列 1〜5 | 列 6〜10 | 列 11〜15 | 役割 |
|---|---|---|---|---|
| H-G | Gaussian（分散 0.1） | Gaussian（0.1） | Gaussian（0.1） | 単一分布 |
| H-P | Poisson | Poisson | Poisson | 単一分布 |
| H-B | Bernoulli | Bernoulli | Bernoulli | 単一分布 |
| **M-BGP** | Gaussian（0.1） | Bernoulli | Poisson | 混合（追加 C と同じ並び） |
| **G-INFO** | Gaussian（0.1） | Gaussian（分散 $1/c_l$） | Gaussian（分散 $1/c_l$） | M-BGP の対照 |

- G-INFO の分散（D4、V8 で独立に検証）：$\eta_l=f_l^\top z\sim N(0,s_l^2)$、$s_l^2=\lVert f_l\rVert^2$。Bernoulli の列は $c_l=\mathbb E[\sigma(\eta)(1-\sigma(\eta))]$（Gauss–Hermite 200 点、適応積分と照合）、Poisson の列は $c_l=e^{s_l^2/2}$。真の F から決定論的に計算し、データは見ない。
- 正規化・clip はしない。危険な率は既存の canonical 生成器と同じ規則で停止し、seed を救済しない。
- **Y の観測**：test の 10% を全条件で共通に固定し（Exp A の `a_masks` と同じ手順）、学習には残りの pool の割合 ρ を使う。$\rho\in\{1.0,0.3\}$、0.3 の学習ペアは 1.0 の部分集合。ρ=0.3 の学習ペアは約 $0.3\times0.9\times11{,}175\approx3{,}017$。
  - ρ=0.3 を選んだ理由（DERIVED の見込み、確認ではない）：追加 C（K_TRUE=9）の 6→7 の段で Y の改善は約 −250。0.3 倍で約 −75 になる。K=6→7 の固定コスト約 471（$425.68+9\times5.0106$、13 章 §4.2）に比べて、X の寄与が決定的になる。結果を見て ρ を変えない。
- データ数：10 replicate（根拠は 1.9 節の検出力）。seed は新しい系統（例：`33,261,201,000 + rep`）。凍結前に既存の seed manifest と重ならないことを確認する。

### 1.7 固定条件と変更条件

| 固定 | 変更（因子） |
|---|---|
| n=150、d=15、K_TRUE=7、regime b の信号、Bernoulli-Y、w0、L=10、MCEM 10 反復、2 初期値、`fail_fast`、候補 K=1..10、seed の規則、基準、同点規則 | X の構成（5）× ρ（2） |

### 1.8 比較モデル・選択基準

- PRIMARY の比較：M-BGP vs G-INFO（ρ ごと）。
- SECONDARY の比較：M-BGP・G-INFO と H-G・H-P・H-B（記述的）。ρ=1.0 と 0.3 の対応比較。
- 選択規則：データごと・候補 K ごとに 2 初期値の C_Q を非加重平均した $\bar C_Q(K)$ の、**候補 K=1..10 全体での最小**（差 $10^{-9}$ 以内は小さい K）。K-exp2 と同じ。
- 副次の基準：C_Lap（追加 C と同じ evaluator v1、Z_last から開始、max_iter 200。NOT_STATIONARY は事前に決めた 1 回だけ max_iter 400）。近似で、正しい基準とは扱わない。

### 1.9 評価指標・集計単位・推論

**3 つの量を区別する**

| 量 | 定義 | 意味 |
|---|---|---|
| $G$（主要） | $\bar C_Q(K_{TRUE}-1)-\bar C_Q(K_{TRUE})$ | 隣り合う 1 段だけの局所的な量。$G>0$ は K_TRUE が K_TRUE−1 に勝つこと |
| $G^{+}$ | $\bar C_Q(K_{TRUE}+1)-\bar C_Q(K_{TRUE})$ | 過大側の 1 段 |
| $M$（大域的な margin） | $\min_{K\neq K_{TRUE}}\bar C_Q(K)-\bar C_Q(K_{TRUE})$ | **選択が K_TRUE になる ⇔ $M>0$**（同点を除く） |

- $G>0$ は K_TRUE が選ばれるための必要条件にすぎない。選択は全候補での argmin で決まる（$M$）。G の差と選択の差は別々に報告し、一方から他方を推論しない。
- G を主要にした理由：選択（10 データの正解数）は離散で、10 対では差を検出しにくい（下の検出力）。G は連続量で、対応比較の精度が高い。

**主要評価項目と推論**

- 単位は独立に生成した replicate（10）。構成・ρ・初期値は独立な反復として数えない。
- 主要な対比：$\Delta_{\rm mix}(\rho)=\overline{G_{\text{M-BGP}}-G_{\text{G-INFO}}}$（ρ=1.0、0.3 のそれぞれ）。
- **3 通りの判定を事前に決める**（「CI が 0 を含む」を差がない証拠として使わない）：

| 判定 | 条件 |
|---|---|
| 差あり | 対応のある t の 95% 信頼区間が 0 を含まない（2 つの ρ を Holm で調整） |
| 同等（\|差\| < δ） | TOST：90% 信頼区間が $(-\delta,+\delta)$ に入る（各 ρ の有意水準 0.05、2 つの ρ を Holm で調整） |
| 判定不能 | どちらでもない。「差がない」とは書かない |

- 感度分析：paired bootstrap（seed 固定）、符号検定。
- **許容幅 δ（Human Gate H-2 で決める。データを見る前に凍結）**：候補は δ = 100（−2 × 対数尤度の単位、G と同じ尺度）。理由：
  - K=6→7 の固定コスト約 471 の約 21%。
  - Exp B で、z についての情報量の差が大きい G01 と GM の G の差（平均 569.2）の約 18%。
  - 追加 C（K_TRUE=7）の G のデータ間 SD（93.3）とほぼ同じ。これより小さい差は、データ間のばらつきに比べて小さい。
  - δ=50 にすると、10 replicate では同等性をほぼ示せない（下の見積もり）。
- 交互作用：$\Delta_{\rm mix}(0.3)-\Delta_{\rm mix}(1.0)$（記述と 95% CI）。C_Q の絶対値は ρ が違うと比べられない（Y の項のペア数が違う）。ρ をまたいで比べるのは、同じ ρ の中で作った対比の差だけにする。

**10 replicate で何が検出できるか**（V9。既存の CSV からの fit なしの見積もり）

| 量（Exp B、Z・F・Y 共有、K_TRUE=9、10 データ） | 値 |
|---|---|
| 対応のある差 G(GM) − G(P) の SD | 63.4（平均 +28.9） |
| → 10 replicate の 95% CI の半幅 | 約 45 |
| → 最小検出差（両側 α=0.05、検出力 80%） | 約 63 |
| → TOST で δ=100 を示すのに必要な replicate（真の差 0、検出力 80%） | 約 5 |
| → 同じく δ=50 | 約 17 |
| 選択の差（McNemar 正確検定） | 不一致が 6 対以上で同じ向きのとき初めて p < 0.05 |

- この SD は K_TRUE=9・trace 一致・単一分布の対で、P0-1（K_TRUE=7・混合・ρ 因子）にそのまま当てはまる保証はない。pilot は技術検査だけに使い、SD の推定に使わない（結果を見ることになるため）。そのため replicate 数は 10 のまま凍結し、δ が示せなかった場合は「判定不能」と報告する。replicate 数を増やす場合（例：20、計 4,000 fit）は凍結前に H-2 で決める。

**副次**：選んだ K の正解・過小・過大の数（Clopper–Pearson）、混同行列、基準の曲線、全段の $2\Delta\ell$ と固定コスト（C_Q の値から厳密に計算）、E-step サンプルによる family ごとの項の分解、$G^+$ と $M$、C_Lap の選択（INCOMPLETE は分母に残す）、K_TRUE での Procrustes RMSE(Z)、test の 10% での Y の held-out 対数スコア・AUC、初期値ごとの選択と一致率、最後の 2 反復の Q の相対変化（記述のみ）。

### 1.10 初期値と乱数 seed

- init_seed = 10·data_seed + t、mc_seed = 10·data_seed + 5 + t（t=0,1）。5 構成・2 つの ρ で同じ init/mc seed（対応設計）。
- 同じ seed でも、構成が違えば E-step の Newton の経路と乱数の消費の順序は同じにならない。seed の共有は「同じ乱数の流れから始める」ことだけを保証する。
- 初期化は観測データからの informed init。真値は fit に渡さない（`true_params_leak_check` と同じ test）。

### 1.11 推定・収束・失敗時の扱い

- `fail_fast`。retry・seed の変更・置換 fit・反復の追加はしない。FAILED は 1 回だけ記録する。
- G に必要な fit（K=6・7 の 2 初期値）が 1 つでも FAILED なら、その replicate の対比は欠測。選択に必要な 20 fit のどれかが FAILED なら INCOMPLETE。補完せず、分母は 10 のまま欠測数を併記する。
- 収束：10 反復の固定予算で、収束は主張しない。Q の相対変化と M-step での Q の減少回数を記録するが、ゲートにしない。
- STOP（技術的な条件だけ）：生成器の停止、較正値・情報量の照合の不一致、コードの hash の不一致、working tree が clean でない、出力先が既にある。結果の値を見て止めない。

### 1.12 比較の公平性：統制できる要因と残る交絡

| 要因 | M-BGP と G-INFO で | 根拠 |
|---|---|---|
| Z・F・Y・mask・init/mc seed・実装クラス・反復数・候補 K | 同一 | 生成と設計 |
| **z についての期待 Fisher 情報行列**（真の F、$z\sim N(0,I)$ で平均） | **一致** | D4（V8 で 2 経路の数値積分が 10⁻¹⁵ で一致） |
| ノードごとの z の情報 $\sum_l A_l''(f_l^\top z_i)f_lf_l^\top/\phi_l$ | **違う**。Gaussian は z によらず一定、Poisson は $e^{\eta}$ で大きく変わり、Bernoulli は飽和する | 期待値だけを一致させた |
| **loading F についての情報** | **違う**。f 方向と直交方向の比が Gaussian 1、Poisson $1+s^2$（s²=0.5 で 1.5）、Bernoulli 1 未満（s²=0.5 で 0.81） | V8 |
| 尤度の形（裾・歪み）。K−1 と K のモデルの KL 距離は、局所的な情報だけでは決まらない | 違う | $2\Delta\ell$ は大域的な当てはまりの差 |
| Gaussian 列の分散の推定数 | G-INFO 15、M-BGP 5 | p は K によらないので G に影響しないが、推定の誤差は残る |
| E-step の数値の経路・MC の経路 | 違う | 1.10 節 |
| 正規化定数・測度 | 違う（Gaussian は密度、他は確率質量） | G は同じ構成の中の K 間の差なので、測度の違いは打ち消す（V5） |

- したがって、同等性が示されても「この条件では、M-BGP と、z についての期待 Fisher 情報行列が同じ Gaussian-X の G の差は δ 未満だった」までしか言えない。差が出ても、上の残る要因のどれが原因かはこの設計では特定しない。
- H-* と M-BGP の比較は情報量が違うので、混合の効果の根拠にしない（記述のみ）。

### 1.13 期待する結果と解釈

| 判定 | 書けること | 書かないこと |
|---|---|---|
| 同等 | この条件で、M-BGP と G-INFO の G の差は ±δ 未満 | 「K 選択は情報量だけで決まる」「混ぜることに効果はない」 |
| 差あり | z についての期待情報行列を一致させても G が違う。原因は 1.12 節の残る要因のどれか（未特定） | 「混ぜると K 選択が良くなる／悪くなる」（一般化） |
| 判定不能 | 10 replicate では、差があるともないとも言えない | 「差がない」 |
| H2 と整合（ρ=0.3 で G が下がる） | 学習ペアを減らすと、この条件では C_Q の K 選択が下がる | Y の観測率の一般法則 |

### 1.14 失敗しても得られる知見

- 判定不能でも、δ と対応 SD の推定値が次の設計に使える。
- C_Lap が多く INCOMPLETE になれば、per-column＋mask での C_Lap の数値的な限界として記録する。

### 1.15 予備検査（技術だけ。科学的な値は見ない）

1. 生成器の不変量：rank F = 7、平均行ノルム² = 0.5、Y の対称性と対角 0、5 構成で Z・F・Y の hash が一致、G-INFO と M-BGP の期待情報行列の相対差 < 10⁻¹⁰（2 経路）。
2. 実装の確認（R1〜R3）：per-column クラス＋mask で、未観測の Y を変えても strict Q・E-step・M-step が変わらない（Exp A の `mask_checks` の方式）。H-* で per-column クラスと scalar クラスが一致（Bernoulli-Y・mask あり）。per-column＋mask の C_Lap の勾配・Hessian を数値微分と照合。
3. 技術 pilot：別の seed の 1 replicate × 5 構成 × 2 ρ × K∈{6,7} × 1 初期値 = 20 fit と、同一 seed の再現 1 fit。確認するのは有限性・時間・NPZ の再読み込みでの C_Lap の再現だけ。

### 1.16 必要な fit 数

本実験 10 × 5 × 2 × 10 × 2 = **2,000 fit**（20 replicate なら 4,000）。pilot 21 fit。C_Lap は保存状態で評価。

### 1.17 推定計算量

1 fit の中央値 68.8 s（追加 C、同じクラス・n・d・L・反復数、4 並列。F9）から CPU 約 38 時間、8 並列で wall 約 5 時間（UNVERIFIED。pilot で測る）。C_Lap の評価時間・保存容量は pilot で測る。

### 1.18 実装の再利用

| 再利用できるもの | 新しく必要なもの |
|---|---|
| `run_em_experimental`（`family_x_list`＋`train_mask`）、`DualExpFamLSMPerColumnConsistent`、`build_full_rank_loadings`、Exp A の mask の手順、追加 C の C_Lap ラッパと項の分解、Clopper–Pearson | 5 構成の生成関数、期待情報の計算と照合、runner、凍結 protocol、解析スクリプト（TOST・Holm を含む。本実験前に commit、偽データで test）、独立集計 |

### 1.19 未解決の前提条件

- R1〜R3。
- δ の値と replicate 数（H-2）。
- 混合 X の識別可能性（K_TRUE = K* か）は未証明（T7）。評価は K_TRUE との一致だけ。
- 系列 E-3 は prototype。

### 1.20 Human Gate

- 実装の開始前：H-1、H-3。
- pilot の開始前：H-P1（R1〜R3 の結果の確認）。
- 本実験の開始前：H-2（δ・replicate 数・主要評価項目の凍結）、H-6。
- 一覧は [`experiment_prioritization.md`](experiment_prioritization.md) §6。

---

## 2. P0-2 MISSPEC-K

### 2.1 研究背景

- 誤指定の実験（fixed Exp4、M1、E1、MX2、Exp A）はすべて K を固定していた（F5）。K を選んだ実験はすべて正しい family で fit していた。
- K-exp2 regime a では、正しい family の C_Q が全 20 セルで 10/10 だった（F7）。

### 2.2 Research Question

正しい family なら C_Q が K_TRUE を選ぶデータで、fit する観測モデルを誤指定すると、選ばれる K は**正しい fit で選ばれた K から**変わるか。変わるなら、どの向きか。

### 2.3 仮説（向きは事前に決めない）

- **H-over**：誤指定で残った当てはまりの悪さを余分な次元が吸収し、過大選択になる。
- **H-under**：誤指定のもとで $2\Delta\ell$ が固定コストに届かず、過小選択になる。
- **H-null**：選ばれる K は変わらない。
- 主要な推論は両側。

### 2.4 既存実験との違い

| 既存 | 違い |
|---|---|
| fixed Exp4・M1・E1・MX2・Exp A | K 固定 → K=1..10 から選ぶ |
| K-exp2・Exp B・追加 C | 正しい family だけ → 誤った family を当てる |

### 2.5 誤指定のもとでの推定対象（estimand）

- 誤指定したモデルには「正しい K」がない。データの真の分布は誤ったモデルの族に入っていないので、各 K での最良近似（KL を最小にするパラメータ）に対して基準が決める K（K† と書く）は、K_TRUE と一致する理由がない（DERIVED）。
- したがって、**主要な推定対象は「同じデータでの、正しい fit から選択 K がどれだけ変わるか」** $\Delta K=\hat K_{W}-\hat K_{\rm correct}$ とする。正の arm はこのデータで 10/10 が K_TRUE なので、数値としては $\hat K_W-K_{TRUE}$ と同じになる。
- 「誤指定でも K_TRUE を選んだ」は「正しい fit と同じ K を選んだ」という記述で、誤指定モデルで K を正しく推定できた証拠ではない。逆に K_TRUE と違う K は「誤った K」ではなく、誤ったモデルのもとで C_Q が選ぶ K。
- K_TRUE との一致は記述統計として報告する。

### 2.6 データ

- **新しいデータは作らない。** K-exp2 regime a の凍結 seed（`data_seed = 20261125000 + 100000·series_idx + 1000·K_TRUE + rep`、O=0・A=1・B=2・C=3。F10）で canonical-clean-v1 を再生成し、使う**全データ**（3 系列 × 2 K_TRUE × 10 = 60）で `main/per_fit.csv` の `x_hash`・`y_hash` と一致を確認する。1 つでも一致しなければ STOP。
- K_TRUE ∈ {3, 7}、各 10 replicate。K_TRUE=3 のデータは regime a・b で共有しているが、使うのは regime a だけ。

### 2.7 arm：何を変えているか

| arm | データ（真の X/Y） | fit する X / Y | 変わるもの |
|---|---|---|---|
| 正（既存または再実行） | 系列 A・C・O | 真と同じ | — |
| **W1** | 系列 A（Poisson/Bernoulli） | Gaussian / Bernoulli、X は生のまま | X の観測モデル（分散関数・リンク・support・正規化）、分散パラメータ d 個、informed init と E-step の経路 |
| **W2** | 系列 A | Gaussian / Bernoulli、X を列ごとに中心化 | W1 ＋ データの変換（列平均を引く） |
| **W3** | 系列 C（Bernoulli/Gaussian） | Poisson / Gaussian | X の観測モデル（分散関数 $e^\eta$ vs $\sigma'(\eta)$）、init と E-step の経路。パラメータ数は同じ |
| **W4** | 系列 O（Gaussian/Bernoulli） | Gaussian / Poisson | Y の観測モデル。パラメータ数は同じ |

- どの arm も、変えるのは「fit する観測モデル」と、それに必ず付いてくるもの（分散パラメータの有無、family ごとの informed init、E-step の数値の経路）である。**「family のラベルだけを変えた」とは書かない。** これらを family から切り離すことは、このモデルではできない。
- W1 と W4 は、データの support は両立するが、W1 では Gaussian に切片がないため、count の列平均（$\mathbb E[x]=e^{s^2/2}>0$）が当てはまらずに残る。これは「count に切片なしの Gaussian を当てた」ことの一部として扱う。
- **W2 の解釈**：列の中心化は、各列に切片（標本平均で固定）を足した Gaussian モデルと同じ。
  - W2 − W1：誤指定した Gaussian の中での、切片（中心化）の効果。
  - W1 − 正：切片なしの Gaussian への誤指定の効果。
  - W2 − 正：誤指定と中心化を合わせた効果。
  - 正しい Poisson のほうは中心化できない（負の値が出て support から外れる）ので、「中心化の効果」を正しい family の側で測ることはできない。W2 は W1 との比較でだけ解釈し、単独で「分布の誤指定の効果」とは読まない。
- 固定：n=150、d=15、regime a の信号、L=10、MCEM 10 反復、2 初期値、`fail_fast`、候補 K=1..10、seed の規則（K-exp2 と同じ init/mc seed）、選択規則。

### 2.8 正の arm を再利用するための事前の判定手順

**結果の値を見て規則を変えないため、次の手順を凍結 protocol に書き、誤った arm の fit を 1 つも実行する前に実行して、結果を `reuse_decision.json` として commit する。** 判定に使うのは正の arm の再現だけで、W1〜W4 の値は使わない。

| 段階 | 確認すること | 合格の条件 |
|---|---|---|
| S1 コード | K-exp2 の `protocol_v2/protocol.json` の `code_sha256` にある 13 ファイルと、**その一覧にない import 先**（`objective_consistent_numerics.py`、`model_dual_expfam_percolumn.py`、`model_dual_expfam_nb.py`、`diagnostics.py` ほか、import をたどって機械的に列挙したもの）の SHA-256 を、実行時の head と `d4e5eb9` で比べる | すべて一致 |
| S2 環境 | python・numpy・scipy の版、BLAS のスレッド数（1）、platform を記録 | K-exp2 の runinfo にある項目（python 3.13.14、numpy 2.3.5、BLAS 1）は一致。**scipy の版は K-exp2 の runinfo に記録がない**ので照合できず、S4 に任せる |
| S3 データ | 60 データすべての `x_hash`・`y_hash` | すべて一致（不一致なら STOP） |
| S4 再実行 | 事前に決めた 6 fit（3 系列 × K_TRUE{3,7} の rep 0、K=K_TRUE、初期値 t=0）を再実行し、`Q_strict` と `C_Q` を比べる | **ビット単位で一致**（float64 のビット列が同一。`float.hex` で比較） |

- **判定**：S1・S3・S4 がすべて合格なら REUSE（既存の fit の C_Q を使う）。1 つでも不合格なら RERUN（正の arm 1,200 fit を同じ規則で再実行し、既存の fit は使わない）。
- **ビット一致と許容誤差の区別**：S4 の合否はビット一致だけで決める。数値の許容誤差（例：相対誤差 $10^{-10}$）での一致は、診断として記録するが判定には使わない。許容誤差で再利用を認めると、「どの程度の差なら選択に影響しないか」を結果の近くで判断することになるため。RERUN の費用は約 3 時間で、許容誤差の規則を作る利点より小さい。
- RERUN の場合も、既存の K-exp2 の fit は変更・上書きしない。新しい出力先に書く。

### 2.9 評価指標と集計単位

- 単位：replicate（arm × K_TRUE ごとに 10）。初期値は反復として数えない。
- **主要評価項目**：arm × K_TRUE ごとの $\Delta K=\hat K_W-\hat K_{\rm correct}$ の分布と、変化しなかった・小さい側に変わった・大きい側に変わった数（Clopper–Pearson の 95% CI）。
- 副次：全段の $2\Delta\ell$ と固定コスト（C_Q の値から厳密に計算）、$G$・$G^+$・$M$（P0-1 と同じ定義）、C_Lap の選択（W1・W2・W4。Gaussian-Y の W3 は対象外。INCOMPLETE は分母に残す）、K_TRUE での Procrustes RMSE(Z)（正 vs 誤、対応あり）、初期値ごとの選択と一致率、最後の Q の相対変化。
- 正の arm の RMSE(Z) には K-exp2 の NPZ（git 管理外、`states_sha256_manifest.csv`）が必要。SHA-256 が一致しない、または読めない場合は、RMSE(Z) を副次から外す（凍結前に決める）。
- 10 replicate の検出力：変化の数が 0/10 なら、変化率の 95% 上限は 0.31。10 データで言えるのは「大きな変化があるか」まで。

### 2.10 初期値と乱数 seed

K-exp2 と同じ：init_seed = 10·data_seed + t、mc_seed = 10·data_seed + 5 + t（t=0,1）。正と誤の arm で同じ seed。

### 2.11 推定・収束・失敗時の扱い

P0-1 の 1.11 と同じ。support の検査（`validate_xy`）は W1〜W4 のどれでも通る。`allow_support_mismatch` は使わない。

### 2.12 比較の公平性

- 同じデータ・同じ seed・同じ反復数・同じ基準で、fit する観測モデルだけを変える（2.7 節の付随する違いを含む）。
- 誤指定は 4 種類・2 つの K_TRUE だけで、一般の誤指定については言えない。

### 2.13 期待する結果と解釈

| 結果 | 書けること |
|---|---|
| どの arm でも ΔK = 0 | この 4 種類の誤指定では、C_Q の選択 K は正しい fit と変わらなかった |
| 大きい側に変わる | 誤指定で残った当てはまりの悪さを、余分な次元が吸収した可能性（HYPOTHESIS。項の分解で確認する） |
| 小さい側に変わる | 誤指定のもとでは、K を増やしたときの改善が固定コストに届かなかった |
| W1 と W2 で違う | 切片なしの Gaussian では、列平均の当てはまりの悪さが K の選択を変える（KI-018・CORA-SH1 GXc と関係づける） |

### 2.14 失敗しても得られる知見

変化がなくても、「family を誤ると K も誤る」という懸念に対する否定的な証拠になる（10 データの範囲で）。

### 2.15 予備検査（技術だけ）

1. 60 データの再生成と hash の照合（fit なし）。
2. 2.8 節の S1〜S4（S4 の 6 fit は判定のための再現で、本実験に入れない）。
3. 別の seed の pilot データ 1 つで W1〜W4 を K=K_TRUE で各 1 fit（有限性・時間）。

### 2.16 必要な fit 数

本実験 4 arm × 2 K_TRUE × 10 × 10 K × 2 初期値 = **1,600 fit**。RERUN の場合は正の arm 3 系列 × 2 × 10 × 10 × 2 = **+1,200 fit**。予備 10 fit。

### 2.17 推定計算量

1 fit の中央値 56〜77 s（K-exp2 の系列ごと、8 並列。F9）から CPU 約 31 時間、8 並列で wall 約 4 時間。RERUN の場合は約 +3 時間。

### 2.18 実装の再利用

- K-exp2 の runner・生成器・解析の形式を使える。**K-exp2 の runner と `k_exp2_design.py` は `main` にない**（未 merge の `9d12dc4` にだけある）。実装は `9d12dc4` から分けた新しいブランチで行う必要がある（H-12）。
- 新しく必要なのは、arm の設定、hash 照合、S1〜S4 の判定スクリプト、凍結 protocol、解析スクリプト（本実験前に commit、偽データで test）。

### 2.19 未解決の前提条件

- 2.8 節の判定（REUSE / RERUN）。
- K-exp2 の NPZ の SHA-256 の照合（RMSE(Z) を使う場合）。
- Gaussian-X の K_TRUE=7 は識別の十分条件の上限。

### 2.20 Human Gate

- 実装の開始前：H-4、H-12。
- pilot の開始前：なし（予備検査は技術的なもので、H-4 の範囲）。
- 本実験の開始前：`reuse_decision.json` の確認（H-P2）、H-5、H-6。
