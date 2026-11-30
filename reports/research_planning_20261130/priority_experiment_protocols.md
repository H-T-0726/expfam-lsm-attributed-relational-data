# 優先実験の研究仕様書（実装前、2026-11-30）

- 状態：**DRAFT（未凍結・未承認）**。この文書は実験の設計で、凍結 protocol ではない。コード実装・pilot・本実験は、研究者の承認（Human Gate）まで始めない。
- 対象：[`experiment_prioritization.md`](experiment_prioritization.md) で P0 にした 2 件。
  - **P0-1 MIX-K-INFO**：混合分布 X は K 選択を変えるか（情報量・Y の観測率を統制）。Q1・Q5 に答える。
  - **P0-2 MISSPEC-K**：family を誤指定すると K 選択は変わるか。Q3 に答える。
- 数値・根拠の出典は [`experiment_gap_analysis.md`](experiment_gap_analysis.md) の F1〜F11（本作業で一次資料から確認した事実）と D1〜D6（導出）。
- 推奨する実行順序：P0-2 → P0-1（P0-2 は新しいコードがほぼ不要で、既存データを再生成して使える）。

リンクはすべて固定 commit を指す。

---

## 1. P0-1 MIX-K-INFO：情報量と Y の観測率を統制した、混合分布 X の K 選択

### 1.1 研究背景

- 混合 X（G5/B5/P5）の K 選択は、高い K_TRUE で C_Q が過小選択した（追加 C：K_TRUE=7 で 6/10、9 で 0/10。F8）。単一分布の系列（K-exp2）との比較は、生成器・seed・family の構成が違い、公平性は C（FC-17）。
- Z・F・Y を共有した単一分布と混合の比較は 2026-09 に行ったが、K_GEN=3・強い Gaussian-Y で全構成が 10/10 の天井だった（F4）。
- Exp B は、Fisher 情報の trace をそろえた Gaussian が Poisson と同じく過小選択することを示したが、一致させたのは trace だけで、混合 X ではない。
- per-column の同時利用の利点は、Z の回復では sparse-Y でだけ大きかった（#27）。K 選択で Y の観測率を変えた実験はない（Q5）。

### 1.2 Research Question

全 X 列で Z と F を共有するとき、

- **RQ1-a**：異なる分布を混ぜた X（M-BGP）は、**期待 Fisher 情報行列が同じ** Gaussian-X（G-INFO）と比べて、C_Q による K の選択を変えるか。
- **RQ1-b**：その差（または差がないこと）は、学習に使う Y の観測率 ρ で変わるか。
- 副次：同じ Z・F・Y の上で、単一分布の構成（H-G・H-P・H-B）と混合（M-BGP）の K 選択はどう違うか（記述的）。

### 1.3 仮説（事前登録する。どちらの結果も報告する）

- **H1（情報量仮説）**：C_Q の基準は列ごとの対数尤度の改善の和だけに依存する（D5）。期待 Fisher 情報行列が同じなら（D4）、M-BGP と G-INFO の K 選択の差は小さい。
- **H1'（対立）**：混合の効果は期待 Fisher 情報で説明できない（z ごとの局所的な情報、尤度の形、Z の事後分布を通した相互作用）。M-BGP と G-INFO の差は 0 から離れる。
- **H2（Y の観測率）**：ρ を下げると Y の改善が小さくなり（D6）、すべての構成で C_Q の過小選択が強まる。X の情報量の違いの影響が大きくなる。
- 方向を決めない副次の問い：H-B（Bernoulli-X）は、2026-09 の天井条件以外で K 選択がどうなるか（K-exp2 に Bernoulli-X/Bernoulli-Y の系列はない）。

### 1.4 既存実験との違い

| 既存 | 違い |
|---|---|
| 2026-09 per-column mixed-X（`d610a8d`） | Gaussian-Y・K_GEN=3 の天井条件だった → Bernoulli-Y・K_TRUE=7・regime b の信号・ρ 因子。情報量をそろえた対照を追加 |
| 追加 C（`9d12dc4`） | 単一分布の対照がなかった → 同じ Z・F・Y で 5 構成を対応比較 |
| Exp B（`1ef9096`） | trace だけ一致・単一分布・K_TRUE=9 → 期待 Fisher 情報**行列**を一致・混合 X・K_TRUE=7・ρ 因子 |
| #27・#31 | Z の回復が指標 → K の選択が指標 |

### 1.5 モデルの数学的定義（AGENTS.md §1 のモデル、変更しない）

$$
z_i\sim N(0,I_K),\quad
y_{ij}\sim\mathrm{Bernoulli}(\sigma(w_0+w\,z_i^\top z_j))\ (i<j),\quad
x_{il}\sim\mathrm{ExpFam}_{f(l)}(\eta=f_l^\top z_i)
$$

- 列ごとの family $f(l)$ を使うので、モデルは `DualExpFamLSMPerColumnConsistent`（系列 E-3、**prototype・本文採用不可**、AGENTS.md §1・§3）。同じ family だけの構成（H-*）も同じクラスで fit し、実装クラスの違いを比較に持ち込まない（FC-17 の交絡を除く）。
- 推定：MCEM、`numerics_mode="consistent"`、Gaussian-X の分散（対角 Σ_X）は M-step で推定する。
- 基準：$C_Q(K)=-2Q_{\rm strict}+p_K\ln n$、$p_K=Kd-K(K-1)/2+(\text{Gaussian 列の数})$。Q ベースの完全データ型（ICL 型）で **Schwarz BIC ではない**（KI-010）。Gaussian 列の数は K によらないので、構成によって p が違っても K の選択には影響しない（D5）。

### 1.6 データ生成方法

- n=150、d=15、K_TRUE=7、regime b の信号：$F=sQ$（Q は d×K の列直交行列、`build_full_rank_loadings`、canonical-clean-v1 と同じ関数）、$s^2=0.5d/K$（平均行ノルム² 0.5）、$w=\sqrt{3/K}$、$w_0=-2.01409$（K-exp2 で凍結した regime b・K=7 の較正値。母集団の平均辺確率 0.20。[preregistered_protocol §3](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/reports/k_selection_exp2_generalization/preregistered_protocol.md)）。
- 乱数の流れ（Exp B の方式。[frozen_protocol_B](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/1ef9096/expfam/results/k_selection/two_gaps_20261127/frozen_protocol_B.md)）：`default_rng(seed)` で Z と F、`default_rng([seed,11])` で Y、Gaussian の雑音 E は `default_rng([seed,22])`、Poisson は `[seed,33]`、Bernoulli は `[seed,44]`。**同じ replicate の 5 構成で Z・F・Y・w・w0 は同一で、X だけが違う。** 列 l の雑音は構成によらず同じ流れから取る。
- X の構成（5 つ、d=15）：

| 構成 | 列 1〜5 | 列 6〜10 | 列 11〜15 | 役割 |
|---|---|---|---|---|
| H-G | Gaussian（分散 0.1） | Gaussian（0.1） | Gaussian（0.1） | 単一分布（情報が多い） |
| H-P | Poisson | Poisson | Poisson | 単一分布 |
| H-B | Bernoulli | Bernoulli | Bernoulli | 単一分布（情報が少ない） |
| **M-BGP** | Gaussian（0.1） | Bernoulli | Poisson | 混合（追加 C と同じ並び） |
| **G-INFO** | Gaussian（0.1） | Gaussian（分散 $1/c_l$） | Gaussian（分散 $1/c_l$） | M-BGP と期待 Fisher 情報行列が一致する対照 |

- G-INFO の分散：Bernoulli の列は $c_l=\mathbb E[\sigma(\eta)(1-\sigma(\eta))]$、Poisson の列は $c_l=e^{\lVert f_l\rVert^2/2}$、$\eta\sim N(0,\lVert f_l\rVert^2)$。真の F から決定論的に計算し、データは見ない。Bernoulli の $c_l$ は Gauss–Hermite（例：200 点）で計算し、独立な経路（適応積分）と照合する。
- 生成後の正規化・clip はしない。危険な率（Poisson の λ の上限など）は既存の canonical 生成器と同じ規則で停止し、seed を救済しない。
- Y の観測：test の 10% を全条件で共通に固定し（Exp A の `a_masks` と同じ手順）、学習には残りの pool の ρ を使う。$\rho\in\{1.0,0.3\}$、0.3 の学習ペアは 1.0 の部分集合（入れ子）。ρ=0.3 の根拠は D6 と追加 C の分解（K_TRUE=9 の 6→7 で Y の改善が約 −250。0.3 倍で約 −75 となり、K=6→7 の固定コスト約 471（$425.68+9\times5.0106$、13 章 §4.2 の式）に比べて X の寄与が決定的になる）。結果を見て ρ を変えない。
- データ数：10 replicate。seed は新しい系統（例：`33,261,201,000 + rep`）。凍結前に、AF1〜AF6・K-exp2・two-gaps の seed manifest と重ならないことを確認する。

### 1.7 固定条件と変更条件

| 固定 | 変更（因子） |
|---|---|
| n=150、d=15、K_TRUE=7、regime b の信号、Bernoulli-Y、w0、L=10、MCEM 10 反復、2 初期値、`fail_fast`、候補 K=1..10、seed の規則、基準、同点規則 | X の構成（5）× ρ（2） |

### 1.8 比較モデル・選択基準

- PRIMARY の比較：**M-BGP vs G-INFO**（ρ ごと）。
- SECONDARY の比較：M-BGP・G-INFO と H-G・H-P・H-B（記述的）。ρ=1.0 と 0.3 の対応比較。
- 選択規則：データごと・候補 K ごとに 2 初期値の C_Q を非加重平均した $\bar C_Q(K)$ の最小の K（差 $10^{-9}$ 以内は小さい K）。K-exp2 と同じ。
- 副次の基準：C_Lap（保存した状態の上で、追加 C と同じ evaluator v1、Z_last から開始、max_iter 200。NOT_STATIONARY は事前に決めた 1 回だけ max_iter 400）。C_Lap は近似で、正しい基準とは扱わない。

### 1.9 評価指標と集計単位

- 統計の単位：独立に生成した replicate（10）。構成と ρ は同じ replicate の中の対応する条件で、独立な反復として数えない。初期値も反復として数えない。
- **主要評価項目**：臨界段の C_Q の差 $G_{c,\rho,r}=\bar C_Q(K_{TRUE}-1)-\bar C_Q(K_{TRUE})$（正なら K_TRUE 側が有利）。主要な対比 $\Delta_{\rm mix}(\rho)=\overline{G_{\text{M-BGP}}-G_{\text{G-INFO}}}$。
  - 報告：平均、対応のある t による 95% 信頼区間、正のデータ数、感度分析として paired bootstrap（seed 固定）。2 つの ρ は Holm で調整する。
  - 解釈の物差し（閾値ではない）：同じデータの $G_{\text{H-G}}-G_{\text{H-P}}$（情報量が大きく違う構成の差）と、K=6→7 の固定コスト（約 471）に対する大きさを並べて示す。
- 交互作用：$\Delta_{\rm mix}(0.3)-\Delta_{\rm mix}(1.0)$（記述＋CI）。
- 副次：選んだ K の正解・過小・過大の数（Clopper–Pearson の 95% CI）、混同行列、基準の曲線、全段の $2\Delta\ell$ と固定コスト（13 章 §4.2 の厳密な関係から C_Q の値だけで計算できる）、E-step サンプルによる family ごとの項の厳密な分解（追加 C と同じく L 個のサンプルを NPZ に保存）、C_Lap の選択（INCOMPLETE は分母に残す）、K_TRUE での Procrustes RMSE(Z)、test の 10% での Y の held-out 対数スコア・AUC（K_TRUE と選んだ K で）、初期値ごとの選択と一致率、最後の 2 反復の Q の相対変化（記述のみ）。

### 1.10 初期値と乱数 seed

- init_seed = 10·data_seed + t、mc_seed = 10·data_seed + 5 + t（t=0,1）。**5 構成・2 つの ρ で同じ init/mc seed** を使う（対応設計。Exp B と同じ）。候補 K によらない。
- 初期化は観測データからの informed init（`initialize_params(true_params=None)`）。真値は fit に渡さない（K-exp2 の `true_params_leak_check` と同じ test）。

### 1.11 推定・収束・失敗時の扱い

- `fail_fast`。retry・seed の変更・置換 fit・反復の追加はしない。例外・非有限の Q_strict/C_Q/θ̂・retry または置換が 0 でない fit は FAILED として 1 回だけ記録する。
- 主要評価項目に必要な fit（その replicate・構成・ρ の K=6・7 の 2 初期値）が 1 つでも FAILED なら、その replicate の対比は欠測とし、補完しない。分母は 10 のまま欠測数を併記する。選択の集計も同じ（INCOMPLETE）。
- 収束：10 反復の固定予算で、収束は主張しない。最後の Q の相対変化と M-step での Q の減少回数を記録するが、ゲートにしない。
- STOP（技術的な条件だけ）：生成器の停止、凍結した較正値・情報量の照合の不一致、コードの hash の不一致、working tree が clean でない、出力先が既にある。結果の値を見て止めない。

### 1.12 比較の公平性

- 同じ Z・F・Y・mask・init/mc seed・実装クラス・反復数で、X の構成だけを変える（評価 A を目指す）。
- **一致させるのは真の F での期待 Fisher 情報行列だけ**（D4）。z ごとの局所的な情報の変動、尤度の形、分散を推定する数（G-INFO は 15 個、M-BGP は 5 個）は一致しない。結果の解釈はこの範囲に限る。
- H-* と M-BGP の比較は情報量が違うので、「混ぜることの効果」の根拠にしない（記述のみ）。
- ρ の比較は同じデータで学習ペアの量だけを変えるが、MC と初期化の経路も変わる（05 章 §10 と同じ注意）。

### 1.13 期待する結果と反証条件

| 結果 | 読み方 |
|---|---|
| $\Delta_{\rm mix}$ の CI が 0 を含み、大きさが $G_{\text{H-G}}-G_{\text{H-P}}$ より十分小さい | H1 と整合：この設定では、混合の効果は期待 Fisher 情報で説明できる。「混ぜると K 選択が良くなる」とは言えない |
| CI が 0 を含まない | H1 を反証：期待 Fisher 情報以外の要因（局所的な情報・尤度の形・事後分布の相互作用）が K 選択に効く。どの要因かはこの設計では特定しない |
| ρ=0.3 で全構成の過小選択が増える | H2 と整合 |
| ρ=0.3 でも変わらない | H2 を反証（D6 のスケーリングの予測が外れる）。X の寄与・Z の推定の変化を項の分解で調べる |

### 1.14 失敗しても得られる知見

- どの結果も「K 選択で何が効くか」の分離に使える。天井・床になった場合も、2026-09（天井）・追加 C との位置関係として記録できる。
- C_Lap が多く INCOMPLETE になれば、per-column＋mask での C_Lap の数値的な限界として記録する。

### 1.15 推奨する予備実験（技術検査だけ。科学的な値は見ない）

1. 生成器の不変量：全 replicate で rank F = 7、平均行ノルム² = 0.5、Y の対称性と対角 0、5 構成で Z・F・Y の hash が一致、G-INFO と M-BGP の期待情報行列の相対差 < 10⁻¹⁰（2 つの経路）。
2. 実装の確認：R1（mask のある per-column クラスで strict Q が未観測の Y に依存しない）、R2（H-* で per-column クラスと scalar クラスの一致、Bernoulli-Y・mask あり）、R3（per-column＋mask の C_Lap の勾配・Hessian と数値微分）。
3. 技術 pilot：本実験と別の seed の 1 replicate × 5 構成 × 2 ρ × K∈{6,7} × 1 初期値 = 20 fit と、同一 seed の再現 1 fit。確認するのは有限性・時間・NPZ の再読み込みでの C_Lap のビット再現だけで、C_Q の値で設計を変えない。
4. 検出力の目安（fit なし）：追加 C の `adjacent_gaps.csv`（`9d12dc4`）から臨界段の C_Q の差のばらつきを読み、10 replicate での CI の幅を見積もる。replicate 数を変える場合は凍結前に決める。

### 1.16 必要な fit 数

- 本実験：10 replicate × 5 構成 × 2 ρ × 10 候補 K × 2 初期値 = **2,000 fit**。
- pilot：21 fit。C_Lap：本実験の 2,000 状態で評価（MCEM なし）。

### 1.17 推定計算量

- 1 fit の中央値 68.8 s（追加 C、同じ per-column クラス・n・d・L・反復数、4 並列。F9）から、CPU 約 38 時間、**8 並列で wall 約 5 時間**。8 並列での per-column クラスの時間と、mask を使ったときの時間は UNVERIFIED（Exp A では dense 48.6 s・sparse 47.2 s でほぼ同じ）。pilot で測る。
- C_Lap の評価時間は追加 C の記録で未確認（UNVERIFIED）。pilot で測る。
- 保存容量：E-step サンプル（n×K×L ≈ 1.5×10⁴ 値/fit）を含む NPZ は git 管理外に保存し、SHA-256 の一覧を commit する。容量は pilot で測る。

### 1.18 実装の再利用

| 再利用できるもの | 新しく必要なもの |
|---|---|
| `em_runner.run_em_experimental`（`family_x_list`＋`train_mask`）、`DualExpFamLSMPerColumnConsistent`、`build_full_rank_loadings`、Exp A の mask の手順、追加 C の C_Lap ラッパと項の分解、K-exp2 の解析・集計の形式、Clopper–Pearson | Z・F・Y を共有して X だけ変える生成関数（既存生成器は変更しない）、期待 Fisher 情報の計算と照合、runner、凍結 protocol、解析スクリプト（本実験の前に commit、偽データで test）、独立集計 |

### 1.19 未解決の前提条件

- R1〜R3（[gap analysis §5](experiment_gap_analysis.md#5-実装前に解決すべき問題p0-共通)）。
- 混合 X の識別可能性（K_TRUE = K* か）は未証明（T7）。評価は K_TRUE との一致だけ。
- 系列 E-3 は prototype。結果は本文採用の根拠にならない（昇格は Human Gate）。

### 1.20 本実験開始前の Human Gate

H-1（実装の開始）、H-2（設計値：K_TRUE=7、ρ∈{1.0,0.3}、10 replicate、5 構成、主要評価項目）、H-3（系列 E-3 を使うこと）、H-6（計算資源と順序）。詳細は [`experiment_prioritization.md`](experiment_prioritization.md) §6。

---

## 2. P0-2 MISSPEC-K：分布族の誤指定は K 選択を変えるか

### 2.1 研究背景

- 誤指定の実験（fixed Exp4、M1、E1、MX2、Exp A）はすべて K を固定していた（F5）。K を選んだ実験はすべて正しい family で fit していた（Q3）。
- fixed Exp4 では、Y の誤指定が Z の回復を最も大きく悪くした（Scen.C で 13〜40 倍）。
- K-exp2 regime a では、正しい family の C_Q が全 20 セルで 10/10 だった（F7）。このデータに誤った family を当てれば、K の選択の変化をすべて誤指定に帰着できる。

### 2.2 Research Question

正しい family なら C_Q が K_TRUE を選ぶデータで、X または Y の family を誤指定すると、選ばれる K は変わるか。変わるなら、どの向き（過小・過大）か。

### 2.3 仮説（向きは事前に決めない）

- **H-over**：誤指定で残った当てはまりの悪さ（リンクの非線形性、Gaussian-X に切片がないことによる列平均の残り、分散関数の違い）を余分な次元が吸収し、過大選択になる。
- **H-under**：誤った family では Z についての有効な情報が減り、$2\Delta\ell$ が固定コストに届かず過小選択になる。
- **H-null**：K の選択は変わらない（Z の推定だけが悪化する）。
- 主要な検定は両側。arm ごとの向きの予想は探索的な期待として記録するだけ。

### 2.4 既存実験との違い

| 既存 | 違い |
|---|---|
| fixed Exp4・M1・E1・MX2・Exp A | K 固定 → K=1..10 から選ぶ |
| K-exp2・Exp B・追加 C | 正しい family だけ → 誤った family を当てる |
| Phase 9D | family の候補が自明で、誤指定の fit はない |

### 2.5 モデルの数学的定義

AGENTS.md §1 の標準モデル（全 X 列で共通の family、`DualExpFamLSMConsistent`、系列 E-scalar、prototype）。基準は C_Q（1.5 節と同じ。ICL 型で Schwarz BIC ではない）。Gaussian-X の分散 d 個は K によらないので選択に影響しない。

### 2.6 データ生成方法

- **新しいデータは作らない。** K-exp2 regime a の凍結 seed（`data_seed = 20261125000 + 100000·series_idx + 1000·K_TRUE + rep`、O=0・A=1・B=2・C=3。F10）で canonical-clean-v1 を再生成し、K-exp2 `main/per_fit.csv` の `x_hash`・`y_hash` とビット単位で一致することを確認してから使う。一致しなければ STOP。
- 対象：K_TRUE ∈ {3, 7}、各 10 replicate。K_TRUE=7 は Gaussian-X で Anderson–Rubin の十分条件（d ≥ 2K+1）の上限。K_TRUE=3 のデータは regime a・b で共有している（K-exp2 の注記どおり、独立なデータとして二重に数えない）。

### 2.7 固定条件と変更条件

| arm | データ（真の X/Y） | fit する family（X/Y） | 誤指定の種類 |
|---|---|---|---|
| 正（既存） | 各系列 | 真と同じ | — |
| **W1** | 系列 A（Poisson/Bernoulli） | Gaussian / Bernoulli（X は生のまま） | count を連続値として扱う。切片なし |
| **W2** | 系列 A | Gaussian / Bernoulli（X を列ごとに中心化） | W1 ＋前処理（CORA-SH1 の GXc に対応）。**family と前処理の組合せ**として扱う |
| **W3** | 系列 C（Bernoulli/Gaussian） | Poisson / Gaussian | support が両立する誤指定（M1・Exp A と同じ種類） |
| **W4** | 系列 O（Gaussian/Bernoulli） | Gaussian / Poisson | Y 側の support が両立する誤指定 |

固定：n=150、d=15、regime a の信号、L=10、MCEM 10 反復、2 初期値、`fail_fast`、候補 K=1..10、seed の規則（K-exp2 と同じ init/mc seed）、選択規則。

### 2.8 比較モデル・選択基準

- 正の arm は K-exp2 の既存 fit（`main/per_fit.csv` の C_Q）を使う。**再利用の条件**（凍結前に確認、R7）：`d4e5eb9`（K-exp2 の実行時の head）と実行時の head で、モデル・EM・基準の該当ファイルに差分がないこと、かつ正の arm の 2 fit を再実行して C_Q がビット単位で一致すること。満たさなければ、正の arm も同じ規則で再実行する（+800 fit）。どちらにするかは凍結前に決め、結果を見て変えない。
- 選択規則は K-exp2 と同じ（2 初期値の $\bar C_Q$ の最小、同点は小さい K）。
- 副次：C_Lap（W1・W2・W4 の保存状態。Gaussian-Y の W3 は C_Lap の対象外。K-exp2 と同じ制約）。

### 2.9 評価指標と集計単位

- 単位：replicate（arm × K_TRUE ごとに 10）。初期値は反復として数えない。
- **主要評価項目**：arm × K_TRUE ごとの $\hat K_{\rm wrong}-K_{TRUE}$ の分布と、正解・過小・過大の数（Clopper–Pearson の 95% CI）。正の arm は regime a で 10/10（F7）なので、変化の数そのものが誤指定による変化の数になる。
- 副次：臨界段とその前後の $2\Delta\ell$ と固定コスト（C_Q の値から厳密に計算）、C_Q の margin、C_Lap の選択（INCOMPLETE は分母に残す）、K_TRUE での Procrustes RMSE(Z)（正 vs 誤、対応あり）、初期値ごとの選択と一致率、最後の Q の相対変化。
- 正の arm の RMSE(Z) には K-exp2 の NPZ（git 管理外、`states_sha256_manifest.csv`）が必要。使えない場合は RMSE(Z) を副次から外す（凍結前に決める）。

### 2.10 初期値と乱数 seed

K-exp2 と同じ：init_seed = 10·data_seed + t、mc_seed = 10·data_seed + 5 + t（t=0,1）。正と誤の arm で同じ seed（対応設計）。

### 2.11 推定・収束・失敗時の扱い

P0-1 の 1.11 と同じ（`fail_fast`、FAILED は再実行しない、INCOMPLETE は分母に残す、技術的な STOP だけ）。support の検査（`validate_xy`）は W1〜W4 のどれでも通る（Gaussian は任意の実数、Poisson は {0,1} を含む）。`allow_support_mismatch` は使わない。

### 2.12 比較の公平性

- 同じデータ・同じ seed・同じ反復数・同じ基準で、fit する family だけを変える（評価 A を目指す）。W2 は前処理も変えるので、family だけの効果とは読まない。
- 正の arm を再利用する場合、実行日・環境が違う。R7 の条件でビット一致を確認できたときだけ再利用する。
- 誤指定は 4 種類・2 つの K_TRUE だけで、一般の誤指定については言えない。

### 2.13 期待する結果と反証条件

| 結果 | 読み方 |
|---|---|
| どの arm でも 10/10 のまま | 「この範囲の誤指定は Z の推定を悪くしても K の選択は変えない」（H-null と整合） |
| 過大選択が出る | H-over と整合。K の選択が誤指定の診断に使える可能性（HYPOTHESIS として記録） |
| 過小選択が出る | H-under と整合。誤指定で Z についての情報が減る |
| W1 と W2 で向きが違う | 切片なし（列平均の残り）が K の選択を変える（KI-018・CORA-SH1 GXc と関係づける） |

### 2.14 失敗しても得られる知見

- 変化がなくても、「family を誤ると K も誤る」という懸念に対する否定的な証拠になる。Q4 の同時選択で、family と K の誤りがどれだけ独立かの前提になる。

### 2.15 推奨する予備実験（技術検査だけ）

1. データの再生成と hash の照合（4 系列 × K_TRUE 3・7 の rep 0、計 6 データ。fit なし）。
2. R7：正の arm の 2 fit の再実行でビット一致。
3. 別の seed の pilot データ 1 つで W1〜W4 を K=K_TRUE で各 1 fit（有限性・時間）。

### 2.16 必要な fit 数

- 本実験：4 arm × 2 K_TRUE × 10 replicate × 10 候補 K × 2 初期値 = **1,600 fit**（正の arm を再実行する場合は +800）。
- pilot：6 fit 程度。

### 2.17 推定計算量

1 fit の中央値 56〜77 s（K-exp2 の系列ごと、8 並列。F9）から、CPU 約 31 時間、**8 並列で wall 約 4 時間**。正の arm を再実行すると約 6 時間。

### 2.18 実装の再利用

K-exp2 の runner・生成器・解析スクリプトの形式をそのまま使える。新しく必要なのは、arm（fit する family と前処理）を表す設定、hash 照合、凍結 protocol、解析スクリプト（本実験前に commit、偽データで test）だけ。

### 2.19 未解決の前提条件

- R6・R7（[gap analysis §5](experiment_gap_analysis.md#5-実装前に解決すべき問題p0-共通)）。
- 誤指定のもとでの「正しい K」は定義できない（KL を最小にする K は K_TRUE と限らない）。評価は K_TRUE との一致と変化の向きだけで、誤指定モデルでの K の選択が「正しい／誤り」とは書かない。
- Gaussian-X の K_TRUE=7 は識別の十分条件の上限（未証明の領域ではないが余裕はない）。

### 2.20 本実験開始前の Human Gate

H-4（arm W1〜W4 と K_TRUE {3,7}、正の arm の再利用規則）、H-5（git 管理外の NPZ の使用）、H-6（計算資源と順序）。
