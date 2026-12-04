# 修士研究 総合監査と引き継ぎ資料（2026-12-03）

- 種類：AUDIT / HANDOFF。**新しい fit・MCEM・データ生成はしていない。** 既存の一次資料・canonical docs・PR/Issue を読み、既存 CSV（`fixed_official/exp4`）を表示しただけ。
- 既存の文書・CSV・protocol は変更していない。本書は **未コミット**（どの branch に置くかは研究者が決める）。
- 正の順位は `AGENTS.md` §4。本書は派生資料であり、数値の一次根拠にしない（数値は必ず記載のパスへ遡る）。
- ラベル：FACT（一次資料で確認）/ DERIVED / OBSERVED / INTERPRETATION / HYPOTHESIS / JUDGMENT（提案。決定ではない）。

---

## 0. GitHub と作業ツリーの状態（FACT、2026-12-03 確認）

| 項目 | 状態 |
|---|---|
| `origin/main` | `eb6f4c8` = PR #191 の merge（K 選択スタック：K-exp2 → 混合 X #183 → 監査・Laplace v2 #185 → G #186 → 統合 #187 → registry 修正 #188 → H #189 → 統合 v2 #190） |
| #183・#185〜#190 | 内容は #191 で main に入ったが、**PR は draft のまま open**（superseded として閉じるのは人間） |
| 作業 branch `docs/thesis-adoption-20261124`（push 済み、PR なし） | merge-base `1b5030b`（#154）。**main にない 55 commit**：AF1〜AF8-v3・総括（#174 相当）・CORA-SH1（strict held-out、105 fit）・thesis adoption 4 文書＋追補。逆に main の 54 commit（K-exp2〜H）はこの branch にない |
| AF9 | PR #182（base #173）。P1・P2 とも支持されず（逆向き） |
| 計画系 | PR #180（P0-1 MIX-K-INFO / P0-2 MISSPEC-K の計画、未実行）、PR #181（MISSPEC-K の実装のみ、未実行） |
| 未コミットのローカル文書 | `reports/research_scope/*.md`（4 件、2026-09-07、別 branch で作成）、`reports/identifiability/gaussian_y_k_identifiability_adversarial_audit_20260907.md`、`.worktrees/` |
| canonical docs | `RESEARCH_MASTER.md` の Claim Ledger は §22（2026-11-05）まで。**K-exp2・Laplace v2・G・H の Ledger 追記はまだない**（統合 v2 §14 が事実上の主張範囲） |
| test | `test_dual_expfam.py` はスクリプト形式（pytest では fixture 不在で 1 ERROR、4 PASS）。`test_cora_strict_heldout.py` を含む 39 PASS（本監査で実行） |

---

## 1. 元論文（Mikawa et al. 2024, NOLTA 15(2):335–353）の要点（FACT：PDF 本文を確認）

- 目的：連続関係の先行モデル [7] を **二値関係（Bernoulli）** に拡張。Y が離散なので z_i の事後が閉形式でなくなり、**z_i ごとの Laplace 近似 N(μ_i, A_i)** で事後を近似し、そこから標本を取る **MCEM**。
- 生成モデル：`x_i = F z_i + μ_x + ε_i`（ε ~ N(0, Ψ)、Ψ 対角）、`z_i ~ N(0, σ_z² I)`、`y_ij ~ Bern(σ(w0 + w z_iᵀz_j))`。**X に平均項 μ_x がある**（本研究の正式モデルは「X バイアスなし」。Wine では X を標準化して μ_x = 0）。
- Eq.(19)(20)(22)(23)・Appendix A に 1/2（本研究の採用式は extra 1/2 なし：`AGENTS.md` §2）。
- M-step：F・μ_x・Ψ・σ_z² は閉形式、w0・w は Adam（Eq.24–25）。E-step の μ_i は Newton。
- K 選択：Eq.(26) `BIC = −2 ln L + {(k+1)d − k(k−1)/2} ln n`。ln L は Eq.(16)（z_i に条件づけた量）で、Z の評価点は本文から一意に決まらない。「BIC は一致性をもつ」と述べるが本モデルでの証明はない。
- 人工データ：Z ~ N(0, I)、w0・w はランダム、F の要素 ~ N(0, 10)、Ψ = 0.1 I、μ_x = 0。

| 実験 | 設定 | 指標 | 結果（著者） | 限界（JUDGMENT） |
|---|---|---|---|---|
| Exp1 | n150 d15 k*=3、k=1..6、L10、10 反復、10 試行（初期値違い） | Z・F・Y・X・w0・w の RMSE、Q | k < k* で悪化、k ≥ 3 でほぼ同じ（Table II、Z の最小 RMSE は k=3 で 0.3337） | 試行は同一データの初期値違いと読める（PR #165 も同じ読み）。最良値の報告。比較手法なし |
| Exp2 | k* ∈ {1,3,5,7,9}、k=1..10 | Eq.(26) | 各 k* で最小（Fig.3） | 図のみ。データ数・Z の評価点が不明。強い X 信号（N(0,10)） |
| Exp3 | n=50..300（d15）、d=5..30（n150）、k=3 | 同上 | n・d とともに概ね改善（Table III・IV） | w の RMSE は大きい（0.5〜1.8） |
| 実データ | Wine n178 d13、Y=同クラス、**k=6（BIC）**、L10 | RMSE X 0.7924・Y 0.1415、w0 −1.18、w 1.72、F の解釈 | 因子解釈・内積で関係を説明 | Y はラベル由来、held-out なし、比較なし |

---

## 2. 4 テーマの状態（判定は JUDGMENT、根拠は FACT）

区分：完了・証拠十分 / 一部完了・証拠不足 / 実装済みだが実験不足 / 設計段階 / 未着手 / 研究上不要 / 未確認

### ① 指数型分布族への拡張（X・Y を G/B/P から独立に指定）

| 軸 | 判定 | 根拠 |
|---|---|---|
| 数学 | 完了 | `RESEARCH_MASTER.md` §4・§6（V=A''/φ、extra 1/2 なし）、`docs/math_notes/half_factor_*` |
| 実装 | 完了（ただし系列が 3 つ） | B `model_dual_expfam.py`（0.5 あり、予稿）、C `model_dual_expfam_fixed.py`、E `experimental/model_dual_expfam_consistent.py`（目的関数と一致する数値処理、K-exp2・G・H・CORA-SH1 で使用、prototype 扱い） |
| 単体検証 | 一部完了 | 勾配・曲率の有限差分（#23：2.26e-10 / 7.51e-09、Laplace v2 Hessian 1e-9〜1e-10、CORA-SH1 test）。B の Y 側 0.5（KI-001） |
| 人工データ | 完了（C 系列） | `fixed_official/exp2`（n：A −49.3%・B −41.2%・C −58.6%）、`exp3`（d：シナリオ依存）、`exp1_k9`（C_Q で K=3 30/30） |
| 比較（従来モデル） | **一部完了**（既存 CSV で代替可能） | `fixed_official/exp4/*_ratios.csv` の est = (Gaussian-X, Bernoulli-Y) 行 = 従来モデルを当てた場合：A 2.09×、B 7.87×、C 28.4×（RMSE(Z) 平均比、10 試行）。正しい family の提案モデルが基準 |
| 頑健性 | 一部 | 誤指定（同上）、シナリオ依存の d 効果 |
| 実データ | 一部（特徴づけのみ） | Wine（C、C_Q 最小 k=3、Y はラベル由来）、旧 Cora（transductive、strict でない）、MovieLens（差なしに近い）、CORA-SH1（BX−GX +1.06e-4 nats/pair、中心化 GX で逆転、未 merge） |
| 再現性 | 完了（C 系列） | registry、fixed_official |
| 新規性 | **弱い** | `reports/prior_art/...20261013.md`：Lv 2025・Fontaine 2025・CMF と大きく重なる（DECISION C） |

### ② 複数属性（A：d を増やす / B：同じ family の複数列 / C：異なる family の列の同時推定）

- A・B は標準モデルそのもの（`family_x` 全列共通で X 尤度は列ごとに因子分解）。C は per-column prototype（F：`model_dual_expfam_percolumn.py`、E：`DualExpFamLSMPerColumnConsistent`）。**正式手法ではない**（Human Gate 未通過）。
- per-column の数式は標準モデルと同じ形（列ごとに A'・A''、Gaussian 列だけ 1/σ_l² の重み、F は混在時に重み付き Adam、Σ は Gaussian 列だけ MLE）。共通 Z・F の定義は同じ。family はユーザー指定（選択機構は別：③）。

| 問い | 既存の証拠 | 状態 |
|---|---|---|
| 個別 block vs 同時（共通 Z） | #27 complementary（sparse-Y で joint が y_only・単独 block より RMSE_Z 改善：+0.51/+0.42/+0.39/+0.20、dense では +0.009 まで縮小）、`single_vs_joint`（n80、3 試行） | 一部完了（人工・prototype・特定の生成） |
| 異種 family の同時 vs 全列共通 family（誤指定） | `single_vs_joint`：all_gaussian ≈ per_column（0.234 vs 0.235）。#168：All Gaussian +0.322（Y100%）/ +0.176（Y10%）、B6→P6 +0.012 / +0.082 | **結果が生成条件で割れる** |
| 機構（latent coverage） | #31：Gaussian comparator だけ整合、secondary は追随せず | 未解明 |
| 実データ | MovieLens #33：平均正だが変動に埋もれる | 効果なしに近い |
| 混合 X の K 選択 | K-exp2 混合 X（regime b で C_Q 過小、C_Lap 改善） | 探索的 |
| 情報量の重複・d との関係 | 系統的な設計なし（#180 P0-1 MIX-K-INFO は計画のみ） | 設計段階 |

### ③ 分布の自動選択

| 対象 | 状態 | 根拠 |
|---|---|---|
| X の列ごとの family（support で候補を絞り、Q スコアで選ぶ） | prototype・実験済み | Phase 9C/#74、PR #129（multi-support、K=3 既知で回復率 0.95〜1.0）、AF1〜AF9 |
| Y の family | **未着手**（Y は指定） | — |
| family と K の同時選択 | 3 replicate の pilot のみ（Phase 9D：K exact 2/3 replicate、family は全正解）。本実験は数理的理由で BLOCKED（#180） | `reports/distribution_selection/phase9d_*` |

- G/B/P の範囲では、選択の大部分は **support で決まる**（連続→G、非負整数→P、{0,1}→B か P）。{0,1} 列の B vs P は解析的にほぼ決まる（AF1、log Bern − log Pois = e^η − log(1+e^η) > 0）。
- 統計的に難しい選択は G/B/P の外（Poisson vs CMP2 など）で生じる：Q 選択は CMP2→Poisson に偏る（AF2・AF3）、Laplace 型は事前登録の確認で未達成（AF6）、積分型は prior 依存（AF8-v3 NO-GO）、refit + held-out 検証も逆効果（AF9）。
- 異なる support・基底測度の尤度（例：Gaussian の密度と Poisson の確率）は直接比較できない → support gate が前提。

### ④ 潜在次元 K の選択（最も完成度が高い）

- C_Q = −2Q̄_strict + p_K ln n は Schwarz BIC ではなく ICL 型：理想化すると C_marg + 2H(π)。方向ごとの情報が少ないと事後エントロピーの罰則で過小選択（DERIVED）。
- C_Lap = −2ℓ_Lap + d_K ln n（Z を Laplace で積分、θ̂ は代入）。v2 は信頼領域 Newton＋証明書で数値失敗を解消（7,800/7,800、G 2,400、H 1,000）。
- **確認的**：G-A-b-9 C_Q 0/30 → v2 26/30、G-B-b-9 22/30 → 30/30（Holm 後 p = 3.0e-8・0.0039）。対照 2 セルは両方 30/30、過大選択 0。
- **探索的**：H（n=75 両方 0/10、n=150 で差、n=300 両方 10/10、d=12・15・30 で v2 > C_Q）。PR #165（元論文 Fig.3 に近い条件、未 merge）：C_Q 29/50、誤りはすべて K_GEN+1 への過大選択。
- 未解決：Laplace 近似の精度、一致性、Bernoulli-Y の K 識別（U2）、Gaussian-X の K_TRUE=9 が K_0 か（Anderson–Rubin 条件外）。
- 統合 v2 の推奨：位置づけ B（拡張を補強する成果）。新しい K 実験は区切る。

---

## 3. 元論文と現行研究の実験対応（要約）

| 元論文 | 現行の対応 | 系列 | 主な結果 | 不足 |
|---|---|---|---|---|
| Exp1（k を変えた推定） | `reproduction/results/comparison/comparison_main_table.csv`（k_est 別 RMSE(Z)、5 試行）、fixed exp1 | B（0.5 あり）／C | k_est=3・4 で再現実装と差 < 0.001（k_est=6 で 0.024） | F・w0・w・X・Y の RMSE を系統的にまとめた canonical 表は確認できず（未確認）。採用式の検証ではない |
| Exp2（K 選択） | fixed exp1_k9、K-exp2（O = G/B）、PR #165、G、H | C／E | C：30/30（K=3 のみ）。E：regime 依存、元論文型条件で過大選択 | 元論文の「常に k* を選ぶ」は再現していない（#165、条件の仮定あり） |
| Exp3（n・d） | fixed exp2・exp3、H | C／E | n で改善、d はシナリオ依存。K 選択は n で差の有無が変化 | — |
| Wine | `wine_clean`（C） | C | C_Q 最小 k=3（元論文は BIC で k=6）、Y が分離の主因 | Y はラベル由来 |
| なし | 誤指定（exp4、M1/E1/#168）、複数属性（#27/#31）、分布選択（AF）、Cora・MovieLens・CORA-SH1 | C／E | 本文 §2 | — |

---

## 4. 追加実験の優先順位（JUDGMENT）

**P0（修論の中心的な主張に不可欠）**
- P0-A（判断。計算なし）：指導教員と ①位置づけ（下記 §5）②実装系列（C の結果と E の結果をどう本文に置くか、E-scalar を正式実装に昇格するか）③per-column と AF を本文・付録のどちらに置くか。
- P0-B（小さい確認実験、条件付き）：**系列の橋渡し**。fixed_official の保存データ（または同じ seed の再生成）で、正しい family と従来モデル (G/B) の arm を E-scalar で再推定し、C と同じ RMSE(Z)・C_Q の振る舞いになるかを確認。目的は「④の E と ①の C が同じ提案手法である」と書けるようにすること。**先に PR #160〜#162（旧推定器 vs lineage E の比較）で代替できるかを確認**し、代替できれば不要。

**P1（説得力を高める）**
- P1-1：MISSPEC-K（PR #181、実装済み・未実行、約 1,600 fit・約 4 h の見積もり）。誤った family で K̂ がどう動くか。「family を先に決めてから K を選ぶ」順序（方式 A）の根拠になる。③と④をつなぐ唯一の直接証拠。
- P1-2：正式モデル（全列共通 family）での「誤指定 × Y の情報量」（MS-3 の空白）。per-column を本文に採用しない場合だけ必要。#168 の基盤を共通 family の生成に適用。

**P2（余裕があれば）**
- Laplace 近似精度の AIS 確認（統合 v2 `03_*` §3、8 状態）。
- MIX-K-INFO（#180 P0-1）。
- CORA-SH1 の追加分析（新しい fit なし）。

**不要**：新しい K 選択実験、新しい分布選択基準の開発（AF の延長）、family×K 同時選択の本実験、Categorical、実データの探索的追加（結果を見て選ぶ危険）、d-sweep の追加。

---

## 5. 修論ストーリーの比較（JUDGMENT）

| 構成 | 主貢献 | 証拠の十分さ | 危険 |
|---|---|---|---|
| A：拡張中心 | モデルと推定の一般化 | 十分（C 系列） | 先行研究との重なりで新規性が弱い |
| B：混合属性＋モデル選択の統合 | X,Y → family・K・Z | **不十分**（分布選択は否定的、統合は pilot） | 未完成の手法を完成したように書く |
| **C（推奨）：検証できた範囲** | ①一般化モデルと推定（V=A''/φ、1/2、数値処理）②「分布の指定がいつ効くか」（従来モデルの悪化 2.1〜28×、Y の情報量との交互作用）③K 選択基準の構造（ICL 型）と Laplace 型基準の確認的改善 | 十分〜条件付き | 分布自動選択を主役にしない点を先生と合意する必要（Issue #71 の方針と食い違う） |

章立て案（C）：1 序論 / 2 先行研究（Mikawa 2024、GLLVM・Lv 2025・Fontaine 2025・CMF）/ 3 モデルと推定 / 4 人工データ：推定と従来モデルとの比較・n・d / 5 分布の指定が効く条件（誤指定×Y 情報量、複数属性：条件付き）/ 6 潜在次元の選択（C_Q・C_Lap・G・H）/ 7 分布選択の可能性と限界（support で決まる範囲と統計的に難しい範囲、AF の否定的結果）/ 8 実データ（Wine・Cora strict・MovieLens）/ 9 考察・限界・今後。

---

## 6. 今後の相談で使う索引

| 質問 | まず見る場所 |
|---|---|
| 書いてよい主張 | `RESEARCH_MASTER.md` §14・§16・§18〜§22、K は `reports/k_selection_synthesis_v2_20261203/01_*` §14、AF・Cora は `reports/thesis_adoption/claim_adoption_matrix.md`（branch のみ） |
| K 選択の数式・数値 | 統合 v2 `01_*`、`reports/k_selection_completion_audit_20261201/02_math_audit.md` |
| 分布選択 | `reports/research_synthesis_20261116/*`、`expfam/results/auto_family_z_recovery/*/README.md`、PR #182 |
| 複数属性 | `RESEARCH_MASTER.md` §12.3〜12.5、`reports/per_column_family/`、PR #168 |
| 先行研究 | `reports/prior_art/prior_art_family_selection_joint_latent_models_20261013.md` |
| 実験計画の既存案 | PR #180（`reports/research_planning_20261130/`）、PR #181 |
| 指導教員の方針 | Issue #71（2026-09-23：分布自動選択と K 選択を中心に）、Issue #138（reframing）、`reports/advisor_feedback/` |
