# 未検証の研究課題の調査（2026-11-30）

- 種類：THEORY / AUDIT / PLANNING。**新しい fit・データ生成・最適化は行っていない。** 既存の CSV・protocol・コードを読み、fit なしの軽い再集計だけをした。
- 既存の結果・CSV・protocol・研究結果集（PR #175〜#179）は変更していない。
- 修論への採用は判断基準にしていない。採用・実験の開始はすべて Human Gate。
- ラベル：FACT（一次資料で確認）／DERIVED（数式から導出）／OBSERVED（既存実験の結果）／INTERPRETATION／HYPOTHESIS／UNVERIFIED（未確認）。
- 関連資料：[`experiment_gap_matrix.csv`](experiment_gap_matrix.csv)（研究課題ごとの不足一覧）、[`existing_experiment_evidence_map.csv`](existing_experiment_evidence_map.csv)（既存実験と問いの対応）、[`experiment_prioritization.md`](experiment_prioritization.md)、[`priority_experiment_protocols.md`](priority_experiment_protocols.md)。

リンクはすべて固定 commit を指す（GitHub `H-T-0726/expfam-lsm-attributed-relational-data`）。

> **版：r2（2026-11-30、設計レビュー後）。** r1 は commit `ecdeed2`。§3 の Q1・Q4、§4 の D1〜D6、§5 の R7 を改訂した。何をなぜ変えたかは [`design_review_r2_20261130.md`](design_review_r2_20261130.md) に記録している。

## 0. 調査した範囲と基準点

| 項目 | 値 |
|---|---|
| `origin/main` | `1b5030b`（2026-11-30 に fetch） |
| 研究結果集の最新（PR #179、Draft、未 merge） | `docs/research-records-final-20261130` @ `75c905a`。01〜14c 章、`experiment_inventory.csv`（88 件）、`experiment_quality_grade_v2_20261130.csv`（92 記録：A 14・B 64・C 14） |
| 読んだ canonical docs | `AGENTS.md`・`CLAUDE.md`・`RESEARCH_MASTER.md`・`KNOWN_ISSUES.md`・`EXPERIMENT_REGISTRY.md`（いずれも `75c905a` の版） |
| 一次資料まで確認した未統合ブランチ | K-exp2 `9d12dc4`、two-gaps `1ef9096`／`c035df7`、per-column mixed-X K 選択 `d610a8d`、AF1–AF8 `f71c04d`、CORA-SH1 `8a66894`、MX2 `856d475` |
| open PR | 40 件程度を一覧で確認（#159〜#179 ほか）。#175〜#179 は積み重ね型で、本作業では触れていない |

**本作業で一次資料から新しく確認した事実（fit なしの再集計）**

| # | 事実 | 根拠 |
|---|---|---|
| F1 | Phase 9D の family の候補は {0,1} 列（列 3〜8）の **Bernoulli と Poisson だけ**。Gaussian・Poisson の列は support gate で決まり、score で選んでいない | [`protocol.json`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/1b5030b/expfam/results/joint_family_k_selection/gate75b_20260927/protocol.json)、[`family_by_k.csv`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/1b5030b/expfam/results/joint_family_k_selection/gate75b_20260927/family_by_k.csv) の `decided_by` 列 |
| F2 | Phase 9D で score により決めた 180 件（3 データ × 2 初期値 × K=1..5 × 6 列）は**すべて Bernoulli**。K を誤った場合（K≠3）も同じ | `family_by_k.csv`（`decided_by=score` 180 行、`selected_family≠bernoulli` 0 行。本作業で集計） |
| F3 | Phase 9D の K 選択は 6 path 中 4 が正解（rep1 の 2 初期値が K=2 で過小）。初期値はデータを共有し、独立な反復ではない | [`joint_selection.csv`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/1b5030b/expfam/results/joint_family_k_selection/gate75b_20260927/joint_selection.csv)、`summary.json` の `claim_boundary` |
| F4 | 2026-09-07 の per-column mixed-X K 選択は、**Z・F・Y を 7 つの X 構成で共有**した対応設計で、単一分布（H-B・H-G・H-P）と混合（M-BG・M-BP・M-GP・M-BGP）を同じ実験の中で比べていた。ただし Gaussian-Y（σ_Y=0.1）・K_GEN=3 で **70/70 が正解（天井効果）**。当てはまりの改善は `mean_delta_fit_Y` −138.8・`mean_delta_fit_X` −30.0（homogeneous 3 構成の平均）で、Y が支配していた | [`family_config.csv`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/d610a8d/expfam/results/percolumn_mixed_x_k_selection_20260907/family_config.csv)、[`seed_provenance_full.csv`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/d610a8d/expfam/results/percolumn_mixed_x_k_selection_20260907/seed_provenance_full.csv) の `shared_across_configs`、[`mixed_vs_homogeneous_comparison.csv`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/d610a8d/expfam/results/percolumn_mixed_x_k_selection_20260907/mixed_vs_homogeneous_comparison.csv)、[`run_manifest.json`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/d610a8d/expfam/results/percolumn_mixed_x_k_selection_20260907/run_manifest.json) |
| F5 | fixed Exp4（誤指定 3×3）は `k=K_TRUE` で fit しており、K を選んでいない | [`exp_scenario_lib.py` L.251-270](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/1b5030b/expfam/src/exp_scenario_lib.py#L251-L270)（`run_exp4` が `k=K_TRUE` を渡す） |
| F6 | AF6（と AF2 のデータ）は `K=3`（=K_TRUE）固定 | [`af6 protocol.json`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/f71c04d/expfam/results/auto_family_z_recovery/af6_laplace_confirmation_20261114/protocol.json) の `data.K` |
| F7 | K-exp2 の regime a は 4 系列 × 5 K_TRUE の全 20 セルで C_Q が 10/10。regime b で外れたのは A-b-7（1/10）・A-b-9（0/10）・B-b-9（5/10）だけ | [`summary_by_cell.csv`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/results/k_selection/k_exp2_generalization_20261125/analysis/summary_by_cell.csv) |
| F8 | K-exp2 追加 C（混合 X、G5/B5/P5、regime b）：C_Q は K_TRUE=5/7/9 で 10/6/0、C_Lap は 6/10/9（K_TRUE=5 は INCOMPLETE 4） | [`mixedx_highk_20261126/analysis/summary_by_cell.csv`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_highk_20261126/analysis/summary_by_cell.csv) |
| F9 | 1 fit の実行時間の中央値（n=150・d=15・L=10・10 反復）：K-exp2 の単一 family 56〜77 s（8 並列）、追加 C の per-column 68.8 s（4 並列）、Exp A 47〜49 s・Exp B 45.9 s（Exp B は 4 並列。Exp A の並列数は未確認）。CORA-SH1（n=2708、8 反復）は 31〜35 分（3 並列） | `main/per_fit.csv`・`mixedx_highk_20261126/run/per_fit.csv`（`9d12dc4`）、`expA|expB/run/per_fit.csv`（`1ef9096`）の `runtime_s` を本作業で集計。CORA-SH1 は[報告 §1](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/8a66894/reports/real_data/cora_strict_heldout_family_main_report_20261124.md) |
| F10 | K-exp2 の data seed は `20261125000 + 100000·series_idx + 1000·K_TRUE + rep`。series_idx は O=0・A=1・B=2・C=3。`per_fit.csv` に `x_hash`・`y_hash` があるので、データを再生成したときにビット単位で照合できる | [`protocol_v2/protocol.json`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/results/k_selection/k_exp2_generalization_20261125/protocol_v2/protocol.json)、`main/per_fit.csv`（`data_seed` から本作業で逆算） |
| F11 | `run_em_experimental` は `family_x_list`（per-column）と `train_mask` を同時に受け取り、`DualExpFamLSMPerColumnConsistent` に渡す。`laplace_k_criterion` は対称な pair mask（`model._mask_f`）を score と曲率に掛ける | [`em_runner.py`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/1ef9096/expfam/src/experimental/em_runner.py)（`build_model`）、[`laplace_k_criterion.py` L.80-140](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/src/experimental/laplace_k_criterion.py#L80-L140)。**per-column と mask を同時に使った C_Lap の数値検証はまだない**（UNVERIFIED） |

## 1. 既存研究で十分に分かっていること（実施済み）

実施済みのものと、設計・pilot・未完了のものを分けた。系列（lineage）を必ず付ける（KI-002）。

| 領域 | 実施済みで分かっていること | 系列 | 状態 |
|---|---|---|---|
| Scenario A/B/C、Exp1–4 | fixed 系列で n とともに RMSE(Z) が改善、誤指定で悪化（最悪 4.34/9.04/40.37 倍）。Exp1 は C_Q が 30/30 | C（予稿は B、別表） | 実施済み（VERIFIED） |
| 誤指定 × Y の量（Z の回復） | M1・E1・MX2（per-column）と Exp A（全列共通、E-scalar）で、Bernoulli→Poisson の悪化は sparse-Y で大きい。MX2 では誤指定の種類で向きが逆 | E-3、E-scalar | 実施済み。fixed 系列（C）では未実施 |
| per-column の同時利用（Z の回復） | sparse-Y・補完的 block で y_only 比 +0.51。dense-Y では最良の単独 block との差 +0.009 | E+F | 実施済み（事前登録、10 trial）。機構は未同定 |
| 分布の自動選択 | {0,1} 列の Bernoulli vs Poisson は解析的に決まる。Poisson vs CMP2 は 8 割前後で誤りが一方向。Laplace 型が Q より良いという仮説は AF6 で未達成 | E-3、PR #129 | 実施済み。**すべて K=K_TRUE 固定**（F6） |
| family と K の同時選択 | Phase 9D（3 データ × 2 初期値）。family は自明な候補対だけ | E | **PILOT_ONLY 相当**（F1〜F3） |
| K 選択 | regime a で 200/200、regime b の高 K_TRUE で C_Q が過小。同じ fit で C_Lap は多くが K_TRUE。C_Q の K 増加条件が厳密に書けた | E-scalar | 実施済み（8,000 fit、事前登録） |
| 混合 X の K 選択 | K_GEN=3・Gaussian-Y で 70/70（天井）。G5/B5/P5・regime b で C_Q 10/6/0 | E-3 | 実施済み。ただし**単一分布との統制比較はない**（§3 Q1） |
| 情報量と K 選択 | Fisher 情報の trace を Poisson にそろえた Gaussian（GM）は C_Q で 0/10。分散 0.1 の Gaussian は 10/10 | E-scalar | 実施済み（K_TRUE=9 の 1 条件、trace だけ一致） |
| MCEM 反復と K 選択 | 8→40 反復で K_TRUE=5 の選択は一貫して改善しない。変化の約 2/3 は E-step の MC 雑音 | E-scalar | 実施済み（448 fit、#157、K-exp2 収束感度 600 fit） |
| 実データ | 属性・family による予測の差は小さい。MovieLens の raw-count Poisson は悪化。CORA-SH1 の BX−GX は中心化で逆転、EM 未収束 | C、E+F、E-scalar | 実施済み（各 1 データセット） |

## 2. すでに実施しているのに重複提案しやすい実験

新しい計画を作る前に、次が**既にある**ことを確認した。同じ設計を再提案しない。

| 重複しやすい提案 | 既存の実験 | 何が既に答えられているか | それでも残ること |
|---|---|---|---|
| 「単一分布と混合分布の X で K 選択を比べる（Z・F・Y 共有）」 | 2026-09-07 per-column mixed-X（`d610a8d`、7 構成 × 10 trial） | K_GEN=3・強い Gaussian-Y では全構成 10/10 | 天井効果で差が出ない条件だった。Bernoulli-Y・高 K_TRUE・sparse-Y では未実施 |
| 「混合 X の高次元 K 選択」 | K-exp2 追加 C（`9d12dc4`） | G5/B5/P5 で C_Q 10/6/0、C_Lap 6/10/9 | 単一分布との比較は生成器・seed・family 構成が違う（FC-17 = C） |
| 「Gaussian と Poisson の情報量をそろえて K 選択を比べる」 | Exp B（`1ef9096`） | trace をそろえると C_Q は似た結果 | 一致させたのは trace だけ。混合 X、他の K_TRUE、Y の量は未検証 |
| 「Y の量 × X の誤指定（Z の回復）」 | M1・E1・MX2・Exp A | E-3 と E-scalar で確認 | fixed 系列（C）。K 選択への影響は未検証 |
| 「family と K の同時選択」 | Phase 9D | 自明な候補対で 4/6 path | 非自明な候補・独立反復・基準の妥当性 |
| 「K を誤ると Bernoulli/Poisson の選択は悪化するか」 | Phase 9D の `family_by_k.csv` | 180/180 が Bernoulli（F2）。§4 の D1 で解析的にも K によらない | 非自明な候補対（Poisson vs CMP2 など）では未検証 |
| 「MCEM の反復を増やせば K 選択は直るか」 | EM 収束感度（448 fit）、K-exp2 収束感度（600 fit）、R1 | 直らない／非単調 | θ̂ の最適化不足と MC 雑音の分離（#157 で一部） |
| 「同じ fit で C_Q と C_Lap を比べる」 | #164、K-exp2（6,600 評価）、追加 A・B | 高 K_TRUE で C_Lap がより大きい K を選ぶ | C_Lap の近似誤差そのもの |
| 「held-out 予測で K を選ぶ」 | Phase 7e・8b、clean n-sweep の S1 | n=75 で不安定、n=150 で改善 | — |
| 「d を変えて K 選択」 | d-sweep、R1/R2 | Poisson-X（n=75、K_GEN=5）で d=15/30/60 と増やすと、正解数（/8）が C_Q 0/3/5、C_Lap 3/3/6 に増えた（registry L.539） | 混合 X での列数 |
| 「関係の信号 w・密度で K 選択」 | Phase 9P・9T・9W/9X | 信号・密度の感度 | Y の観測率（mask）との分離 |
| 「Laplace 型の分布選択の確認」 | AF6（事前登録） | 主要評価項目は未達成 | 検出力は約 0.30 |

## 3. 研究課題ごとの検討（Q1〜Q7）

### Q1：複数分布の属性 X を使うと K 選択は改善するのか

**既存実験で分離できているか**

| 要因 | 分離できているか | 根拠 |
|---|---|---|
| 異なる分布を混ぜること自体 | **分離できていない** | 2026-09 は Z・F・Y を共有したが天井効果（F4）。追加 C は単一分布の系列と生成器・seed が違う（FC-17 = C、[07 章 §10](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/75c905a/docs/research_results/07_latent_dimension_selection.md)） |
| 属性の情報量 | **単一分布の中でだけ一部分離**（Exp B：trace を一致） | 混合 X では情報量をそろえた対照がない |
| 列数 | 単一分布（Poisson-X）の d-sweep だけ | 混合 X では family ごとの列数を変えていない（2026-09 の 8/7 分割は天井） |
| 潜在方向の補完性 | Z の回復（#27・#31）だけ | K 選択では未検証 |

**数式から言えること（DERIVED、§4 の D4・D5）**

- 尤度が列ごとに因子分解されるので、C_Q で K を 1 つ増やす条件 $2\Delta\ell>n(1+\ln2\pi)+(d-K+1)\ln n$ の左辺は $2\Delta\ell_Y+\sum_l 2\Delta\ell_{X,l}$ になる。**「混ぜること」に対応する項は基準の中にない。** 構成の違いは、列ごとの改善の和と、全列で共有する Z の事後分布を通してだけ効く。
- 3 つの family の、z についての期待 Fisher 情報は、どれも列ごとに $c_l f_l f_l^\top$ の形（rank 1）になる。したがって、**列ごとに分散 $\sigma_l^2=1/c_l$ を決めた Gaussian-X は、任意の混合構成と、z についての期待 Fisher 情報行列が一致する**（Exp B は trace だけの一致だった）。ただし、ノードごとの情報・loading についての情報・尤度の形は一致しない（D4）。

**結論**：PARTIAL。z についての期待 Fisher 情報行列を一致させた Gaussian の対照を置けば、「その情報行列の違いでは説明できない、混合 X に固有の差があるか」を、既存の対応設計（Z・F・Y 共有）の延長で調べられる。**「混ぜること自体の効果」を完全に分離できるわけではなく、「情報量だけで説明できる」という結論も出せない**（残る交絡は [P0-1 §1.12](priority_experiment_protocols.md#112-比較の公平性統制できる要因と残る交絡)）。天井を避けるため、Bernoulli-Y・regime b・高めの K_TRUE・sparse-Y で行う → P0-1。

### Q2：潜在次元 K を誤指定すると分布の自動選択は悪化するのか

- FACT：AF1〜AF8 と PR #129 はすべて K=K_TRUE 固定（F6）。Phase 9D だけが K=1..5 のそれぞれで family を選んでいた（F2）。
- DERIVED（D1、r2 で範囲を限定）：{0,1} 列の Bernoulli vs Poisson は、**同じ Z サンプルの上で列ごとの score を比べる場合**（9D・AF1 の方式）と、他のパラメータを共通にした正確な最大周辺尤度の場合には、どの K でも Bernoulli が選ばれる。この範囲では **K の誤指定は選択に影響しない**。Phase 9D の 180/180 はこれと一致する（OBSERVED）。family ごとに再推定した C_Q・C_Lap で選ぶ場合は保証されない（§4 D1 (d)）。
- 非自明な候補対（Poisson vs CMP2、Poisson vs NB）では未検証。ただし、その選択基準自体が AF6 で確認されていない（Laplace vs Q が未達成）。
- K の誤指定が Z の推定・予測に与える影響：A-REPRO の k_est=3,4,6（0.5 系列、KI-022 で公平性に問題）、held-out score の K 依存（7e/8b、CORA-SH1 K=3/6）があるだけで、体系的ではない。
- **結論**：{0,1} の候補対は、列ごとの score で選ぶ限り DONE（新しい実験は不要）。非自明な候補対は NOT_DONE だが、選択基準が確立していないため P2。

### Q3：分布族を誤指定すると K 選択は悪化するのか

- 探索範囲：`EXPERIMENT_REGISTRY.md` 全体、研究結果集 04・06・07・13 章、fixed Exp4 の runner、M1・E1・MX2・AF1〜AF6・Exp A の protocol、K-exp2 の全系列。
- FACT：誤指定の実験（Exp4・M1・E1・MX2・Exp A）はすべて K 固定（F5、04 章 §3）。K を選んだ実験（K-exp2・Exp B・混合 X）はすべて正しい family で fit している。
- **結論：NOT_DONE。** 正しい family と誤った family で選ばれる K を比べた実験は見つからなかった。
- HYPOTHESIS（向きは事前に決められない）：誤指定で残った当てはまりの悪さを余分な次元が吸収すれば過大、Z についての情報が減れば過小になりうる。Gaussian-X には切片がないので、count に Gaussian を当てると列平均の分が系統的に残る（KI-018 と同じ交絡）。どちらの向きでも研究結果になる。
- K-exp2 regime a は正しい family で 200/200 正解だった（F7）ので、そのデータに誤った family を当てれば、K 選択の変化をすべて誤指定に帰着できる → P0-2。

### Q4：分布族と K を同時に自動選択できるのか

**Phase 9D の精査（FACT）**：n=75・d=12・K_TRUE=3・G3/B6/P3・Bernoulli-Y。family の候補は列 3〜8 の Bernoulli/Poisson だけで、K は C_Q（`family_search_penalty: none`）。3 データ × 2 初期値 = 6 path、K 正解 4・過小 2、family は 6/6 正解。初期値は独立でない。

**基準の数理監査（§4 の D2・D3 を参照）**

| 論点 | 判定 |
|---|---|
| 正規化定数（support と測度） | Gaussian の密度と Bernoulli/Poisson の確率質量は**別の測度**に関する量で、そのまま比べられない。support が違う候補をまたぐ比較には、D3 の必要条件を満たす共通の観測モデルが要る。今の実装にはそれがない。9D・PR #129 は support gate／support class で避けていた |
| C_Q の family 間比較（r2 で訂正） | 実装の C_Q は `scale_Z` で事前分布の項が定数になる。理想化（厳密な事後分布 π、尺度変換を無視）では $C_Q-c_K\approx C_{\rm marg}-2\,\mathrm{KL}(\pi_f\Vert p_Z)$（D2、#163 の $(C_Q-P_Z)^\ast$ と同じ）。**事後分布が事前分布から離れる（情報の多い）family ほど、周辺尤度とは別に有利になる**。r1 の「$+2H(\pi_f)$」は、事前分布の項がデータに依存する（尺度変換しない）場合の式で、実装には当てはまらない。どちらの式でも、family ごとに別の事後分布で評価した値を比べるので、周辺尤度の比較とは一致しない |
| パラメータ数 | Gaussian-X の分散の数だけ p が変わる。family の離散探索（$2^{\#列}$ 通り）は罰則に入っていない |
| K をまたぐ比較 | C_Q には K だけで決まる $nK(1+\ln2\pi)$ がある（`scale_Z`、命題 D）。family をまたいでも同じ K なら打ち消すが、(family, K) の同時探索では K 方向のコストの形を決める |
| C_Lap | 原理的には周辺尤度の近似なので family 間で比べられるが、近似誤差の大きさ・向きは family と K で違いうる（未測定、T3）。AF6 で Q より良いとは示せなかった |
| 一致性 | どの基準も未証明（T2） |

**4 条件（A：Oracle+Oracle、B：Oracle+自動 K、C：自動 family+Oracle K、D：自動+自動）の設計について**

- 候補対が {0,1} 列の Bernoulli/Poisson で、family を**同じ Z サンプルの上の列ごとの score**（9D・AF1 の方式）で選ぶなら、D1 から C = A、D = B がほぼ決まる。実験しても新しい知見は少ない（NOT_NEEDED）。ただし、family ごとに再推定した C_Q で選ぶ場合は D1 の範囲外（D1 の (c)）。
- 同じ support の非自明な候補対（Poisson vs CMP2、Poisson vs NB）では、family 選択の基準そのものが確認されていない（AF6 で主要評価項目が未達成）。この状態で A/B/C/D を実行すると、D の失敗が「同時選択の難しさ」なのか「family 基準の欠陥」なのか区別しにくい。
- **結論（r2 で表現を修正）**：
  - **support をまたぐ候補**（例：count 列で Gaussian と Poisson）の同時選択は、共通の観測モデル（D3）がない今の実装では **BLOCKED**。
  - **同じ support の候補**の同時選択は、原理的には設計できる。ただし family の基準を先に決める必要があり、本実験は**前提条件の解決待ち**（DEFERRED、P2）とする。r1 の「同時選択の本実験は BLOCKED」は、この 2 つを区別していなかった。
  - 先に決めること（H-7、fit なしでできる）：(i) 候補を同じ support に限るか、共通の観測モデルを定義するか、(ii) family の比較に、同じ Z の上の列ごとの score・C_Q・C_Lap・held-out 予測のどれを使うか。

### Q5：Y の分布と観測量は K 選択にどう影響するか

| 要因 | 分離の状態 | 根拠 |
|---|---|---|
| Y の family | 分離できていない。K-exp2 の系列 O/A/B/C は X の family・ノイズ・w の規則が同時に違う（FC-16 = C）。Gaussian-Y の実験（F-GAUSSY・2026-09）はどれも天井 | 07 章 §10 |
| Y の観測率（mask） | **K 選択では未実施**。mask を使った実験（Y sparsity stress・#27・M1・AF・Exp A）はすべて Z の回復か family 選択で、K 固定 | registry L.134・L.471、13 章 §2 |
| Y の信号（w・密度） | 一部（Phase 9P・9T・9W/9X、n=75、regime a/b） | registry L.457-463 |

- DERIVED（スケーリング、D6）：Y の改善 $\Delta\ell_Y$ は観測したペアの数にほぼ比例して小さくなるが、C_Q の 1 次元あたりのコスト $n(1+\ln2\pi)$ はペアの数によらない。したがって sparse-Y では C_Q の過小選択が強まり、K の選択が X の情報量に強く依存するはずである（予測。実験では未確認）。
- **結論**：観測率は NOT_DONE。Q1 と同じ統制設計に因子として入れられる（P0-1 の ρ 因子）。Y の family の分離は、Y 側の Fisher 情報をそろえる設計が必要で P2。

### Q6：実データで何を検証すべきか

- 実データでは真の K・真の family が分からない。「正しく選んだ」は評価できず、評価できるのは held-out 予測・選択の安定性・前処理への頑健性だけ。
- 既存の問題：CORA-SH1 は 8 反復で EM 未収束で、arm によって収束の度合いが違う（BX の Q の増分が大きい）。1 fit 31〜35 分。MovieLens は co-rating の var/mean = 9.89 で過分散、raw-count Poisson 属性は 29/30 で悪化（KI-018）。
- 優先度の判断（INTERPRETATION）：
  - 実データでの family 選択・同時選択は、人工データで基準が確立するまで意味のある評価ができない（P3）。
  - CORA-SH1 の family 差は、収束の違いと交絡している。この結果を本文や対外資料に使うなら、収束をそろえた比較が先に必要になる（P2。使う予定なら P1）。計算量が大きい（§5 の見積もり）。
  - K 選択の安定性（旧 Cora で C_Q は k=1、AUC/AP は k=6、NMI は k=3）は、人工データで C_Q・C_Lap の性質がもう少し分かってから設計するほうがよい（P2）。
- 結論：**今すぐ追加すべき実データ実験はない。** 人工データの P0 の結果を見てから、実データで確かめる問いを 1 つに絞るのがよい。

### Q7：数理的・統計的な問題は残っていないか

| # | 問題 | 状態 | 計画への影響 |
|---|---|---|---|
| M1 | C_Q は Schwarz BIC ではない（Q ベースの ICL 型。KI-010） | 確定 | 名前を「C_Q」で統一。BIC の一致性の議論を当てはめない |
| M2 | C_Lap は同時 mode でのラプラス近似で、誤差は未測定（T3）。θ̂ は C_Lap の停留点ではない（T4） | UNRESOLVED | C_Lap は副次指標にとどめる。INCOMPLETE は分母に残す |
| M3 | K_TRUE と K* の違い。Gaussian-X の K_TRUE=9 は Anderson–Rubin の十分条件外。混合 X の識別可能性は未証明（T7） | UNRESOLVED | 「K_TRUE との一致」とだけ書く。P0-1 は K_TRUE=7（d=15 で Anderson–Rubin の十分条件 d ≥ 2K+1 の範囲内。ただし混合 X での識別可能性は別問題） |
| M4 | family で Fisher 情報が違う | 一部（Exp B） | P0-1 で z についての期待 Fisher 情報行列をそろえる対照を置く（loading の情報・ノードごとの情報は一致しない。D4） |
| M5 | 多峰性・局所解（初期値の不一致、margin が小さい） | 観測あり | 2 初期値の平均を事前に決め、初期値ごとの選択と一致率を報告する |
| M6 | MCEM の有限反復（10 反復）と MC 雑音 | 観測あり（#157） | 固定予算として明示。最後の Q の相対変化を記録するがゲートにしない |
| M7 | 実装系列の違い（B・C・E・E-3） | 確定 | P0 はどちらも E 系列（prototype）。結果を fixed・旧 0.5 と同じ表にしない |
| M8 | 情報量を合わせる比較の妥当性 | — | 一致させるのは「真の F での期待 Fisher 情報」で、z ごとの局所的な情報・尤度の形・分散の推定の有無は一致しない。結果の解釈をこの範囲に限る |
| M9 | 探索と確認の区別 | — | P0 は新しい seed で、主要評価項目を fit 前に凍結する。既存の追加 A〜C・AF5・AF8-v3 は探索として扱う |
| M10 | 有効標本数（罰則は ln n だが Y は n(n−1)/2 ペア） | 未定義（registry clean n-sweep の限定 ⑧） | ρ を変えると Y のペア数が変わるが罰則は変わらない。これは設計上の性質として記録する |
| M11 | 原論文 Fig.3 の手順が特定できない | BLOCKED | 再現を目的にしない |
| M12 | Bernoulli-Y での識別可能性（U2） | UNRESOLVED（理論） | 実験では証明できない |

## 4. 計画の根拠にした導出（DERIVED）

以下は既存の式（RESEARCH_MASTER §6・§17、#163、13 章 §4）からの短い導出で、既存の数式を変更するものではない。新しい主張として使う前に研究者の確認が必要（Human Gate H-8）。

r2 で D1〜D6 を見直した（[`design_review_r2_20261130.md`](design_review_r2_20261130.md) §2）。r1 の文面は commit `ecdeed2` に残っている。

**D1（{0,1} 列の Bernoulli vs Poisson）— 成り立つ範囲を限定した**

- (a) 要素ごと：$x\in\{0,1\}$ では $\ln x!=0$ なので、どの $\eta$ でも $\ln p_B(x\mid\eta)-\ln p_P(x\mid\eta)=e^\eta-\ln(1+e^\eta)>0$（$\ln(1+u)<u$、$u>0$）。
- (b) **Z を固定した列ごとの score**：同じ Z サンプル $\{Z^{(l)}\}$ の上で、同じ形 $\eta=f^\top z$（切片・分散パラメータなし）の loading を family ごとに最適化した $S_B=\sup_f\ell_B(f)$、$S_P=\sup_f\ell_P(f)$ について、どの $f$ でも $\ell_B(f)>\ell_P(f)$ だから $S_B\ge S_P$（Poisson の最大が達成されれば $S_B>S_P$）。K・Z・L によらない。9D・AF1 の score はこの形で、9D の 180/180 はこれと一致する。
- (c) **他のパラメータを共通にした周辺尤度**：(a) から、どの Z でも $p_B(X\mid Z,F)>p_P(X\mid Z,F)$（{0,1} 列の積。他の列は同じ）。同じ $p(Z)p(Y\mid Z)$ で積分しても順序は保たれるので、どの θ でも $p_B(X,Y\mid\theta)>p_P(X,Y\mid\theta)$、最大化しても $\max_\theta$ の順序は同じ。パラメータ数も同じなので、正確な最大周辺尤度に基づく基準でも Bernoulli が選ばれる。
- (d) **保証されないもの**：family ごとに MCEM で再推定し、それぞれ別の事後サンプルで評価した Q_strict・C_Q の比較（D2 の KL 項が入る）。C_Lap（family ごとに別の mode で評価する近似）。最適化が収束していない score（(b) の不等式は、Bernoulli 側の最適化が少なくとも $\ell_B(\hat f_P)$ に達したときだけ実際の値で成り立つ。9D には収束の WARNING があるが margin は 45〜58 と大きい）。切片・過分散などのパラメータを持つ候補、{0,1} 以外の値を含む列。
- 結論：「K によらない」は (b)・(c) の範囲の主張で、「family ごとに再推定した C_Q でも K によらない」とは言えない。

**D2（C_Q による family 比較に加わる項）— 実装に合わせて訂正した**

任意の分布 $q(Z)$ について、次の恒等式が成り立つ（$\pi=p(Z\mid X,Y,\theta)$、$p_Z=N(0,I)$）。

$$
\mathbb E_q[\ln p(X,Y,Z)]=\ln p(X,Y)-H(q)-\mathrm{KL}(q\Vert\pi),\qquad
\mathbb E_q[\ln p(X,Y\mid Z)]=\ln p(X,Y)+\mathrm{KL}(q\Vert p_Z)-\mathrm{KL}(q\Vert\pi)
$$

- 尺度変換をしない Q（事前分布の項がデータに依存する）なら、$q=\pi$ で $-2Q=-2\ln p(X,Y)+2H(\pi)$（r1 の式、#163 の $C_Q^\ast\approx C_{\rm marg}+2H$）。
- **実装（V1・V2）**では、`scale_Z` で尺度をそろえたサンプル $\tilde Z$ を尤度にも事前分布にも使い、事前分布の項は定数 $c_K=nK(1+\ln2\pi)$ になる。$\tilde q\approx\pi$ と仮定すると
  $$C_Q-c_K\approx-2\ln p_f(X,Y\mid\hat\theta_f)-2\,\mathrm{KL}(\pi_f\Vert p_Z)+p_f\ln n$$
  （#163 の $(C_Q-P_Z)^\ast\approx C_{\rm marg}-2\mathrm{KL}(\pi\Vert p_Z)$ と同じ）。
- 同じ K で family $f,f'$ を比べると、周辺尤度の差に $-2[\mathrm{KL}(\pi_f\Vert p_Z)-\mathrm{KL}(\pi_{f'}\Vert p_Z)]$ が加わる。**事後分布が事前分布から離れる（z についての情報が多い）family ほど有利になる。** 向きは r1 と同じだが、項は $+2H$ ではなく $-2\mathrm{KL}$。
- 恒等式は厳密（DERIVED）。$\tilde q\approx\pi$（尺度変換と有限 MCEM の影響を無視する）は仮定で、その誤差（$\mathrm{KL}(q\Vert\pi)$、MC 誤差、尺度変換による歪み）は測っていない。

**D3（測度）— 共通の観測モデルの必要条件を書いた**

尤度に基づく基準で support の違う family を比べるには、次がすべて必要（必要条件。満たしても基準の一致性は別問題）。

1. **同じ標本空間**：どの候補も、データを記録した空間（count なら $\mathbb Z_{\ge0}$、2 値なら {0,1}）の上の確率分布であること。$\mathbb R$ 上の Gaussian 密度は $\mathbb Z_{\ge0}$ 上の分布ではない。
2. **同じ支配測度**：尤度が同じ測度（記録した support の上の計数測度など）に関する密度であること。そうでないと、データの単位を変えるだけで（Gaussian 密度には Jacobian が掛かり、確率質量には掛からない）対数尤度の差が変わる。
3. **その空間の上での正規化**：例えば区間で積分した Gaussian $\Pr(x-\tfrac12<X\le x+\tfrac12)$ を、support の外の確率の扱い（切り捨てて再正規化する、端に寄せる）も含めて定義すること。
4. **同じデータ**：中心化・log 変換などの前処理を family ごとに変えると、尤度は別のデータについての量になる。変換した場合は Jacobian または離散の対応を含める。
5. **パラメータの数え方**：追加したパラメータ（区間の幅、切片、過分散）を罰則に入れること。

今の実装はこれを満たす共通の観測モデルを持たないので、support をまたぐ比較は BLOCKED。同じ support の候補（{0,1} 上の Bernoulli/Poisson、$\mathbb Z_{\ge0}$ 上の Poisson/NB/CMP）は 1・2・3 を満たす。

**D4（z についての期待 Fisher 情報行列の一致）— 独立に検証し、範囲を明記した**

- ノード i の X 行から得る z の情報は、canonical link では $x$ によらず $I_i(z)=\sum_l A_l''(f_l^\top z)\,f_lf_l^\top/\phi_l$。$z\sim N(0,I_K)$ では $f_l^\top z\sim N(0,s_l^2)$（$s_l^2=\lVert f_l\rVert^2$）なので $\mathbb E[I_i(z)]=\sum_l c_lf_lf_l^\top$。$c_l$ は Gaussian で $1/\sigma_l^2$、Bernoulli で $\mathbb E[\sigma(\eta)(1-\sigma(\eta))]$、Poisson で $e^{s_l^2/2}$。
- 数値検証（V8、乱数なし）：Bernoulli の $c$ は Gauss–Hermite 200 点と適応積分、Poisson は解析式と有限区間の適応積分で、$s^2\in\{0.3,0.5,1,2\}$ の差は最大 $1.3\times10^{-15}$。
- 一致**しない**もの：
  - ノードごとの情報 $I_i(z)$ の z による変動（Gaussian は一定、Poisson は $e^\eta$ で大きく変わる）。E-step の精度行列はこの局所的な値を使う。
  - **loading F についての情報** $\mathbb E[A''(f^\top z)zz^\top]/\phi$。f 方向と直交方向の比は Gaussian 1、Poisson $1+s^2$（解析式 $e^{s^2/2}(I+ff^\top)$）、Bernoulli 1 未満（$s^2=0.5$ で 0.81、$s^2=1$ で 0.70）。
  - 尤度の形（裾・歪み）と、K−1 と K のモデルの大域的な当てはまりの差（$2\Delta\ell$ は局所的な情報だけでは決まらない）。

**D5（C_Q の加法性）— 意味を限定した**

C_Q で K を 1 つ増やす条件 $2\Delta\ell>n(1+\ln2\pi)+(d-K+1)\ln n$（13 章 §4.2）と、尤度の因子分解 $\Delta\ell=\Delta\ell_Y+\sum_l\Delta\ell_{X,l}$ は、**与えられた fit の状態の上での**分解である。各列の改善は、全列で共有する Z の事後分布と θ̂ を通して他の列に依存するので、「構成の効果は列ごとの効果の和になる」という意味ではない。Gaussian 列の分散の数は K によらないので、G と選択には影響しない。

**D6（Y の観測率）— コードで依存関係を確認した**

- strict Q の Y の項は、学習 mask の上三角のペア $O$ だけの和（V3）。Poisson・Gaussian の Y の正規化の補正も $O$ の上だけ。X の項は全ノード・全列。事前分布の項は定数 $c_K$。罰則 $p_K\ln n$ の $n$ はノード数で ρ によらない（V4）。
- したがって ρ を変えると、C_Q の中で変わるのは Y の項のペア数と、それを通した事後分布・θ̂ だけ。Y の改善 $\Delta\ell_Y$ はおよそ ρ 倍になる（ペアの寄与が均一なら期待値で厳密、実際は Z の推定を通して非線形）。固定コストは変わらない。
- C_Q の絶対値は ρ が違うと比べられない。比べるのは、同じ ρ の中の K 間・構成間の差だけ。

## 5. 実装前に解決すべき問題（P0 共通）

| # | 問題 | 種類 | 解決方法（fit なしで可能かどうか） |
|---|---|---|---|
| R1 | per-column consistent モデルで mask を使ったとき、strict Q が未観測の Y に依存しないこと | 実装確認 | Exp A の `mask_checks` と同じ検査を per-column クラスで実行（技術検査、fit 1〜2 回） |
| R2 | 同じ family の構成で、per-column クラスと scalar クラスが一致すること（Bernoulli-Y・mask あり） | 実装確認 | 2026-09 の `audit_percolumn_parity.csv` は Gaussian-Y・mask なしの確認。Bernoulli-Y・mask ありで再確認が必要 |
| R3 | per-column と mask を同時に使った C_Lap（勾配・Hessian の数値微分照合） | 実装確認 | 追加 C の `tech_check_v3` と同じ照合 |
| R4 | 期待 Fisher 情報を一致させる関数（Gauss–Hermite の 1 次元積分）と、独立な経路（数値積分）での照合 | 新規実装 | 生成前に決定論的に計算でき、データを見ない |
| R5 | Z・F・Y を共有し X だけを変える生成関数（Exp B の方式の拡張） | 新規実装 | 既存生成器は変更しない |
| R6 | K-exp2 データの再生成と `x_hash`・`y_hash` の一致（P0-2） | 再現確認 | 生成だけで確認できる（fit なし）。ただし生成も本作業では禁止なので、承認後に行う |
| R7 | K-exp2 の正しい family の fit を再利用してよいか | 再現確認 | r2：事前に決めた S1〜S4 の手順（[P0-2 §2.8](priority_experiment_protocols.md#28-正の-arm-を再利用するための事前の判定手順)）。`code_sha256` にない import 先も照合し、6 fit のビット一致で判定する |
| R8 | 解析スクリプトを本実験の前に commit し、偽データだけで test する | 手順 | K-exp2・Exp A/B と同じ |

## 6. 次に人間が判断すること

[`experiment_prioritization.md`](experiment_prioritization.md) §6 の Human Gate の一覧を参照。
