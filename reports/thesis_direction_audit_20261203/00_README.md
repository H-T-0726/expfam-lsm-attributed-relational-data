# 修論の方向性を決めるための監査記録（2026-12-03）

- branch：`audit/thesis-direction-20261203`（base `origin/main` = `eb6f4c8`、PR #191 の merge）。作業 branch `docs/thesis-adoption-20261124` の 55 commit は含まない。
- 種類：AUDIT / SYNTHESIS / 相談資料。**新しい MCEM・fit・データ生成はしていない。** 既存の成果物・canonical docs・凍結 protocol は変更していない。
- 実行した軽量検証：既存テスト `expfam/src/experimental/test_experimental_models.py`（全件 PASS）、`test_objective_consistent_numerics.py`（9/9 PASS）。生成器による真の η の範囲の数え上げ（MCEM なし、スクリプトは保存していない。結果は 02 §2）。
- AF1〜AF8-v3・CORA-SH1・thesis adoption 文書は main に統合されていないため、commit 固定で参照する（`f71c04d`、`d383cb5`、`cb86642`、AF9 は `c62a90a`）。

| ファイル | 内容 |
|---|---|
| `01_master_audit_handoff_20261203.md` | 総合監査の引き継ぎ資料（同日作成、本文は作成時のまま） |
| `02_C_vs_E_lineage_correspondence.md` | C 系列と E 系列の対応、PR #160〜#162 |
| `03_family_selection_research_synthesis.md` | 分布の自動選択の研究としての整理 |
| `04_thesis_positioning_ABC.md` | 修論の位置づけ 3 案の比較と推奨 |
| `05_advisor_consultation_brief.md` | 指導教員との相談資料（案 C を推奨した版。06 で研究目的を変更） |
| `06_research_purpose_and_next_experiment.md` | 研究者の方針（指導教員の了承前）に沿った 4 つの柱の整理、02 の訂正（テストの保証範囲）、次の実験 MISSPEC-K の選定 |
| `07_C_vs_E_clip_recheck.md` | C と E の clip の作用の再確認（符号付きの真の η の範囲、clip の正確な条件、Exp4 の ŵ の張り付き）。02 §2・06 §1 への訂正（2026-12-04） |
| `08_advisor_consultation_brief_v2.md` | 指導教員との相談資料（05 の後継、2026-12-04。研究目的と 4 テーマで構成し、09 の Exp4 の問題を反映） |
| `09_exp4_support_and_budget.md` | fixed Exp4 の支持集合外の観測値と M-step の更新予算。07 への訂正（2026-12-04） |
| `scripts/exp4_support_check.py`・`.csv`、`scripts/exp4_ratio_by_support.py`・`.csv` | 09 の計算（生成器と一次 CSV だけ。fit なし） |
| `scripts/true_eta_range_fixed_official.py`・`.csv` | 07 §3 の計算（生成器だけ。fit なし） |

## 01 への訂正（forward、01 の本文は変更しない）

1. 01 §4 の P0-B は「PR #160〜#162 で代替できるか確認」と書いたが、#160〜#162 が比べたのは旧 0.5 推定器（`reproduction/src/model.py`）と E 系列で、C 系列は含まない。C と E の対応は 02 で別に確認し、**橋渡し実験は不要**と判断した（02 §5）。P0-B は取り下げる。
2. 01 §3 で「F・w0・w・X・Y の RMSE を系統的にまとめた canonical 表は確認できず（未確認）」と書いた。0.5 系列のシナリオ実験（`expfam/src/exp_scenario_lib.py` の `METRICS`：rmse_Z・rmse_F・rmse_sigma・rmse_Y・rmse_X・w0_err・w_err）で記録されている。fixed_official は rmse_z・rmse_x・rmse_y・w_est を記録している。
3. 01 §2 ① の「実装：系列が 3 つ」について、C と E は同じ推定量（E は Bernoulli・Poisson の裾の数値処理だけが違う）である（02 §1）。

## 02・06 への訂正（2026-12-04、forward、02・06 の本文は変更しない）

詳細は 07 §7。

1. 02 §2 の真の η の表は、スクリプトが保存されておらず再現できない。07 §3（スクリプト・CSV 付き）で置き換える。
2. Exp2・Exp3 の Scenario A では、Bernoulli の曲率の下限が真の η_Y の 27 セルで作用する（影響は無視できる）。
3. Exp4 の Bernoulli-Y の誤指定 arm（B・C）では、全試行で ŵ が M-step の予算の上限（約 4.5）にある。7.87 倍・28.4 倍は予算に依存する値。
4. 橋渡し実験の判断は「不要」から「任意」に改める。

## 07 への訂正（2026-12-04、forward、07 の本文は変更しない）

詳細は 09 §7。

1. 07 §4 の「w の最尤推定値は有限にならない」は、証明なしの断定だった。09 §3 の、真の Z の下での条件付きの証明で置き換える。
2. 7.87 倍・28.4 倍の根本の問題は、支持集合外の観測値（09 §2）である。予算の上限はその症状。KNOWN_ISSUES に KI-022 として記録した。

## 05・06 への訂正（2026-12-04、forward、05・06 の本文は変更しない）

05 §4-1 と 06 §2・§6 は、Exp4 の「2.09・7.87・28.4 倍」「2〜28 倍悪化」を拡張の根拠として書いた。7.87 倍と 28.4 倍は support-invalid の arm の値なので、主な根拠にしない（09、`RESEARCH_MASTER.md` §23、`KNOWN_ISSUES.md` KI-022）。相談資料の最新版は 08。

