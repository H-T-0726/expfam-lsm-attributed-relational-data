# Phase 5：分布の自動選択（④）の整理（2026-12-05）

- 種類：既存記録の整理のみ。**新しい実験・新しい実装はしていない**（今回の指示の Phase 5 の範囲）。
- 主な出典（いずれも main 未統合の記録を含む。本文採用は Human Gate 未通過）：
  - `reports/thesis_direction_audit_20261203/03_family_selection_research_synthesis.md`（branch `audit/thesis-direction-20261203`）
  - AF1〜AF8-v3：branch `docs/thesis-adoption-20261124`（`expfam/results/auto_family_z_recovery/`）
  - AF9：Draft PR #182（未マージ）
  - 選択規則の実装：`expfam/src/experimental/family_selection.py`（docstring）
- ラベル：FACT / DERIVED / OBSERVED / INTERPRETATION / HYPOTHESIS。

## 1. 何ができて、何ができていないか

| 区分 | 内容 | ラベル |
|---|---|---|
| G/B/P の範囲 | 候補は観測値の support でほぼ決まる（連続値→Gaussian、2 以上の非負整数→Poisson）。統計的な判断が残るのは {0,1} だけの列（Bernoulli か Poisson か） | FACT（`family_selection.py`） |
| {0,1} 列 | 同じ η で log Bern − log Pois = e^η − log(1+e^η) > 0。f を最適化しても Bernoulli が優越し、選択は解析的にほぼ決まる | DERIVED |
| 誤指定の回避 | AF1：160/160 列で正しく選び、Wrong（誤指定）の Z 悪化を回避 | OBSERVED（解析的にほぼ決まる問題での結果） |
| **近い分布（Poisson vs CMP2）** | AF2 で正解率 dense 0.900・sparse 0.767。AF3 で Q スコアが Z を作った分布に引き寄せられる偏り（incumbent bias）を確認 | OBSERVED |
| **事前登録した確認実験** | **AF6：主要評価は未達成**（+0.225 [−0.075, 0.525]）。**AF9：P1・P2 とも支持されず、向きは逆**（正解数 −0.775 [−1.225, −0.325]） | OBSERVED |
| 失敗の理由 | 近い候補の 1 観測あたりの KL が小さい／Z が潜在で選択が自己確認的／偏りの補正が別の任意の選択（境界・prior の尺度）に置き換わる／L を 100 にしても誤りが減らない（MC 誤差ではない） | INTERPRETATION（根拠は AF3・AF7・AF8・AF9） |

**近い分布の選択について、確認実験（AF6・AF9）が失敗した事実は、修論でもそのまま書く必要がある。**

## 2. 今回の μ_x 実験との関係

- 今回の μ_x 付きモデル（MUX・MUX-HET・MUX-EXT）は、**分布を既知として与えた**比較である。自動選択の結果は何も含まない。〔FACT〕
- 関係があるのは、AF の誤指定 arm が示した「分布を誤ると Z の推定が悪化しうる」という動機の部分だけである。
  - MUX（P1+P2）：切片をそろえた比較でも、Poisson 属性では Gaussian＋μ が正しい分布＋μ より RMSE 比 1.38（20/20）。Bernoulli 属性では差が見えなかった。〔OBSERVED、`expfam/results/mu_x_intercept_20261204/combined_analysis/`〕
  - これは「support で決まる Poisson か Gaussian か」の判断の価値を示すもので、近い分布（Poisson vs CMP2）の選択の価値は示さない。〔INTERPRETATION〕
- AF1〜AF9 は **μ_x なし**（HG-5：X の切片なし）のモデルで行われた。真の切片が 0 でないデータで、μ_x の有無が選択の正誤を変えるかは**確認していない**。〔FACT〕
  - HYPOTHESIS：{0,1} 列の B vs P は support と η の範囲で決まるため、μ_x の追加では結論は変わりにくい。一方、Poisson vs CMP2 のような近い分布では、切片がないと平均の違いが分散の違いと混ざり、選択の偏りが変わる可能性がある。検証には新しい実験が必要で、今回の承認範囲外。

## 3. 修論での位置づけ（選択肢。決定は研究者・指導教員）

1. ④は「限界と知見」の節として書く（support でほぼ決まる・{0,1} 列は解析的・近い分布は確認実験が失敗）。新しい実験はしない。
2. μ_x を正式モデルに入れる場合、AF の結果は「μ_x なしのモデルでの結果」と明記する。
3. 「分布をデータから自動選択できる手法を提案した」「近い分布を選べる」「family と K を同時に選べる」「実データで有効」とは書かない。
