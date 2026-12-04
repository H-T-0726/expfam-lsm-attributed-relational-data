# 分布の自動選択：研究としての整理（2026-12-03）

- 種類：SYNTHESIS（read-only）。新しい実験はしていない。
- 出典：Issue #71・#73〜#75、`reports/distribution_selection/`、`expfam/src/experimental/family_selection.py`、AF1〜AF8-v3（branch `docs/thesis-adoption-20261124`、`f71c04d`）、AF9（PR #182、`c62a90a`）、PR #129、`reports/research_synthesis_20261116/`（特に `mathematical_open_questions.md`）、先行研究調査 `reports/prior_art/prior_art_family_selection_joint_latent_models_20261013.md`。
- **すべて lineage E（AF2 以降は PR #129 の generic model も）の prototype。本文採用は Human Gate 未通過。AF は main に統合されていない。**
- ラベル：FACT / DERIVED / OBSERVED / HYPOTHESIS / INTERPRETATION / JUDGMENT。

## 1. 本来の研究目的〔FACT：Issue #71、2026-09-23 の指導教員フィードバック〕

1. 属性ごとの確率分布をデータから自動選択する。
2. K も候補から自動選択する。
3. 最終的に、X・Y を入力すると family・K・Z を推定できる形にする。

研究上の動機（INTERPRETATION）：実データでは分布が未知で、誤指定は Z の推定を大きく悪化させうる（fixed Exp4：従来モデル arm で 2.1〜28 倍）。分析者が分布を決める作業を減らしたい。

## 2. 現在の選択規則〔FACT：`family_selection.py` の docstring と実装〕

1. **support gate**（`support_gate`）：
   - 連続値 → Gaussian
   - 2 以上の値をとる非負整数 → Poisson
   - {0,1} だけ → 候補 {Bernoulli, Poisson}
   - PR #129 では count / positive / bounded ごとに候補を広げた（Poisson・Binomial(2)・CMP ν=0.5/2・ZTP など）。
2. **候補スコア**：列 j・候補 m ごとに、incumbent の割当てで得た事後標本 Z^(l) を使って
   `S_j(m) = max_f (1/L) Σ_l Σ_i log p_m(x_ij | fᵀ z_i^(l))`（正規化定数込み、consistent numerics）。
3. **hybrid（HG-1）**：探索の EM の中で割当てを更新し、最後に割当てを固定して fresh refit した結果を報告する。探索コストの罰則は加えない（HG-3）。X の切片なし（HG-5）。
4. **K との組合せ**（Phase 9D）：K ごとに 1〜3 を行い、C_Q(K) の argmin をとる。

**決定的な事実**：docstring には「3 family と support gate の下では、スコアが決めるのは観測が {0,1} だけの列（Bernoulli か Poisson か）に限られる。Gaussian と多値の count 列は gate だけで決まる」と書かれている。**G/B/P の範囲の「自動選択」は、大部分が観測値の型による規則であり、統計的な選択は {0,1} 列だけに残る。**

## 3. 数学的に成立している部分〔DERIVED〕

| 結果 | 内容 | 出典 |
|---|---|---|
| {0,1} 列の B vs P | 同じ η で log Bern − log Pois = e^η − log(1+e^η) > 0。f を最適化しても Bernoulli が優越し、選択は解析的にほぼ決まる | AF1 README、AF2 Part A |
| 母集団の KL 不等式 | (z, x) の同時分布での期待値と、データに依存しない f なら、真の family のスコアが期待値で最大 | `mathematical_open_questions.md` §2.1(1) |
| Q スコアへの適用条件 | Z^(l) が**真の割当て・真の θ の下での厳密な事後分布**から得られる場合だけ。有限標本で真の分布が勝つことは保証しない | 同 §2.1(2) |
| 積分した基準の測度依存 | 最適化した値は再パラメータ化で不変だが、loading を積分した値は prior（測度）に依存し、非入れ子の 2 候補では O(1) の差が残る | AF8 `mathematical_derivation.md` §1、S-4 |
| 異なる support の比較 | 基底測度が違う尤度（密度と確率）は直接比べられない → support gate が前提 | 設計書、PR #129 の互換性監査 |

## 4. 未解決の数理的問題〔UNRESOLVED、`mathematical_open_questions.md` §2〕

- S-1：Z が潜在のとき、有限標本で family を識別できるか。Poisson と CMP2 の期待 KL は 1 観測あたり 0.027〜0.061 と小さく、n=75 では列ごとの対数尤度比は数単位にとどまる。
- S-2：Q スコアが incumbent（Z を作った分布）に引き寄せられる偏り。機構 (a)〜(c) は仮説。
- S-3：profile 型の基準の判定境界のずれ（中央値 +1.0、AF7、事後の観察）。
- S-4・S-5：prior の「正しい」選び方（規範的な問題）。
- S-6・S-7：θ_{−j} を固定した基準の位置づけ、Z の Laplace 近似の誤差。
- S-8：選択と Z の推定の相互依存（固定点が正しい割当てに収束する条件）。
- S-9：誤選択が Z の推定をどれだけ悪くするか（AF5〜AF9 では主要評価でない）。
- family と K の同時選択：基準が測度・事後エントロピー項・探索の罰則の問題を抱え、本実験は BLOCKED（PR #180）。

## 5. 実験の経緯と、確認実験で失敗した理由

| 段階 | 問い | 結果（OBSERVED） | 失敗・限界の理由（INTERPRETATION） |
|---|---|---|---|
| Phase 9C / #74 | 機構が動くか（K 固定） | 実行可能 | {0,1} 列の B/P だけが統計的な判断 |
| PR #129 | 同じ support の複数候補を選べるか（K=3 既知） | 真の Z では回復率 0.95〜1.0。Auto の RMSE(Z) ≈ Oracle（差 ≤ 0.002） | 22 fit が失敗（CMP 候補の認証）。未マージ |
| Phase 9D | family と K を同時に | 3 replicate：K exact 2/3、family 全正解 | {0,1} 列の B/P なので family はほぼ解析的。pilot |
| AF1 | 自動選択は誤指定の悪化を防ぐか | 160/160 で全列正解し、Wrong の悪化を回避 | 解析的にほぼ決まる問題 |
| AF2 | 近い分布（Poisson vs CMP2） | Q の正解率 dense 0.900・sparse 0.767。Z は Support-only より小さく改善（joint mode のみ CI が 0 を含まない） | 統計的に難しい選択が初めて現れた。CMP2→Poisson に偏る |
| AF3 | 偏りの原因 | Oracle Z では 60/60、Support-only Z では 0.78/0.53 | **Q スコアは Z を作った分布に引き寄せられる**（incumbent bias） |
| AF4〜AF5 | Laplace 型の基準で改善するか | 手法を作ったデータでは sparse +0.40 | 同じデータで設計した |
| **AF6（事前登録の確認）** | 新しい 40 データで再現するか | **主要評価項目は未達成**（+0.225 [−0.075, 0.525]） | 誤りの向きが Poisson→CMP2 に入れ替わっただけ（AF7：判定境界のずれ） |
| AF7 | AF6 の誤りの分解 | 真の θ を anchor にしても AUC 0.968 | θ の誤差ではなく基準の偏り |
| AF8〜AF8-v3 | loading を積分した基準 | 数値は安定化できた（v3）が、改善は境界の移動 | **prior の尺度に依存**（NO-GO） |
| **AF9（事前登録の確認）** | 候補ごとの refit ＋ held-out X 検証 | **P1・P2 とも支持されず、向きは逆**（正解数 −0.775 [−1.225, −0.325]） | 真 CMP2 を Poisson と誤った 51 列のうち 45 列は選択の開始状態で既に系統的な誤り。L を 100 にしても減らない＝MC 誤差ではない |

**失敗の共通の理由（INTERPRETATION、根拠は上表）**：
1. **情報が少ない**：近い候補の 1 観測あたりの KL が小さく、n=75・d=9 では列ごとの差が数 nats しかない（S-1）。
2. **Z が潜在である**：スコアは推定した Z に依存し、Z は仮定した分布で推定される。そのため選択が自己確認的になる（AF3、S-2、S-8）。
3. **基準の任意性**：偏りを直そうとすると、境界の位置（AF6・AF7）や prior の尺度（AF8）という別の任意の選択に置き換わる。
4. **MC 誤差ではない**：AF9 で L を増やしても系統的な誤りは残った。

## 6. 既存研究との差分〔FACT：先行研究調査、検索範囲つき〕

- 列ごとに候補の尤度から型を推論する研究は X 単独では既にある（Valera & Ghahramani 2017：mixture の重み、ABDA 2019）。
- 共有 Z で X と関係 Y をモデル化する研究（Lv 2025、Fontaine 2025、CMF）は family を指定し、選ばない。
- 「関係 Y と共有 Z の下で列ごとの family を選び、K の選択と同じモデルで扱う」研究は、**今回の検索範囲では**確認できなかった。ただし本研究の該当部分は prototype で、手法として成功していない。

## 7. 修論で主張できる成果〔JUDGMENT、すべて「prototype・人工データ・特定条件」を明記〕

- 主張できる：
  1. G/B/P の範囲では、family の候補は観測値の support でほぼ決まり、統計的な判断が必要なのは {0,1} 列だけで、そこでは Bernoulli が解析的に優越する。
  2. 自動選択は誤指定による Z の悪化を回避できた（AF1、{0,1} 列）。
  3. 近い分布（Poisson vs CMP2）では、潜在変数を介した選択に incumbent bias があり、事前登録した 2 つの確認実験（AF6・AF9）で改善策は再現しなかった。原因は情報量・自己確認性・基準の任意性で、MC 誤差ではない。
- 主張できない：「分布をデータから自動選択できる手法を提案した」「Laplace・積分型の基準が Q より優れる」「family と K を同時に選べる」「実データで有効」。

## 8. 追加研究が必要な部分（修論の範囲外を推奨）

| 課題 | 必要なもの | 修論期間での見込み（JUDGMENT） |
|---|---|---|
| 有限標本での識別（S-1） | 理論 | 低い |
| incumbent bias の除去（S-2・S-8） | Z と family を同時に扱う推論（例：割当ての事後分布、変分法） | 低い。新しい方法が必要 |
| 規範的な prior（S-4） | 理論と確認 | 低い |
| family × K 同時選択 | 上の 3 つの解決が前提 | 低い |
| 全列共通の family の選択（標準モデルの範囲） | support gate と同じ種類の判断と推測される（未検証） | 実験は不要。本文で一言 |

**推奨**：分布の自動選択は「限界と知見の章（または節）」として書き、新しい実験は行わない。PR #129 の generic model（CMP など）を本文で扱うかは Human Gate。
