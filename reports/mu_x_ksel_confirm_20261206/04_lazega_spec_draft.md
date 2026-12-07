# 実データ実験の事前仕様（案）：Lazega 法律事務所データ（2026-12-06）

- 状態：**案（DRAFT）。実データは取得していない。本実験は開始していない。**
- 確定・開始には研究者の承認（Human Gate）が必要。対象：
  - データ取得と利用条件の確認
  - モデル・family・K・主要指標の確定
- 実装は lineage E の prototype（列ごとの family と μ_x はどちらも Human Gate 未通過）。
- 出典：Snijders の SIENA データページ（https://www.stats.ox.ac.uk/~snijders/siena/Lazega_lawyers_data.htm、2026-12-06 に閲覧。zip は開いていない）。原典：Lazega, E. (2001), *The Collegial Phenomenon*, Oxford University Press。

## 1. データについて確認できたこと（FACT：上のページの記述）

| 項目 | 内容 |
|---|---|
| 対象 | 米国ニューイングランドの法律事務所 SG&R の弁護士 71 人（partner と associate）。1988〜1991 年に調査。先頭 36 人が partner。36 人だけのファイルもある |
| 関係 | 強い協働（cowork）、助言（advice）、友人（friendship）。回答者が名簿から相手をチェックする形式 |
| 属性（`ELattr.dat`） | seniority（コード・範囲の記載なし）、status（1 partner／2 associate）、gender（1 男性／2 女性）、office（1 Boston／2 Hartford／3 Providence）、years with the firm、age、practice（1 litigation／2 corporate）、law school（1 Harvard・Yale／2 UConn／3 その他） |
| 利用条件 | **ページに利用条件・ライセンス・引用の指示はない。** 参考文献として Lazega（2001）と Snijders et al.（2006）が挙がっている。配布元として elazega.fr も示されている（未確認） |
| 欠損 | ページに記載なし |

**取得前に研究者が確認すること**：
- 利用・再配布の条件：原典、または elazega.fr の配布条件で確認する。
- 論文での引用方法。
- データを repository に置くか、ローカルだけに置くか。

ページから確認できないこと（取得後に一次確認する）：
- 関係の有向・二値の別：形式から有向・二値と推測されるが、ページには明記がない。
- seniority の意味（順位か年数か）。
- 欠損の有無。

## 2. 現在の実装で扱えるか（DERIVED：コードの仕様）

| 項目 | 扱い | 根拠・限界 |
|---|---|---|
| 関係 Y | 無向の Bernoulli だけ（i < j の対称行列）。有向関係はそのまま扱えない | モデル定義（AGENTS.md §1） |
| 二値属性 | status・gender・practice → Bernoulli 列（0/1 に変換） | — |
| カテゴリ属性 | office（3 値）・law school（3 値）：カテゴリ分布はない。one-hot の Bernoulli 列にすると列の間に従属がある（和が 1）ので、モデルの独立の仮定に反する | 未解決 |
| カウント候補 | years with the firm（非負整数）→ Poisson 候補。age は整数だが範囲が大きく、Gaussian 候補 | 過分散の確認が必要 |
| 連続 | age → Gaussian 列（＋μ） | — |
| 欠損 | X の欠損の mask は未実装（Y の mask だけある） | 欠損がある場合、完全ケースにするか補完するかを決める必要がある |
| K 選択 | C_Q と C_Lap v2（Bernoulli-Y に対応）。n=71 は小さい | H 実験：n=75 では 2 基準とも K_TRUE 9 を 0/10 で選べなかった |

## 3. 事前に定める仕様（案）

### 3.1 データと前処理

1. **Y（主解析）**：cowork 関係。対称化は「どちらかが選べば 1」（OR）を主解析とする。「両方が選べば 1」（AND）を感度分析とする。advice と friendship は副解析。
   - 理由：cowork は協働で、相互性の解釈が比較的自然。advice は本質的に有向で、対称化の損失が大きい（INTERPRETATION）。
2. **X**：

   | 属性 | 分布 |
   |---|---|
   | status・gender・practice | Bernoulli |
   | years with the firm | Poisson |
   | age | Gaussian |

   - office と law school は、主解析では使わない（カテゴリ分布がないため）。one-hot にした感度分析は、限界を明記して行う。
   - seniority は意味を確認してから決める。
3. **分布の適合**：years with the firm の分散/平均を報告する。過分散なら Poisson の限界として記録し、Gaussian＋μ との比較を必ず並べる。結果を見てから family を変えない。
4. **欠損**：取得時に件数を数える。欠損がある場合の規則（完全ケース）を、実行前に固定する。

### 3.2 比較するモデル（すべて同じ Y・同じ mask・同じ初期値）

| モデル | X | μ_x |
|---|---|---|
| R1 | 列ごとの family（上の対応） | あり |
| R2 | 全列 Gaussian（生の値） | あり |
| R3 | Y のみ（F = 0） | — |
| R4（副） | 列ごとの family | なし。人工データの結果（切片の有無）が実データで起きるかを見る |

### 3.3 評価

- **主要指標**：held-out Y の平均対数スコア（大きいほど良い）。
  - ペアの 20% を test にする。分割は 5 通り（seed を事前に固定）、各分割で初期値 2 つ。
  - 単位は分割。初期値は平均し、独立に数えない。
  - 定数モデル（密度だけ）のスコアも並べる。
- **副指標**：
  - 初期値の間・分割の間での Z の一致（Procrustes 距離）
  - μ̂ と、属性の実際の平均との対応
  - M-step の Q の減少
  - 数値エラー
- **真の Z がないので、Z の推定誤差は評価できない。** 「Z の回復が良い」とは書かない。
- **K**：候補 1〜6。
  - C_Lap v2 と C_Q を両方報告し、不一致はそのまま記録する。
  - held-out のモデル比較は、C_Lap v2 で選んだ K で行う（事前に固定）。
  - 全候補 K での held-out スコアも並べ、K への依存を示す。
  - n=71 では K 選択が不安定になりうる（H 実験）ことを前提に書く。
- **規模の目安**：4 モデル × 6 K × 5 分割 × 2 初期値 ＝ 240 fit。全データでの K 選択用に、さらに 4 × 6 × 2 ＝ 48 fit。実行前に上限を承認してもらう。

### 3.4 言えること・言えないこと（事前に宣言）

- 言える可能性があるもの：
  - この 1 つのデータで、列ごとの family＋μ が Gaussian＋μ・Y のみより held-out の関係予測を良くするか。
  - 切片の有無で選ばれる K が変わるか。
- 言えないもの：
  - 一般の実データでの有効性
  - Z の推定精度
  - 分布の自動選択の有効性（ここでは family を事前に固定する）

## 4. 未解決事項（研究者の判断が必要）

1. 有向 Y の対称化（OR／AND／有向モデルへの拡張は範囲外）。
2. カテゴリ属性（除外／one-hot の感度分析／カテゴリ分布の追加は新しい実装になる）。
3. Poisson を years with the firm に使ってよいか（過分散）。
4. データの利用条件と保管場所。
5. 71 人全体か 36 人の partner だけか（主解析は 71 人を推奨。36 人は n が小さすぎる）。
