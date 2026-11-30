# 追加実験計画の設計レビューと改訂の記録（r1 → r2、2026-11-30）

- 種類：THEORY / AUDIT（forward update の記録）。**新しい fit・データ生成・最適化はしていない。** 一次コード・凍結 protocol・既存の CSV を読み、fit なしの再集計と、乱数を使わない数値積分だけをした。
- 対象：PR #180 の計画資料の r1（commit `ecdeed2`）。本レビューを反映した版を r2 とする。
- r1 の文面は `ecdeed2` に残っている。r2 では計画資料（未凍結の DRAFT）を書き換え、**何を・なぜ変えたかをこのファイルに記録する**。既存の一次結果・NPZ・凍結 protocol・研究結果集は変更していない。
- 本実験の承認ではない。

リンクはすべて固定 commit を指す。`9d12dc4` は K-exp2 の作業ブランチ（未 merge）の先端で、レビューしたコードはこの版である。

## 1. レビューで確認した事実（V1〜V12）

| # | 事実 | 根拠 |
|---|---|---|
| V1 | E-step の後に `scale_Z` で Z のサンプルの尺度をそろえ、**その Z を M-step にも strict Q にも使う**。尤度の項も尺度変換後の $\tilde Z$ で評価される | [`em_runner.py` L.272](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/src/experimental/em_runner.py#L272)（`Z_samples = model.scale_Z(Z_samples)` の後に M-step と `calc_Q_dual_strict_exp`） |
| V2 | `scale_Z` は要素の平均二乗を 1 にする。したがって $-2\ln p(\tilde Z)=nK(1+\ln2\pi)$ はデータによらない | [`reproduction/src/model.py` L.468-](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/reproduction/src/model.py#L468)、K-exp2 claim ledger の命題 D |
| V3 | strict Q は $\frac1L\sum_l[\ln p(\tilde Z^{(l)})+\ln p(X\mid\tilde Z^{(l)})+\ln p(Y\mid\tilde Z^{(l)})]$ ＋正規化の補正。Y の項と Y の補正は**学習 mask の上三角のペアだけ**、X の項は全要素 | [`eval_utils.py` L.186-229](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/src/experimental/eval_utils.py#L186-L229)、[`model_dual_expfam_consistent.py` L.49-65](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/src/experimental/model_dual_expfam_consistent.py#L49-L65)（`ln_p * self._mask_f` の半分の和） |
| V4 | $C_Q=-2Q_{\rm strict}+p\ln n$、$p=Kd-K(K-1)/2+$（Gaussian 列の数）$+[\text{Gaussian-Y}]$。$w_0,w$ は数えない。$n$ は `X.shape[0]`（ノード数）で、mask によらない | [`eval_utils.py` L.232-256](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/src/experimental/eval_utils.py#L232-L256) |
| V5 | `_mask_f` は `train_mask` から作られ、per-column クラスの E-step の score と曲率にも掛かる | [`model_dual_expfam_masked.py` L.68](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/src/experimental/model_dual_expfam_masked.py#L68)、[`model_dual_expfam_percolumn.py` L.132・L.148](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/src/experimental/model_dual_expfam_percolumn.py#L132-L148)。per-column クラスで未観測の Y に依存しないことの**数値確認はまだない**（R1） |
| V6 | K-exp2 の凍結 protocol の `code_sha256` は 13 ファイルだけで、consistent モデルが import する `objective_consistent_numerics.py`・`model_dual_expfam_percolumn.py`、`em_runner.py` が import する `model_dual_expfam_nb.py`・`diagnostics.py` を含まない | [`protocol_v2/protocol.json`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/results/k_selection/k_exp2_generalization_20261125/protocol_v2/protocol.json)、[`model_dual_expfam_consistent.py` L.16-18](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/src/experimental/model_dual_expfam_consistent.py#L16-L18)、[`em_runner.py` L.26-34](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/src/experimental/em_runner.py#L26-L34) |
| V7 | K-exp2 の runinfo は python 3.13.14・numpy 2.3.5・BLAS 1 スレッド・platform・開始時の head `d4e5eb9` を記録しているが、**scipy の版は記録していない**。`k_exp2_design.py` は `main` にない（K-exp2 は未 merge） | [`main/runinfo.json`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/results/k_selection/k_exp2_generalization_20261125/main/runinfo.json)、`git diff d4e5eb9 origin/main -- expfam/src` で `k_exp2_design.py` が削除として出る（本作業で確認） |
| V8 | D4 の数値検証（乱数なし）：Bernoulli の $c$ は Gauss–Hermite 200 点と適応積分、Poisson は解析式 $e^{s^2/2}$ と有限区間の適応積分で、$s^2\in\{0.3,0.5,1,2\}$ の差は最大 $1.3\times10^{-15}$。loading の情報の f 方向と直交方向の比は Bernoulli 0.876/0.814/0.698/0.553、Poisson 1.3/1.5/2.0/3.0（$=1+s^2$）、Gaussian 1 | [`scripts/review_check_d4.py`](scripts/review_check_d4.py) |
| V9 | 検出力の目安（Exp B、Z・F・Y 共有、K_TRUE=9、10 データ。2 初期値の平均から G を計算）：G(GM)−G(P) の平均 +28.9・SD 63.4、G(G01)−G(GM) の平均 569.2・SD 84.8。10 データの 95% CI の半幅は約 45、最小検出差（両側 0.05、検出力 80%）は約 63。TOST の必要 replicate 数の目安（真の差 0、検出力 80%、正規近似に df=9 の分位点）：δ=100 で約 5、δ=50 で約 17 | [`scripts/review_power_from_existing.py`](scripts/review_power_from_existing.py)（`1ef9096` の `expB/run/per_fit.csv` を読む） |
| V10 | 追加 C（混合 X、ρ=1 相当）の G：K_TRUE=5 で平均 301.9（10/10 が正）、K_TRUE=7 で平均 23.6・SD 93.3（6/10 が正）、K_TRUE=9 で −152.0（0/10）。K_TRUE=7 は天井でも床でもない | 同上（`9d12dc4` の `adjacent_gaps.csv`） |
| V11 | Phase 9D には候補の最適化の収束 WARNING がある（K・path ごとに 2〜20 件）。選んだ K での family の margin は 45.6〜58.9 | [`summary.json`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/1b5030b/expfam/results/joint_family_k_selection/gate75b_20260927/summary.json) の `candidate_convergence_warnings_by_k`、[`joint_selection.csv`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/1b5030b/expfam/results/joint_family_k_selection/gate75b_20260927/joint_selection.csv) の `margins_at_k_hat` |
| V12 | per-column クラスは、全列が Gaussian なら `family_x="gaussian"`（p に d を足す）、それ以外は `"mixed"`（p に Gaussian 列の数を足し、Poisson 列だけ $\ln x!$ を補正）。同じ family だけの構成（H-P・H-B）を per-column クラスで fit しても、p と正規化の補正は scalar クラスと同じ数え方になる | [`model_dual_expfam_percolumn.py` L.71](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/src/experimental/model_dual_expfam_percolumn.py#L71)、[`em_runner.py` L.345-347](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/9d12dc4/expfam/src/experimental/em_runner.py#L345-L347)、`eval_utils.py` L.217-223 |

## 2. 数式と主張の修正

| # | r1 | r2 | 理由 |
|---|---|---|---|
| D1 | 「どの Z・どの K でも Bernoulli が勝つ」 | 成り立つのは (b) 同じ Z サンプルの上の列ごとの score、(c) 他のパラメータを共通にした正確な最大周辺尤度。**family ごとに再推定した Q・C_Q、C_Lap、収束していない最適化では保証されない** | r1 は「固定した Z・η の形での比較」と「family ごとの再推定」を区別していなかった |
| D2 | $C_Q\approx C_{\rm marg}+2H(\pi_f)$、family 比較に $+2[H_f-H_{f'}]$ | 実装では `scale_Z` で事前分布の項が定数（V1・V2）。理想化すると $C_Q-c_K\approx C_{\rm marg}-2\mathrm{KL}(\pi_f\Vert p_Z)$、family 比較に $-2[\mathrm{KL}_f-\mathrm{KL}_{f'}]$。恒等式 $\mathbb E_q\ln p(X,Y\mid Z)=\ln p(X,Y)+\mathrm{KL}(q\Vert p_Z)-\mathrm{KL}(q\Vert\pi)$ を明記 | r1 の式は事前分布の項がデータに依存する場合のもので、実装の C_Q に当てはまらない。向き（情報の多い family が有利）は同じ |
| D3 | 「共通の測度の上の尤度が必要」 | 共通の観測モデルの必要条件 5 つ（同じ標本空間、同じ支配測度、その上での正規化、同じデータ、パラメータの数え方） | 何を定義すれば比較できるかを具体化した |
| D4 | 「期待 Fisher 情報行列が一致」 | 「**z についての**期待 Fisher 情報行列（真の F、$z\sim N(0,I)$ で平均）が一致」。数値で検証（V8）。一致しないもの（ノードごとの情報、**loading の情報**、尤度の形）を明記 | 何の情報が一致するかが曖昧だった。loading の情報は family で異方性が違う |
| D5 | 「C_Q は列ごとの改善の和だけに依存」 | 与えられた fit の状態の上での分解であり、列の改善は共有する事後分布と θ̂ を通して互いに依存する | 「構成の効果は列の効果の和」と読める表現を避けた |
| D6 | 「$\Delta\ell_Y$ はおよそ ρ 倍」 | コードで依存関係を確認（V3・V4）：変わるのは Y の項のペア数と、それを通した事後分布・θ̂ だけ。罰則の n はノード数で ρ によらない。C_Q の絶対値は ρ をまたいで比べない | 依頼の点 1-8 |

## 3. P0-1 MIX-K-INFO の修正

| 論点（依頼） | r1 | r2 |
|---|---|---|
| D4 の独立な検証 | 導出だけ | 2 経路の数値積分で検証（V8） |
| 統制できる要因と残る交絡 | 「z ごとの局所的な情報と尤度の形が一致しない」の 1 文 | 統制・非統制の表（§1.12）。loading の情報の異方性を数値で示した |
| 強い主張の回避 | H1 を「情報量仮説」と呼び、「混合の効果は期待 Fisher 情報で説明できる」と読める結論表があった | H1 を同等性（$\lvert\Delta\rvert<\delta$）に変更。「情報量だけで説明できる」はどの結果からも書かないと明記（§1.2・§1.13） |
| G と argmin による選択の区別 | G だけ | $G$（隣の 1 段）、$G^+$、大域的な margin $M$（選択が K_TRUE ⇔ $M>0$）を区別し、G から選択を推論しない（§1.9） |
| CI が 0 を含むこと | 「CI が 0 を含めば H1 と整合」 | 差あり・同等（TOST）・判定不能の 3 通りの判定を事前に決め、判定不能を「差がない」と書かない |
| 同等性の許容幅 | なし | δ の候補 100（固定コスト 471 の約 21%、Exp B の情報量の効果 569 の約 18%、追加 C の K_TRUE=7 のデータ間 SD 93 とほぼ同じ）。値は H-2 で凍結前に決める |
| 10 replicate の検出力 | 「凍結前に見積もる」 | V9 の値を記載。δ=100 の同等性は 10 replicate で示せる見込み、δ=50 は難しい。この SD は別条件からの推定で、pilot で推定し直さない |
| ρ と strict Q・C_Q | D6 の見込みだけ | V3〜V5 で確認した式を §1.5 に記載。per-column クラスでの数値確認は R1 として pilot 前に行う |

## 4. P0-2 MISSPEC-K の修正

| 論点（依頼） | r1 | r2 |
|---|---|---|
| W1〜W4 は分布の誤指定だけを変えているか | 「fit する family だけを変える」 | 変えるのは「観測モデル」とそれに必ず付くもの（分散パラメータ、family ごとの informed init、E-step の経路）。「family のラベルだけ」とは書かない（§2.7） |
| W2 の中心化 | 「family と前処理の組合せ」 | 中心化は「標本平均で固定した切片」と同じ。W2−W1 を切片の効果、W1−正 を切片なしの Gaussian への誤指定の効果として分ける。正しい Poisson 側では中心化できないので、中心化の効果を正しい family の側で測ることはできない |
| 誤指定モデルでの K_TRUE との一致 | 「K_TRUE との一致と変化の向き」 | 誤指定モデルには正しい K がない（KL を最小にする近似に対して基準が決める K† は K_TRUE と一致する理由がない）。推定対象を「正の fit からの選択 K の変化」$\Delta K$ にした（§2.5） |
| 再利用の条件 | 「コードの差分がない＋2〜4 fit のビット一致」 | S1 コード（`code_sha256` にない import 先も含む、V6）、S2 環境（scipy は照合できない、V7）、S3 全 60 データの hash、S4 事前に決めた 6 fit の再実行（§2.8） |
| ビット一致と許容誤差 | 区別していない | 合否はビット一致（`float.hex`）だけで決める。許容誤差での一致は診断として記録するだけ |
| 結果を見て規則を変えない | 「凍結前に決める」 | 判定を誤った arm の fit の前に実行し、`reuse_decision.json` として commit する。判定に W1〜W4 の値を使わない。不合格なら正の arm 1,200 fit を全部再実行（r1 の「+800」は数え間違いで、正しくは 3 系列 × 2 × 10 × 10 × 2 = 1,200） |
| 実装の場所 | 記載なし | K-exp2 の runner は `main` にないので、`9d12dc4` から分けたブランチで実装する（H-12） |

## 5. 分布と K の同時選択の修正

- D1 の範囲を §2 のとおり限定した。{0,1} の候補対の A/B/C/D が NOT_NEEDED なのは、family を同じ Z の上の列ごとの score で選ぶ場合だけ。
- D2 を実装に合わせて訂正した。
- **BLOCKED の範囲を狭めた**：r1 は「同時選択の本実験は BLOCKED」としていた。r2 では、support をまたぐ候補（共通の観測モデルがない）だけを BLOCKED、同じ support の非自明な候補は「family の基準が決まるまで DEFERRED（P2）」とした。同じ support の候補は D3 の条件 1〜3 を満たし、数理的に比較できないわけではないので、r1 の表現は強すぎた。
- gap matrix：RQ-09 を BLOCKED から PILOT_ONLY（9D は gate pilot 規模）に変え、support をまたぐ場合を RQ-31（BLOCKED）として分けた。

## 6. 解消した懸念と残る問題

**解消した（設計の文書の上で）**

- D4 の正しさ（数値で検証）と、何が一致し何が一致しないか。
- ρ を変えたときに C_Q が依存する観測（コードで確認）。
- 主要指標 G と選択の区別、3 通りの判定、δ の候補と検出力の目安。
- P0-2 の推定対象、W2 の解釈、再利用の判定手順（ビット一致、事前の commit）。
- D1・D2・D3 の範囲と、同時選択の BLOCKED の範囲。

**残る（未解決）**

| 種類 | 問題 |
|---|---|
| 科学 | 同等性が示されても「情報量だけで説明できる」とは言えない（loading の情報・ノードごとの情報・尤度の形が残る）。K_TRUE=7・regime b・n=150 の 1 条件だけ |
| 科学 | δ の値は研究者の判断。V9 の SD は別条件（K_TRUE=9、trace 一致、単一分布）からの推定で、P0-1 で同じとは限らない |
| 科学 | 誤指定モデルでの選択 K の解釈は「正の fit からの変化」まで。4 種類の誤指定・2 つの K_TRUE だけ |
| 科学 | D2 は理想化（$\tilde q\approx\pi$）で、尺度変換・有限 MCEM の影響の大きさは測っていない |
| 実装 | R1〜R3（per-column＋mask の strict Q・E-step・M-step・C_Lap の数値確認）。V12 の数え方は H-* の per-column と scalar の一致（R2）で確かめる |
| 実装 | P0-2 は未 merge の K-exp2 のコードに依存する。scipy の版は K-exp2 の記録にないので、ビット一致しない可能性があり、その場合は RERUN（約 +3 h） |
| 実装 | 8 並列での per-column クラスの時間、C_Lap の評価時間、NPZ の容量は UNVERIFIED |

## 7. 実装を始めてよいかについての判断（推奨。決定は研究者）

- **P0-2**：設計上の障害はない。H-4・H-12 が承認されれば実装（arm の設定、hash 照合、S1〜S4 の判定スクリプト、解析スクリプトと偽データでの test）を始められる。
- **P0-1**：設計上の障害はない。H-1・H-3 が承認されれば実装（5 構成の生成関数、期待情報の計算と照合、runner、TOST・Holm を含む解析スクリプト）を始められる。δ と replicate 数は実装に影響しないので、本実験の凍結前（H-2）に決めればよい。
- pilot・本実験・merge は、それぞれの Gate（[`experiment_prioritization.md`](experiment_prioritization.md) §6）まで行わない。

## 8. 再現

```bash
git fetch origin
python reports/research_planning_20261130/scripts/review_power_from_existing.py   # V9・V10（固定 commit の CSV を git show で読む）
python reports/research_planning_20261130/scripts/review_check_d4.py              # V8（数値積分、乱数なし）
python reports/research_planning_20261130/scripts/build_planning_tables.py        # 2 つの CSV（監査者が書いた記録）
```
