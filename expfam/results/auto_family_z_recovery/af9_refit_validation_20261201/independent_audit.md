# AF9 独立監査

- 監査者：subagent `research-auditor`（read-only。Read / Grep / Glob のみで、git は実行できない）。研究者が AF9 の成果物として明示的に要求した。
- 対象：commit `7f7ec83` 時点のコードと、working tree にあった結果（README、experiment_report、seminar_material、main/*.csv、runinfo、tally）。
- **総合判定：BLOCKER 0、WARNING 3、NOTE 7。** 事前登録した P1・P2 が「支持されない（逆向き）」という結論を崩す実装上の誤り、leakage、protocol からの逸脱は見つからなかった。
- この文書は、監査者が返した所見を実行者（同じ session）が要約し、対応を書き加えたものである。

## 1. 問題がなかった点（監査者が FACT として確認）

1. **X mask**：`af9_xmask.py` の mask は次の箇所すべてに掛かっている。
   - E-step の勾配と精度行列
   - M-step の loading と、Gaussian の σ²（観測行だけで平均）
   - X の対数尤度、log joint、勾配、Hessian
   - Hard-Q の採点
   
   held-out の要素は 0 埋めではなく尤度から除外されている。親クラスで X を読むのは `calc_eta_newton` だけで、上書きした関数を経由する。`informed_init` は Y しか使わない。φ（Gaussian の分散）も落ちていない。余分な 1/2 もない。
2. **予測量**：
   - Hessian の非対角ブロック `w² p(1−p) z_j z_iᵀ − w r_ij I` を手で再導出し、実装と一致した。
   - Poisson と CMP2 の pmf は、基底測度を含めて正規化されており、台も同じである。
   - 失敗した mode 2 件は、どちらも Hessian が PD ではなかった（NOT_STATIONARY の 1 件も min_eig −0.342）。protocol の `valid_if` どおり FAILED として扱っている。
3. **D に leakage はない。**
   - fold の mask は `x_final & ~(fold==f)` で、test 要素と自分の fold の要素は assert で排除している。
   - 真の分布は、正誤の判定にしか使っていない。
   - FAILED 7 件は `failure_registry.csv` と一致し、処理は protocol どおりである。
4. **統計**：
   - 統計の単位はデータセット。bootstrap は 10000 回、seed 20261201。P1・P2 の判定 `mean>0 and ci_low>0` は protocol のとおりに実装されている。
   - protocol の sha256 は、pilot と main の runinfo で一致する。
   - pilot gate は正誤を読んでいない。
5. **数値の抜き取り照合**：README・report・seminar の P1/P2、正解率、訂正と副作用、感度分析、RMSE、RQ1 表、失敗数、wall time、AF3/AF6 から引いた値は、一次 CSV とすべて一致した。「Schwarz BIC」という呼称もない。

## 2. WARNING と対応

| ID | 所見 | 対応 |
|---|---|---|
| W1 | 「65 列中 62 列が系統的 → MC は主な原因ではない」は言い過ぎである。Hard-Q refit の状態では、誤った分布がすでに incumbent になっている。Hard-Q が誤った真 Poisson 列 14 列は、Support-only の状態では 9 列が MC で不安定だった。 | **修正した。** `explore_af9_validation_power.py` に、Hard-Q の誤りを Support-only 状態で分類する処理を足し、`main/exploratory/hardq_errors_on_support_only_state*.csv` を出力した（事後・探索的）。<br>結果：CMP2 → Poisson の 51 列は系統的 45 / 不安定 6。Poisson → CMP2 の 14 列は不安定 9 / 系統的 3 / 正解 2。<br>README §0・§3.3・§4、report §0・§2・§6、seminar §1・§5・§6 の RQ1 の結論を、「CMP2 の取りこぼしは MC で説明できない。Poisson の誤りについては言えない」に改めた。 |
| W2 | 「併合しても誤る列はすべて incumbent 側」は事実として誤りだった（support_only の Poisson 行は 0/3、0/2）。候補が 2 つなので、残りの部分も定義から自明である。 | **修正した。** この主張は削除した。incumbent bias の証拠として、状態間の誤選択率の差（sparse の CMP2 で 0.458 / 0.333 / 0.025）を示す書き方に改めた。 |
| W3 | runtime 集計のバグ：`"_D_f" in k` が `_D_final` にも一致していた。fold fit の合計 46,069 s には D_final の 1,226 s が含まれていた。 | **修正した。** `analyze_af9_refit_validation.py` の該当行を直して再生成した。変わったのは `runtime_summary.csv` と `results_tables.md` の runtime 表だけで、ほかの CSV はハッシュが一致した。文書の値は 44,843 s（fold 1680 回）と 1,226 s（final 42 回）に直した。 |

## 3. NOTE と対応

- **N1**：「L=100 でも下がらない」が当てはまるのは CMP2 列だけ。→ 文書を直し、Poisson 列で 0.035 → 0.017 と下がることを書き加えた。
- **N2**：探索的診断について 3 点の指摘があった。
  - 「正の割合 = D の正解率」は恒等式である。→ その旨を明記した。
  - fold が欠けた列は NaN になり、「正でない」として数えられる。→ 記録として残す。
  - 「最小値 −167」は fold 単位の平均の最小値である。→ 文書と script の docstring に明記した。
- **N3**：RQ1 の「systematic」には θ̂ の誤差と Q 基準の偏りが混ざっている。「loading の誤差」は候補ごとの loading の収束だけを指し、M-step の F の誤差は分離していない。採点はゼロの loading から始めるが、selector は現在の F から始める。→ README §4 と report §2 に明記した。
- **N4**：予測量は proper scoring rule だが、θ̂ は plug-in で、Laplace 近似の精度は分布によって違いうる。→ README §2 と report §5 に明記した。
- **N5**：AF3 の「|ΔQ|<2 は 12%」を AF9 の推論に使っていた。→ 削除し、別データなので使わないと明記した。
- **N6**：README の「結果の commit」と、`independent_audit.md` がまだ存在しないこと。→ 本文書と結果は同じ commit に入れる。
- **N7**：C − B の改善は副次的な対比で、CI も広い。→ seminar §6 に、ラベルと CI を明記した。

## 4. 監査者が確認できなかった点と、実行者による確認

監査者が UNVERIFIED とした点を、実行者が git で確認した。

1. **protocol の凍結がデータ生成より前か**：`cff5a37` の commit 時刻は 2026-11-30T15:35:57Z、pilot の最初の started_utc は 15:36:05Z。**commit が先である。**
2. **cff5a37 と be93787 の間でコードが変わっていないか**：`git diff --name-only cff5a37 be93787` は results 以下だけで、コードの変更はない。
3. **analyze script の事後変更**：`git diff cff5a37 7f7ec83` で見ると、凡例の 2 行だけだった。その後に W3 の 1 行を修正した（この commit に含む）。
4. **AF1–AF8 の成果物と共有コード**：`git diff --name-only f71c04d HEAD` で、AF9 以外のパスに変更は 0 件だった。
5. **test**：15 件。`cf37b04` で pytest を再実行し、15 passed（34.6 s）。repo 外の npz は、tally が 41 件の sha256 を照合して一致した。
6. **新規性（AF4–AF8・CORA-SH1・PR #180 で未実施）**：実施前の調査による。監査者は確認していない。

## 5. 独立な再集計

`tools/research_audit/tally_af9_refit_validation.py` は runner も analyzer も import しない。別の Claude session が作成し、実行者が全文を読んで採用した。

- 出力は `main/independent_tally/tally_checks.json`。
- tracked の変更がない状態で 43/43 項目が PASS した。
- 照合した項目：P1・P2 の平均、CI、符号の件数、正解率の表、seed、X・Y・Z のハッシュ、観測要素数、AF1–AF8 の成果物が変わっていないこと。
