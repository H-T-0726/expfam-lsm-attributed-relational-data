# 14 品質監査（2026-12-16）

## 数学

| 項目 | 確認 | 結果 |
|---|---|---|
| 正式モデルの定義 | `RESEARCH_MASTER` §24・§24.1、`formal_model.py` の docstring | x_ic ~ ExpFam_c(μ_c + f_cᵀ z_i)、y_ij ~ ExpFam_Y(w0 + w z_iᵀz_j)、z_i ~ N(0, I)。Gaussian-X は対角 Σ_X、Gaussian-Y は σ_Y² の MLE（実装では標準偏差を保持） |
| E-step の式 | `09` §2 の数値確認 | 採用式（1/2 なし）と、実装の差が約 1e-15 |
| 近似 MCEM | 設計書 `03` F-5 | MH 補正なし・Adam の M-step・収束の主張なし（KI-024）。今回は推定器に触れていない |
| 2 種類の Laplace | 設計書 `03` F-2 | E-step（ノードごと）と C_Lap（nK 次元）。今回の文書でも分けて書いた |
| パラメータ数と K ≤ d | `02` A-1・`04` | p_K が正しいのは K ≤ d のときだけ。案 B では全候補で K ≤ d |
| C_Q と C_Lap | `laplace_k_criterion_v2` の docstring | 罰則は同じ p_K ln n。C_Q は Schwarz BIC ではない（KI-010）。v2 は ridge なしで、λ_min(H) > 0 を OK の条件にする |
| Hessian の正定値性 | `02` A-1（DERIVED） | K − rank F ≥ 2 のとき回転で不変になり、特異になりうる。jitter は使わない |
| Fisher 情報量 | 既存の information_pre_fit.csv（凍結済み）を参照しただけ | 新しい計算はしていない |

## 実験

- データ生成と比較の統制：v3 のまま。案 B は行を除くだけで、残る行は v3 と同じであることを機械的に確かめた。
- seed：fit_id と、fit ごとの init・MC の seed は一意。data seed は 1 データに 1 つ。R3-K は対応ありの比較のために共有している（設計どおり）。
- fit 数とデータ数を区別した。各セルは 10 データ × 2 初期値 × 候補 K。単位はデータ。
- 評価器が失敗した候補は incomplete として数え、除外しない（凍結済みの selection の規則。偽データの selftest でも確かめた）。
- 事前に決めた比較と探索を分けた（`03` §2・`11`）。
- **CSV と報告書の数値**：
  - 520・560・1,600・余裕 3・protocol SHA `9141b253`・v4 の manifest の LF SHA `246a207a` は、出力ファイルと一致した。
  - 実行時間の見積もり（`02` A-6）は、R1B v2 の per_fit と pilot の CSV から計算した。
- 自分の誤りを 1 件直した：
  - `grid_summary.json` で、manifest ファイルの LF SHA と protocol の `manifest_sha256` を比べていた。後者はジョブの辞書のハッシュで、別の規約である。比べる相手を、同じ規約の `support_files_sha256_lf` に直して出力し直した。結果は一致した。
  - 凍結時との一致は、v4 草案の check（`v3_manifest_regenerated_equals_frozen: true`）でも確かめてある。
- 同じく自分の誤りを 1 件直した：対応確認のスクリプトで、最初は勾配の符号の規約（実装は −ln f の勾配を返す）を見落とし、不一致に見えた。docstring に規約を書いて再実行した。

## 再現性

- 起点のコミット：`aa260f2`。参照したもの（読み取りのみ）：`c2807d4`（R2-K v3）、`293348c`（PR #207）、R1B v2・R1A・pilot の per_fit（r1r3・r2k3k の worktree）。
- 実行したコマンド（すべて fit なし。venv の Python 3.13.14）：
  - `python tools/validate_r2k_r3k_grid.py D:/tento/kennkyu-r2k3k <out>/config_validation`
  - `python r2k_r3k_v4_DRAFT/run_formal_r2k_r3k_v4_DRAFT.py check --tools D:/tento/kennkyu-r2k3k/tools/research_audit`（`write-draft` も同様）
  - `python r2k_r3k_v4_DRAFT/analyze_formal_r2k_r3k_v4_DRAFT.py selftest --tools ...`
  - `python tools/check_original_correspondence.py D:/tento/kennkyu-thesis-experiments`
  - `pytest test_formal_r2k_r3k.py test_formal_run_session_v3.py`（r2k3k、basetemp は scratchpad）：24 passed

## Git

| 確認 | 結果 |
|---|---|
| 既存の worktree への変更 | r2k3k・dbal・densm は変更 0 件。執筆用 worktree は作業前と同じ未追跡 1 件。主 worktree は作業前と同じ 3 件 |
| 既存の実験結果の上書き | なし |
| commit・push・PR・merge・cherry-pick・rebase | どれも行っていない。今回のブランチの head は `aa260f2` のままで、remote にも存在しない |
| 承認ファイルの代理作成 | なし |
| 研究用の fit | 0 件。作業終了時にも python プロセスは 0 |
| 今回の成果物 | `reports/thesis_additional_experiments_20261216/` に未追跡のまま置いてある |
