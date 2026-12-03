# mixedx_regime_a_20261201 — 混合分布 X・regime a の K 選択実験（600 fit）

- 探索的実験。lineage E（`DualExpFamLSMPerColumnConsistent`、prototype、Human Gate 未通過）。
- 事前登録：`reports/k_selection_exp2_generalization/mixedx_regime_a_preregistered_protocol_20261201.md`
- 結果レポート：`reports/k_selection_exp2_generalization/mixedx_regime_a_results_20261201.md`
- 独立監査：`reports/k_selection_exp2_generalization/mixedx_regime_a_independent_audit_20261201.md`
- C_Q は Q ベースの完全データ型（ICL 型）基準で **Schwarz BIC ではない**。C_Lap はラプラス近似で厳密な周辺尤度ではない。

## 1. 記録（FACT）

| 項目 | 値 |
|---|---|
| branch | `experiment/mixedx-kexp2-regime-a-20261201`（基点 `9d12dc4` = 混合 X・regime b の結果 commit） |
| runner 追加 commit | `79186ea`（runner ＋ tech check） |
| protocol 凍結 commit | `d07f147`（＝本実験の実行時 HEAD、`run/runinfo.json`） |
| protocol SHA-256 | `df45ff942969b8369154931aedd37c051dcb9fc2bcfa734e237316b7f8c01797` |
| 本実験 | 2026-12-01 04:51:11 〜 07:07:28 +09:00（8,176.6 s、6 worker、BLAS 1 スレッド、停止なし） |
| 環境 | Python 3.13.14、numpy 2.3.5、scipy 1.16.3、Windows 11 |
| fit | 600/600 OK（失敗・retry・置き換え 0） |
| C_Lap（max_iter 200） | 598 OK、2 NOT_STATIONARY（max_iter 400 の副次評価でも 2 とも NOT_STATIONARY） |
| 独立集計 | `independent_tally/tally_checks.json`：36/36 PASS |

## 2. ディレクトリ

| パス | 内容 | git |
|---|---|---|
| `tech_check/` | 生成器・w0 較正・FD 勾配などの技術確認（27/27 合格） | 追跡 |
| `pilot/` | 技術 pilot（data_seed +6,000,000、K_TRUE 7・9、rep 100・101、80 fit）。`pilot_check.json`、`worker_invariance.csv`（4 fit の逐次再実行でビット一致）。選択は計算していない | 追跡（NPZ は除く） |
| `protocol/` | `protocol.json`（凍結）、`manifest.csv`（600 fit の fit_id・seed） | 追跡 |
| `run/` | `per_fit.csv`（1 行 = 1 fit、C_Q・family 項・C_Lap・診断・NPZ の SHA-256）、`run_events.jsonl`、`runinfo.json` | 追跡（`run/states/*.npz` は gitignore） |
| `analysis/` | 事前登録した解析の CSV・図 A〜F・`checks.json` | 追跡 |
| `independent_tally/` | runner を import しない独立集計の結果 | 追跡 |
| `states_sha256_manifest.csv` | pilot・本実験の NPZ 680 個の SHA-256（`per_fit.csv` の値と全件一致を確認） | 追跡 |

NPZ（推定状態 θ̂・Z_last・E-step サンプル・M-step の Q 履歴、計 約 53 MB）は git 外で、作業 worktree
`D:/tento/kennkyu-mixedx-a` の `run/states/`・`pilot/states/` にある。

## 3. 再実行手順

repository root で、`.python-version`（3.13.14）と `requirements*.txt` の環境を使う。

```bash
P=expfam/results/k_selection/k_exp2_generalization_20261125/mixedx_regime_a_20261201
R=tools/research_audit/run_k_exp2_mixedx_regime_a.py
# 0) 技術確認（fit なし）
python $R --tech-check $P/tech_check
# 1) 技術 pilot（別 seed、80 fit）
python $R --pilot $P/pilot --workers 6
# 2) protocol 凍結（pilot・tech check の合格を確認して protocol.json と manifest.csv を書く）
python $R --freeze $P/protocol --pilot-dir $P/pilot --tech-dir $P/tech_check --workers 6
# 3) 本実験（code の SHA-256・tracked file の clean を確認してから開始。中断時は --resume のみ）
python $R --execute $P/run --protocol $P/protocol/protocol.json --workers 6 [--resume] [--deadline ISO8601]
# 4) 事前登録した解析（regime b の確定済み CSV を読み取り専用で使う）
python $R --analyze $P/run --out $P/analysis
# 5) 独立集計（runner を import しない）
python tools/research_audit/tally_k_exp2_mixedx_regime_a.py
```

- 既存の出力先へは書かない（新しい出力先を指定する）。BLAS スレッドは runner が 1 に固定する。
- worker 数を変えても結果は変わらない（pilot の逐次再実行でビット一致を確認）。
- `states_sha256_manifest.csv` は、`pilot/states`・`run/states` の NPZ を名前順に SHA-256 で列挙して作った（hashlib、追加の処理なし）。作成時に `per_fit.csv` の `state_sha256` と照合し、pilot 80/80・本実験 600/600 で一致した（記録は独立監査 §3）。
- `protocol.json` の SHA-256 `df45ff94…` は、作業ファイル（CRLF 改行）のバイト列に対する値である。git の blob は LF に正規化されているので SHA-256 は `971a810a…` になる。両者の違いは改行コードだけである（`core.autocrlf=true` で checkout すると CRLF に戻る）。

## 4. 数式と実装の対応

| 数式 | 実装 |
|---|---|
| z_i ~ N(0, I_K)、F = s_a Q（Q：d×K 列直交、s_a = √(d/6)） | `data_generator_canonical_mixed.generate_canonical_mixed_data(f_scale=kd.f_scale_of("a",K))`。Q は Gaussian 行列の QR |
| x_il ~ ExpFam_l(η = f_lᵀ z_i)、列 1–5 Gaussian（分散 0.1）・6–10 Bernoulli・11–15 Poisson | 同生成器、`family_x_list = [gaussian]*5 + [bernoulli]*5 + [poisson]*5`、`sigma_x_var=0.1` |
| y_ij ~ Bernoulli(σ(w0 + w z_iᵀ z_j))、i < j | 同生成器。w = `kd.w_of("A","a",K)` = 1.0、w0 = `rc.bern_table()[("a",K)]["w0"]`（K-exp2 protocol_v2 の凍結較正表、母集団の平均辺確率 0.20）。tech check で `kd.calibrate_bernoulli_w0(1.0, K)` と一致を確認 |
| 推定（MCEM、L = 10、10 反復） | `em_runner.run_em_experimental(family_x_list=..., numerics_mode='consistent', failure_policy='fail_fast')` → `DualExpFamLSMPerColumnConsistent` |
| C_Q = −2 Q_strict + p ln n、p = Kd − K(K−1)/2 + 5 | runner `fit_one`（regime b の `run_k_exp2_mixedx_highk` と同一）。`per_fit.csv` の `C_Q`、`num_params`。独立集計で再計算 |
| Q_strict = ln p(Z) + Σ_family ln p(X_family｜Z) + ln p(Y｜Z) の MC 平均 | `per_fit.csv` の `llZ`・`llX_gauss`・`llX_bern`・`llX_pois`・`llY`。和が `Q_strict` と一致（最大差 3.6×10⁻¹²） |
| C_Lap = −2 log p̂(X,Y) + d_K ln n（ラプラス近似、v1、Z0 = Z_last、grad_tol 10⁻⁸、max_iter 200） | `run_k_exp2_clap_comparison.evaluate_state`（regime b と同じ evaluator）。`lap_*` 列 |
| 選択：2 初期値の基準値の単純平均の argmin（10⁻⁹ 以内の同点は小さい K） | `run_k_exp2_mixedx_highk.analyze_rows` → `rc.pick` |
| 95% CI | Clopper–Pearson（`rc.clopper_pearson`） |
| a/b 対応比較の検定 | McNemar 正確検定（不一致ペアの二項検定、両側） |
