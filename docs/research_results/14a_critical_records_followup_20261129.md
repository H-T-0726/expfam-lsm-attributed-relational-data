# 14a. 修論で重要な実験の記録不足の追加確認（2026-11-29）

> **位置づけ**：14 章（`b280849`、Draft PR #176）の追補です。14 章と既存の台帳 CSV は変更していません。
> 新しい fit・データ生成・最適化はしていません。既存の結果・runinfo・protocol・NPZ・`EXPERIMENT_REGISTRY.md` も変更していません。
> 確認は Git の固定 SHA の読み取り、GitHub の Issue・PR の検索、Git 管理外 NPZ の読み取り専用の hash 照合だけです。
> 補足 CSV：[`data/critical_records_followup_20261129.csv`](data/critical_records_followup_20261129.csv)（58 行。出典 SHA・ファイル・行または列を記録）。

対象は、修論で引用する可能性が高く、14 章で記録不足とした次の 5 群です。

1. `B-OLD05-EXP1-4`：学会予稿の本文に採用した実験（旧 0.5 系列）
2. `B-FIXED-EXP1`〜`EXP4`：fixed 系列の正式実験
3. `A-REPRO`：先行研究モデルとの同条件比較
4. `C-CORA-SH1`、`F-165`：修論で引用する場合に必要な条件と根拠
5. `F-CLAP-REEVAL`、`F-162`：Git 管理外の NPZ の所在と保全状況

## 0. 結論

| 対象 | 実行時の証拠で確認できたこと | コード・protocol からしか言えないこと | 残る不足 | 修論への影響 |
|---|---|---|---|---|
| `B-OLD05-EXP1-4` | **実行ログ 3 本を新たに確認**。結果 CSV と一致し、実験の形（K・n・d・試行数・条件数）も確認できた。シナリオ A の Exp1 試行 0–4 は別の実行と完全に一致 | L=5・反復 8・seed 規則・生成器・モデル（結果と同じ一括取り込み commit のコード） | 実行時の git head・環境。シナリオ B・C と Exp2〜4 の L・反復・seed は実行時の証拠が無い | 条件は「実行コードの設定値」として書ける。実行時の記録で裏付けられたとは書けない。KI-001 の付記は必須 |
| `B-FIXED-EXP1`〜`EXP4` | **fit ごとの n・d・k・分布族・seed・成否が出力 CSV にある**（全 1,180 行が成功、seed は全行が規則どおり）。runner は結果と同じ commit にある | L=5・反復 8・生成器・モデル | runinfo・git head・環境・再試行の回数 | データ条件と seed は出力で確認できる。L と反復数はコード由来と明記すれば引用できる |
| `A-REPRO` | **n=150・d=15・K=1..6・5 試行は fit ごとの出力で確認**。L=5・反復 8 は実行スクリプトが書き出した報告に記録がある。主表 12 行を fit 行から再計算して一致 | seed 規則・生成器・2 つのモデルの実装 | git head・環境。**評価に使う状態が 2 つのモデルで異なる**（新しい所見、§2.3） | 「同条件比較」と書くなら、状態選択の違いを付記するか、人間が扱いを判断する必要がある |
| `C-CORA-SH1` | 記録はほぼ完全。コード 10 件・入力データ 2 件・requirements の hash が run head と一致し、dirty=false、105/105 fit が成功 | — | 結果は main に無く、PR も見つからない | 条件の不足は無い。引用時は「prototype（lineage E）」「8 反復で未収束」「1 ネットワークの記述統計」と「main 未統合」の注記が必要 |
| `F-165` | 初期値 seed（500/500）、データの hash（500/500）、run head（500 fit とログ）を確認 | 生成器の規則は実行前に凍結した protocol と run head のコード | 実行時のコード hash・dirty 状態の記録が無い | 条件は十分。引用時は lineage E と、未 merge の Draft PR #165（main に無い）の注記が必要 |
| `F-CLAP-REEVAL`・`F-162` | NPZ はこの PC のディスクにあり、SHA256 は **1/1・112/112・56/56** で Git の記録と一致。`F-162` の d・L・初期値 seed も run head と hash が一致する protocol で確認 | — | NPZ は 1 台のディスクにだけある。Git・remote・バックアップの記録は無い | 現時点では再評価できる状態にある。ディスクが失われると再評価できなくなる |

補足 CSV の判定（58 行）は次のとおりです。

| 判定 | 行数 | 意味 |
|---|---:|---|
| RESOLVED | 23 | 実行時の証拠で確認できた |
| PARTIAL | 24 | コード・protocol で値は分かるが、実行時の証拠が無いか一部だけ |
| UNRESOLVED | 7 | 確認できなかった |
| LOCAL_ONLY | 3 | ローカルのファイルでだけ確認できた |
| NEW_FINDING | 1 | 新しい所見（§2.3） |

## 1. 証拠の区分

**実行時の証拠**と、**コードから読める条件**を分けました（補足 CSV の `evidence_class` 列）。

| 区分 | 意味 | 強さ |
|---|---|---|
| `RUNTIME_OUTPUT` | 実行が書き出した出力（runinfo・実行ログ・fit ごとの CSV の列・manifest） | 実行時の証拠 |
| `RUNTIME_HASH_VERIFIED` | 実行時に記録されたコードやデータの SHA256 が、run head の Git blob と一致した | 実行時の証拠（最も強い） |
| `INDEPENDENT_RUN_MATCH` | 別の実行の出力と数値が文字列として完全に一致した | 間接的な実行時の証拠 |
| `FROZEN_PROTOCOL` | 実行前に凍結された protocol | 計画の記録 |
| `CODE_AT_RUN_HEAD` | 実行時に記録された git head にあるコード（hash は記録されていない） | コード由来 |
| `CODE_AT_RESULT_COMMIT` | 結果と同じ commit に含まれるコード。実行時の記録は無い | コード由来（推測ではないが、実行の証明ではない） |
| `LOCAL_ONLY_CHECKED` | Git 管理外のローカルファイルを読み取り専用で hash 照合した（2026-11-29、このPC） | GitHub では確認できない |
| `NOT_FOUND` | 見つからなかった | — |

現在のコードの既定値は使っていません。コード由来の値は、すべて結果が commit された時点（または実行時の head）のファイルから読みました。

## 2. 実験ごとの確認結果

### 2.1 `B-OLD05-EXP1-4`（学会予稿の本文採用実験、旧 0.5 系列）

**新たに見つかった実行時の証拠**
- [`expfam/results/log_scenario_{A,B,C}.txt`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/tree/1b5030b/expfam/results)（`7c3040f` で追加、各 323 行）。
  - 中身：Exp1〜4 の fit ごとの進捗、Exp1 の RMSE(Z)・BIC、シナリオごとの所要時間（A 92.0 分・B 81.7 分・C 76.4 分）。
  - 14 章の抽出はこのファイルを runinfo として拾っていませんでした。
- Exp1 の進捗行は、シナリオごとに 60 行すべてが `exp_scenario_*_exp1_k.csv` と丸め誤差の範囲で一致しました。
- 結果 CSV の形はコードの設定と一致しています。
  - Exp1：K=1..6 × 10 試行
  - Exp2：n=50..300 × 10 試行
  - Exp3：d=5..30 × 10 試行
  - Exp4：推定 family 9 組合せ＋ablation 2 × 10 試行 = 110 行
- NaN による再試行を示す出力（`[NaN iter=… retry=…] Resetting.`）はログに 0 件でした。コードどおりなら再試行は起きていません（コードと出力からの推論です）。

**シナリオ A・Exp1 の試行 0–4 だけは別の実行で一致（`INDEPENDENT_RUN_MATCH`）**
- `A-REPRO` の比較実行は、補助比較としてシナリオ A を Dual 側で計算し直しています。
  - その実行の出力には L=5・NUM_ITER=8 が記録され、コードの seed は 4000+100·trial と +50 です。
- その Dual 30 行（K=1..6 × 試行 0–4）が、旧 0.5 の `exp_scenario_A_exp1_k.csv` と rmse_Z・BIC・Q_strict のすべてで文字列として完全に一致しました（30/30）。
- このため、この 30 fit は同じ seed・L・反復数で計算されたと強く推定できます。試行 5–9、Exp2〜4、シナリオ B・C には適用できません。

**コードからしか言えないこと**（すべて `7c3040f`。結果とコードの一括取り込み commit で、`1b5030b` まで変更なし）

| 条件 | 値 | 出典 |
|---|---|---|
| n・d・K_TRUE・試行数 | n=150・d=15・K_TRUE=3・10 試行 | `exp_scenario_lib.py` L.40-41 |
| L・MCEM 反復数 | L=5・8 反復（収束判定なし） | `exp_scenario_lib.py` L.42 |
| データ seed（Exp1・Exp4） | 基点（4000 または 6000）＋100·trial | `exp_scenario_lib.py` L.76, L.261, L.287 |
| データ seed（Exp2・Exp3） | 5000＋1000·trial＋n＋d | `exp_scenario_lib.py` L.160 |
| シナリオごとの seed のずらし | A +0・B +1000・C +2000 | `exp_run_scenario_{A,B,C}.py` L.10 |
| 初期値 seed | データ seed ＋50（Exp1・Exp4）、＋500（Exp2・Exp3） | `exp_scenario_lib.py` L.77, L.161, L.262, L.288 |
| 生成器 | `generate_dual_data`（var_f=5.0、uniq=0.1。Y の既定値は Bernoulli w0=-1・w=1.5、Poisson 0・0.5、Gaussian 0・0.5・σ_y=0.1） | `data_generator_expfam.py` L.216-235 |
| モデル | `run_em_dual` → `DualExpFamLSM`（0.5 あり） | `utils_expfam.py` L.433-439 |
| Newton | max_iter=10・alpha=0.5。NaN のときは alpha を半減して最大 2 回再試行 | `utils_expfam.py` L.433, L.501 |

**確認できなかったこと**
- 実行時の git head、Python・numpy の版、実行日時。
- 事前の protocol ファイル。

学会予稿本文（`conference_submission_final_draft.md` L.75）が書いているのは、n・d・k*・10 試行・K 範囲・n 範囲です。L と反復数は書かれていません。
L と反復数の文書記載は `RESEARCH_MASTER.md` L.107 だけで、これもコードを引用したものです。

### 2.2 `B-FIXED-EXP1`〜`EXP4`（fixed 系列の正式実験）

**runner は結果と同じ commit にあります。** 14 章で runner を MISSING とした `B-FIXED-EXP1` も同じです。

| 記録 | commit（日時） | runner |
|---|---|---|
| EXP1 K=1..6 | `d3eaca3`（2026-06-17 01:17） | `run_fixed_official_exp1_bic_full.py` |
| EXP1 K=7..9 | `37b82d1` | `run_fixed_official_exp1_bic_k9_extension.py`（K=1..6 は full の CSV を結合、L.315-321） |
| EXP2 | `24dfb9d` | `run_fixed_official_exp2_n_sweep.py` |
| EXP3 | `06db7bb` | `run_fixed_official_exp3_d_sweep.py` |
| EXP4 シナリオ A・B | `830985b` | `run_fixed_official_exp4_scen_ab.py` |
| EXP4 シナリオ C | `25a4365` | `run_fixed_official_exp4_scen_c.py` |

**実行時の出力（`RUNTIME_OUTPUT`）**
- 各 `*_summary.csv` は fit ごとに次の列を持ちます：seed_data・seed_model・n・d・k（または k_true）・分布族（Exp4 は真と推定の両方）・success。
- 行数はすべて success=True で、seed は全行が runner の規則と一致しました。

| 記録 | 行数 |
|---|---:|
| EXP1 | 270 |
| EXP2 | 180 |
| EXP3 | 180 |
| EXP4（A 110・B 110・C 330、C だけ 30 試行） | 550 |

- 14 章で MISSING とした次の項目は、列名の違いによる抽出漏れでした：EXP3 の K_TRUE、EXP4 の K_TRUE・X/Y の分布族。
- k1to9 の K=1..6 の行と full の CSV の差は、float の書き出し直しによるものだけです（相対差 ≤ 3.9e-15）。

**コードからしか言えないこと**
- L=5・8 反復。
- 生成器 `generate_dual_data`：旧 0.5 系列と同じ関数で、`7c3040f` から `06db7bb` まで変更なし。
- モデル `DualExpFamLSMFixed`：`05bc062` で追加され、以後変更なし。
- 初期値は `reproduction/src/model.py` の `initialize_params` で、F の分散の初期値に真の var_f の 2 倍を使います。そのあと Y 側・X 側を informed init で上書きします。この初期化は旧 0.5 系列と `A-REPRO` でも共通です。

**確認できなかったこと**
- runinfo、実行時の git head、環境。
- NaN 時の再試行（最大 2 回、seed+1000·retry）が何回起きたか。出力には success しかありません。

### 2.3 `A-REPRO`（先行研究モデルとの同条件比較）

**実行時の出力**
- [`comparison_control_exp1.csv`](https://github.com/H-T-0726/expfam-lsm-attributed-relational-data/blob/1b5030b/reproduction/results/comparison/comparison_control_exp1.csv) には、fit ごとに n=150・d=15・k_true=3・X=Gaussian・Y=Bernoulli・k_est=1..6・trial=0..4 があり、Baseline と Dual が各 30 fit です。
  - 14 章では、seed 列の無い CSV から n・d を取らない規則のため MISSING としていました。
- 主表 `comparison_main_table.csv` の rmse_Z_mean 12 行は、この fit 行から再計算して一致しました。
- `reproduction/reports/comparison_summary.md` は実行スクリプト（`run_comparison_all.py` L.156-157）が書き出した報告です。
  - 変数（L.38-40）から N_TRIALS=5・L=5・NUM_ITER=8 を記録し、所要時間 37.4 分も実行時の値です。
  - ただし冒頭の日付「Generated: 2026-04-24」はスクリプト内の固定文字列で、実行時刻ではありません。

**コードから言えること**（`7c3040f`）
- 両モデルとも同じデータを使います：`generate_dual_data`、データ seed 4000+100·trial、初期値 seed +50（`experiment_compare_with_dual.py` L.291-292）。
- Baseline は `LatentStructuralModel`、Dual は `DualExpFamLSM` です（いずれも 0.5 あり）。

**新しい所見：評価に使う状態が 2 つのモデルで違う**（`CODE_AT_RESULT_COMMIT`）
- Baseline 側（`experiment_compare_with_dual.py` L.162-197）：反復ごとに対数尤度を計算し、**最大だった反復の状態**で RMSE を評価します。
- Dual 側（`utils_expfam.py` L.543）：**最終反復の最後の E-step サンプル**で評価します。
- `comparison_summary.md` の同条件化の表（L 10→5、反復 10–30→8、試行 3→5）にはこの違いが書かれていません。
- Control の 30 組のうち、両モデルの rmse_Z が一致するのは 5 組です。
- この違いが比較結果にどれだけ影響するかは評価していません。評価には新しい計算が必要なので、今回は行っていません。

**確認できなかったこと**
- git head・環境・protocol。結果は一括取り込み commit `7c3040f` にあります。

### 2.4 `C-CORA-SH1`（Cora strict held-out での X の分布族の比較）

記録は今回の 5 群の中で最も完全です（`8a66894`、結果 commit `d383cb5`、run head `74f874b`）。

- **コード**：`protocol_frozen.json` の `code_sha256` 10 件が、run head `74f874b` の Git blob とすべて一致しました。
  - 6 件はそのまま一致し、4 件は CRLF 改行に変換すると一致しました。Windows の checkout（`core.autocrlf=true`）で hash を取ったためと考えられます（推論）。
  - runinfo の `git_dirty_tracked=false`。
- **入力データ**：`expfam/data/cora/cora.content`・`cora.cites` は run head で Git 管理されています。SHA256 は runinfo の値と一致しました。
  - 14 章の「生成器 MISSING」（GAP-151）は、実データなので生成器は該当しません。入力ファイルと前処理コードの同一性で解消しました。
- **環境**：Python 3.13.14、numpy 2.3.5、scipy 1.16.3、sklearn 1.8.0。requirements の hash は run head の `requirements.txt` と一致しました。
- **fit**：105/105 が OK で、retry・replacement・seed rescue はすべて 0。L=5・num_iter=8。fit ごとに init_seed・mc_seed と、mask・データの hash があります。
- **修論で引用するときの注記**（protocol 自身の記載）：
  - 「lineage E（DualExpFamLSMConsistent）prototype」
  - 「8 EM 反復で未収束、固定計算量」
  - 「1 つのネットワークの記述統計で、p 値なし」
- **所在**：結果は `origin/experiment/cora-strict-heldout-family` と `origin/docs/thesis-adoption-20261124` にだけあり、main にはありません。対応する PR は検索で見つかりませんでした。

### 2.5 `F-165`（原論文 Fig.3 に近い条件での K 選択基準の比較）

- **初期値 seed**：`fit_results.csv` の `seed` 列は、protocol の式 9300000+10000·K_GEN+100·K+trial と 500/500 一致しました。14 章では列名が `seed` だったため、初期値 seed と判定できませんでした。
- **生成器**：実行前に凍結した `experiment_protocol.csv` に規則があります（G_paper_text、data_seed=9260000+100·K_GEN）。
  - 実装は run head `16e4deb` の `tools/research_audit/paper_fig3_protocol.py` です。
  - fit ごとの X・Y の sha256 は preflight と 500/500 一致しました。
- **run head**：500 fit と `run_log_K{1,3,5,7,9}.txt` はすべて `16e4deb` です。
  - `16e4deb` は事前登録の commit（22:05:40）で、実行開始は 22:05:50 です。
  - preflight の `433fc07` はその親 commit です。
- **記録されていないもの**：実行時のコードの hash と dirty 状態。
- **NPZ**：ローカルに 500 個あり、500/500 が一致しました。Git には入っていません。
- **修論で引用するときの注記**：
  - estimator は lineage E です。
  - 結果は未 merge の Draft PR #165（base `research/criterion-impact-validation-20261108`、#164 の上に積み重ね）にあり、main にはありません。

### 2.6 `F-CLAP-REEVAL`・`F-162`（Git 管理外の NPZ）

読み取り専用で、存在・サイズ・更新日時・SHA256 だけを確認しました。ファイルは開いて読んだだけで、変更・移動・コピーはしていません。

| 記録 | 場所（このPC） | 照合結果 |
|---|---|---|
| `F-CLAP-REEVAL` | `D:\tento\kennkyu_artifacts\em_convergence_sensitivity_20260905\checkpoint_states.npz`（50,922,968 bytes、更新 2026-09-06 07:11） | runinfo（full・pilot）の `npz_sha256` と一致（1/1） |
| `F-162` | `D:\tento\kennkyu_artifacts\weak_n75_old_vs_expfam_allpairs_20261107\W\*.npz`（更新 2026-11-07 00:12〜00:22） | fit JSON の `npz_sha256` と 112/112 一致 |
| `F-162` が再利用する #160 の状態 | `D:\tento\kennkyu_artifacts\fair_model_estimator_criterion_comparison_20261106\e2\…` | #160 の fit JSON と 56/56 一致 |

- **保全状況**：この 1 台のディスクにだけあります。Git・GitHub・バックアップの記録は見つかりませんでした。
- **`F-162` の条件**：14 章で MISSING とした d・L・初期値 seed・生成器は、すべて確認できました。
  - `tools/research_audit/weak_protocol.py` の COMMON：n=75・d=15・K_GEN=5・K=1..7・L=5・8 反復。
  - 112 fit の JSON はすべて同じ `code_sha` を持ち、4 ファイルとも run head `025b176` の Git blob と一致しました。
  - fit ごとに seed と初期状態の hash があり、OLD と E の初期状態は 112/112 で同一でした。

## 3. 14 章の判定との関係（14 章は変更していない）

この追補で、14 章の MISSING のうち次のものは「記録が無い」のではなく、14 章の自動抽出が拾えていなかったことが分かりました。

| 記録 | 14 章で MISSING とした項目 | 実際の記録 |
|---|---|---|
| `B-FIXED-EXP3` | K_TRUE | `k` 列 |
| `B-FIXED-EXP4` | K_TRUE・X/Y の分布族 | `k`・`true_x`・`true_y` 列 |
| `B-FIXED-EXP1` | runner | 結果と同じ commit にある |
| `A-REPRO` | n・d・候補 K | fit ごとの CSV |
| `F-165` | 初期値 seed | `seed` 列 |
| `F-162` | d・L・初期値 seed | Python の protocol モジュールと `seed` 列 |
| `B-OLD05-EXP1-4` | runinfo | 実行ログ（L・seed は書かれていないので部分的） |

14 章の CSV と記録品質の分類（A・B・C）は変更していません。この追補を反映して分類を見直すかどうかは、人間の判断です。

## 4. 修論への利用への影響

- **学会予稿の実験（`B-OLD05-EXP1-4`）**
  - データ条件・試行数・K の範囲は、出力とログで確認できます。
  - L=5・8 反復・seed は、「結果と同じ commit の実行コードの設定値」と書けます。シナリオ A の Exp1 の一部は、別の実行との完全一致で裏付けられます。
  - 「実行時の記録で全条件を確認した」とは書けません。0.5 系列の注意書き（KI-001）は引き続き必須です。
- **fixed 系列（`B-FIXED-*`）**：データ条件と seed は fit ごとの出力で確認できます。L と反復数はコード由来です。
- **`A-REPRO`**：本文で「同条件比較」と書く場合は、評価に使う状態が両モデルで違うこと（§2.3）を付記するか、扱いを人間が判断する必要があります。
- **`C-CORA-SH1`・`F-165`**：条件の記録は十分です。ただし、どちらも main に無い結果で、lineage E（prototype）です。修論で採用するかどうかは、この追補では決めていません。
- **`F-CLAP-REEVAL`・`F-162`**：現時点では再評価できる状態にあります。NPZ を保全しない限り、将来も再評価できるとは言えません。

## 5. 追加実験なしで対応できる残作業（いずれも未実施・人間の判断が必要）

1. Git 管理外の NPZ を保全する：別ディスクやクラウドへの複製、またはリリース資産として保存し、hash 一覧を残す。対象は `F-CLAP-REEVAL`・`F-162`・`F-165` などです。
2. `A-REPRO` の状態選択の違いを `KNOWN_ISSUES.md` などに forward update として記録するかどうかを決める。
3. 14 章の自動抽出で、列名の別名（`k`・`true_x`・`seed`）と Python の protocol モジュールを読むようにし、14 章の CSV を再生成するかどうかを決める。
4. `EXPERIMENT_REGISTRY.md` に、`B-FIXED-EXP1` の runner と旧 0.5 系列の実行ログへの参照を追記するかどうかを決める（追記のみ）。
5. `C-CORA-SH1`（PR なし）と `F-165`（Draft PR #165）を main に統合するかどうかを決める。

旧 0.5 系列と fixed 系列の実行時の git head・環境は、追加実験なしでは補えません。

## 6. 範囲と限界

- 主要数値の照合（96 項目・38 項目の監査）はやり直していません。今回の照合は条件と記録の所在です。
- GitHub の Issue・PR は、キーワードと head branch で検索しました。本文をすべて読んではいません。
- ローカルの NPZ の確認は、2026-11-29 時点のこの PC の状態です。GitHub では確認できません。
- この確認は、同じ AI が書いた一時スクリプトによるもので、人間の第三者査読ではありません。一時スクリプトは repository に入れていません。

## 7. 再確認の方法（読み取りのみ）

```sh
# 旧 0.5 系列の実行ログと設定
git show 1b5030b:expfam/results/log_scenario_A.txt | head
git show 7c3040f:expfam/src/exp_scenario_lib.py | sed -n '40,45p'
# fixed 系列：runner と結果が同じ commit
git show --stat d3eaca3
# A-REPRO：評価に使う状態
git show 1b5030b:reproduction/src/experiment_compare_with_dual.py | sed -n '160,200p'
git show 7c3040f:expfam/src/utils_expfam.py | sed -n '540,545p'
# CORA-SH1：コードの hash（CRLF 変換で一致するものがある）
git show 8a66894:expfam/results/real_data/cora_strict_heldout_family_main_20261124/protocol_frozen.json
```
