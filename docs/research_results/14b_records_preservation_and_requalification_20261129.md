# 14b. 研究記録の保全と 14 章の記録品質の補完（2026-11-29）

> **位置づけ**：14 章（`b280849`、Draft PR #176）と 14a 章（`01cc2c9`、Draft PR #177）の追補です。
> 14 章・14a 章・既存の台帳 CSV・結果・runinfo・protocol・NPZ・`EXPERIMENT_REGISTRY.md` は変更していません。新しい fit・データ生成・最適化はしていません。
> `KNOWN_ISSUES.md` の末尾にだけ、日付入りの forward update（KI-022）を追記しました。

| 補足ファイル | 内容 | 行数 |
|---|---|---:|
| [`data/npz_preservation_manifest_20261129.csv`](data/npz_preservation_manifest_20261129.csv) | 保全対象の NPZ。実験 ID・相対パス・サイズ・更新日時・Git に記録された SHA-256・ローカルの SHA-256・照合結果・記録元（SHA・ファイル・キー） | 669 |
| [`data/ch14_missing_reevaluation_20261129.csv`](data/ch14_missing_reevaluation_20261129.csv) | 14 章の MISSING の再判定（対象 10 記録の 44 項目）と、ほかの記録で見つかった未確認の候補（23 項目） | 67 |
| [`data/ch14_quality_grade_update_20261129.csv`](data/ch14_quality_grade_update_20261129.csv) | 対象 10 記録の記録品質 A・B・C（14 章の判定と、同じ規則を再適用した結果） | 10 |

## 0. 結論

| 項目 | 結果 |
|---|---|
| **バックアップ** | **作成していません。** 保管先（別ディスク・クラウド同期先）の指定が無かったため、複製は行っていません。保全 manifest と手順（§1.3）までを成果物にしました |
| **保全対象** | 669 ファイル、92,108,352 bytes（約 87.8 MiB）。SHA-256 は **669/669 が Git の記録と一致**（2026-11-29、このPC） |
| **`A-REPRO`** | Baseline は反復中の完全データ対数尤度が最大の状態を、Dual は最終反復の状態を評価に使います。BIC の尤度項も違います。過去の比較報告には書かれていません。KI-022 として記録しました（§2） |
| **14 章の MISSING** | 対象 10 記録の MISSING 44 項目のうち **33 項目を解消**しました（VERIFIED 17・DOCUMENTED 15・NOT_APPLICABLE 1）。11 項目は MISSING のままです（§3） |
| **記録品質** | 14 章の規則を変えずに再適用すると、**4 記録の分類が変わります**（B→A 3 件、C→B 1 件）。全体は A 11→14、B 64→62、C 17→16 です（§3.3） |

## 1. NPZ の保全（Task 1）

### 1.1 保全対象

対象は 14a 章で存在と hash を確認した NPZ です。manifest は、Git に記録された SHA-256 を記録元から読み、ローカルのファイルを読み取り専用で hash して作りました。

| 実験 ID | 場所（`D:\tento\kennkyu_artifacts\` 以下） | ファイル数 | bytes | 照合 | 記録元 |
|---|---|---:|---:|---|---|
| `F-CLAP-REEVAL` | `em_convergence_sensitivity_20260905\checkpoint_states.npz` | 1 | 50,922,968 | 1/1 一致 | `1b5030b`：`clap_checkpoint_reeval_20261105/full/runinfo.json` の `inputs.npz_sha256` |
| `F-162` | `weak_n75_old_vs_expfam_allpairs_20261107\W\*.npz` | 112 | 2,026,304 | 112/112 一致 | `bada1d2`：`weak_n75_old_vs_expfam_allpairs_20261107/W/fits/*.json` の `npz_sha256` |
| `F-162` が再利用する #160 の状態 | `fair_model_estimator_criterion_comparison_20261106\e2\…`（gaussian・weak・n75） | 56 | 1,004,080 | 56/56 一致 | `bada1d2`：`fair_model_estimator_criterion_comparison_20261106/` の該当 fit JSON |
| `F-165` | `paper_fig3_condition_criteria_20261109\*.npz` | 500 | 38,155,000 | 500/500 一致 | `bada1d2`：`paper_fig3_condition_criteria_20261109/fits/*.json` の `npz_sha256` |
| **合計** | | **669** | **92,108,352** | **669/669** | |

- `F-CLAP-REEVAL`・`F-162`・`F-165` のディレクトリには、manifest に無いファイルはありません。
- `fair_model_estimator_criterion_comparison_20261106` には、対象外の NPZ（`e1` 320 個、`e2` の残り 224 個、`e3` 56 個、`gate` 3 個）もあります。今回の範囲外なので manifest に入れていません。
- 記録元の `bada1d2` は、Draft PR #165 のブランチ `research/paper-fig3-condition-criteria-20261109` の commit です（#160・#162 の結果を含む）。main にはありません。

### 1.2 実施しなかったこと

- **複製はしていません。** 依頼の条件（ユーザーが指定した別ディスクまたはクラウド同期先がある場合に限る）を満たさないため、代わりの場所にもコピーしていません。
- 元の NPZ は読んだだけで、変更・移動・削除はしていません。NPZ を Git に入れたり GitHub に push したりもしていません。
- したがって、**現時点でバックアップは存在しません**。NPZ はこの PC の 1 台のディスクにだけあります。

### 1.3 バックアップの手順（研究者が保管先を決めてから実行）

1. 保管先を決めます（例：外付けディスク、大学のストレージ、クラウド同期フォルダ）。認証情報は Git に書きません。
2. PowerShell で、manifest の相対パスのまま複製します。元のファイルは読むだけです。

   ```powershell
   $root = 'D:\tento\kennkyu_artifacts'
   $dest = '<保管先>\kennkyu_artifacts'          # 例: 'E:\backup\kennkyu_artifacts'
   $m = Import-Csv 'docs\research_results\data\npz_preservation_manifest_20261129.csv'
   foreach ($r in $m) {
     $s = Join-Path $root $r.relative_path
     $d = Join-Path $dest $r.relative_path
     New-Item -ItemType Directory -Force (Split-Path $d) | Out-Null
     Copy-Item -LiteralPath $s -Destination $d
   }
   ```

3. 複製先と元の両方を、manifest の `sha256_recorded` と全件照合します。

   ```powershell
   $res = foreach ($r in $m) {
     $hs = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $root $r.relative_path)).Hash.ToLower()
     $hd = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $dest $r.relative_path)).Hash.ToLower()
     [pscustomobject]@{ path = $r.relative_path; src_ok = ($hs -eq $r.sha256_recorded); dst_ok = ($hd -eq $r.sha256_recorded) }
   }
   $res | Group-Object src_ok, dst_ok | Select-Object Name, Count   # 期待値: "True, True" が 669
   ```

4. 669 件すべてが `True, True` になったときだけ「バックアップ済み」とします。保管先の種類・日付・照合結果は、パスワードなどの秘密情報を含めずに、日付入りの追補として記録します。

## 2. `A-REPRO` の比較上の問題（Task 2）

詳細は `KNOWN_ISSUES.md` の「2026-11-29 forward update」（KI-022）に記録しました。ここでは要点だけを書きます。

**確認したこと**（コードは `7c3040f`、`1b5030b` まで変更なし）

| 項目 | Baseline | Dual |
|---|---|---|
| 評価に使う状態 | 反復ごとに完全データ対数尤度を計算し、**最大だった反復の状態**（`experiment_compare_with_dual.py` L.162-201） | **最終反復**の最後の E-step サンプルと最終の θ（`utils_expfam.py` L.543） |
| BIC の尤度項 | 最良状態 1 点の完全データ対数尤度（L.83-89、L.201） | `Q_strict`（Q 関数の MC 近似。`calc_bic_dual`、L.310-311） |
| NaN 時の処理 | なし | alpha を半減して最大 2 回やり直す（L.433-438） |
| データ・seed・反復数 | 同じ：`generate_dual_data`、データ seed 4000＋100·trial、初期値 seed ＋50、L=5、8 反復、n=150、d=15、K_TRUE=3、K=1..6、5 試行 | 同左 |

- データ条件は fit ごとの出力 CSV、L と反復数は実行スクリプトが書き出した報告、seed と生成器はコードで確認しました（14a 章 §2.3）。
- **過去の比較報告で、この違いは明示されていません。** `comparison_summary.md`、`comparison_summary_final.md`、`claims_and_evidence.md`、`RESEARCH_MASTER.md` の Claim Ledger、修論の詳細構成案は、いずれも「同条件」「実質的に同等」と書いています。
- 既存の CSV だけで見ると、RMSE(Z) は 30 組のうち 15 組で差が 1.4e-8 以下、15 組で 1.2e-3〜6.8e-2 の差があります。差のある組では Dual が小さいものが 9 組、大きいものが 6 組です。BIC は 30 組すべてで異なります。
- 状態選択の違いが結果に与える影響の大きさと方向は、新しい計算をしないと分かりません。**どちらが有利かは未確認です。**

**14a 章の記載の補正**：14a 章 §2.3 の「両モデルの rmse_Z が一致するのは 5 組」は、CSV の文字列が完全に同じ組の数です。浮動小数の丸めの差（1.4e-8 以下）まで含めると 15 組です。14a 章は書き換えていません。

**修論への影響**
- 「両モデルが同条件で公平に比較された」「同等性能が証明された」とは書けません。
- 書けるのは、同じデータ・seed・L・反復数で実行した結果の数値と、評価状態・BIC の尤度項が異なるという注記を並べた形です（KI-022 の例文）。
- `RESEARCH_MASTER.md` Claim Ledger の「RMSE(Z) 差 < 0.001」を引用するときは、この注記が必要です。

## 3. 14 章の記録品質の補完（Task 3）

### 3.1 方法

- 92 記録を最初から調べ直してはいません。14a 章の対象 10 記録について、14 章で MISSING だった主要項目（主要 14 項目と protocol・候補 K）だけを再判定しました。
- 証拠の区分は 14a 章 §1 と同じです。**判定の基準は次のとおりです。**
  - **VERIFIED**：実行時の出力（fit ごとの列・実行ログ・実行スクリプトが書き出した報告）か、実行時に記録された hash が Git blob と一致したもの。runner の項目だけは、14 章と同じく「結果の commit にファイルがある」ことで VERIFIED とし、実行時に使われた証明ではないと注記しました。
  - **DOCUMENTED**：結果と同じ commit のコードからしか読めない値（L・反復数・seed 規則・生成器）。**同じ commit にコードがあることを、実行時にそのコードが使われた証明としては扱っていません。** 14 章でも、コード由来の値は DOCUMENTED でした。
  - **NOT_APPLICABLE**：実データの生成器のように、そもそも該当しないもの。
- 記録品質の規則（14 章 §1.3、`build_experiment_records_audit.py` L.1140-1168）は変えずに再適用しました。

### 3.2 MISSING の再判定（対象 10 記録、44 項目）

| 記録 | 14 章の MISSING | → VERIFIED | → DOCUMENTED（コード由来） | → NOT_APPLICABLE | MISSING のまま |
|---|---|---|---|---|---|
| `B-OLD05-EXP1-4` | runinfo・protocol | runinfo（実行ログ 3 本） | — | — | protocol |
| `B-FIXED-EXP1` | code・L・反復数・生成器・runinfo・protocol | code（runner は結果と同じ commit） | L・反復数・生成器 | — | runinfo・protocol |
| `B-FIXED-EXP2` | L・反復数・生成器・runinfo | — | L・反復数・生成器 | — | runinfo |
| `B-FIXED-EXP3` | K_TRUE・L・反復数・生成器・runinfo・protocol | K_TRUE（`k` 列） | L・反復数・生成器 | — | runinfo・protocol |
| `B-FIXED-EXP4` | K_TRUE・X/Y の分布族・L・反復数・生成器・runinfo・protocol | K_TRUE（`k` 列）・X/Y の分布族（`true_x`・`true_y` 列） | L・反復数・生成器 | — | runinfo・protocol |
| `A-REPRO` | n・d・候補 K・L・反復数・データ seed・初期値 seed・生成器・runinfo・protocol | n・d（fit ごとの列）・候補 K（`k_est` 列）・L・反復数（実行スクリプトの報告） | データ seed・初期値 seed・生成器 | — | runinfo・protocol |
| `C-CORA-SH1` | 生成器 | — | — | 生成器（実データ。入力ファイルの hash が一致） | — |
| `F-165` | 初期値 seed・生成器 | 初期値 seed（`seed` 列、500/500）・生成器（凍結 protocol と X・Y の hash） | — | — | — |
| `F-162` | d・初期値 seed・L・生成器 | d・L（hash が一致した Python の protocol モジュール）・初期値 seed（`seed` 列）・生成器（データ hash が #160 と一致） | — | — | — |
| `F-CLAP-REEVAL` | protocol | — | — | — | protocol |
| **計** | **44** | **17** | **15** | **1** | **11** |

14 章が MISSING とした理由は、次の 6 種類でした。

| 原因 | 該当 |
|---|---|
| `k` を K_TRUE の別名として拾わなかった | `B-FIXED-EXP3`・`EXP4` の K_TRUE |
| `seed` を初期値 seed と判定できなかった | `F-165`・`F-162` の初期値 seed |
| `true_x`・`true_y` を分布族として拾わなかった | `B-FIXED-EXP4` の X/Y の分布族 |
| 実行ログ `log_scenario_*.txt` を runinfo として拾わなかった（`^run_log` で始まる名前だけを拾う規則） | `B-OLD05-EXP1-4` の runinfo |
| Python の定数・protocol モジュールを読まなかった | `B-FIXED-*` の L・反復数・生成器、`F-162` の d・L |
| 規則上取らなかった（seed 列の無い CSV から n・d を取らない、実データの生成器を NOT_APPLICABLE にしない、Markdown を読まない） | `A-REPRO` の n・d・L・反復数、`C-CORA-SH1` の生成器 |

`gap_id` との対応は補足 CSV にあります。14 章の不足台帳（307 行、うち MISSING 296 行）のうち、33 行が解消し、11 行は残ります。

### 3.3 記録品質 A・B・C の変化

| 記録 | 14 章 | 再適用 | 変わった理由 | 根拠 |
|---|---|---|---|---|
| `B-OLD05-EXP1-4` | B | **A** | 唯一の欠落だった runinfo に実行ログが該当 | `7c3040f`：`expfam/results/log_scenario_{A,B,C}.txt` |
| `C-CORA-SH1` | B | **A** | 唯一の欠落だった生成器が NOT_APPLICABLE（実データ） | `8a66894`：`runinfo.json` の入力 hash、run head `74f874b` |
| `F-165` | B | **A** | 初期値 seed と生成器を実行時の出力・凍結 protocol で確認 | `bada1d2`：`fit_results.csv` の `seed` 列、`experiment_protocol.csv` |
| `F-162` | C | **B** | 主要条件の欠落が 4 → 0。主要数値が未照合で、再評価にローカル NPZ が必要なので A にはならない | `bada1d2`・`025b176`：`weak_protocol.py`、fit JSON の `code_sha` |
| `B-FIXED-EXP1`〜`EXP4` | B | B | 欠落は runinfo だけに減った | 補足 CSV |
| `A-REPRO` | B | B | 欠落は runinfo だけに減った。KI-022（評価状態の違い）があるので、runinfo が見つかっても A にはしない方がよい | 補足 CSV、KI-022 |
| `F-CLAP-REEVAL` | B | B | 主要数値が未照合で、再評価にローカル NPZ が必要 | 補足 CSV |

全体（92 記録）では **A 11→14、B 64→62、C 17→16** です。14 章の CSV と分類は書き換えていません。

**A になった記録の注意**
- 記録品質は「条件・主要数値・一次根拠の所在」の分類です。研究結果の強さや、修論で採用するかどうかとは別です。
- `B-OLD05-EXP1-4` が A になるのは、14 章の規則が DOCUMENTED（コード由来）を欠落と数えないためです。L・反復数・seed の大部分はコード由来のままで、実行時の git head・環境もありません。KI-001（0.5 系列）の付記も引き続き必要です。
- `C-CORA-SH1`・`F-165` は lineage E（prototype）の結果で、main にはありません（`C-CORA-SH1` は PR なし、`F-165` は Draft PR #165）。

### 3.4 ほかの記録で見つかった候補（状態は変えていない）

同じ種類の取りこぼし（列名の別名・ログ・Python の protocol）がほかの記録にもあるかを、14 章が探したディレクトリの中だけで機械的に探しました。対象は、14 章で MISSING だった 136 項目です。

- **14 記録の 23 項目に候補があります**：`A-HALF`、`B-FIXED-GRID`、`B-OLD05-AUX`、`C-CORA-BFS`、`C-CORA-OLD`、`C-ML-MIXED`、`C-OD-DIAG`、`C-OD-SYN`、`C-RECON`、`E-AF8`、`F-158`、`F-159`、`F-164`、`F-9M-9O`。
- 同じディレクトリにある別の実験の列や、意味の違う列（例：推定に使った `k`、データ seed としての `seed`）かもしれません。**同じ実験のものか、値の意味が合っているかは確認していないので、MISSING のまま**にしています。補足 CSV では `row_type=OTHER_CANDIDATE` です。

## 4. 再現に必要な条件が欠けたままの実験

| 記録 | 欠けているもの | 追加実験なしで補えるか |
|---|---|---|
| `B-OLD05-EXP1-4`（学会予稿） | 実行時の git head・環境・protocol。L・反復数・seed の実行時の証拠（シナリオ A Exp1 の 30 fit を除く） | 補えない |
| `B-FIXED-EXP1`〜`EXP4` | runinfo・git head・環境・NaN 時のやり直し回数。L・反復数はコード由来 | 補えない |
| `A-REPRO` | runinfo・git head・環境・protocol。評価状態の違い（KI-022）の影響 | 前者は補えない。後者は新しい計算が要る（Human Gate） |
| `F-CLAP-REEVAL`・`F-162`・`F-165` | 再評価に要る NPZ のバックアップ | 補える（§1.3 の手順。保管先の決定が必要） |
| `F-165` | 実行時のコードの hash・dirty 状態 | 補えない（run head は記録されている） |
| `F-CLAP-REEVAL` | protocol | 補えない |
| 14 章で C の記録（`A-HALF`・`B-OLD05-AUX`・`B-FIXED-GRID` など） | 条件の大半と runinfo（14 章 §4.1） | 今回は再調査していない。§3.4 の候補の確認で一部は補える可能性がある |

## 5. 範囲と限界

- ローカルの NPZ の確認は、2026-11-29 時点のこの PC の状態です。GitHub では確認できません。
- `A-REPRO` の数値の観察は、既存の CSV を比べただけです。状態選択の効果は評価していません。
- 再判定と候補の探索は、同じ AI が書いた一時スクリプトによるもので、人間の第三者査読ではありません。一時スクリプトは repository に入れていません。
- 14 章の自動抽出のスクリプトは直していません。14 章の CSV を再生成するかどうかは、研究者の判断です。

## 6. 再確認の方法（読み取りのみ）

```sh
# NPZ の記録された hash（例: F-165 の 1 fit）
git show bada1d2:expfam/results/k_selection/paper_fig3_condition_criteria_20261109/fits/pf_K3_k3_t1.json
# A-REPRO：Baseline の最良状態の選択と BIC、Dual の最終状態
git show 7c3040f:reproduction/src/experiment_compare_with_dual.py | sed -n '160,201p'
git show 7c3040f:expfam/src/utils_expfam.py | sed -n '543p'
# B-FIXED-EXP4：k・true_x・true_y 列
git show 1b5030b:expfam/results/fixed_official/exp4/fixed_exp4_scen_a_summary.csv | head -2
```
