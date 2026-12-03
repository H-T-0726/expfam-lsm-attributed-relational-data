# 04 実験 G：最終設計の監査・実装・テスト（2026-12-02、protocol r2）

- **2,400 fit の本実行・G のデータによる選択結果の解析・protocol の凍結・技術 pilot の実行・main へのマージは行っていない。**
- 研究者の決定（2026-12-02）を protocol 案 r2（`protocol_G_DRAFT.json`、未凍結）に反映した。r1（`6e2c714`）の `03` は設計時の記録として残す。r2 と違う点は本書が優先する。

## 1. 研究者の決定の反映（r2）

| 項目 | r2 |
|---|---|
| 規模 | 中核案 4 セル：G-A-b-9（主要 1）、G-B-b-9（主要 2）、G-A-b-3（過大選択の対照）、G-A-a-9（信号設定の対照）。各 30 データ、候補 K 1〜10、初期値 2、計 2,400 fit |
| 基準 | C_Q（比較対象）、C_Lap v2（主要な比較対象、r3 の凍結評価器を変更せずに使う）、C_Lap v1（副次）。すべて同じ推定済みの状態 |
| 主要な問い | A-b-9 と B-b-9 で、独立なデータでも C_Lap v2 の方が C_Q より生成時の K を選ぶことが多いか |
| 位置づけ | K-exp2 の 10 データの結果を見て条件を選んだ。G はそれを検定するのではなく、新しい独立データで事前に指定した仮説を評価する。G の結果で仮説・検定・データ数を変えない |

**データ数の数え方**：G-A-a-9 と G-A-b-9 は同じ seed を共有するので、30 組の**対応のあるデータ**である（60 の独立な反復ではない）。独立に生成されるデータは 90（A-b-9 と A-a-9 の組 30、B-b-9 30、A-b-3 30）。主要な 2 セル（A-b-9、B-b-9）は seed が異なり、互いに独立である。

## 2. 統計設計の最終監査

| # | 確認事項 | 結論 |
|---|---|---|
| 1 | 観測単位 | データセット。McNemar 検定はデータ間の独立を仮定する。主要セル内の 30 データはすべて異なる data_seed（検査済み） |
| 2 | 2 初期値 | 選択規則の中で平均し、反復として数えない（`analyze_k_confirm_g.select`）。30 × 2 の独立データとして扱っていない |
| 3 | 片側の方向 | H1：P(v2 だけ正解) > P(C_Q だけ正解)。方向は探索的な K-exp2（A-b-9：v2 だけ正解 6、C_Q だけ正解 0。B-b-9：5 と 0）から決めた。逆方向（v2 の方が悪い）は検定しないが、c（C_Q だけ正解）の数と両側 95 % CI で報告するので見落とさない |
| 4 | Holm の対象 | A-b-9 と B-b-9 の 2 つに固定（protocol の `analysis.primary.family`）。A-b-3・A-a-9 は記述だけで、検定の族に入れない。Holm は検定間の依存によらず FWER を守る |
| 5 | INCOMPLETE | 主解析では「正解でない」。MCEM の失敗は両基準とも INCOMPLETE になり、一致（d）に入るので検定に影響しない。v2 だけの INCOMPLETE は v2 に不利に働く（H1 に対して保守的）。complete-case を併記 |
| 6 | 結果の内訳 | exact / under / over / INCOMPLETE を基準ごと・セルごとに別々に報告（`analysis.json` の secondary） |
| 7 | 対応のある差 | 正解率の差 (b − c)/30 と、Newcombe（1998）method 10 の 95 % CI。独立に再実装した監査版と 300 表で一致し、モンテカルロでの被覆率は 2 つの設定で ≥ 0.92（テスト）。CI（両側 95 %）と検定（片側、Holm）は境界付近で食い違うことがある。判定は検定で行う |
| 8 | 小さい効果 | 効果が小さいと有意にならない。例：v2 だけ正解 0.2・C_Q だけ正解 0.05 なら検出力 0.24。その場合は「この規模では支持されなかった」と報告し、効果がないとは言わない |
| 9 | 検出力の別実装 | 標準ライブラリによる三項分布の正確な数え上げとモンテカルロ（10 万回）で再計算（`power_independent_G_20261202.py`）。A-b-9 の効果が半分の場合 **0.9234**（MC 0.9229）、B-b-9 の効果が半分の場合 **0.7974**（MC 0.7992）。scipy 版（`design_check_G`）の 0.923・0.797 と一致。Holm での同時の検出力（両方とも半分）は H1 0.961、H2 0.895 |
| 10 | 前提の確率 | 検出力は、データごとの p10 = P(v2 だけ正解)、p01 = P(C_Q だけ正解) を仮定して計算した。A-b-9：0.6/0（K-exp2 の値）、0.3/0（半分）。B-b-9：0.5/0、0.25/0。弱い場合：0.2/0.05。K-exp2 の値は、10 データを見て選んだセルの値なので、平均への回帰で小さくなると考えるのが自然 |

- 補足：正確な条件付き McNemar 検定は離散なので、実際の有意水準は名目より小さい（保守的）。c = 0 のとき、片側 0.025 で棄却するには b ≥ 6、0.05 なら b ≥ 5 が必要。

## 3. 実験条件の監査（一次コード・protocol との照合）

照合元：K-exp2 の凍結 protocol（`protocol_v2/protocol.json`、SHA-256 `14757d4a…`）と、そこに記録されたコードの hash。

| 項目 | K-exp2（一次資料） | G | 一致 |
|---|---|---|---|
| n、d | 150、15（`kd.N`、`kd.D`） | 同じ | ✓ |
| K_TRUE | {1,3,5,7,9} | 3・9 | ✓（部分集合） |
| 候補 K | 1〜10 | 1〜10 | ✓ |
| L、反復数、初期値 | 10、10、2 | 同じ（`fit_one` を変更せずに呼ぶ。テストで引数を確認） | ✓ |
| numerics、失敗の扱い | consistent、fail_fast（retry・seed の変更なし） | 同じ | ✓ |
| regime a | F = √(d/6)·Q、w = 1.0（A）／0.12（B） | 同じ | ✓ |
| regime b | F = √(0.5d/K)·Q、w = √(3/K)（A）／0.12√(3/K)（B） | 同じ | ✓ |
| 分布族 | A：Poisson-X / Bernoulli-Y。B：Gaussian-X / Poisson-Y | 同じ | ✓ |
| w0 | Bernoulli：平均の辺確率 0.20 に較正した表。Poisson：(K/2) log(1 − w²) | 同じ表（a-K9 −2.8302、b-K9 −2.0229、b-K3 −1.9673）。preflight で再計算して 10⁻⁸ 以内を確認 | ✓ |
| ノイズ | Gaussian-X の分散 0.1 | 同じ | ✓ |
| パラメータの初期化 | `initialize_params(true_params=None, seed=init_seed)`：Z・F ~ N(0,1)、w0 ~ N(0,1)、w = 3·N(0,1)、var_f = 10、var_z = 1 | 同じ | ✓ |
| C_Q | fit の中の bic = −2 Q_strict + p ln n | 同じ | ✓ |
| C_Lap | v1：Z_last から。v2：r3（開始点 Z_last・Z_mean、Φ が最大の OK の峰、N = n、d_K） | r3 の評価関数をそのまま呼ぶ（既存の技術 smoke 状態で同じ値になることをテストで確認） | ✓ |
| コード | 13 ファイルの hash | 12 ファイルはバイト単位で一致、`k_exp2_design.py` は改行を LF にそろえると一致（作業ツリーが CRLF のため。内容は同一） | ✓ |

**A-a-9 と A-b-9 の対応設計**：同じ rep では data_seed・init_seed・mc_seed が同じ。乱数は Z → Q → X → Y の順に消費されるので、**Z と Q（直交行列）は同一**。違うのは F の大きさ（√2.5 ≈ 1.58 と √(7.5/9) ≈ 0.91）、w（1.0 と 0.577）、w0（−2.830 と −2.023）で、X・Y は率が違うため別の乱数値になる。同じ初期値の乱数列から推定を始める。したがってこの比較は「Z・Q を固定したときの信号設定の違い」であり、同じデータの比較ではない。

**A 系列と B 系列の違い**：X の分布族（Poisson / Gaussian）、Y の分布族（Bernoulli / Poisson）だけでなく、w の大きさ（B は 0.12 倍）、w0 の決め方、ノイズの有無、辺の密度も違う。A-b-9 と B-b-9 の結果の差を、分布族だけの因果効果と解釈してはいけない。

## 4. 新しい seed と独立性

- **乱数ストリームの設計**：データ・初期値・モンテカルロは、それぞれ `np.random.default_rng(seed)`（SeedSequence → PCG64）で独立に作る。整数全体がエントロピーになり、2³² で割った余りにはならない（生成器・`initialize_params`・`em_runner` で確認）。異なる整数からは実用上独立な乱数列が得られるが、これは数学的な証明ではない。
- **値の重複検査（PASS）**（`seedscan_r2.json`）：
  - 32 の作業ツリーにある結果 CSV 6,149 ファイルの seed 列（6,416 値）と重複 0。
  - git の全 ref（ローカル・リモートの branch、tag の先端 148 個、CSV・JSON の blob 5,967 個、8,065 値）とも重複 0。作業ツリーのない branch もここで対象になる。
  - G の中で data・init・mc の役割が重ならない。本実行と pilot の seed も重ならない。
  - G の init・mc の seed（4.03×10¹¹〜）は、既存の最大値（3.23×10¹¹）より大きい。
- **検査の範囲外**：各 branch の過去の commit（先端以外）、CSV・JSON 以外の場所（コードの定数、ログ）、repo の外のディレクトリ。G 自身の記録（パスに `k_confirmation_g` などを含むもの）は除外した。
- **共有しているもの（意図どおり）**：生成規則、較正表、推定器のコードと設定は K-exp2 と同じ。新しいのは乱数の値だけである。したがって G は「同じ科学的条件での新しい乱数による確認」であり、条件の一般化ではない。

## 5. 実装

| ファイル | 内容 |
|---|---|
| `tools/research_audit/run_k_confirm_g.py` | runner。`manifest`、`seedscan`、`preflight`、`pilot`、`run`、`freeze`。1 job = 1 fit（**K-exp2 の `fit_one` をそのまま呼ぶ**）→ 同じ NPZ で C_Lap v1・v2（**r3 の `evaluate_state` をそのまま呼ぶ**）。fsync 付きで追記し、fit_id ごとに 1 回だけ。再開は記録のない fit だけを凍結した seed で行う。`run` は、protocol が FROZEN でコードの hash と設定が一致すること、同じ protocol・同じ head で PASS した preflight、clean な作業ツリーを要求する。r3 の評価器のコード・設定、K-exp2 の生成器・推定器のコードとの一致も検査する。部分的な実行は組み立てない。選択は計算しない |
| `tools/research_audit/k_confirm_g_stats.py` | 正確な片側 McNemar、Holm、Wilson、Newcombe method 10、Clopper–Pearson |
| `tools/research_audit/analyze_k_confirm_g.py` | 事前に決めた解析（主要：対応表・McNemar・Holm・差と CI・complete-case。副次：§2 の項目すべて）。COMPLETE で、かつ fit の集合と seed が protocol の manifest と一致しなければ拒否 |
| `tools/research_audit/audit_k_confirm_g_independent.py` | 独立監査 B1〜B10（標準ライブラリだけ。runner・解析・統計モジュールを import しない。再実行の B10 だけ runner を呼ぶ） |
| `tools/research_audit/power_independent_G_20261202.py` | 検出力の別実装 |
| `tools/research_audit/k_confirm_g_fakes.py`・`test_k_confirm_g.py` | 偽データとテスト |
| `tools/research_audit/design_check_G_20261202.py` | r2 に対応させ、git の全 ref の検査と G 自身の記録の除外を追加 |

**停止ゲート**（実行中）：fit・評価でのプログラムの例外（TypeError など。モデルの FAILED は結果として記録し、停止しない）、fit と C_Lap 評価のデータの hash の不一致、G1（同じ峰で v1 と v2 の値が許容範囲を超えて違う）、空きメモリ < 1,500 MB が 2 回続く。終了後：v2 の ERROR が 1 % を超えたら技術的な失敗として報告。

## 6. 独立監査（B1〜B10）

manifest を protocol の式から独自に再生成して fit の集合・seed と照合（B1）／seed の役割・本実行と pilot・対応設計以外の共有がないこと（B2）／各 fit が 1 回だけ、失敗した fit に C_Lap がないこと（B3）／NPZ の再 hash（B4）／C_Q と C_Lap v2 の式の再計算（B5）／データセット内でデータの hash が同じこと（B6）／選択の再計算（B7）／対応表・McNemar（分数で正確に計算）・Holm・Newcombe・Clopper–Pearson（二分法）の再実装との照合（B8）／解析・監査スクリプトの commit が本実行の開始より前であること（B9）／N fit の再実行がビット単位で一致すること（B10）。

## 7. テスト（15 件、すべて合格）

| 依頼の項目 | テスト |
|---|---|
| 正解・過小・過大・INCOMPLETE・同点・初期値間で結果が違う場合・対応表の集計 | `test_complete_run_outcomes_and_primary_table` |
| 偽データでの McNemar・Holm の正しさ | `test_primary_mcnemar_and_holm_on_fake_data`（b = 7 → p = 1/128 で棄却、b = 4 → 1/16 で棄却しない）、`test_mcnemar_holm_newcombe_units`（Holm の 4 通り、Newcombe・McNemar・CP を監査版の再実装と照合） |
| Newcombe の CI の妥当性 | `test_newcombe_coverage_monte_carlo` |
| seed の重複の検出 | `test_seed_overlap_detected`（既存 CSV との重複、G 自身の記録の除外、役割の衝突） |
| hash の不一致 | `test_gates_stop_run`（データの hash・G1・プログラムの例外で停止）、`test_audit_passes_and_detects_tampering`（NPZ の変更） |
| 中断と再開 | `test_interrupt_resume_equals_uninterrupted`（途中停止と書きかけの行の後に再開し、中断なしとバイト単位で同じ） |
| 部分結果の拒否 | `test_partial_results_refused` |
| 凍結前の protocol での実行拒否 | `test_runner_refuses_unfrozen_protocol`、`test_check_protocol_binds_code_and_settings` |
| 独立監査での改ざんの検出 | `test_audit_passes_and_detects_tampering`（選択・p 値・C_Q・NPZ） |
| 並列と逐次の一致 | `test_parallel_equals_sequential` |
| 実際の配線（MCEM なし） | `test_real_job_wiring`（推定関数をスタブに置き換え、L = 10・10 反復・consistent・fail_fast・seed・分布族が渡ることを確認。pilot の seed のデータを 1 つ生成しただけ） |
| 評価経路 | `test_evaluation_path_on_existing_smoke_state`（既存の K-exp2 技術 smoke 状態で、G の評価が r3 の `evaluate_state` と同じ値になる） |

本実験・pilot のデータは使っていない。テストの調整に G の結果は使っていない（存在しない）。

## 8. 技術 pilot の計画（未実行）

- seed：本実行とは別（+5,000,000、rep 100・101、重複検査済み）。4 セル × 2 データ × K {1, 5, 9, 10} × 初期値 2 = **64 fit**。
- 確認すること：全 fit の記録、NPZ から C_Lap の digest を再現、4 fit を逐次で再実行してビット単位で一致、v2 がすべての状態で動くこと、時間・メモリ、数値エラー。**選択は計算せず、正解数の予測に使わない。**
- 実行：`python tools/research_audit/run_k_confirm_g.py pilot --protocol <protocol> --out <repo の外> --workers 6`（clean な作業ツリーと r3 の評価器との一致を要求）。約 25 分。
- pilot で科学的な設定の変更が必要になった場合は停止し、変更履歴を付けて protocol の版を分ける。

## 9. 計算資源の再見積もり

| | 1 fit（K-exp2 の同じセル、実測） | 1 状態の C_Lap v1 + v2（v2 本評価の同じセル、実測） |
|---|---|---|
| A-b-9 | 75.2 s（最大 83） | 7.9 s（最大 43） |
| B-b-9 | 79.1 s（最大 101） | 7.9 s（最大 62） |
| A-b-3 | 75.5 s（最大 83） | 13.4 s（最大 117） |
| A-a-9 | 75.5 s（最大 83） | 7.0 s（最大 32） |

- 合計：fit 50.9 CPU 時間 + C_Lap 6.0 CPU 時間 → **6 worker で約 9.5 時間**（±30 %）。pilot は約 25 分。
- メモリ：K-exp2 では 8 worker でメモリ不足による中断が 1 回あったので 6 worker とする。preflight で空きメモリ 3,000 MB 以上を要求し、1,500 MB を下回ったら停止する。
- ディスク：NPZ 約 50 MB、fits.jsonl 約 15 MB（repo の外）。

## 10. GitHub と次の手順

依存関係は変わっていない（2026-12-02 に確認）：`main 1b5030b` ← K-exp2 `9d12dc4`（PR なし）← #183 `bb7c5b2`（Draft、OPEN）← 監査 `4c81c05` ← v2 `177731c` ← G の設計 `experiment/k-confirmation-g-design-20261202`（local）。

- Draft PR の構成とマージ順序は `02` のまま（1 K-exp2 → main、2 #183、3 監査 + v2 → #183 の branch、4 G → v2 の branch）。マージは研究者が下から順に行う。
- **EXPERIMENT_REGISTRY**：v2 本評価は、独立した実験としての登録案（`02` §4）を維持する。**G は本実行と独立監査が完了した後に**、正式な記録として 1 行を追記する（それまでは追記しない）。
- 既存の結果・凍結 protocol・v1 の記録は変更していない（`git status`、r3 と K-exp2 のコードの hash の一致で確認）。

**次の実行手順**（各段階で研究者が判断）：
1. 本書・テスト結果の確認 → protocol の凍結の承認。
2. `freeze` で `protocol_G_FROZEN.json` を作成 → commit → `preflight`（seed の全範囲の再検査を含む）。
3. 技術 pilot（64 fit）→ 報告。
4. 本実行の承認 → `run`（約 9.5 時間）→ `analyze_k_confirm_g.py` → `audit_k_confirm_g_independent.py --rehash --repro 20 --repo-root .` → 報告 → registry への追記。

## 11. 残る研究上の判断事項

1. protocol r2 の内容で凍結してよいか（特に、主要な族を 2 セルに固定、INCOMPLETE を「正解でない」とする規則、Newcombe method 10 の CI）。
2. 技術 pilot の実行の承認（約 25 分、64 fit）。
3. 本実行の承認（約 9.5 時間）。
4. pilot の後に資源の設定（worker 数）だけを変えることを認めるか（科学的な設定は変えない）。
5. 結果の報告で、「支持された／この規模では支持されなかった」の表現と、K-exp2 との関係（探索 → 確認）の書き方。
