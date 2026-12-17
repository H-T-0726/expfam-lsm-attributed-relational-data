# 01 実行前確認とプロトコル照合 — FORMAL Y-MISSPEC（2026-12-17）

系列: 正式モデル（μ_x あり）、lineage E intercept 推定器（`formal_model.fit_formal`）。人工データだけ。
本実験は、correct arm（A2・R1A）の結果を知った後に計画したものである（protocol の `planned_after_correct_results_known`）。

## 1. 環境と凍結状態（FACT、2026-12-17 に確認）
| 項目 | 値 |
|---|---|
| worktree / branch | `D:/tento/kennkyu-thesis-experiments` / `experiment/thesis-v4-ym-20261216` |
| HEAD | `e37e9449462199d185aa031d636260147d7f9a39`（追跡済みファイルの差分なし） |
| protocol.json SHA-256 | `28390e52e511087c4529d9472d9d5de9ddeef0c91ed1f9c43f78ebb78a904949`（研究者の記録値と一致） |
| APPROVAL.txt | 上記 SHA と `APPROVED-BY-RESEARCHER`（CRLF、SHA-256 `fe59a91a…5ff4`）。`_approved()` 通過 |
| verify_frozen | []（code 27 件、analysis code 1 件、support 4 件、再利用 per_fit 2 件、manifest SHA `08269b95…be2a`） |
| manifest.csv / pair_map.csv / expected_hashes | 80 行（全 JOB_FIELDS が design 関数と一致）/ 80 件で 1 対 1 / 80 件 |
| test | `tools/research_audit/test_formal_y_misspec.py` 10 passed（attempt 01 の前と attempt 02 の前の 2 回） |
| Python 環境 | 3.13.14（`.python-version` と一致）、numpy 2.3.5、scipy 1.16.3 |
| CPU / RAM / disk | 12 論理 CPU / 16,231 MB / D: の空き 825 GB |
| 他の worktree | 読み取りだけ（runner が `kennkyu-fmain`・`kennkyu-r1r3` の per_fit を参照して照合する。書き込みはない） |

attempt 02 の直前のメモリ: 利用可能 8,678 MB、commit 9,437 / 上限 17,255 MB、**空き commit 7,818 MB**、Pages/sec 0、python プロセス 0。
worker 1 つあたりの commit ピーク実測値（YM-B 652 MB、YM-P 104 MB）から、8 worker のピークは約 5.4 GB と見積もった → 研究者の目安 6 GB 以上を満たす。

## 2. 実験設計（protocol.json と design モジュールで照合）
| 項目 | YM-P | YM-B |
|---|---|---|
| 真の Y 分布 | Poisson（A2 条件 P: w = 0.12、w0 = −0.0218（K=3）/ −0.0508（K=7）、E[λ] ≈ 1） | Bernoulli（R1 regime I: 密度 0.20、(w0, w) = (−1.967, 1.0)（K=3）/ (−2.931, 1.206)（K=7）、方向あたりの Y 情報量をそろえてある） |
| 正しい指定（既存 arm） | A2 F1（family_y = poisson） | R1A P-COR（family_y = bernoulli） |
| 誤った指定（新規 arm） | F1-GY（family_y = gaussian：恒等リンク・一定分散・σ_Y² を推定） | P-COR-GY（同じ） |
| 属性側 | 15 列すべて Poisson + μ（正しく指定、μ は grid） | 15 列すべて Poisson + μ（R1 set P、正しく指定） |
| 観測マスク | A2 の test mask（20 % のペアを除外、80 % で学習） | 全ペア |
| n / d | 150 / 15 | 150 / 15 |
| K | K_TRUE ∈ {3, 7}、K_fit = K_TRUE（既知） | 同じ |
| データセット | 各 K で rep 0–9 の 10 個（合計 20） | 同じ（20） |
| 初期値 | t ∈ {0, 1}（2 個） | 同じ |
| 乱数シード | data_seed・init_seed・mc_seed とも correct の fit と同じ（例: YM-P K7 r0 = 50261334000 / 502613340000 / 502613340005） | 同じ（R1 の seed） |
| fit 関数 | `run_formal_main.fit_one`（無変更、job の family_y だけが異なる） | `run_formal_r1r3.fit_one`（その呼び出しの間だけ fit_formal の family_y を gaussian に置き換える） |
| 反復 / L | 40 / 10 | 40 / 10 |
| 新規 fit | 40 | 40 → 合計 80 |

- 初期値の公平性: initialize_params の Z・F・μ・σ は family_y に依存しない（freeze 時に確認済み、`init_independence.ok`）。
  (w0, w) と Gaussian の σ_Y の moment-matching 初期値は、当てはめる family ごとに決まるもので、arm 間で必然的に異なる。
- 比較の対象: この対比には、分布族・リンク（条件付き平均の構造）・分散関数が一緒に含まれる。純粋な「分布族の効果」ではない。

## 3. 評価と解析（凍結済み）
- 集計単位: データセット（2 初期値の rmse_c_mean を平均。初期値は独立な標本ではない）
- 主指標: rmse_c_mean = 事後平均 Z と生成 Z の、中心化した直交 Procrustes RMSE（`fair_x_design.procrustes_rmse`、A2・R1A と同じ関数）
- 主解析: サブ実験 × K_TRUE ごとに、対応差 Δ = RMSE(Gaussian-Y) − RMSE(正しい Y)（n = 10）。平均、t 95% CI（df 9）、Δ>0 / <0 / =0 の件数
- 副解析: K をまとめた集計（n = 20、df 19）、データセット単位の bootstrap 95% CI（B = 10000、seed 20261216）、arm ごとの平均、平均の比、
  初期値間のばらつき、σ̂_Y と ŵ（記述統計）、M-step の Q 減少（KI-024）
- 仮説検定: 凍結済みの計画は CI による推定で、p 値による検定は事前に指定していない。多重比較補正も指定されていない
  （本報告の p 値は事前指定のない補足として扱う）
- 比較しないもの: 対数尤度、C_Q、Q_strict、held-out log score（支持集合や分散のパラメータが arm 間で異なるため）。K 選択も行わない
- 失敗 fit: 結果として報告する。どちらかの arm に失敗がある dataset はその対比からだけ除外し、補完・再実行はしない
  （例外は attempt 01 の一度限りの措置。`PROTOCOL_DEVIATION_20261217_MEMORYERROR.md` を参照）
- 停止条件: STOP_DATA_HASH、最初の 80 行で 9 件以上の失敗、disk < 5 GB、fit 外の例外、パイロットの再現不一致

過去の報告にあった「新規 80 fit、パイロット 4 fit、約 1 時間」は、protocol（`expected_new_fits` 80、pilot 2 + 2、`wall_h_8_workers` 0.75–1.25）と一致する。
