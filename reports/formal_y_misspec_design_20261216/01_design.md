# FORMAL Y-MISSPEC 設計書（2026-12-16）：関係 Y の分布族の誤指定

- 実験 ID：FORMAL-Y-MISSPEC（出力 `expfam/results/formal_y_misspec_20261216/`）
- 設計コード：`expfam/src/experimental/formal_y_misspec_design.py`
- 実行コード：`tools/research_audit/run_formal_y_misspec.py`
- 解析コード：`tools/research_audit/analyze_formal_y_misspec.py`（fit の前に書き、偽データで検査した）
- テスト：`tools/research_audit/test_formal_y_misspec.py`
- 研究者の決定（2026-12-16）：この実験（80 fit）を行う。

## 1. 目的と研究問い

- **問い**：X を正しい分布族 ＋ μ で当てはめたうえで、Y を生成分布ではなく Gaussian で当てはめると、Z の復元はどれだけ変わるか。Gaussian は恒等リンク、一定分散で、σ_Y² も推定する。
- **示したいこと**：関係データに合った観測モデルを使う価値。
- **対比の性質**：分布族、リンク（条件付き平均の構造）、分散関数が同時に変わる。純粋な「分布族の効果」とは呼ばない。
- **主要指標**：Z 復元の RMSE（`rmse_c_mean`）。事後平均 Z を生成 Z に中心化 ＋ 直交 Procrustes で合わせた RMSE で、A2・R1A と同じ関数（`fair_x_design.procrustes_rmse`）を使う。
- **前提**：
  - K は既知（K_fit = K_TRUE）。
  - Gaussian-Y の Laplace 評価器は作らない（C_Lap v2 は Gaussian-Y に対応していない）。
  - 台が違う対数尤度・C_Q・Q_strict・held-out 対数スコアは、腕の間で比較しない。

## 2. 条件と fit 数（新規 80 fit）

| 下位実験 | 真の Y | X | 観測ペア | 正しい腕（既存、再実行しない） | 新しい腕 |
|---|---|---|---|---|---|
| YM-P | Poisson（A2 条件 P：w 0.12、E[λ] ≈ 1） | Poisson 15 列 ＋ μ（A2 系列 P-poisson） | A2 の学習ペア 80 % | A2 F1（`formal_main_20261207/a2`）40 fit | F1-GY 40 fit |
| YM-B | Bernoulli（R1 regime I：密度 0.20） | Poisson 15 列 ＋ μ（R1 set P） | 全ペア | R1A P-COR（`formal_r1r3_20261207/r1a`）40 fit | P-COR-GY 40 fit |

- 共通の条件：n 150、d 15、K_TRUE 3・7、データセット 10 個ずつ、初期値 2、40 反復、L = 10。
- 新規の fit 数：2 下位実験 × 2 K_TRUE × 10 データセット × 2 初期値 = **80 fit**。データセットは 40 個。

## 3. 既存の正しい腕との対応（`check` で機械的に確認し、`protocol/correspondence.json` に保存）

新しい job は、正しい腕の job の `family_y` だけを `gaussian` に変えたものである。次の項目が一致することを確かめた。

| 項目 | 確認方法 | 結果 |
|---|---|---|
| データ・データ ID・生成 Z | 同じ data_seed と生成関数で作り直し、X・Y のハッシュを既存の per_fit の x_hash・y_hash と照合 | 80/80 一致 |
| 観測マスク | YM-P：A2 のテストマスク（data_seed から決まる）。n_test_pairs を照合。YM-B：全ペア（R1A と同じ） | 40/40 一致 |
| seed | init_seed・mc_seed・K・rep・t、およびその他の共通列を、per_fit の行と列ごとに照合 | 不一致 0 |
| 初期化 | `initialize_params` が引く Z・F・μ・σ・var_z・var_f は family_y によらない（同じ seed で 3 つの family を比べた） | 一致 |
| 反復と X | 40 反復、X の分布族 ＋ μ、系列（formal、lineage E intercept） | 一致 |
| 推定器のコード | A2・R1A の protocol に凍結されたコードのハッシュと照合 | 一致。`model_dual_expfam_intercept.py` だけ A2 凍結後に docstring が変わったが、docstring を除いた AST は一致した（計算は不変） |
| 指標と整列 | 各下位実験で、正しい腕と同じ fit 関数を使う（YM-P：`run_formal_main.fit_one`、YM-B：`run_formal_r1r3.fit_one`） | 同じ処理 |
| 既存結果のファイル | 正しい腕の per_fit.csv が、元の実行場所のファイルと一致 | 一致 |

- 違いが出るのは、各分布族の情報にもとづく初期値だけである（観測ペアのモーメントから決める w0・w と、Gaussian の σ_Y）。これは当てはめるモデルの一部なので、必然的に異なる。
- R1A の fit 関数は Y を `bernoulli` に固定している。YM-B では、その 1 回の呼び出しの間だけ formal_model への参照を差し替え、`family_y` だけを `gaussian` にする。既存のコードは変更していない。
  - テストで確かめたこと：推定器に渡る family_y が `gaussian` であること、呼び出し後に参照が元に戻ること、正しい腕の再現 job では元の family が渡ること。
- 既存の fit は再利用できるので、追加の fit は不要（80 で足りる）。

## 4. 解析（`ANALYSIS_PLAN`、protocol に凍結）

- **単位**：データセット。2 初期値は平均する（独立な標本ではない）。
- **主要な比較**：下位実験 × K_TRUE ごとに、同じデータセットでの差 Δ = rmse_c_mean(Gaussian-Y) − rmse_c_mean(正しい Y) をとる（10 データセット）。報告するのは次の 3 つ：
  - 平均
  - t 95% CI（自由度 9）
  - Δ > 0、Δ < 0、Δ = 0 のデータセット数
- **副次的な比較**：
  - K_TRUE をまとめた比較（20 データセット、自由度 19）
  - データセット単位の bootstrap 95% CI（B = 10000、seed 20261216）
  - 腕ごとの平均、平均の比（記述）
  - 初期値によるばらつき
  - Gaussian-Y の σ_Y・w の推定値（記述）
  - M-step での Q の減少回数（KI-024）
- **失敗した fit**：報告する。どちらかの腕に失敗のあるデータセットは、その比較からだけ除き、一覧にする。補完・再実行はしない。
- **読み方**：
  - 分布族・リンク・分散構造の合成効果として読む。
  - n 150、d 15、X Poisson ＋ μ、2 つの Y 条件、40 反復の外へは一般化しない。
  - 有意差がないことを同等とは読まない。
  - 80 件すべてを報告する。
- **事後の計画であることの記録**：この実験は、正しい腕（A2：2026-12-06 完了、R1A：2026-12-08 完了。各 `run/finished.json`）の結果を知った後に計画した。比較・指標・解析は、Gaussian-Y の fit を 1 件も行う前に、ここで固定する。

## 5. 技術 pilot（承認後、本実験の前）

- Gaussian-Y の 2 fit：研究データではない rep 100 で、YM-P と YM-B を K_TRUE 7、40 反復で 1 つずつ。
- 再現の 2 fit：既存の正しい腕の job（A2 と R1A、K_TRUE 7、rep 0、t 0）を変更せずに現在のコードで再実行する。rmse_c_mean、Q_strict、w_hat、データのハッシュが、凍結済みの per_fit と完全に一致することを確かめる。
- `execute` は、`pilot/pilot_info.json` の all_ok が true でなければ実行を拒否する。
- pilot の結果で条件を変えることはしない。

## 6. 停止条件・保存・再開

- 停止する条件：
  - STOP_DATA_HASH
  - 最初に記録された 80 行のうち 9 件以上が失敗
  - ディスクの空きが 5 GB 未満
  - fit の外で起きた例外
- 実行・保存・再開には session v3 を使う（R2-K v3 と同じ）。
  - 投入数に上限を設ける。
  - NPZ を書いてから CSV の行を確定する。
  - `--resume` のときは、既存の記録を監査し、残ったファイルを隔離し、中身のないフォルダを消す。
  - 出力は追記のみで、上書きしない。
- 出力先：`run/per_fit.csv`、`run/states/*.npz`、`run/runinfo*.json`、`run/finished.json`、`analysis/*`

## 7. 計算資源

- 見積もり：CPU 5〜7 h、8 worker で wall 0.75〜1.25 h。根拠は正しい腕の実行時間の中央値（A2 F1 239 s、R1A 276 s）。
- 1 worker のメモリは 1 GB 未満。並列数は 8 に固定し、他の実験とは並行させない。

## 8. 承認と実行

- 承認ファイル：`expfam/results/formal_y_misspec_20261216/protocol/APPROVAL.txt`。中身は protocol の SHA-256 と `APPROVED-BY-RESEARCHER` で、既存の規則のとおり研究者が書く。
- この 1 つの承認で、pilot 4 fit、本実験 80 fit、`--resume` による再開、凍結済み解析 1 回の実行を承認したことになる。
- コマンド：`python tools/research_audit/run_formal_y_misspec.py pilot` → `execute` → `analyze`
- protocol の SHA-256 などの凍結値は、freeze の出力と `protocol/protocol.json` を正とする。
