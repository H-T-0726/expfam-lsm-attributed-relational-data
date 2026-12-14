# FORMAL DENS-M の K 選択実験の設計（2026-12-14、protocol 凍結済み・研究者の承認待ち・未実行）

- 依頼：研究者、2026-12-14。平均の Y 情報量が同じでも、関係の密度によって K 選択の精度が変わるかを調べる。
- コード：
  - 設計：`expfam/src/experimental/formal_dens_m_k_design.py`
  - 実行：`tools/research_audit/run_formal_dens_m_k.py`
  - 解析：`tools/research_audit/analyze_formal_dens_m_k.py`
  - テスト：`tools/research_audit/test_formal_dens_m_k.py`
- 出力先：`expfam/results/formal_dens_m_k_20261214/`
- 研究用の fit：0 件。承認ファイル：なし。

## 1. 条件（依頼どおり）

- 固定するもの：
  - n = 150、d = 15、K_TRUE 3・7・9、各 10 データ、2 初期値、40 反復
  - X：Poisson、正しい family ＋ μ で推定（P-COR）
  - Y：Bernoulli
- 評価：C_Q と C_Lap v2 を、10・20・40 反復目に計算する。
- 候補 K：max(1, K_TRUE − 3) 〜 K_TRUE + 3。R1B v2 や DENS / BAL と同じ範囲である。
- 条件：**密度 0.05、平均 I_Y 8、X λ 2**。
  - これは DENS / BAL の条件 M005 そのもので、w と w0 は M005 と同じ値を使う。
  - データと seed は DENS / BAL・R1 と共有する（案 S）。

## 2. 新規 fit 数と、既存の fit を使えるか

- 既存の DENS / BAL の M005 P-COR の Z 推定 fit（k = K_TRUE、60 件）は、**K 選択には使えない**。
  - 10・20 反復目の状態が保存されていない。
  - C_Lap も評価されていない。
- k = K_TRUE の 60 件も新しく実行する。
  - 同じジョブなので、既存の Z 推定 fit とビット単位で一致するはずである（R1A と R1B v2 では 420 / 420 対が一致した）。
  - この一致は「再現性の確認」（`z_twins`）として報告し、結果には使わない。
- **新規の fit 数：400 件**（候補 K の数 6・7・7 × 10 データ × 2 初期値）。
- **見積もり**：約 39 CPU 時間、8 並列で実時間約 5 時間。NPZ は約 0.16 GB。
  - 根拠：DENS / BAL の Y8-X2 の K 選択 fit について、候補 K ごとの実行時間の中央値をとり、Z 推定 fit での M005 と Y8 の実行時間の比を掛けた。

## 3. 比較（データセット単位で対応あり）

| 区分 | 比較 | 何を見るか |
|---|---|---|
| 主 | M005-X2 と Y8-X2 | I_Y 8 での密度 0.05 と 0.2 |
| 副 | M005-X2 と D005-X2 | 密度 0.05 での I_Y 8 と w = w_K |
| 副 | M005-X2 と D020-X2（R1B v2） | 基準条件との比較 |
| 副 | M005-X2 と D002-X2 | 密度 0.02 との比較 |
| 内部 | M005-X2 の中での C_Lap と C_Q | 2 つの基準の違い |

- 比較するときは、選択できたデータの中でと、予定したデータ全体での 2 通りを出す。どちらにも、比較できた数と除外した数を付ける。
- 解析には、R2-K v2 の凍結済みコード（`selection`・`tally`・`_compare`・`truncation`）を使う。
- C_Q と C_Lap の分解（`analyze_cq_underselection`）も、M005 と Y8 を並べて記述する。
- **読み方の規則**：
  - 各 K_TRUE は 10 データなので、結果は記述的に扱う。
  - 平均の I_Y が同じでも w と w0 も変わるので、差は「密度だけの因果効果」とは書かない。
  - 収束は主張しない。
  - データを共有しているので、独立した再現ではない。

## 4. 密度 0.5・I_Y 8（M050）の K 選択：今回の計画には含めない

- **費用**：新規 400 fit、約 42 CPU 時間、実時間約 5.3 時間、NPZ 約 0.16 GB。
- **何が分かるか**：I_Y 8 で密度が 3 点（0.05・0.2・0.5）になる。M005 と Y8 の差が、密度に対して単調な効果なのか、疎なグラフに特有なのかを見分けられる。
- **必要性**：
  - DENS / BAL の Z 推定では、M050 と Y8 の RMSE がほぼ同じだった（P-COR、K_TRUE 9 で 0.350 と 0.353）。
  - Y8-X2 の C_Lap は 10 / 10 / 10 で正解した。
  - したがって、密度 0.2 より密にしたときの差は小さい可能性が高い。
  - 必要になるのは、M005 で差が見つかり、それが単調かどうかを確かめたい場合である。
- 研究者の承認なしには追加しない。protocol の `not_in_plan` に記録した。

## 5. pilot

- 研究データでは pilot を実行していない。
- テストで、pilot データ（rep 100）を使って M005 の K 経路を 2 反復だけ動かし、次の 2 点を確認した。
  - C_Lap が評価されること。
  - Z 経路と結果が一致すること。
- 同じ推定器と K 経路は、DENS / BAL で 2,000 / 2,000 件が OK だった（40 反復目の C_Lap もすべて OK）。DENS / BAL の pilot では、M005 の Z 推定も確認している。

## 6. 実行

- session は、R2-K・R3-K v3 で直した再開処理（`formal_run_session_v3`）を使う。
- DENS / BAL のコードと成果物は変更しない。読み込むだけで、ハッシュを照合する。

## 7. 凍結した protocol

- **SHA-256**：`732ad534c8526b86ad26aacad551d38ca2f6211b392bc9fa85cdee18f00ba053`
- 場所：`expfam/results/formal_dens_m_k_20261214/protocol/`。付属ファイルは manifest.csv（400 行）、preflight.json（30 データ）、z_twin_map.csv（60 行）。
- freeze 時の git head は `02bb7b1`、対象コードに未 commit の変更なし。
- freeze で確認したこと（すべて合格）：
  - データ 30 個のハッシュが、DENS / BAL の preflight と一致。
  - DENS / BAL の protocol との照合が通る。
  - 再利用する per_fit.csv（DENS / BAL・R1B v2）と protocol ファイルが、結果 commit・元の実行ディレクトリと一致。
  - 比較に使う K 選択 fit 1,200 件（DENS / BAL）と 400 件（R1B v2）が、すべて OK。
  - fit_id が DENS / BAL と重複しない。新しい seed はない。
- 承認ファイルがない状態で execute を試し、拒否されることを確認した。fit は 0 件で、run ディレクトリも作られていない。
