# 04 構成の検査（fit を伴わない検査、2026-12-16）

| 検査 | 方法 | 結果 |
|---|---|---|
| 構文と import | 草案の 2 本と検査スクリプトを venv の Python 3.13.14 で実行した | OK（Pyright の import 未解決の警告は、実行時に sys.path を渡すため。実行には影響しない） |
| v3 の凍結記録との照合 | `rk.verify_frozen(protocol_v3)` | 問題 0 件 |
| v3 の manifest の再生成 | `D.manifest()` の `manifest_sha` を凍結値と比べた | 一致（`a409e3d8…f77420`） |
| 実験グリッドの生成 | `tools/validate_r2k_r3k_grid.py` → `config_validation/grid_conditions.csv`（セル × K_gen × K_fit ごとに 1 行） | 2,400 fit・18 の (セル, K_gen)・126 の候補行 |
| **K_fit ≤ d** | 全候補を機械的に検査した | **v3 では 520 fit が違反（すべて d = 5）。案 B では 0 fit**（d − max K_fit ≥ 3） |
| K_gen ≤ d | 同上 | v3 では 560 fit が違反（d5・K_gen 7・9）。案 B では 0 |
| p_K と正しい F の自由度 | `p_K_used` と `p_true_rank_min` を比べた | ずれるのは d5 の K ≥ d + 2 だけ。案 B ではずれなし |
| seed の重複 | fit_id、(init, mc, k, セル)、データごとの data_seed | fit_id はすべて一意。init・MC の seed は fit ごとに一意。data_seed は 1 データに 1 つ。R3-K の 4 セルは、対応ありの比較のために data seed を共有している（設計どおり） |
| データ生成の条件 | v3 の preflight.json（データのハッシュ）と information_pre_fit.csv は凍結済み。案 B では d ≠ 5 の行をそのまま使う | 草案では作り直していない。freeze のときに v3 とのバイト単位の一致を確かめる |
| 評価器の対応分布 | `laplace_k_criterion` v1 の `_check_supported` | Bernoulli-Y は対応 |
| 保存先の衝突 | `formal_r2k_r3k_20261211/run` | 存在しない（v3 は未実行） |
| v4 の manifest | `v4_DRAFT check` | 1,600 fit、一意、v3 の行と同一、K_fit > d が 0。ok = true |
| 解析（偽データ） | `analyze_..._v4_DRAFT selftest`（1,600 ＋ 基準 400 の偽 fit で、凍結済みの関数を実行） | 条件は 7 個（n075・n150・n300・A/B-d15・A/B-d60）。比較に d05 はない。偽の評価器の失敗（n075・K9・K12 の 2 データ）が incomplete 2・正解 8 と正しく集計された |
| 既存のテスト | `pytest test_formal_r2k_r3k.py test_formal_run_session_v3.py`（basetemp は scratchpad） | **24 passed** |
| 中断と再開 | session v3（模擬の再起動テストは既存のテストに含まれる） | 合格 |
| ディスク | NPZ は n150 の K fit で 0.39 MB。n300・d60 は大きくなる。1,600 件で 1 GB 未満と見積もった | D: の空きは 826 GB。停止条件（5 GB）までの余裕は十分 |
| メモリ | pilot のピークは 674〜738 MB/worker | 8 worker で約 6 GB。作業開始時の空きは 8 GB。**ほかの重い処理と同時に動かさないこと** |
| 書き込み先 | r2k3k の worktree の git status を、検査の前後で比べた | 0 → 0（書き込みなし） |

- **未検査**：d60 の 40 反復の実行時間（pilot は 3 反復だけ）。実時間の見積もりの幅（`02` A-6）の主な原因である。
