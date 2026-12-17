# 01 凍結状態の確認（Phase 0）

確認は 3 回行い、結果はいずれも同じだった（2026-12-17 02:2x、02:38、02:57）。区分: FACT（一次資料で確認）。

| 項目 | 結果 |
|---|---|
| worktree / branch | `D:/tento/kennkyu-thesis-experiments`、`experiment/thesis-v4-ym-20261216` |
| HEAD | `e37e9449462199d185aa031d636260147d7f9a39`。追跡済みファイルの差分は 0 行（`git status --untracked-files=no`） |
| 凍結コミット | 3b453e9「freeze R2-K / R3-K protocol v4 (plan B; 1,600 fits; not approved, not executed)」 |
| protocol.json | SHA-256 `07ab6998ef50f7a3224596f0e7cc047730f3ed647eb4bc03bd94959eba079c50`。記録値、APPROVAL.txt、`git show 3b453e9:` のいずれとも一致 |
| APPROVAL.txt | 1 行目が上記の SHA、2 行目が `APPROVED-BY-RESEARCHER`（CRLF）。`_verify_and_approved()` を通過 |
| manifest.csv | SHA-256 `246a207a…7a9f`。凍結コミットの内容と一致 |
| support files | `verify_frozen(protocol_v4)` = []（LF 正規化後の SHA で照合。preflight.json の raw SHA `07c8b3c8…` と記録値 `48978b12…` の違いは CRLF による） |
| job | 1,600 件。R2K n75 d15、R2K n300 d15、R3K-A n150 d60、R3K-B n150 d60 が各 400 件。K の候補は max(1, K_TRUE−3) から K_TRUE+3 まで |
| 凍結済みテスト | `test_formal_r2k_r3k_v4.py` と `test_formal_run_session_v3.py` で 12 passed（3 回とも） |
| 既存の run と pilot | `expfam/results/formal_r2k_r3k_20261211/run/` はない。`pilot_v4/` は P0 の前にはなかった（P0 で初めて作られた） |
| 研究プロセス | P0 の開始前、python プロセスは 0 |
| Y-MISSPEC の成果物 | `reports/formal_y_misspec_run_20261217/HASHES_v2.txt` の 172 件がすべて OK（FAILED 0） |

## 凍結済みパイロット（P0）の仕様（実際のコードとプロトコルで確認）
- `run_formal_r2k_r3k_v4.pilot_jobs()`: `PILOT-v4timing-R3K-A-d60-KT9-r100-k12-t0` と `…R3K-B-…`。n = 150、d = 60、K_TRUE = 9、K = 12、
  40 反復、data_seed は 80261217100（rep 100 で、研究用の rep 0〜9 ではない）
- `cmd_pilot`: 2 fit を ProcessPoolExecutor(2) で同時に実行する。state_dir は None（状態ファイルは保存しない仕様）。
  出力は `pilot_v4/pilot.csv` と `pilot_info.json`

## 注意（コードを読んで分かったこと）
- `cmd_execute` は、`pilot_v4` の all_ok を開始条件にしていない。パイロットを先に行う順序は、運用で守る必要がある
- C_Lap の評価中に例外が起きると、`run_formal_robust.py:285` で捕まえられて `C_Lap_status = "ERROR <型>: …"` として記録される。fit の status は OK のまま残り、
  FAILED にもならず、停止条件の件数にも数えられない。fit 全体の例外は `run_formal_r1r3.py:198` で FAILED になる
- 停止規則「最初の 80 行のうち 9 件以上が FAILED なら止める」は、80 行目でしか判定されない
