# 03 再現性の改善計画（2026-12-18、計画のみ・未実施）

- 前提：凍結 protocol、既存の研究結果・runinfo・承認記録、historical な記録は**変えない**。改善はテスト・ツール・CI・新しい実験の手順の側で行う。
- 各項目は独立した PR として実施できる（依存がある場合は「依存」に書いた）。実施するかどうかと順序は研究者が判断する。
- 根拠：main `fed34ad` の clean checkout での実行結果（監査資料 `reports/repo_integration_audit_20261218/evidence/main_fed34ad/`、Git の外）、`KNOWN_ISSUES.md` KI-026。

## P1. 既知の失敗と新規の失敗を区別する仕組み（ほかの項目の土台）
- **問題**：今は 8 ファイルが常に失敗しているので、「失敗 0」を合格の条件にできない。単純に除外すると、同じ場所で新しく起きた失敗も見えなくなる。
- **方針**：既知の失敗を**テスト ID と理由の単位**で台帳に登録し、結果と照合する。
  - 台帳：`tools/test_baseline/known_failures.csv`（列：nodeid、種類（collection error・fixture error・assertion）、理由、KI 番号、登録日、解消の予定）。
  - 照合スクリプト：`tools/test_baseline/check_pytest_results.py`。pytest の JUnit XML（`--junitxml`）を読み、各テストを次に分類する。
    - `new_failure`：台帳にない失敗。**1 件でもあれば不合格**。
    - `known_failure`：台帳どおりの失敗（合格扱いだが、件数を報告する）。
    - `fixed`：台帳にあるのに通ったもの。台帳の更新を促すために警告を出す（不合格にはしない）。
    - `missing`：台帳にあるのに実行されなかったもの。収集の変化を見逃さないように警告を出す。
  - xfail・skip は使わない。テストのコードを変えずに済み、「失敗を成功扱いにする」ことを避けられる。
- **確認**：統合前の main（`274c48f`）と現在の main（`fed34ad`）で、どちらも `new_failure` 0 になることを確かめる。わざと 1 件失敗させたブランチで不合格になることも確かめる。

## P2. テストの順序依存（約 100 件）
- **問題**：1 つのプロセスでまとめて実行すると、`sys.modules` の差し替え（em_runner のガード）や、DENS/BAL の runner による `formal_r1r3_design.job_data` の monkeypatch が、後のテストに漏れる。
- **短期の対応（コードの変更なし）**：テストファイルごとに別プロセスで実行する runner（`tools/test_baseline/run_per_file.py`）を作る。今回の検証もこの方法で、順序依存を回避した。
- **中期の対応（別 PR）**：漏れの原因になっているテストを、`monkeypatch` の fixture と `importlib.reload` を後始末する形に直す。runner 本体を書き換える場合は、凍結に使ったコードの SHA を確認するテスト（P4）が壊れないよう、**実験の実行に使ったファイルは変えず、テスト側だけを直す**。
- **依存**：P1（直したテストが `fixed` として見えるように）。

## P3. 既存の失敗 8 件
| テスト | 原因（FACT） | 方針 |
|---|---|---|
| `test_misspecification_m1.py`・`test_seed_separation_e2a.py`・`test_z_point_estimator_e1.py`（収集エラー） | runner のモジュール（`run_misspecification_m1` など）が import path にない | runner の場所を確認する。テスト側の `sys.path` を直すか、runner が main に無い（未統合の PR にある）なら、それを台帳に記録する |
| `test_dual_expfam.py::test_q_monotonicity` | fixture `results_table` が無い | テスト関数ではなくヘルパーが `test_` で始まっている可能性。名前を変えるか fixture を加える |
| `test_em_budget_nesting.py::test_nan_retry_is_invisible_in_the_returned_counters` | `em_runner.py` のソース文字列の照合が、現行コードと一致しない | 実験に使った em_runner は変えない。テストの期待値が古いのか、em_runner が変わったのかを、git の履歴で確かめてから決める |
| `test_em_convergence_sensitivity.py::test_nothing_has_been_run_yet` | 「未実行」を確かめるテストだが、結果が既にある | 実行後の状態を確かめるテストに置き換える（historical な結果は変えない） |
| `test_k_confirm_g.py::test_check_protocol_binds_code_and_settings`・`test_k_nd_h.py::test_protocol_mismatch_refused` | 凍結時の raw SHA と、CRLF で checkout した後のファイルの SHA が一致しない | P4 |
- 直すまでの間は、P1 の台帳に「既知」として登録する。

## P4. CRLF・LF によるハッシュの不一致と、KSEL-C の protocol のバイト保持
- **問題**：`core.autocrlf=true` の環境では、checkout の時点で改行が変わる。protocol や凍結に使ったコードの raw SHA-256 が、checkout の方法によって承認記録の値と一致したりしなかったりする。
  - KSEL-C の `protocol.json` は `-text` の指定がない。Git の blob は LF（`4d8d1b3e…`）で、承認記録の値（`7cfc8bb8…`）は Windows の CRLF の checkout での値。LF で checkout すると一致しない。
- **方針（既存のファイルも承認記録も変えない）**：
  1. **照合ツールを 2 通りの SHA に対応させる**：`raw`（作業ツリーのバイト）と `lf`（CRLF→LF に正規化したバイト）の両方を計算する。承認記録の値がどちらかと一致すれば「一致（どちらで一致したかを明記）」とし、どちらとも一致しなければ不一致とする。
     既存の verify 系スクリプトは変えず、新しい共通関数（`tools/research_audit/sha_compat.py` など）を作って、新しい照合とテストから使う。
  2. **KSEL-C 用の説明ファイルを追加する（既存ファイルは変えない）**：protocol ディレクトリの外（例：`expfam/results/mu_x_ksel_confirm_20261206/PROTOCOL_BYTES_NOTE_20261218.md`）に、Git の blob の SHA（LF）、Windows の checkout の SHA（CRLF、承認記録の値）、両者の関係を記録する。
     - `.gitattributes` に `-text` を後から加えると、checkout の結果が変わり、既存の作業ツリーの一致を崩すおそれがある。そのため加えない（またはどう扱うかを研究者が判断する）。
  3. **今後の実験**：protocol・凍結対象のコードのディレクトリには、**凍結の前に** `-text` を指定する（Y-MISSPEC・DENS-M などで既に行っている方法）。
  4. P3 の 2 件（G・H）は、テストの照合を 1. の方式にすれば、凍結時のファイルを変えずに通る見込み。
- **確認**：LF の checkout（`core.autocrlf=false`）と CRLF の checkout の両方で、16 実験の承認記録との照合が「一致」になることを確かめる。

## P5. 兄弟 worktree のパスに依存する解析コード
- **問題**：C_Q 過小選択の解析（YO の部分）、DENS-M の z_twins、R2-K/R3-K の照合などが、`ROOT.parent / "kennkyu-r1r3"` のように兄弟 worktree の NPZ を探す。worktree の名前・場所が変わると再計算できない。
- **方針**：
  - 共通の解決関数（`tools/research_audit/artifact_paths.py`）を作る。探す順序は、①環境変数 `KENNKYU_ARTIFACT_ROOT`、②リポジトリの中の結果ディレクトリ、③兄弟 worktree（今の動作）、④OneDrive のバックアップ（`.../research_backups/formal_model_backup_20261217/data/<worktree>/<path>`）とする。
  - 見つけたファイルは、`MANIFEST.csv` の SHA-256 で照合してから使う。
  - **凍結済みの解析スクリプトは変えない**。新しい解析・再計算のスクリプトだけが、この関数を使う。凍結済みのものを再実行するときは、`README_RESTORE.md` §5 の手順（元の worktree の名前で `D:/tento/` に戻す）を使う。
- **確認**：兄弟 worktree が無い状態で、バックアップだけから C_Q 解析の YO 部分を再計算でき、保存された出力と一致すること。

## P6. CI への pytest の追加
- **依存**：P1、P2（短期の対応）。
- **方針**：
  - `light-checks.yml` に、pytest のジョブを**別ジョブとして**加える（既存の 3 つのジョブは変えない）。
  - テストファイルごとに別プロセスで実行し、JUnit XML を P1 のスクリプトで照合する。`new_failure` が 1 件以上なら失敗にする。
  - 重いテスト（数分かかる `test_dual_expfam.py`・`test_em_budget_nesting.py`・`test_k_confirm_g.py` など）は、最初は `workflow_dispatch` と週 1 回の schedule に分け、PR ごとのジョブは軽いテストに限る。どれを重いとするかは、時間の実測にもとづいて台帳に記録する。
  - Linux の CI では LF で checkout される。そのため P4 の 1. を先に入れないと、raw SHA の照合が CI だけで失敗する。
  - NPZ が必要なテストは、CI では skip ではなく「artifact 不在」として別の区分で報告する（P1 の台帳の種類に加える）。
- **確認**：#211 を merge した後の main で CI が緑になり、わざと壊したブランチで赤になること。

## 推奨する順序
P1 → P2（短期）→ P4（照合関数と KSEL-C の説明ファイル）→ P6 → P3・P2（中期）・P5。
最初の 3 つ（P1・P2 短期・P4）は、研究のファイルに一切触れずに実施できる。

## 補足（2026-12-18、研究者の指示による）
状態：**計画として保存し、まだ実装しない。** 修論の執筆と並行して、研究者が承認した項目から実施する。

### A. LF 正規化後のハッシュ一致と、原本のバイト一致を区別する（P4 の補足）
- 照合の結果を 3 つに分け、**区分の名前を必ず出力する**。単に「一致」とは書かない。
  - `byte_identical`：作業ツリーのバイトそのものの SHA-256 が、承認記録・manifest の値と一致した。
  - `lf_normalized_only`：CRLF→LF に正規化した後にだけ一致した。**原本のバイト一致の証拠にはならない。**
    この区分は、理由を登録した項目（例：KSEL-C の protocol.json。説明ファイルと KI-026 で扱う）だけで許す。登録の無いものは不一致として扱う。
  - `mismatch`：どちらでも一致しない。
- 原本のバイト一致を確かめる方法を別に用意する：Git の blob（`git cat-file blob <commit>:<path>`）と、OneDrive の manifest にある `sha256_source`（実行時の worktree での値）を照合する。
  CI の結果だけで「承認された protocol と同一のバイトである」とは言わない。
- 報告書・CI の要約は、実験ごとに `byte_identical` の件数と `lf_normalized_only` の件数を分けて表示する。

### B. 実行されるべきテストが欠けたとき、CI を成功させない（P1・P6 の補足）
- **期待するテストの台帳**（`tools/test_baseline/expected_tests.csv`）を作る。項目は、テストファイル、収集される nodeid、区分（通常・既知の失敗・artifact が必要）。
  台帳は、研究者が承認した基準の commit で `pytest --collect-only` を実行して作り、更新するときは PR で差分を見せる。
- CI の判定（どれか 1 つでも当てはまれば失敗にする）：
  1. 台帳にある nodeid が、収集されない、または実行されない（`missing`）。**P1 で警告にしていた扱いを、失敗に改める。**
  2. 台帳に無い失敗（`new_failure`）が出た。収集エラーも含む。
  3. 実行されたテストの数が 0、または台帳の件数より少ない。JUnit XML が出力されない、または壊れている。
  4. テストファイルごとの実行のうち、どれかが異常終了した（タイムアウトや強制終了を含む）。
- skip は、台帳で「artifact が必要」とした項目に限って許し、理由を出力する。それ以外の skip は失敗にする。
- 台帳に新しいテストを加えるのは自由にする。台帳からの削除と区分の変更は、理由を書いて PR で行う。
- 確認：テストファイルを 1 つ消したブランチ、収集エラーを起こすブランチ、テストを skip にしたブランチで、CI がそれぞれ失敗することを確かめる。

### C. 凍結 protocol と実験結果は変更しない（全項目の共通条件）
- どの項目も、次のパスの**既存ファイル**を変更・削除・改名しない。
  - `expfam/results/**/protocol*/**`、`expfam/results/**/run/**`、`expfam/results/**/analysis/**`、承認記録（`APPROVAL.txt`・`APPROVED_BY_RESEARCHER.txt`）、逸脱記録、`reports/<日付入りの phase>/**`。
  - 実験の実行・凍結解析に使ったコード（例：`laplace_v2_main_core.py`、各 runner・analyze_*.py）。直すのはテスト側か、新しいモジュールにする。
- 新しいファイル（説明ファイル・台帳・照合スクリプト）の追加はしてよい。
- 守られていることを機械的に確かめる：CI に、PR が上のパスの既存ファイルを変更・削除していないかを、main との差分（`git diff --diff-filter=MDR`）で検査するジョブを加える。
  これは既存の `test_family_selection.py` のガードと同じ考え方で、対象を研究結果のパスに広げたもの。
- `.gitattributes` に、既存の protocol・結果のための `-text` を後から加えない（checkout の結果が変わるため。P4 の 2.）。今後の新しい実験だけ、凍結の前に加える。
