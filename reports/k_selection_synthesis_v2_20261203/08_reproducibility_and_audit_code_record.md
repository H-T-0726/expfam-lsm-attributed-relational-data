# 再現性の確定：H の監査コードの不一致・OS 間の改行・registry-links・PR 統合準備（2026-12-03）

- 種類：読み取り監査と、既存コードの再実行による再現性の確認。**新しい MCEM・数値実験なし。凍結済みの protocol・manifest・一次成果物は変更していない。** 既存の監査記録（`audit/audit.json`・`audit_r2/audit.json`）も上書きしていない。
- 本書は `04_integration_audit.md` の続き。新しい記録は `expfam/results/k_selection/k_selection_synthesis_v2_20261203/reproducibility/`。

## 1. 実験 H の監査コードの不一致（Phase 1）

### 1.1 2 つの版（FACT）

| | 凍結版 | 凍結後の監査修正版 |
|---|---|---|
| commit | `0cb75ab` で作成、`86bdcdc`（protocol r1.1 の凍結 commit）まで不変 | `c1a3c94`（以後 `cfc01e9` まで不変） |
| git の blob（LF）の SHA-256 | `38da131ffb2b513300e764758c12229cfa765b1fef0e088ecf1ba8b3a94a8034` | `fda1d8903fe71399df36fe8b662bda36e4f637f0d742d5d25b5033fa66a96f77` |
| Windows の作業ツリー（CRLF）の SHA-256 | `b708f310a127d7a528484410c1f980b76cdcf3adc0d55e38e27ac7c6c399ad95` | `ac8dc14b26e6daaa0bf7eebde20d2bfc5412361c4b14562e323e606717bd57db` |
| protocol r1.1 の `code_sha256` との一致（LF に正規化して比較） | **一致**（記録値 `38da131f…`） | **不一致** |

**2 つの版は同一ではない。** 凍結版と修正版を同じものとして扱わない。

### 1.2 変更の内容と、評価値への影響

差分（`git diff 86bdcdc c1a3c94 -- tools/research_audit/audit_k_nd_h_independent.py`）は、`import os` と、次の 1 ブロックの追加だけ（9 行追加、削除なし）：

```python
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
```

- 監査ツールは、C_Q・C_Lap を自分では計算しない。C9 は runner の `run_k_nd_h.real_job`（変更なし）を呼んで fit と評価をやり直し、記録と比べるだけ。C1〜C8 は記録・CSV・NPZ・データの照合で、BLAS を使う計算はデータの再生成（C3）だけ（生成は乱数と行列積で、照合はハッシュの完全一致）。
- 本実験の runner は、各 worker で BLAS のスレッド数を 1 に設定して実行した（`run_summary.json` の environment：OMP / OPENBLAS / MKL = 1）。修正は、**監査の再実行を本実験と同じスレッド設定にそろえるもの**で、runner・評価器・解析・生成器・protocol・一次結果は変えていない。
- したがって、修正は科学的な評価値（C_Q・C_Lap・K̂・正解数）に影響しない。影響するのは、監査の C9 の再実行が本実験とビット単位で一致するかどうかだけ。

### 1.3 どの監査がどのコードで実行されたか

| 監査 | 実行時刻（JST） | 監査コード | 結果 |
|---|---|---|---|
| 1 回目 `audit/audit.json` | 〜08:44:53 | **凍結版**（作業ツリーは `86bdcdc`、このファイルは未編集） | C1〜C8 合格、C9 不合格（5/10 で C_Lap の digest が不一致） |
| 2 回目 `audit_r2/audit.json` | 〜09:03:05 | **修正版**（作業ツリーの `86bdcdc` に未 commit の修正を加えた状態。その内容は 09:04:25 の commit `c1a3c94` と同じ） | C1〜C9 PASS |
| 再現確認（本書）`reproducibility/audit_frozen_code_env1.json` | 2026-12-03 | **凍結版**（`86bdcdc` を checkout した別の worktree で、ファイルは無変更）。実行前にシェルで BLAS のスレッド数 = 1 を設定 | **C1〜C9 PASS**、C9 は 10/10 がビット単位で一致（C_Q・C_Lap の digest・NPZ）。worktree は未変更（`git status` 0 件）、監査コードの LF 正規化 SHA-256 = 記録値 `38da131f…`。run のディレクトリはコピーを使用（元の `main_run` には書き込んでいない）。記録：`reproducibility/audit_frozen_code_env1.json`・`frozen_code_audit_meta.json` |

- 注意：監査の JSON は自分のコードのハッシュを記録していない。2 回目が修正版で実行されたことは、編集（08:55〜08:57 頃）・監査の終了（09:03:05）・commit（09:04:25）の時刻の順序と、その間にこのファイルを編集していないことに基づく。記録から機械的に証明できるのは 1 回目と本書の再現確認だけ。

### 1.4 10 fit のビット一致を確認した環境

- Windows 11（10.0.26300）、Python 3.13.14、numpy 2.3.5、scipy 1.16.3、12 CPU、BLAS のスレッド数 1（OMP・OPENBLAS・MKL）。
- 作業ツリー `D:/tento/kennkyu-H`（head `86bdcdc` ＋ 監査ツールの未 commit の修正）。対象の 10 fit は `random.Random(20261203)` で選んだ同じ 10 件（n = 75・150 の条件。n = 300 は含まれない）。
- 補助の診断（`expfam/results/k_selection/k_nd_sensitivity_H_main_20261203/audit_c9_diagnosis/`）：最初に 1 スレッドを設定した新しいプロセスで 10/10 一致。numpy を先に読み込むと同じ 5 fit で不一致（C_Lap v2 の差は最大 1.0e-11、相対 1.6e-15）。

### 1.5 凍結版を復元した場合と、修正版を実行した場合の違い

| 実行の仕方 | C1〜C8 | C9（10 fit の再実行） |
|---|---|---|
| 凍結版、`--regen` あり、スレッド数を外から設定しない | 合格 | **不合格**：`--regen` のために numpy が先に読み込まれ、runner の `setdefault` が効かず多スレッドになる（1 回目の監査） |
| 凍結版、シェルでスレッド数 = 1 を設定してから実行 | 合格 | **合格**（10/10 ビット一致、本書の再現確認） |
| 修正版（スレッド数をコードの中で設定） | 合格 | 合格（2 回目の監査） |

- 結論：**凍結版の監査コードでも、実行環境を本実験と同じ（BLAS 1 スレッド）にすれば C1〜C9 を再現できる**（上の表の 2 行目で確認）。修正版は、その環境の設定をコードの中で行うようにしたもので、判定の論理は変えていない。
- protocol r1.1 の凍結コードとの照合で見ると、HEAD の監査ツールは凍結版ではない。**H の runner（preflight・run）を HEAD で実行すると、この 1 ファイルの不一致で拒否される。** 凍結時の状態で再実行するには `86bdcdc` を使う。

## 2. OS 間の再現性（Phase 2）

### 2.1 4 つのバイト列の区別

| 対象 | 何か | 改行 |
|---|---|---|
| (a) git の blob | commit に保存されたバイト列 | `reports/`・`tools/`・`expfam/src/` のテキストは LF（`core.autocrlf` による正規化）。`-text` 属性の結果ファイルは保存したままのバイト列 |
| (b) Windows の作業ツリー | checkout されたファイル | `core.autocrlf = true` なので、git が checkout したテキストは CRLF。agent が書いてまだ checkout されていないファイルは LF のまま |
| (c) protocol が記録した SHA-256 の対象 | 凍結時の (b) のバイト列 | protocol ファイル自体：CRLF。r3・G の `code_sha256`：凍結時の (b)（ファイルごとに CRLF と LF が混在。r3 は CRLF 9・LF 4、G は CRLF 20・LF 3）。H の `code_sha256`：CRLF を LF に正規化したバイト列 |
| (d) runner が実行時に検証する対象 | 実行時の (b) のバイト列 | G・r3 の照合（`file_sha`）と protocol の照合：生のバイト列。H の自分のコードの照合（`file_sha_lf`）：LF に正規化 |

### 2.2 新しい checkout での状態（確認済み、`reproducibility/eol_gate_checks.json`）

| worktree | 照合の結果（復元前） |
|---|---|
| `86bdcdc`、LF で checkout（Linux の新規 checkout と同じ） | H：r3 protocol のハッシュ不一致で拒否。protocol r1.1 自体のハッシュも記録と不一致 |
| `6d28475`（G の実行 head）、LF で checkout | G：照合の問題 21 件（r3・G のコードの不一致など）で拒否。protocol G のハッシュも記録と不一致 |
| `86bdcdc`、Windows の既定（CRLF）で checkout | H：`laplace_v2_main_core.py`（r3 では LF で記録）が不一致で拒否 |

**制限事項（記録）：Linux の新しい checkout では、G・H の runner はそのままでは起動できない**（凍結の照合で拒否される）。Windows の新しい checkout でも同様。数値には影響しない（Python はソースの改行を正規化して読む。結果ファイルは `-text` で全環境で同じバイト列）。止まる方向の問題で、誤った結果を出す方向ではない。

### 2.3 元の protocol を変えない再現手順

`tools/research_audit/restore_frozen_eol_20261203.py`：記録されたハッシュ（`FROZEN_SHA256*.txt`、r3・G・H の `code_sha256`、`R3_SHA`、`V1_SHA`）ごとに、現在の内容の LF 形・CRLF 形のどちらが記録値と一致するかを調べ、一致する形を作業ツリーに書く。**内容は変えない。どちらの形も一致しなければ NO_MATCH として止まる。** 既定は dry run。`--apply` は主 checkout と staged の変更がある場合は拒否する。

```
# 1. 使い捨ての worktree（Linux なら autocrlf の設定は不要）
git worktree add --detach ../repro-H 86bdcdc        # G を再現する場合は 6d28475
cd ../repro-H
# 2. 復元（スクリプトは #190 の branch から取得して実行）
python /path/to/restore_frozen_eol_20261203.py --out /tmp/restore.json            # dry run
python /path/to/restore_frozen_eol_20261203.py --apply --out /tmp/restore.json    # 実行
# 3. 照合の確認：H なら run_k_nd_h.check_protocol(protocol) が空リスト、
#    protocol r1.1 の SHA-256 が f2f45b1c… になること
# 4. runner を実行。変更したファイルは commit しない。worktree は使い終わったら削除
```

確認結果（3 つの worktree、`reproducibility/restore_*.json`・`eol_gate_checks.json`）：

| worktree | 復元で変えたファイル | 復元後の照合 |
|---|---|---|
| H `86bdcdc`・LF | 27（CRLF に） | `check_protocol` の問題 0、protocol r1.1 の SHA-256 = 記録値 |
| G `6d28475`・LF | 25（CRLF に） | `check_protocol` の問題 0、protocol G の SHA-256 = 記録値 |
| H `86bdcdc`・CRLF（Windows） | 6（LF に） | `check_protocol` の問題 0 |

- 注意：HEAD（`cfc01e9` 以降）で dry run を行うと、H の監査ツールだけが NO_MATCH になる（内容が凍結版と違うため、改行の復元では一致しない。§1）。H を凍結時の状態で再現するときは `86bdcdc` を使う。

### 2.4 今後の実験で採用するハッシュ・改行の規則（提案。既存の記録には適用しない）

1. 凍結時のハッシュは、**LF に正規化したバイト列**で計算する（H の自分のコードの方式）。protocol ファイル自体のハッシュも同じ。記録に「LF-normalised」と明記する。
2. runner の照合も LF に正規化したバイト列で行う。生のバイト列との照合はしない。
3. `.gitattributes` で、protocol・コード・報告書に `text eol=lf` を指定する（新しい checkout でも全 OS で LF）。結果ファイルは従来どおり `-text`。
4. 監査ツールは、自分のコードの SHA-256・git head・BLAS のスレッド設定を出力の JSON に記録する。
5. スレッド数などの実行環境の設定は、numpy を読み込む前に、すべての入口（runner・監査・解析）で設定する。

## 3. registry-links の最終確認（Phase 3）

| 項目 | 結果 | 根拠 |
|---|---|---|
| 6 件の訂正先が存在する | はい（図 3・4・3・2・6 枚、状態ファイル 8,000 件の manifest。すべて git 管理、その行の実験ディレクトリの下） | `integration_audit/registry_links_audit.json` R2 |
| 既知の 6 件以外の新しいリンク切れを検出する | はい（存在しないパスは TRUE_BROKEN） | 同 R4、本書の追加の試験 |
| 同じ不正なトークンが将来追加された場合 | **例外として扱われ、検出されない**（使い捨ての worktree で registry の末尾に `analysis/fig_*.png` を含む行を追加：そのトークンは KNOWN_NOTATION_DEFECT、同じ行の存在しないパスは TRUE_BROKEN） | `reproducibility/registry_duplicate_token_test.json` |
| 既存の registry は書き換えられていない | はい（#188 の registry の差分は追記 13 行、削除 0） | 同 R5 |

**状態**：「修正済み」ではなく、「既知の表記の不備 6 件を、訂正先が存在する間だけ例外として扱う」状態。

### 3.1 改善案（実装していない。#188 の範囲を変えないため）

- registry は追記のみなので、既存の行の行番号は変わらない。そこで、waiver に**登録時の行番号**を持たせ、その行の出現だけを例外にする。

```python
NotationDefect(source="EXPERIMENT_REGISTRY.md", raw="analysis/fig_*.png",
               correction="expfam/results/k_selection/k_exp2_generalization_20261125/analysis/fig_*.png",
               lines=(557, <訂正表の行>), ...)
# 分類：(source, raw) が一致し、かつ candidate.line ∈ defect.lines のときだけ KNOWN_NOTATION_DEFECT。
#       それ以外の行の同じトークンは通常どおり判定（TRUE_BROKEN）。
```

- self-test に「同じトークンを別の行に書くと TRUE_BROKEN」を追加する。
- 実装する場合は、#188 とは別の小さな PR（`maintenance/`）にし、既存の waiver（今回の 6 件と既存の 1 件）に行番号を付ける。行番号は今の registry から機械的に決まる。

## 4. PR の統合準備（Phase 4）

### 4.1 PR ごとの状態（2026-12-03 時点）

| PR | CI | レビュー | 競合 | 科学的成果物の不変性 | 凍結ファイルの整合性 | マージしてよい条件 | 残る問題 |
|---|---|---|---|---|---|---|---|
| #184 K-exp2 → main | **未実行** | なし（Draft） | なし | 追加のみ（削除 0） | manifest なし（K-exp2 の状態は manifest CSV で管理） | CI を起動し、syntax・self-test が success、registry-links の失敗が既知の 5 件だけ。研究者のレビュー | CI 未実行。既知の不備 5 件 |
| #183 混合 X → #184 | 11-30 の run が failure（古い base） | なし | なし | 追加のみ | manifest なし | base を main に変えた後に CI を起動し直し、同上（既知の 6 件） | CI が古い。既知の不備 6 件 |
| #185 監査・v2 → #183 | **未実行** | なし | なし | 追加のみ | 14 エントリ一致（CRLF 形 2、gz 1） | 同上 | CI 未実行 |
| #186 G → #185 | **未実行** | なし | なし | 追加のみ | 35 一致（CRLF 形 3、gz 1） | 同上 | CI 未実行 |
| #187 統合初版 → #186 | **未実行** | なし | なし | G の 06 報告書の 3 行（依頼による文言の訂正）以外は追加のみ | 53 一致 | 同上 | CI 未実行 |
| #188 registry 修正 → #187 | success | なし | なし | registry は追記のみ。validator の self-test 1 行 | 53 一致 | base が main になった後に CI を起動し直して success | 将来の重複トークン（§3.1） |
| #189 H → #188 | success | なし | なし | 追加のみ（merge commit で #188 を取り込み） | 95 一致（CRLF 形 5、gz 1） | 同上 | H の監査コードの不一致（§1）、Linux での runner の起動（§2） |
| #190 統合改訂版 → #189 | success（最新の push で再実行） | なし | なし | H の報告書への前方訂正の追記、registry の注記の追記（いずれも追記のみ） | 137 一致 | 同上 | なし（文書） |

**CI が未実行・失敗の PR を PASS として扱わない。** このリポジトリには必須のチェックがないので、GitHub の画面では CI がなくてもマージできてしまう。

### 4.2 研究者が行う GitHub 操作

**A. #184〜#187 の CI の起動（1 PR ずつ）**

```
gh pr close 184 && gh pr reopen 184
gh pr view 184 --json state,isDraft,baseRefName,headRefOid --jq '[.state,.isDraft,.baseRefName,.headRefOid]'
#   期待：["OPEN",true,"main","9d12dc4…"]
gh pr checks 184 --watch
```

| PR | 期待する base | 期待する head | 期待する CI |
|---|---|---|---|
| #184 | `main` | `9d12dc4` | syntax・self-test success、registry-links failure（既知の 5 件だけ） |
| #185 | `experiment/mixedx-kexp2-regime-a-20261201` | `177731c` | syntax・self-test success、registry-links failure（既知の 6 件だけ） |
| #186 | `audit/laplace-v2-design-20261202` | `4fc4480` | 同上 |
| #187 | `experiment/k-confirmation-g-design-20261202` | `2e51b68` | 同上 |

- registry-links の失敗の内容の確認：`gh run view <run-id> --log-failed` の `TRUE_BROKEN (n)` の一覧が、`analysis/fig_*.png`・`convergence_sensitivity/analysis/fig_*.png`・`clap_comparison/analysis/fig_*.png`・`mixedx_highk_20261126/analysis/fig_*.png`・`main/states/`（#183 以降は `mixedx_regime_a_20261201/analysis/fig*.png` も）だけであること。それ以外があれば止める。

**B. 下位から順のマージ（今回は実施しない。手順だけ）**

各段階の前に §4.3 のゲートを確認する。マージ方式は **Create a merge commit**（squash・rebase は記録に引用した commit の SHA を main から辿れなくする）。

1. #184：Draft を解除（`gh pr ready 184`）→ ゲート → main へ merge commit。
2. #183：`gh pr edit 183 --base main` → close → reopen で CI を起動し直す（base の変更では CI は動かない）→ ゲート → merge。
3. #185・#186・#187・#188・#189・#190：同じ（base を main に変更 → CI の起動 → ゲート → merge）。#188 が main に入ると、それ以降の registry-links は success になる見込み。
4. マージ後に head の branch を削除すると、GitHub は次の PR の base を自動で変更することがある。その場合も CI の起動し直しは必要。

### 4.3 各段階のゲート

1. 現在の head・現在の base で CI が実行された。
2. syntax・validator-self-test が success。registry-links は success、または既知のトークンだけの failure。
3. `python tools/research_audit/verify_frozen_manifests_20261203.py --refs <head> --out <json>` が PASS（不一致・欠落 0）。
4. 差分のファイル数・削除行が §4.1 と一致。
5. 研究者が差分を確認した。

## 5. 修論資料の最終確認（Phase 5）

`tools/research_audit/check_thesis_material_numbers_20261203.py` → `integration_audit/thesis_material_number_check.json`：**PASS**。`05`・`06` の主要な数値 21 件を一次成果物（G の `summary_by_cell.csv`・`primary.json`、H の `summary.csv`・`k8_k9.csv`、事後の分解、信号の確認）から再計算し、資料中の表記と一致。必須の記述 9 件の存在も確認：

| 確認事項 | 結果 |
|---|---|
| G は確認的実験 | `05` §6〔確認的〕、`06` 原稿の 4 |
| H は探索的実験 | `05` §7〔探索的〕、各 10 データと明記 |
| n・d について一般的な単調性を主張しない | `05` §7「単調性や一般的な優位性は主張しない」、`01` §13.5・§15 |
| n = 300 の尤度の利得の事後分析 | `05` §7〔事後〕の表、`01` §11.3（POST-HOC と明記） |
| Laplace 近似の精度は未検証 | `05` §8、`06` Q2 |
| 大域最大の保証はない | `05` §5・§8 |
| 生成時の K と識別可能な K_0 の違い | `05` §8（本書で追記）、`01` §13.4 |

数式・図表と一次成果物の対応は `07_evidence_map.md`。

## 6. 未解決事項と重要度

| 事項 | 重要度 | 状態 |
|---|---|---|
| #184〜#187 の CI 未実行 | 高（マージの前提） | 研究者の close → reopen が必要 |
| 全 PR のレビュー未完了（Draft） | 高（マージの前提） | 研究者の確認 |
| H の監査コードと凍結コードの不一致 | 中（記録の整合性） | 凍結版でも 1 スレッドの環境で再現できることを確認（§1.5）。HEAD での H の runner は拒否される |
| 新しい checkout での runner の起動 | 中（再現性） | 復元手順で解消できることを確認（§2.3）。既存の記録は変えない |
| registry の重複トークン | 低〜中 | 改善案（§3.1）。未実装 |
| Laplace 近似の精度・一致性 | 研究上の課題 | 未検証・未証明として記載 |
