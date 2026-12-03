# K 選択研究：統合レポート改訂版（G・H まで、2026-12-03）

| ファイル | 内容 |
|---|---|
| `01_K_selection_synthesis_v2.md` | 統合レポート改訂版（15 節＋付録 A〜C）。初版 `reports/k_selection_synthesis_20261203/` に実験 H・事後の分解・H の最終監査を加えたもの。初版は変更していない |
| `02_advisor_explanation_v2.md` | 指導教員への説明（12 の問いに、事実・仮説・未検証を区別して答える） |
| `03_thesis_positioning_and_next_steps.md` | 位置づけ A / B の比較、Laplace 近似の精度の最小限の確認案（実行しない）、次の判断 |
| `04_integration_audit.md` | GitHub 統合の最終監査：PR スタック・CI・マージ計画、凍結ファイルのハッシュと改行コード、registry-links の監査 |
| `05_thesis_materials.md` | 修論向け資料（案 B）：数式・パラメータ数・C_Q と C_Lap・v2・G・H・限界・元論文との比較・新規性・図表の構成案 |
| `06_advisor_talk_and_QA.md` | 指導教員への説明原稿（約 4 分）と想定質問 14 |
| `07_evidence_map.md` | 数式・数値・図表と一次成果物の対応表 |
| `08_reproducibility_and_audit_code_record.md` | 再現性の確定：H の監査コードの凍結版と修正版（凍結版でも 1 スレッドで C1〜C9 PASS を確認）、OS 間の改行と凍結ハッシュの復元手順、registry の重複トークン、PR ごとの状態と研究者の操作 |
| `09_integration_pr_plan.md` | main への統合用 PR #191 の事前確認・CI・統合方法 A / B の比較（推奨 B）・手順 |

- 新しい MCEM・fit・評価は実行していない。数値はすべて commit 済みの一次成果物から取った。
- 生成物：`expfam/results/k_selection/k_selection_synthesis_v2_20261203/`（`g_h_figures/`・`posthoc/`・`signal_check/`、`SHA256SUMS`）。
- スクリプト：`tools/research_audit/k_selection_synthesis_v2_figs_20261203.py`（G・H の比較図表と選択の再計算）、`k_selection_posthoc_logdet_20261203.py`（K = 8 → 9 の事後の分解）、`k_nd_h_signal_check_20261203.py`（H の信号の規格化の確認）。

## 1. 再生成

```
python tools/research_audit/k_nd_h_signal_check_20261203.py --protocol reports/k_nd_sensitivity_H_20261203/protocol_H_FROZEN_r1.1.json --out expfam/results/k_selection/k_selection_synthesis_v2_20261203/signal_check
python tools/research_audit/k_selection_synthesis_v2_figs_20261203.py --out expfam/results/k_selection/k_selection_synthesis_v2_20261203/g_h_figures
python tools/research_audit/k_selection_posthoc_logdet_20261203.py --out expfam/results/k_selection/k_selection_synthesis_v2_20261203/posthoc/logdet_k8_k9.csv
```

`signal_check/h_signal_summary.json` の `protocol_sha256` は、読み込んだ protocol ファイルのバイト列の SHA-256（Windows の CRLF の作業ツリーでは `f2f45b1c…`、LF の checkout では `b5d2c551…`。`01` 付録 C.1）。

## 2. GitHub の PR とスタック（2026-12-03 01:00 UTC 時点。最新の監査と下位からのマージ計画は `04_integration_audit.md`）

```
main ← #184 (K-exp2) ← #183 (混合 X) ← #185 (監査・v2) ← #186 (G) ← #187 (統合) ← #188 (registry 修正) ← #189 (H) ← 本 PR (統合改訂版)
```

| PR | CI | 備考 |
|---|---|---|
| #183 | 11-30 の run：registry-links が既存の 6 件で failure | head は 11-30 から変わっていない |
| #184〜#187 | **未実行**（GitHub の障害中に作成され、イベントが失われた。障害は 12-02 20:51 UTC に解消） | 再起動には PR の close → reopen、または新しい commit の push が必要。agent による close / reopen は権限の設定で拒否されたので実行していない |
| #188 | success（3 回） | registry-links の前方訂正 |
| #189 | success（#188 を merge commit で取り込んだ後の head `76fd8a7`） | base を #188 の branch に変更。取り込み前の head `c1a3c94` の run は registry-links が既存の 6 件で failure |

### 2.1 #184〜#187 の CI を起動する方法（研究者が実行）

- 4 つの PR にはレビュー・コメントがない（0 件）。close → reopen は git の内容を変えず、Draft・base も保たれる。通知は PR の購読者（本人）に届く。
- 実行例：`gh pr close 184 && gh pr reopen 184`（185・186・187 も同様）。
- 予想：syntax・validator-self-test は success、**registry-links は既存の 6 件で failure**（#188 の修正がまだ base に入っていないため）。これは既知の問題で、#188 が各 branch に入ると解消する。

### 2.2 registry-links の扱い（再確認）

- **リンクそのものは修正していない。** K-exp2 の registry の 6 か所は、相対パスの誤った表記のまま残っている（registry は追記のみで、既存行を書き換えられないため）。
- #188 は、(1) registry の末尾に正しいパスを示す前方訂正の表を追記し、(2) validator の既存の仕組み `KNOWN_NOTATION_DEFECTS` に (文書, 元の表記) の完全一致で 6 件を登録した。validator は**訂正先が実在する間だけ**これらを非ブロッキングとする。
- `main/states/`（K-exp2 の状態ファイル、git 外）は、訂正先を SHA-256 の manifest にした。状態ファイルが repo にあるとは主張しない。
- この方式は、追記のみの規約のもとで取れる唯一の方法で、妥当と判断した。ただし「既知の不備として扱っている」のであって、「リンクが直った」のではない。

### 2.3 マージ順の選択肢（研究者の判断。agent はマージしない）

- (a) **上から順に base へ取り込む**：本 PR → #189 → #188 → #187 → … → #184 → main。registry 修正が下の branch へ順に入るので、最後の #184 の CI で registry-links も通る。
- (b) **下から順に main へ**：#184 → #183 → … 。各 PR の registry-links は #188 が入るまで failure のまま（既知の 6 件）なので、failure を承知でマージすることになる。
- どちらの場合も、凍結済みの成果物は全 head で SHA-256 を照合済み（不一致 0、`01` 付録 C.1）。
