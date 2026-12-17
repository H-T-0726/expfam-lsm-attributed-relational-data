# PROGRESS（最終更新 2026-12-16、実行前検査の時点）

## 実験の状態

| 実験 | 状態 | 完了 fit | 未完了 fit | 失敗 fit |
|---|---|---|---|---|
| Y の誤指定（FORMAL-Y-MISSPEC、protocol `28390e52…`） | **BLOCKED_PENDING_APPROVAL**：凍結済み（c2e3519）。`protocol/APPROVAL.txt` がない | 0 | pilot 4 ＋ 本実験 80 | 0 |
| R2-K/R3-K v4（protocol `07ab6998…`） | **BLOCKED_PENDING_APPROVAL**：凍結済み（3b453e9）。`protocol_v4/APPROVAL.txt` がない | 0 | pilot 2 ＋ 本実験 1,600 | 0 |
| R2-K/R3-K v3 | v4 に置き換え（未承認・未実行） | 0 | — | 0 |

- 実験の開始時刻：未開始。経過時間：0。
- 実行中のプロセス：**なし**。検査の時点で python プロセスが 0 であることを確かめた。
- 保存先の状態：
  - `formal_y_misspec_20261216/` には `protocol/` だけがある。
  - `formal_r2k_r3k_20261211/` には `run/` と `pilot_v4/` がない。
  - 既存の結果に書き込む処理は行っていない。

## 実行前検査（2026-12-16）

- worktree `D:/tento/kennkyu-thesis-experiments`。branch `experiment/thesis-v4-ym-20261216`、HEAD は `e37e944`。追跡ファイルに変更なし。
- 凍結済みのコードと付属ファイルが、両方の protocol と一致する（`verify_frozen` の結果は問題 0 件）。manifest SHA も一致する。凍結後にコードの変更はない。
- 環境：
  - Python 3.13.14（`D:/tento/kennkyu/.venv`）
  - i7-8750H（6 コア / 12 スレッド）
  - 空きメモリ 6.3 GB / 15.9 GB
  - 空きディスク：D: 826 GB、C: 26 GB
- **承認ファイル**：
  - 次の 2 つとも存在しない：
    - `expfam/results/formal_y_misspec_20261216/protocol/APPROVAL.txt`
    - `expfam/results/formal_r2k_r3k_20261211/protocol_v4/APPROVAL.txt`
  - worktree 内で 2026-12-15 以降に更新された APPROVAL* は、過去の実験のもの（checkout の時刻）だけだった。
  - 承認ファイルの代理作成はしないので、pilot・execute はどちらも実行していない。

## Laplace 評価器 v2 の実際の挙動（コードを読んで確認。評価器は変更していない）

- **CONVERGED**：PD（Cholesky）、δ² ≤ 1e-16、max|g| ≤ 1e-5 のすべてを満たすときだけ（`trust_region_mode.py` l.182）。
- **PRECISION_FLOOR**：モデル上でこれ以上改善できない、または信頼半径が下限に達したときに、PD かつ δ² ≤ 1e-10 なら返す（l.206、l.251）。
  - このときは **max|g| ≤ grad_inf_cap を検査しない**。
  - 呼び出し元の v2（`laplace_k_criterion_v2.py` l.106–157）も、この後に勾配の上限を検査しない。
  - 一方、凍結された v2 の仕様（docstring l.9–12、`reports/laplace_v2_design_20261202/05_math_and_implementation.md` l.35）は、OK に max|∇Φ| ≤ 1e-5 を求めている。
  - **これは仕様と実装の不一致である（FACT）。**
  - 影響の上限（DERIVED）：PD で δ² ≤ 1e-10 なら、Newton 方向への Φ の改善は約 δ²/2 ≤ 5e-11。そのため C_Lap の値の誤差は cert_tol（1e-6）よりずっと小さい。違いは OK の判定（ラベル）に限られ、評価値の精度には実質的に影響しない。
  - per_fit には start ごとの convergence_type と grad_inf が保存されないため、PRECISION_FLOOR で OK になった件数は事後に数えられない（記録の限界）。
  - v2 の本評価（2026-12-02）では PRECISION_FLOOR は 0 件で、すべて decrement だった（`09_main_results.md` l.26）。
- **Hessian の正定値性**：
  - 停止後に eigh で λ_min > 0 と slogdet の符号 > 0 を確かめる。満たさなければ STATIONARY_NOT_PD。
  - ridge も jitter も使わない。
- **certificate**：純粋な Newton ステップ 1 回の後の |ΔC_Lap| ≤ 1e-6 なら OK、超えると CERTIFICATE_FAIL。
- **time_limit**：start ごとに 600 s。超えると NOT_CONVERGED（max_iter 1000 も同じ扱い）。
  - 既存の技術 pilot（`pilot/smoke.csv`）では、n 300・K 12（nK = 3600）と d 60・K 12 で、C_Lap はすべて OK だった。
  - d 5・K 12（K > d）は NO_OK_START だった。これは d = 5 を除外した理由と整合する。
- **複数の start**：Z_last と Z_mean。
  - OK の start が 1 つ以上あれば、Φ が最大の OK 点を primary とする。
  - 0 なら NO_OK_START。mode が複数あれば flag_multimodal を立てるが、status は変えない。
- **呼び出し元の最終判定**：`run_formal_robust.eval_state` は v2 の status をそのまま使う。
- **候補次元の INCOMPLETE**：解析（`analyze_formal_r2k_r3k.selection`）は、データセットの全候補 × 全初期値で status が OK のときだけ C_Lap で選ぶ。それ以外は incomplete（`clap_not_ok`、`fit_failed`、`criterion_nan`）とし、補完しない。

## 再開の方法（承認ファイルが作られた後）

作業ディレクトリ `D:/tento/kennkyu-thesis-experiments`、python は `D:/tento/kennkyu/.venv/Scripts/python.exe`。

1. `tools/research_audit/run_formal_y_misspec.py pilot` → `execute` → `analyze`
2. `tools/research_audit/run_formal_r2k_r3k_v4.py pilot` → `pilot_v4/` を監査 → `execute` → `analyze`

中断した場合は、同じ `execute` に `--resume` を付けて再開する。
