# 04 単体テストの設計、実装計画、計算資源、Issue・PR との関係

- 種類：PLANNING。ここに書いたテスト・実装・評価はどれも実行していない。

## 1. 独立した小規模テスト（実装の前に固定、v1 の失敗状態は使わない）

v2 の最適化部分は、(f, ∇f, ∇²f) を受け取る一般の関数として作り、モデルと切り離して検証できるようにする。

| ID | 対象 | 内容 | 合格条件 |
|---|---|---|---|
| T1 | 凹の 2 次関数 | f = −½(z − μ)ᵀA(z − μ)、A は条件数 10⁶ まで | 1〜2 反復で z = μ、δ² ≤ ε_δ |
| T2 | 鞍点からの脱出 | f(x, y) = −x² + y² − y⁴（原点は鞍点、極大は y = ±1/√2）。開始点を**ちょうど原点**にする | v2 は極大に着き λ_min > 0。比較として、v1 と同じ手順は原点で HESSIAN_NOT_PD になることを確認 |
| T3 | 負の曲率の領域からの上昇 | T2 を高次元に埋め込み、条件の悪い方向を加える | v2 は 1,000 回以内に OK。反復数を記録 |
| T4 | 精度の限界 | T1 に定数 −10⁴ を加える（Φ の大きさを実データに合わせる） | 停滞せずに Newton decrement で OK になる（v1 の判定では NOT_STATIONARY になることも確認） |
| T5 | ほぼ平らな方向 | 最小固有値 10⁻⁸ の 2 次関数 | OK または STATIONARY_NOT_PD の扱いが規則どおり。WEAK_CURVATURE の印 |
| T6 | 対称な 2 峰 | f = −(x² − 1)² − y²、開始点を (±0.5, 0) | 2 つの峰を異なる峰と判定、ln Σ exp が ln 2 だけ大きい |
| T7 | Laplace が厳密になるモデル | Gaussian-X のみが Z に依存する設定（w = 0）では Φ は Z の 2 次式なので、Laplace 近似は厳密。観測データの対数尤度は Σ_i ln N(x_i; 0, FFᵀ + Σ) + (Y の Z によらない項) | v2 の ℓ_Lap が閉形式と相対誤差 10⁻¹⁰ 以内 |
| T8 | 勾配・Hessian | 既存の有限差分テスト（Bernoulli・Poisson・Gaussian-X、混合 X）を v2 経由でも実行 | 既存と同じ許容 |
| T9 | v1 の回帰 | v1 のモジュールの SHA-256 が変わらない。既存の v1 テスト（`test_k_exp2_clap_comparison.py` など）が全合格 | 全合格 |
| T10 | 決定性 | 同じ入力で 2 回、worker 数 1 と 6 | ビット単位で一致 |
| T11 | 極小の数値積分（参考） | n = 2、K = 1 で格子求積と Laplace を比較 | **評価器の正しさの確認に限る**。近似精度の主張には使わない |

## 2. 実装計画

| 段階 | 内容 | 成果物 |
|---|---|---|
| I-1 | 一般の信頼領域 Newton（Moré–Sorensen、hard case）と停留判定・証明書 | `expfam/src/experimental/trust_region_mode.py` |
| I-2 | v2 の評価器（v1 の Φ・勾配・Hessian を import して使う。開始点集合・峰の判定・印） | `expfam/src/experimental/laplace_k_criterion_v2.py` |
| I-3 | T1〜T11 | `tools/research_audit/test_laplace_v2.py` |
| I-4 | runner（入力・コードの SHA-256 照合、新しい出力先、再開、メモリ監視）と事前の解析スクリプト（偽データでテスト） | `tools/research_audit/run_laplace_v2_reeval.py`、`analyze_laplace_v2_reeval.py` |
| I-5 | 技術 pilot（100 状態、選択は計算しない） | `.../laplace_v2_reeval_<日付>/pilot/` |
| I-6 | protocol の凍結（数値の確定、SHA-256、git head） | `protocol.json` |
| I-7 | 本評価（Human Gate） | `.../run/` |
| I-8 | 事前登録した解析と、runner を import しない独立集計 | `.../analysis/`、`independent_tally/` |

- 各段階で commit する。I-6 の前に本評価のデータに触れない。

## 3. 計算資源の見積もり（実測値に基づく）

| 項目 | 実測 | 出典 |
|---|---|---|
| v1 の OK 評価の時間 | 中央値 0.32 s、平均 0.76 s（K = 10 で平均 2.8 s）。6,543 評価の合計 5,003 CPU 秒 | `clap_comparison/run/evaluations.csv` |
| v1 の失敗評価の時間 | 負の曲率の未収束 約 29 s、正定値停滞 約 13 s（200 反復） | 12-01 監査 Part B |
| 1 スレッドの線形代数（nK = 1,500） | eigh 0.61 s、eigvalsh 0.24 s、Cholesky 0.05 s | 本日の計測 |

見積もり：

- OK になる評価（約 7,700）：v1 とほぼ同じ反復数で、Cholesky の経路に加え、最後に eigh（v1 は eigvalsh）と証明書の 1 ステップ、NONQUADRATIC の診断（Φ を 2 回）。**v1 の約 1.5 倍**として 7,800 × 0.76 × 1.5 ≈ 8,900 CPU 秒。開始点 2 つで約 17,800 CPU 秒。
- 失敗だった評価（約 70 × 開始点 2）：信頼領域の 1 反復は eigh を含めて約 1 s（nK = 1,500）。100 反復で収束すると仮定して約 14,000 CPU 秒。上限（1,000 回・600 s）に達するものが多ければ最大 84,000 CPU 秒。
- **合計の目安：9〜10 CPU 時間（6 worker で 1.5〜2 時間）。上限に多く達した場合の最悪は 6 worker で約 5 時間。**
- メモリ：nK = 1,500 の Hessian と固有ベクトルで 1 評価あたり約 60 MB。6 worker で 1 GB 未満。
- 実装とテスト：I-1〜I-4 で 1〜2 日。pilot 約 10 分。

## 4. GitHub の既存 Issue・PR との関係

| Issue / PR | 関係 |
|---|---|
| #71（Phase 9 の親）・Z9-U8 | 「joint-mode solver の NOT_STATIONARY を評価の定義としてどう扱うか」。本計画はこの未解決事項に答える |
| #102（9O）・#108（9R） | 正定値の near-threshold NOT_STATIONARY を特徴づけ、「許容値を事後に緩めるのは評価器の定義の変更」とした。本計画は**事前登録した新しい評価器**として行い、v1 の結果は置き換えない |
| #92（9J）・PR #160 | Laplace 近似の誤差（重点サンプリングが退化）。v2 はこれに答えない |
| PR #183 と K-exp2 のブランチ | 評価対象の状態と CSV がある。未マージ |
| PR #180 の C04 | Laplace 近似の精度。v2 とは別の問い |
| 2026-12-01 監査（`audit/k-selection-completion-audit-20261201`、`4c81c05`） | 本計画の直接の前段。本書の `01` で訂正した |

- **新しい Issue は作っていない。** 本評価を承認する場合、v2 専用の Issue を 1 つ作るか、#71 の下に置くかを研究者が決める（`AGENTS.md`：類似の Issue を増やさない）。

## 5. 研究者が判断する事項

1. `03` §12 の D-1〜D-7（特に D-1：主要な値を開始点集合の ℓ_Lap 最大にするか、Z_last にするか）。
2. 実装（I-1〜I-4）を始めてよいか。
3. 技術 pilot（I-5）の実行。
4. 凍結後の本評価（I-7）の実行。
5. v2 の結果の位置づけ：v1 を公式のまま残し、v2 を並べて報告する（推奨）か。
6. Issue を作るか。このブランチを push して Draft PR にするか。
