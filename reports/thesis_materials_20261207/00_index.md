# 論文用の資料（2026-12-07）：目次と、依頼された成果物との対応

- 状態：論文用の資料（案）。詳しい文書の入口。
- branch は `docs/mu-x-thesis-materials-20261207`（実験 branch を merge 済み）。
- 結果の一次資料：`expfam/results/formal_main_20261207/`。実験報告：`reports/formal_main_20261207/01_results.md`（§7 が最終レビューへの対応の追記）。
- 2026-12-07 の最終レビューの指摘（M-2〜M-5）を 01・04・05・06 に反映した。正式モデルの定義は `AGENTS.md` §1・RESEARCH_MASTER §24.1・KNOWN_ISSUES KI-025 を正とする。

| # | 依頼された成果物 | 場所 |
|---|---|---|
| 1 | モデルの完全な仕様 | `01_model_spec_and_prior_work.md` §1 |
| 2 | 先行研究との比較 | `01` §2（文献は Mikawa et al. 2024 だけ。他の文献は研究者が確認する） |
| 3 | E-step・M-step・MCEM・Laplace の導出 | `02_math_derivations.md` |
| 4 | 分布ごとの勾配とヘッセ行列 | `02` |
| 5 | 更新式 | `02` |
| 6 | 条件の一覧 | `03_conditions_and_changes.md` §1 |
| 7 | 結果の表 | `04_integrated_results.md`（表 1〜6）、`reports/formal_main_20261207/01_results.md` |
| 8 | 図（分布、異種の属性、K 選択） | `expfam/results/formal_main_20261207/figures/`（a1・a2・b1・c2） |
| 9 | 自動選択の状況 | `05_status_claims_future.md` §1、`04` テーマ ④ |
| 10 | 実データの結果、または実行しなかった理由 | `05` §2、`reports/formal_main_20261207/00` §2 |
| 11 | 旧実験からの変更点 | `03` §2 |
| 12 | 主張してよいこと・いけないこと | `05` §3・§4 |
| 13 | 今後の実験 | `05` §5 |
| 14 | 指導教員向けの短い報告 | `06_advisor_brief.md` |
| 15 | 詳しい文書 | この目次と 01〜05 |
| 16 | 章立て案の更新 | `07_chapter_outline.md` |
