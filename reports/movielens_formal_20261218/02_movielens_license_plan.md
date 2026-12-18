# MovieLens 100K の再配布問題：現状と対応案（2026-12-18、変更は未実施）

本資料は対応案であり、公開設定・既存データ・Git 履歴は変更していない（今回の承認範囲外）。判断と実行は研究者が行う。

## 1. 利用条件（FACT）
一次資料：公式配布物 `ml-100k.zip` に同梱の `ml-100k/README`「USAGE LICENSE」（手元の zip から直接読んだ）。
- 研究目的なら利用できる。ただし次の条件がある。
  - ミネソタ大学・GroupLens による推奨・保証を表明・示唆しない。
  - 出版物ではデータの利用を明記し、引用する（F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4, Article 19. DOI 10.1145/2827872）。
  - **「The user may not redistribute the data without separate permission.」**（別途の許可なく再配布しない）
  - 商用・収益目的の利用には事前の許可が要る。
- 公式ページ（https://grouplens.org/datasets/movielens/100k/、2026-12-18 に取得）：「Stable benchmark dataset … Released 4/1998」。zip の URL は `https://files.grouplens.org/datasets/movielens/ml-100k.zip`、MD5 ファイル `ml-100k.zip.md5` へのリンクがある。ページ本体には利用条件の記載がない（条件は README にある）。
- `files.grouplens.org` は今回の環境から TLS 証明書エラーで取得できず、**公式 README の Web 版と MD5 ファイルは未確認**。

## 2. 公開リポジトリで追跡されているファイル（FACT、`tracked_movielens_files.csv`）
| 区分 | 件数 | 内容 | 再配布の観点 |
|---|---:|---|---|
| A 生データ | 1 | `expfam/data/ml-100k.zip`（4.9 MB、commit `7c3040f`、2026-04-27 から） | **データそのものの再配布に当たる** |
| B データの一部の写し | 1 | `expfam/data/movielens_pilot/movielens_movies_metadata.csv`（u.item 由来の映画名・ジャンル、commit `b7bf8d4`、2026-06-17） | データの一部の再配布に当たりうる |
| C 観測値の抜粋を含む表 | 6（見出し語による自動判定） | 例：`movielens_colike_top_predicted_pairs.csv`（映画対ごとの観測共評価数）、`movielens_colike_factor_top_movies.csv`（映画ごとの評価数・平均評価） | 少量の派生値。灰色。うち 3 件（ppc_summary、data_summary、provenance）は中身を見ると集計値・ハッシュのみで、自動判定の過検出 |
| D 図 | 66 | 結果の図 | 研究結果。通常は問題にならない |
| E 集計・指標・runinfo | 66 | 結果の表 | 研究結果。通常は問題にならない |

- 169 本のリモートブランチのすべてが `7c3040f` を含む（すべての開いている PR を含む）。
- zip またはメタデータ CSV を参照するコードは 10 本（テストと validator を除く。`expfam/src/prepare_movielens_data.py`、`run_movielens_userdisjoint_validation.py`（今回の実験も経由）ほか）。
- 手元の zip のハッシュ：SHA-256 `50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229`、MD5 `0e33842e24a9c977be4e0107933c0723`（公式 MD5 との照合は未実施）。

## 3. 今回の成果物での扱い（FACT）
- 新しい実験（`expfam/results/movielens_formal_20261218/`）の Git 側には、評価値・共評価数の行列を入れていない。スコア、集計値、モデル出力、映画 ID・題名・ジャンル・年だけ。
- 評価群の値を含む「誤差の大きい映画対」の一覧は、リポジトリの外（`D:/tento/kennkyu_artifacts/movielens_formal_20261218_local/`）にだけ保存する。
- fit の状態（NPZ）にもデータは含めず、モデル出力・マスク・映画 ID・ハッシュのみ。データはローカルの zip から再生成する。

## 4. 対応案（研究者が判断）
### 4.1 今後の Git 追跡から外す（推奨、通常の commit で可能）
1. 作業ブランチで `git rm --cached expfam/data/ml-100k.zip expfam/data/movielens_pilot/movielens_movies_metadata.csv`。手元のファイルは残す。
2. `.gitignore` に `expfam/data/ml-100k.zip`、`expfam/data/ml-100k/`、`expfam/data/movielens_pilot/*.csv` を追加する。
3. C 区分の 3 件（観測値の抜粋）は、集計値に置き換えるか追跡から外すかを決める（過去の記録の扱いなので研究者が判断）。
4. README に「データは同梱しない。公式から取得する」と取得手順を書く。
- 効果：これ以降の版には含まれない。**過去の commit からは引き続き取得できる**（4.4）。

### 4.2 公式配布元からの取得
- `https://files.grouplens.org/datasets/movielens/ml-100k.zip` を `expfam/data/` に置く（手動か、取得スクリプト）。
- 取得スクリプトを作る場合は、ダウンロード後にハッシュを確認し、一致しなければ停止する。zip はリポジトリに入れない。

### 4.3 入力ファイルのハッシュ検証
- 既存の実験の記録に zip の SHA-256 がある（今回の protocol の `data.zip_sha256`、各 runinfo の `zip_sha256`）。期待値を `50d2a982…` に固定し、読み込み関数（`run_movielens_userdisjoint_validation.load_corpus`）の入口で照合する案。
- 公式の MD5（`ml-100k.zip.md5`）とも、取得できる環境で一度照合して記録する。
- 今回の実験は、分割ごとの映画集合・X・学習用 Y のハッシュを protocol に固定しており、データが変われば実行を停止する（STOP_DATA_HASH）。

### 4.4 既存コードへの影響
- これらのコードは、パス `expfam/data/ml-100k.zip` を前提にしている。追跡から外しても、手元に同じ zip があれば動作は変わらない。新しく clone した環境では、取得手順が必要になる。
- `tools/validate_registry_paths.py`（CI）は EXPERIMENT_REGISTRY のパスを検査する。zip を追跡から外すと、registry に書かれた zip のパスが「Git の外のデータ」として扱われるよう、validator の登録（LOCAL_ONLY_ARTIFACT）が要る可能性がある。外す PR で CI を確認する。

### 4.5 過去の Git 履歴
| 案 | 内容 | 長所 | 短所 |
|---|---|---|---|
| ① 履歴は残し、追跡だけ外す | 4.1 のみ | 安全。既存の SHA・PR・記録を壊さない | 過去の commit から zip を取得できる状態が続く |
| ② 履歴の書き換え | `git filter-repo` などで全履歴から zip とメタデータ CSV を除き、force push | 公開リポジトリの現行の履歴からは消える | **全 commit SHA が変わる**（凍結 protocol・runinfo・registry に記録された git head と一致しなくなる）。全 PR・全ブランチ・他の clone の作り直しが必要。fork やキャッシュに残った写しは消せない |
| ③ 公開範囲の変更 | リポジトリを非公開にする | 再配布の状態をすぐ止められる | 公開を前提とした共有に影響 |
| ④ GroupLens に連絡 | 経緯を説明し、許可または指示を求める | 利用条件の正しい手続き | 回答待ちになる |
- 推奨（INTERPRETATION）：まず ① と ④ を行い、②・③ は GroupLens の回答と指導教員の判断を踏まえて決める。② は研究記録の SHA との対応を壊すため、行う場合は旧 SHA と新 SHA の対応表を残す。

### 4.6 既存 PR への影響
- #204、#210、#212〜#217 などすべてのブランチが zip を含む。① は main での 1 commit で済み、各 PR は main を取り込んだ時点で解消する。② を行うと、すべての PR を作り直す必要がある。
- 本実験の PR（MovieLens 本実験）は zip を変更・追加していない。
