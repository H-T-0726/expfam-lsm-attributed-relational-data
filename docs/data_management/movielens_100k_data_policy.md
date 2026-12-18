# MovieLens 100K の取り扱い（2026-12-19）

## 1. 利用条件（FACT：公式 README `ml-100k-README.txt`、配布 zip に同梱の README と同じ文面）
- 研究目的の利用は可。出版物では本データの利用を明記し、Harper & Konstan (2015), *The MovieLens Datasets: History and Context*, ACM TiiS 5(4) を引用する。
- **別途の許可なく再配布しない**（"The user may not redistribute the data without separate permission."）。
- 商用・収益目的の利用は GroupLens の許可が必要。保証はない。
- 公式：https://files.grouplens.org/datasets/movielens/ml-100k-README.txt

## 2. このブランチの変更
| 対象 | 変更 |
|---|---|
| `expfam/data/ml-100k.zip` | Git の追跡から外す（`git rm --cached`）。手元のファイルは残る |
| `expfam/data/movielens_pilot/movielens_movies_metadata.csv` | 同上（u.item の映画名・ジャンルの写しで、データの一部） |
| `.gitignore` | 上の 2 件、展開先 `expfam/data/ml-100k/`、ダウンロード途中のファイルを追加 |
| `tools/data/fetch_movielens_100k.py` | 公式からの取得（`--download`）とハッシュ照合（既定、通信なし） |

過去の commit には残る（履歴の書き換えは行わない。判断は研究者）。

## 3. 取得と照合の手順
1. 公式 README を読み、利用条件を確認する。
2. `python tools/data/fetch_movielens_100k.py --download`（またはブラウザで https://files.grouplens.org/datasets/movielens/ml-100k.zip を `expfam/data/` に保存）。
3. `python tools/data/fetch_movielens_100k.py` で照合する。期待値：
   - SHA-256 `50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229`
   - MD5 `0e33842e24a9c977be4e0107933c0723`
   - 公式の MD5（https://files.grouplens.org/datasets/movielens/ml-100k.zip.md5）との一致は、この PC では TLS 証明書のエラーで未確認。研究者がブラウザで一度確認する。
4. メタデータ CSV が必要なスクリプトを使うときは `python expfam/src/prepare_movielens_data.py` で作り直し、`--check-metadata` で SHA-256 `dab4b43a…` と照合する（作り直した結果が一致するかは未検証）。
5. 一致しないファイルで実験しない。

ローカルの原本の控え：`D:/tento/research_backups/movielens_data_original_20261219/`（SHA-256 照合済み、Git の外）。

## 4. 影響
- **CI**（`.github/workflows/light-checks.yml`）：構文チェック、validator の self-test、registry のリンク検査だけで、データを読まない。registry に 2 ファイルへのパス参照はない。影響なし。
- **コード**：パスは変えないので、ファイルを取得すれば従来どおり動く。zip を読むもの：`expfam/src/prepare_movielens_data.py`、`run_common_realdata_reconstruction_eval.py`、`run_fixed_real_movielens_colike_interpretation.py`、`tools/overdispersion/diagnose_movielens_overdispersion.py`、`tools/research_audit/run_movielens_attribute_diagnosis.py`、`run_movielens_mixed_x_percolumn.py`、`run_movielens_userdisjoint_validation.py`（これを通じて `movielens_formal_prep.py`・`run_movielens_formal.py` など）。メタデータ CSV を読むもの：`run_fixed_real_movielens_colike_interpretation.py`、`run_movielens_attribute_diagnosis.py`、`run_movielens_mixed_x_percolumn.py`。ファイルがない clone ではこれらが FileNotFoundError で止まる。
- **既存の作業ツリー**：この変更を含む commit を checkout・merge・pull すると、Git はその作業ツリーの 2 ファイルを**削除する**（追跡ファイルの削除として扱われるため）。その後は手順 3 で取得するか、上の控えから戻す。
- **既存の PR**：#214〜#218 などはこの 2 ファイルを変更していないので、内容の競合は起きない。ただし各ブランチには追跡されたまま残るため、各 PR を main に merge しても main からは消えたままになる（削除が優先される）。この PR より前に merge したブランチの checkout では、ファイルは残る。
- **研究記録**：過去の runinfo・protocol は zip の SHA-256 を記録しており、同じファイルを取得すれば再現性は保たれる。
