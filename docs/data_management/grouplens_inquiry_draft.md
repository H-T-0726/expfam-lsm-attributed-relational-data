# GroupLens への問い合わせ文案（未送信。送信するかどうか・送信者・宛先は研究者が決める）

- 宛先の候補：MovieLens の README に記載された連絡先（grouplens-info@umn.edu。送信前に公式 README で確認する）
- 送るときは、リポジトリの URL・氏名・所属を研究者が書き入れる。

---

Subject: MovieLens 100K zip committed to a public research repository — request for guidance

Dear GroupLens team,

I am a master's student at [university], using MovieLens 100K for non-commercial academic research on latent
structure models for attributed relational data (thesis work; the dataset is cited as Harper & Konstan, 2015).

While reviewing our research repository ([repository URL], public on GitHub), I found that the original
ml-100k.zip file and a small CSV excerpt of u.item (movie titles and genres) had been committed to the repository
in the past. I understand that the README states that the data may not be redistributed without separate
permission, and I apologise for this oversight.

We have prepared the following steps:
1. The zip and the u.item excerpt are being removed from the files tracked by the repository, and anyone
   reproducing our work is directed to download the data from the official GroupLens site and verify its hash.
2. Our results files contain only model estimates and aggregate statistics (no individual ratings).

The files remain in the repository's earlier commit history. Could you please advise whether you would like us to
(a) rewrite the repository history to remove them entirely, (b) make the repository private, or (c) whether
removing them from the current version is sufficient? We will follow your guidance.

Thank you for providing the MovieLens datasets to the research community.

Kind regards,
[name]
[affiliation, email]

---

（日本語の要旨）公開リポジトリに ml-100k.zip と u.item の抜粋が過去に追跡されていたことを報告し、現行版からの除外と公式からの取得への切り替えを伝えたうえで、履歴の削除・非公開化が必要かの指示を求める。
