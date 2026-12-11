# FORMAL DENS / BAL 最終設計（2026-12-12、protocol 凍結済み・研究者の承認待ち・本実験は未実行）

`01_design.md`（設計案）に対する研究者の判断（2026-12-12）を反映した最終設計である。01 の §0〜§10 は当時の記録としてそのまま残す。
研究用の fit は 0 件。承認ファイルはない。

## 0. 研究者の判断（2026-12-12）と反映

| 判断 | 反映 |
|---|---|
| データ共有は案 S | R1 データセットの Z・乱数・データ seed・初期値 seed・MC seed を**意図的に共有**する。**R1 から独立した再現実験ではない**。基準の条件セルは R1A・R1B v2 そのもので、一致するのは同一のデータだからであって、再現の証拠ではない |
| 推奨構成、K_TRUE 3・7・9、Y の中間水準 8、Poisson-X の 8 は残す、BAL に混合属性は入れない | 01 §4.4 のとおり |
| R2-K・R3-K を先に実行する | §8 |
| GitHub Issue と Draft PR を作る（base は #205） | §9 |

以前の「新しい seed は既存実験と分離する」という指示は、新しいデータを意図せず重複して生成しないためのもの（研究者の説明）。今回は対応比較と既存 fit の再利用のため、R1 とのデータ共有を許可された。

## 1. 重複 fit の削減（K = K_TRUE の K 選択 fit を Z 推定に流用）

- **確認したこと（OBSERVED、一次 CSV と NPZ）**：R1A（Z 推定の経路）と R1B v2（K 選択の経路）で、K = K_TRUE の同じジョブを比べた。
  - 経路の違い：K 選択の経路は、10・20 反復目の状態を保存し、fit のあとに C_Lap を評価する。
  - 対象：regime I、P-COR・P-FG・M-COR の 420 対。
  - **CSV**：次の 19 列がすべてビット単位で一致した。
    - データ・seed：data・init・MC seed、x・y の hash、反復数、status
    - 推定結果：rmse_c_mean・rmse_u_mean・rmse_c_last、Q_strict、C_Q、w0、w、μ̂、F の行ノルム、Q の減少回数、max η
  - **NPZ**：420 対すべてで、全配列（Z_samples・Z_est・F・sigma・mu・w0・w・q_after・q_before）が一致した。
  - snapshot の保存と C_Lap の評価は、推定の経過を変えていない。
  - この結果は freeze のときに自動で再計算し、`protocol.json` の `z_k_path_identity` に記録した。テスト（`test_z_path_equals_k_path_at_k_true`、2 反復、pilot データ）でも確かめた。
- **流用する範囲**：K 選択の 5 セル（D002・D005 の X2、Y2 の X8、Y8 の X2、D020 の X0.5）の P-COR では、K = K_TRUE の fit を Z 推定の fit として使い、もう一度は実行しない（`zk_map`、300 fit）。
- **削減後の fit 数**：

| 区分 | fit 数 |
|---|---|
| 新規：Z 推定 | **2,340**（2,640 − 300） |
| 新規：K 選択 | **2,000** |
| **新規の合計** | **4,340**（4,640 から −300） |
| K 選択の fit を Z 推定に流用 | 300 |
| R1A から再利用（Z 推定、D020・X2、5 アーム） | 300 |
| R1B v2 から再利用（K 選択、D020・X2、P-COR） | 400 |
| 解析に使う Z 推定の観測 | 2,940 |
| 解析に使う K 選択の fit | 2,400 |

## 2. 最終の実験条件（`formal_dens_bal_design.py`、protocol に凍結）

- 固定するもの：
  - n = 150、d = 15、Y は Bernoulli
  - K_TRUE は 3・7・9。データは R1 の 10 個を共有する。初期値は 2 つ。
  - 40 反復、L = 10、正式モデル（`fit_formal`）は変更しない。
- Y の条件（母集団の値。独立な台形則で確かめた）：

| 条件 | 決め方 | 密度 | 方向あたりの I_Y（K_TRUE 3 / 7 / 9） |
|---|---|---|---|
| D002・D005・D010・D020・D050 | w = w_K に固定し、w0 で密度を決める | 0.02 / 0.05 / 0.10 / 0.20 / 0.50 | 3.30〜22.8（01 §3.2）。D020 は R1 と同一 |
| M005・M050 | I_Y = 8 になるよう w と w0 を同時に解く | 0.05 / 0.50 | 8 |
| Y2・Y8 | I_Y = 2・8 になるよう w と w0 を同時に解く | 0.20 | 2 / 8（Y8 は DENS-M の密度 0.2 の点も兼ねる） |

- X の水準：λ_X ∈ {0.5, 2, 8}（P）。混合属性（M）は λ_X 2 だけ。
- **Z 推定のセル**：
  - DENS：4 密度 × {P-COR, P-FG, M-COR, M-FG, YO}
  - DENS-M：2 密度 × {P-COR, P-FG, YO}
  - BAL：8 セル × {P-COR, P-FG}、YO は Y2・Y8 だけ
- **K 選択のセル**（P-COR、候補 K は max(1, K_TRUE − 3)〜K_TRUE + 3、10・20・40 反復で評価）：
  - D002-X2、D005-X2、Y2-X8、Y8-X2、D020-X0.5
  - 基準：D020-X2（R1B v2）
- YO の K 選択は行わない。C_Q と C_Lap が、推定していない X の負荷を数えているためである（01 §4.3）。

## 3. 技術 pilot（pilot データのみ。研究データは使っていない）

- **1 回目**（`pilot/smoke.csv`、データ rep 100、40 反復、Store 版の Python）：**14/14 件 OK**。

| 条件 | 内容 | 実行時間 | 結果 |
|---|---|---|---|
| 密度 0.02、K_TRUE 9 | P-COR の K 9・12（K 選択の経路）、YO、M-COR | 326〜648 秒 | すべて OK。C_Lap は 10・20・40 反復のすべてで OK。孤立ノード 47 |
| 密度 0.02、K_TRUE 3 | YO | 299 秒 | OK |
| 密度 0.5、K_TRUE 9 | P-COR の K 12、YO | 552 秒 / 363 秒 | OK。C_Lap OK |
| DENS-M の密度 0.05、K_TRUE 9 | P-COR、YO | 381 秒 / 301 秒 | OK |
| X 8・Y 2、K_TRUE 7 | K 10 | 387 秒 | OK。C_Lap OK |
| X 8・Y 2、K_TRUE 9 | K 9・12、P-FG | 260〜430 秒 | OK。C_Lap OK |
| Y 2・X 2、K_TRUE 9 | YO | 230 秒 | OK |

  - 全件で、M-step の Q 減少・retry・replacement・NaN はいずれも 0。
  - Store 版の Python には psutil が入っておらず、ピークメモリは記録されなかった。numpy 2.3.5・scipy 1.16.3・Python 3.13.14 は venv と同じなので、推定値には影響しない。
- **2 回目（補足）**（`pilot_extreme/smoke.csv`、venv）：
  - 実施した理由：rep 100 では、λ_X 8・K_TRUE 9 の Poisson X の最大値が 62 だった。研究データでは最大 362（K_TRUE 9）・247（K_TRUE 7）になる。
  - データの選び方：実行前に規則を固定した。pilot の rep 100〜199 から、最大 count が最も大きい rep を選んだ（K_TRUE 9 は rep 107 で最大 **372**、K_TRUE 7 は rep 140 で **273**）。
  - 結果：**7/7 件 OK**。
    - X8 の K 6・9・12（K_TRUE 9）と K 7・10（K_TRUE 7）で、C_Lap は 10・20・40 反復のすべてで OK。
    - Q 減少・retry・NaN は 0。
    - **ピークメモリは 1 worker あたり 674 MB**（8 並列で約 5.4 GB）。
  - 注意（技術的な異常ではない）：極端な count に P-FG（全 Gaussian と誤指定）を当てはめると、max η_X が 371、max η_Y が 89 になった。誤指定のもとで起きる挙動として記録する。
- **判定**：推定器に重大な問題は見つからなかった。**情報量 8 は維持する**。（X, Y）＝（4, 2）と（2, 4）のような代替案は必要ない。
  - pilot は各条件 1 データだけである。本実験で C_Lap が計算できなかった場合は、R2-K・R3-K v2 と同じく incomplete として数え、補完しない。
- **観察**（pilot データ。結果ではない）：密度 0.02 の YO では、w0 と w の推定値が真値から離れた（K_TRUE 9 で w0 −7.20 対 −9.09、w 0.89 対 1.31）。40 反復の時点の値であり、収束とは言わない。

## 4. 解析での注意（protocol の `analysis_plan`・`limits` に凍結）

- **主指標**：全ノードの整列後 RMSE(Z)。
- **副指標**：孤立ノードと非孤立ノード、および最大連結成分のノードに限った RMSE。主指標と同じ整列を使い、ノードごとの二乗誤差を分けて計算する（`node_errors`。テストで、全体と一致することを確かめた）。
- **孤立ノード**：正の辺が観測されていないだけで、関係の情報が全くないわけではない。観測された n − 1 個の非辺も尤度に寄与する（A''_Y > 0）。
- **DENS-M**：平均の Y 情報量をそろえているが、w と w0 も一緒に変わる。そのため「平均の I_Y が同じときの差」と書き、**密度だけの純粋な因果効果とは書かない**。
- **予測 RMSE**：条件付き Fisher 情報量から計算した近似的な参考値であり、**厳密な下限とは書かない**。予測と観測が合っても、機構の証拠とはしない。
- **K 選択**：R2-K・R3-K v2 の規則をそのまま使う。
  - incomplete を理由別に数え、予定データ全体に対する成功率を出し、分母と Wilson CI を付ける。
  - 比較は、選択できたデータの中でと、予定データ全体での 2 通り。
  - 過小選択が減っても incomplete が増えていれば、改善とは判定しない。
  - 10・20・40 反復で選択が変わるかを見る。
- **統計**：単位はデータセット。2 初期値は平均する。すべて記述的に扱い、同等性は主張しない。40 反復での打ち切りで、収束とは言わない。C_Q は Schwarz BIC ではない。

### 4.1 DENS-M の K 選択が足りない点（追加の費用と必要性。今回は追加しない）

- 今の K 選択の条件では、密度の効果と平均 I_Y の効果を分けられない。
  - D002・D005 は w を固定しているので、密度と I_Y が一緒に動く。
  - 平均 I_Y 8 の条件は、密度 0.2 の Y8-X2 しかない。
- **最小の追加**：M005-X2 の P-COR の K 選択（K_TRUE 3・7・9）。
  - 新規 **400 fit**、約 40 CPU 時間、**実時間で約 5 時間**、NPZ 約 0.08 GB。
  - これで「平均 I_Y 8 での密度 0.05 と 0.2」を対応ありで比べられる。K = K_TRUE の fit は、既にある M005 の P-COR の Z 推定の fit にあたる。その分も K 選択の経路で実行し、Z 推定には流用する。
- **M050 も加える場合**：さらに 400 fit、約 5 時間。
- 必要性：「疎になると過小選択が増える」が見られたときに、それが密度によるのか情報量によるのかを分けるには必要である。
- **今回は追加していない**（無断で規模を広げない）。追加する場合は、本実験の前に protocol を改訂するか、別の protocol にする必要がある。

## 5. protocol と manifest

- **protocol SHA-256：`868ae12d882b9778919bd5985089800166e7f0ecac42fbd3fd9f0600430d2fa7`**
- 場所：`expfam/results/formal_dens_bal_20261212/protocol/`。`.gitattributes` で `-text` にしてある。
  - 付属ファイル：manifest.csv、reuse_map.csv（1,000 行）、preflight.json（600 データ）、information_pre_fit.csv（600 行）
- freeze 時の状態：git head `cc28c12`、対象コードと解析コードに未 commit の変更なし。
- manifest：新規 4,340 fit（Z 推定 2,340・K 選択 2,000）、SHA `e7bc70ca5a7061fb…`。
- freeze で自動的に確かめたこと（すべて一致・合格）：
  - 基準データ 30 個の X・Y の hash が、R1A・R1B v2 の preflight と一致（P と M）。
  - 推定器コードが、R1A・R1B v2 の凍結時と、改行コードの違いを除いて同一。
  - 再利用する fit（R1A 300・R1B v2 400）がすべて OK で、40 反復。
  - R1A・R1B v2 の per_fit.csv が、LF に正規化した SHA で報告値と一致し、結果 commit の blob と元の実行ディレクトリの両方と、全行・全列・全セルで一致。
  - Z/K の経路が同一（§1）。
  - preflight で、非有限値・定数列・非対称な Y・count の異常がない。
- execute と解析は、開始前に次を protocol と照合し、違っていれば拒否する（R2-K v2 の `verify_frozen` を使う）：コード、解析コード、付属ファイル、再利用する一次資料。
- 停止・再開・NPZ の確定順・隔離・失敗の累積判定は、R2-K・R3-K v2 の `run_session` をそのまま使う。
- 承認ファイルがない状態で execute を試し、拒否されることを確認した。run ディレクトリは作られていない。

## 6. 実行時間と容量（DERIVED）

- 見積もり方：manifest の fit ごとに、R1A・R1B v2 で実測した runtime の中央値（アーム × K、8 並列）を足し合わせた。
- 結果：**約 403 CPU 時間、実時間で約 53 時間**。
  - pilot の実行時間は基準の 0.74〜1.17 倍（中央値 1.02 倍）だった。最大の倍率を当てはめると約 62 時間。範囲は 45〜80 時間とする。
- 容量：NPZ 約 0.58 GB（Z 推定 0.067 MB/fit、K 選択 0.21 MB/fit）。ピークメモリは 1 worker あたり 674 MB。
- **注意**：R2-K・R3-K（約 41 時間）を先に実行するので、合わせて約 4 日になる。同時には実行しない（CPU を共有するため）。

## 7. 実行環境

- protocol の確認と execute には、**venv の Python**（`D:\tento\kennkyu\.venv\Scripts\python.exe`、Python 3.13.14、psutil あり）を使う。
- 1 回目の pilot は Store 版の Python で実行したため、ピークメモリが記録されなかった。数値計算のライブラリの版は同じである。
- R2-K・R3-K の execute も同じ venv で実行することを勧める。

## 8. 研究者による承認と実行の手順

1. R2-K・R3-K protocol v2（SHA `2c1e36d0…`）を承認して実行する。§6 の注意どおり、先に済ませる。
2. 本設計書と `protocol.json` を確認する。
3. 研究者ご自身が承認ファイルを作り、実行する（PowerShell）。

```powershell
Set-Location D:\tento\kennkyu-dbal
(Get-FileHash expfam\results\formal_dens_bal_20261212\protocol\protocol.json -Algorithm SHA256).Hash   # 868AE12D…2FA7 であることを確認
@("protocol sha256: 868ae12d882b9778919bd5985089800166e7f0ecac42fbd3fd9f0600430d2fa7", "APPROVED-BY-RESEARCHER", "approved: $(Get-Date -Format s)") | Out-File -FilePath expfam\results\formal_dens_bal_20261212\protocol\APPROVAL.txt -Encoding utf8 -NoClobber
D:\tento\kennkyu\.venv\Scripts\python.exe tools\research_audit\run_formal_dens_bal.py execute
```

- 中断したときは、最後の行に `--resume` を付けて再開する。
- 実行後は、`analyze_formal_dens_bal.py`（凍結済み）で解析し、報告を書いてから registry に追記する。

## 9. GitHub での管理

- ブランチ：`experiment/formal-density-balance-design-20261212`（#205 の head `910c856` から分けた）。
- Draft PR の base は #205 のブランチ。merge の順は #201 → #202 → #203 → #205 → 本 PR。merge は研究者が行う。
- 進み具合は GitHub Issue で管理する（実装・pilot・凍結・承認・実行・解析）。
- NPZ は git の外に置かれ、外部バックアップはない。
