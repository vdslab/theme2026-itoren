# 10 比較手法を新しめの 4 つに入れ替え、VCC-tuned・ユーザ評価・計画の話を論文から外した

- 日付: 2026-12-13
- ブランチ: `feat/new-baselines`（`paper/related-lensing` の上に積んだ）
- 数値は `results/eval/SUMMARY.md` と `reports/tuning_*.md`（自動生成）を見ること

## 伊藤の指示
1. VCC-tuned（参考の行）はいらない
2. ユーザ評価の話は入れない
3. 比較手法は FDEB のような古いものではなく、比較的新しいものにする → CUBu・FFTEB・EPB・S-EPB（AskUserQuestion で選択）
4. 計画からの逸脱は論文に入れない

## 何をしたか
### 比較手法
| 手法 | 実装 | 原論文で確かめたこと |
|---|---|---|
| S-EPB（Wallinger ら, CGF 2023） | `baselines/sepb.py`（新規） | Algorithm 1（貪欲 t-スパナ、ユークリッド長の昇順）、Algorithm 2（スパナ外のエッジを重み \|e\|^ρ で最短路、ユークリッド長が t\|e\| 以下なら束ねる）。実験の値 t=2, ρ=2 |
| CUBu（van der Zwan ら, TVCG 2016） | `baselines/cubu.py`（新規） | Sec. 3.1 の 4 段階。法線へ射影した移流（式 5）、3 反復ごとの取り直し（間隔にゆらぎ）と平滑化（式 6、λ=0.5、L=10）。Sec. 5.1 の推奨値 pR=5%、pN=15、pI=1024、10 px に 1 点 |
| FFTEB（Lhuillier ら, PacificVis 2017） | `baselines/ffteb.py`（新規） | Sec. 3.1–3.3。密度勾配を核の勾配との FFT 畳み込みで求める。Sec. 4.2 の h=R/10、標本間隔 約 3 px、I≈10 |
| EPB（Wallinger ら, TVCG 2022） | `baselines/epb.py`（前のまま） | 前回と同じ |

- 原論文の PDF は、S-EPB が Tampere 大のリポジトリ、CUBu と FFTEB が Telea の著者ページから取得し、本文を読んで確かめた
- 原論文に値が書かれていないもの（CUBu・FFTEB の核の縮小率、FFTEB の移流距離）は調整に含めた
- CUBu の緩和（relaxation）は対話的に使う後処理なので使っていない。S-EPB の 2 連結成分分解は結果を変えない高速化なので省いた
- FDEB・KDEEB・VCC-tuned の config は外した（結果フォルダは残してある）。`baselines/fdeb.py`・`kdeeb.py` も残した（kdeeb.py の関数は CUBu・FFTEB が使う）

### 調整（airlines だけ。基準は各原論文の目的）
- S-EPB: 1 回で決まった（原論文の値 t=2, ρ=2 が選ばれた）
- FFTEB: 2 回目で範囲の内側に収まった
- CUBu: 3 回目で内側に収まった。極端な組（pR=0.15, decay=0.95, iterations 40 と 50）の 2 試行がメモリ不足で失敗（標本点が増えすぎた）。失敗として記録した
- 詳細: `reports/tuning_{sepb,cubu,ffteb}.md`

### 論文（英語版・日本語版）
- 消したもの: VCC-tuned の行・図・文、ユーザ実験の話（限界と今後の課題）、「事前登録」と「計画からの逸脱」の節
- 「計画を固定して変えなかった」「まだ見ていないテストデータ」という主張も消した。逸脱を書かずにこれを残すと事実と違うため。データは「airlines で調整し、eurosis で評価した」とだけ書いた
- 比較手法、結果、考察、要旨、図 1 を新しい 4 手法で書き直した。FFTEB の文献を追加（Crossref で照合）

## 分かったこと
- 両方のデータで、提案手法の VCC_ex は 4 手法すべてより小さい。差は Holm 補正後もすべて有意
- eurosis では直線よりは悪い（有意）。airlines では直線との差は有意でない
- 画像ベース（CUBu・FFTEB）は入り込みが大きい（直線比 eurosis で約 6 倍）

## 問題・注意
- **CUBu と FFTEB は Ink Reduction 最大で調整したため、木のように極端に束ねた描画になった**。原論文の図より強い。比較手法を不利にしたと言われうるので、論文の限界に書いた
- Ink・Ambiguity の値は、比べる手法の組で描画範囲が変わるので、前回と少し違う（提案手法の描画は同じ）
- eurosis で提案手法に下界違反 2 本（前と同じ）

## 判断してほしいこと
- CUBu・FFTEB を Ink 最大のまま使うか、原論文の推奨値（CUBu: pR=5%, pN=15）で走らせた行も載せるか
- PLAN.md 5 節の比較手法の表を、この 4 手法に書き換えること（Claude は変更できない）
