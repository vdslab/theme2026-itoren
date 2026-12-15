# 13 二回目の論文レビューの指摘への対応

ブランチ: `paper/review2`（`paper/review-fixes` の上）

## 何をしたか・なぜ

二回目のレビューの指摘 A〜I と細かい点を、英語版と日本語版の両方で直した。

| 指摘 | 内容 | 対応 |
|---|---|---|
| A | 指標と手法が同じ考えに立つ（循環）ことに触れていない | 考察の「Metric」段落の冒頭で正直に書いた（$\VCCex$ は調整に使っていない、Ink をそろえた比較、負けた指標も報告、効くかはユーザ実験が必要）。序論で「つながって見える（曖昧さ）」と「上を通って見える（$\VCCex$）」の違いを明確にした |
| B | Ink Reduction が小さいのに「バンドリング」と名乗っている | 「ノードを避けるエッジの経路決定法で、束は通り道の共有から副次的に生じる」と位置づけ直した（要旨・序論）。題名を *Light Paths Around Nodes: Routing and Bundling Edges via Fermat's Principle* に変え、キーワードに edge routing を足した → **要判断** |
| C | Ink をそろえた比較で「どの Ink Reduction でも」は言いすぎ | 「試した設定の中では」に限定し、直線（束ねない極限）はより少ないことを明記（要旨・結果） |
| D | 下界違反 2 本の原因が未診断 | 下記「確かめたこと」。結果の妥当性の段落を書き直し、\Check マクロで数値を入れた。指標の節の「半分で 1% 未満」の記述を、δ/4 での数え直しに替えた |
| E | ベースラインの忠実さ | CUBu 論文の Fig. 5b（US airlines）と、本研究の CUBu（推奨値・調整値）を並べた（`figures/13_cubu_vs_paper_airlines.png`、内部用。著作権のため論文には載せない）。限界に「原論文の図より少なく太い束になり、原因は特定できなかった」と書いた |
| F | 序論の流れ（"We take the opposite view" の前に指標の文がある） | 第 1 段落末の指標の文を消し、曖昧さとの違いの文に替えた |
| G | Luo et al. 2012 "Ambiguity-Free Edge-Bundling" がない | Crossref/doi.org で確認し `luo2012ambiguityfree` を refs.bib に足して、評価の段落で引用 |
| H | eurosis の「強いクラスタ構造」が定量化されていない・出典 TODO | Louvain 法（networkx, seed 0）のモジュラリティを `\Data<D>Modularity` として自動生成し本文に入れた。airlines の出典を FDEB (Holten & van Wijk 2009) とした。eurosis は Gephi のサンプルデータ（伊藤の指摘で判明）。配布ファイル eurosis.gexf.zip のノード 1285・エッジ 7586 が本研究のデータと一致することを確かめ、Gephi の論文（Bastian et al. 2009、Crossref で確認）と配布元の URL を脚注で示した。元の報告書のページ（webatlas.fr）は 404 で、正式な出典は見つからなかった |
| I | 表の見出しに列の定義がない | eurosis の表の見出しに全列の定義を書き、airlines の表は「列は表 2 と同じ」とした |
| 細かい点 | 結論で曖昧さの負けに触れていない／計算時間 TODO | 結論に曖昧さの負けとユーザ実験の必要を足した。`make_tables.py` が run の meta.json から `\Res<D><M>TimeSec`・`Workers` を出すようにし、限界に計算時間を書いた |

## 確かめたこと

- 下界違反（eurosis の提案手法のエッジ 64 と 2451）: 間隔 h では 0 個、h/4・h/16・h/64 では 1 個のセルを通過する。曲線がセルの角を標本点の間でかすめていた。重複ノードはなく、ドロネーは全 1285 頂点を使っている。
- `experiments/check_sampling.py`（新規）で、最新の評価のすべての描画を h/4 で数え直した（`results/eval/sampling_check.json`、`paper-folder/tables/check_numbers.tex`）。
  - h/4 では下界違反はどの手法でも 0。
  - 平均 $\VCCex$ はすべての描画で増える（増加率の範囲は `\Check<D>MinRelChangePct`〜`MaxRelChangePct`）。
  - 提案手法とほかの手法との大小関係は両データで変わらない。airlines では CUBu と FFTEB の順位が入れ替わる。
  - h/2 で 1% 未満という以前の記述は h/2 では正しいが、収束はしていないので本文から外した。
- EPB・S-EPB の曖昧さは、airlines で著者の値（quality_metrics.csv）と 0.01〜0.02 ずれる（直線は一致）。報告書 12 を参照。補足資料に書く。
- ビルド: main.pdf は 6 ページ（6 ページ目は参考文献）、Overfull 0、未定義参照 0。main_ja.pdf は 12 ページ、警告なし。

## 問題・判断してほしいこと

1. 題名と位置づけ（B）。"Routing and Bundling Edges" にした。元の "Edge Bundling via Fermat's Principle" に戻すか、別案にするか。
2. ~~eurosis の出典~~ → Gephi のサンプルデータとして引用した（元の調査の正式な文献は見つからず）。
3. CUBu の見た目が原論文の図と違う（太い幹が少数）。減衰を遅くすると幹はむしろ太くなった（`figures/13_cubu_decay_explore.png`）。原因は特定できていない。
4. 6 ページには収まっているが余裕はほとんどない。共著者・謝辞・補足資料の公開先が入ると溢れる可能性がある（候補: airlines の表を補足資料に回す）。

## 追記: 論文全体の正しさの確認（2026-12-13）

本文の主張を一つずつ、数値（numbers.tex・tradeoff_numbers.tex・sampling_check.json）、実装（fermat_grid_eb.py・evaluate.py・tune.py・baselines/）、引用文献の要旨（OpenAlex）と突き合わせた。

正しかったもの: 結果の節の大小関係・範囲（直線比、Ink、曖昧さの順位、Ink をそろえた比較、膨らみ対照と直線の比較、h/4 での数え直し）、要旨の「約 2 倍」、手法の節（場の式、CIC + FFT、端点の項を引く、n<1 を 1 に戻す、2 セル以内は直線、平滑化）とパラメータ表（両データの config が同一）、CUBu・FFTEB の推奨値と減衰率の記述、データの出典（Gephi の配布ファイルとノード ID・エッジ・座標が完全に一致）、Wallinger 2025・2026 の記述。

直したもの:
1. 序論「上を通って見えるかの確立した指標はない」は言いすぎ（グラフ描画にはノードとエッジの重なりの指標もある）→「その指標や Ink・歪みでは捉えられない」に弱めた。
2. Luo et al. の記述（「焦点の周りで束をほどく」）は要旨で確かめられない → 要旨にある範囲（対話的な局所詳細表示のための曖昧さのないバンドリング）に限った。
3. 調整基準に overshoot < 0.25（曲線が外接矩形から長辺の 25% を超えてはみ出す設定を除く）があるのに本文に書いていなかった → 実験の設定に足した。
4. 「CUBu と FFTEB は対照に勝つ」は eurosis だけで、airlines では負けている → 明記した。
5. 記号 δ を標本化の間隔と曖昧さのホップ数の両方に使っていた → 標本化の間隔を σ に替えた。

未対応（判断待ち）: 両データとも、同じノードの組を結ぶ逆向きのエッジが重複して入っている（eurosis 7586 本中 1124 組、airlines 2101 本中 804 組）。評価では 2 回数えている。
