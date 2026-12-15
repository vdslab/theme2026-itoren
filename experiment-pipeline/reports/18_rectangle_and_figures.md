# 18 長方形の広げ方の変更、R=2d の試し、VCC の図、テスト用データの候補（2026-12-15）

## 何をしたか

### 1. 長方形（エッジごとに経路を探す範囲）の最低値 8d をなくした
- 伊藤の質問「長方形の外にエッジがいかなくなることはないってこと？」から、長方形の意味を見直した。
  経路は長方形の外に出られないので、本文の「グリッド上のすべての経路の中で最も速い」は正しくなかった。
- 長方形をなくして（グリッド全体で）解くと、最低値 8d があった論文の設定では、両データで全エッジの経路が
  完全に同じだった（`reports/logs/18/rect_check.log`、`experiments/explore_tools/compare_paths.py`）。
  ただし eurosis の計算時間は約 5 倍になった。
- 最低値をなくす（各辺をエッジの長さだけ広げる）と、経路が変わるのはエッジの 1% 未満（同じログの nomin の行。
  run は `*-fermat-nomin-*`）。伊藤の判断：短いエッジはほとんど同じクラスタの中なので、8d も回り込めるのは
  かえって困る。最低値をなくし、長方形を「迂回の大きさを抑える」手法の一部として書く。
- 調整（airlines だけ）を新しい設定で全 121 組やり直し、同じ組（m=64d, ε=0.3d, R=0.2d）が選ばれた
  （`results/tuning/airlines/fermat-nomin-20261214T200422Z/chosen.json`、ログ `reports/logs/18/tune_nomin.log`）。
- `configs/{airlines,eurosis}/fermat.yaml` と `tune.py` の FERMAT_FIXED を `min_margin_rel: 0.0` にし、
  提案手法を走らせ直して評価・表・図を作り直した（eval: airlines-fa827d992e, eurosis-2de8340400）。
  本文の主張は数値が変わっても全部そのまま成り立つ（`results/eval/SUMMARY.md`）。
- 本文: 手法の節を「各辺をエッジの長さだけ広げた長方形の中で探し、迂回の大きさを抑える」にし、μ と μ0 を消した。
  n_st < 1 の文は、はっきり 1 を下回るのは端点から d 程度の範囲だけだと確かめて、そう書いた。

### 2. 長方形なしでの調整のやり直し（確認用）
- `experiments/explore_tools/tune_fullgrid.py fullgrid`。最初の版は `if __name__ == "__main__"` がなく全試行が失敗した
  （`results/tuning/airlines/fermat-fullgrid-20261214T19333*Z/INVALID.md`）。直した版の結果は `results/tuning/airlines/fermat-fullgrid-20261214T202557Z/chosen.json`（ログ `reports/logs/18/tune_fullgrid.log`）。121 試行すべて ok で、選ばれた組は長方形のときと同じ（rg_rel=64, screen_rel=0.2, eps_rel=0.3）。

### 3. R=2d の試し（論文には載せない）
- `configs/explore/fermat_R2_*.yaml`。Ink Reduction が負（直線よりインクが増える）、凸包の外が大きく増える。
  長方形の縁に張り付く経路が多く、airlines ではグリッド全体の縁にも沿う。
  図 `reports/figures/18_R2_*.png`、評価のログ `reports/logs/18/eval_R2_*.log`。eurosis を見てパラメータは変えていない。

### 4. VCC の図
- 1 本のエッジの例（`make_vcc_figure.py`）→ 5 手法の c(v) の図（`make_vcc_map.py`、拡大は規則で A・B）→
  伊藤の指示で、提案手法だけの c(v) の図（`make_vcc_map_ours.py`）を本文の図 2 にした。
  拡大の枠は c(v) が最大の領域の周り（規則で決める）。

### 5. 表の VCC を平均から通過の総数に（`make_tables.py`）
- 総数 = 全エッジの VCC の和 = 全ノードの c(v) の和。マクロ `\Res...VccTotal` を足した。

### 6. テスト用データの候補（未決定。手法は走らせていない候補が多い）
- Gephi の配布データを調べた（`experiments/explore_tools/datasets/`、図 `reports/figures/18_dataset_candidates_*.png`）。
  eurosis のように「クラスタが多く、その間のエッジも多い」データは見つからなかった。
- diseasome（Goh et al., PNAS 2007）は伊藤の指示で提案手法を試した（`18_diseasome_ours.png`）。エッジが少なく、差が出にくい。
  これを見たので、diseasome をテスト用に使うなら「結果を見てから選んだ」ことになる点に注意。

### 7. 本文の小さな直し
- 「迂回」「窓」などの比喩をやめた、Holm 補正をやめた（本文と make_tables.py の両方。本文に出る p 値は 3 つの中で最大なので値は変わらない。マクロは \Res...VsP...）、
  忠実さの文を消した、膨らみの対照の式を消した、EPB の指摘を原論文の要旨どおりにした、など。

### 論文から膨らみの対照を外し、凸包の外の曲線長の割合だけにした（2026-12-15、伊藤の指示）
- 膨らみの対照は、ノードを見ずに外へ曲げただけの描画で、ほかのバンドリングの論文では使われていない。比較手法の曲線は凸包の外に出ない（Out 0.0%）ので、比較手法については対照と比べる意味がない。
- 本文（要旨・はじめに・指標・結果・考察・おわりに、英日とも）から対照を消し、「レイアウトの外に出た曲線」の段落で凸包の外の曲線長の割合を報告する形にした。
- 計算（evaluate.py の make_bulge_edges など）と `\Res...BulgeVccTotal` のマクロはそのまま残している（eval id を変えないため）。

### 長方形なしの提案手法を論文と同じ評価にかけた（2026-12-15、伊藤の指示）
- `experiments/explore_tools/eval_fullgrid.py` で、論文の評価の 4 手法に `*-fermat-fullgrid-*`（グリッド全体で解いた run）を加えて evaluate.py にかけた。
  出力は `results/explore_eval/<ds>-fullgrid/`（論文の `results/eval/` と latest のポインタには触れていない）。
- 比べた表は `experiments/explore_tools/compare_fullgrid.py`、ログ `reports/logs/18/compare_fullgrid.log`。
- 通過数が長方形ありと同じエッジは eurosis 99.9%、airlines 99.8%。Ink・歪み・曖昧さ・ΣVCC・Out もほぼ同じで、
  各比較手法・直線との比較の向きと有意かどうかは変わらない（airlines の CUBu は長方形なしでも有意でない）。
  論文の主張は長方形の有無で変わらない。

## 判断してほしいこと
- テスト用データを足すか（探す範囲を SNAP/KONECT に広げるか、限界として書くか）。
- PLAN.md（23 行目）は「Bulge control より VCC_ex が小さいこと」を確かめる条件にしている。論文からは外したので PLAN とずれている。PLAN を直すかどうか。
