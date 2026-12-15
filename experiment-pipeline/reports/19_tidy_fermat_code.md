# 19 fermat_grid_eb.py を論文どおりに整理し、出力が一致することを確かめた

2026-12-15、伊藤の指示（「無駄なコードおおいよね」「論文通りに頼むわ、一致するかもたのむ」）。

## 何をしたか
- `fermat_grid_eb.py` を、論文の手法（paper-folder/sections/method.tex の手順 1〜4）に要る部分だけにした（369 行 → 約 250 行）。
  - 消したもの: 遮蔽なし（ニュートン型）の場、シュバルツシルト由来の ε の既定値、次数に比例する質量（`rg_mode`）、
    近傍まで除外する分岐（`exclusion` / `exclusion_hops`）、長方形の余白の最低値（`min_margin_rel`、18 で 0 にしたもの）、CLI の `main()`、調査用の表示。
  - `gravity_lens_eb.py` / `schwarzschild_eb.py` / `fermat_grid_path.py` から使っていた関数（`load_dataset`、`save_result`、CIC、`layout_scale`、勾配を下る処理）をこのファイルに移し、依存をなくした。
    元のファイルはほかの古いスクリプトが使うので残している。
  - `run_bundling()` のパラメータは既定値を持たない（config に全部書く）。Fast Marching の出発円の半径 1.5 セルと戻る刻み 0.5 セルは定数にした。
  - 浮動小数点の結果が変わらないよう、式の計算の順番（K の掛け算の順など）は前の版のままにしている。
- `experiments/common.py` の `CODE_FILES["fermat_grid"]` を `fermat_grid_eb.py` だけにした。`run.py` と `tune.py` は `fermat_grid_eb` から読み書きの関数を読む。
- 論文用の config（airlines / eurosis の fermat.yaml）と `tune.py` の固定値から、消した引数を外した。

## 確かめたこと
- `experiments/explore_tools/check_refactor.py`（ログ `reports/logs/19/check_refactor.log`）: 整理後のコードの出力が、整理前の論文の run
  （eurosis-fermat-0297914c90、airlines-fermat-7ba74ba5e6）と **ファイルとして同一**（全エッジで点の差 0）。
- `make results eval tables` を通した（ログ `reports/logs/19/pipeline.log`）。コードが変わったので exp_id が変わり、新しい run と評価になった。
  - run: eurosis-fermat-2792d74cd5、airlines-fermat-06bc2ee7f0（edges.json は旧 run と同一）
  - 評価: eurosis-9d0e12c589、airlines-45b03e4886
  - `tables/numbers.tex` で変わったのは提案手法の実行時間（`\Res...FermatTimeSec`）だけ。ほかの値と表はすべて同じ。実行時間の文は本文から消してある。

## 問題
- 消した引数を使う試し用の config（`configs/explore/` の fermat_R2_*、fermat_fullgrid_*、fermat_nomin_*、fermat_diseasome、fermat_quick）と
  `explore_tools/tune_fullgrid.py` は、そのままでは動かない。どれも結果は出し終えたもので、論文には使わない。
- 調整の試行（results/tuning）は前のコードの code_sha で記録されているので、今後 tune.py を回すと過去の試行とは比べられない（tune.py の仕様）。選んだ値（chosen.json）は変わらない。

## 判断してほしいこと
- CLAUDE.md の 7 番「`run_bundling()` の既定値と CLI の既定値は違う」は、CLI をなくしたので当てはまらなくなった。直すかどうか。
