# 論文フォルダのルール（VisNotes / PacificVis 2027 短論文）

- このフォルダは原稿だけを置く。実験コードと結果はコードのリポジトリ（--add-dir で渡す）にある
- 形式: VGTC テンプレート、参考文献込みで 6 ページ以内。`latexmk -pdf main.tex` が通る状態を保つ
- `tables/` はコードのリポジトリの `make tables` が自動生成する。手で編集しない
- 本文に数値を手で書かない。`\input{tables/numbers.tex}` のマクロ（例 `\ResEurosisFermatVccEx`）を使う
- 引用は DBLP などから取得した実在の BibTeX だけを `refs.bib` に入れる。存在を確認できない文献は書かない
- 主張は `experiments/PLAN.md`（コードのリポジトリ）の範囲を超えない。主指標で負けた結果も書く
- 手法の説明は実装（fermat_grid_eb.py）と食い違わないこと
- 謝辞に、執筆と実験に AI（Claude）を使ったことを書く
- `main_ja.tex` と `sections_ja/` は伊藤の確認用の日本語版（提出しない）。英語版の本文を変えたら、同じ節の日本語版も合わせて直す
