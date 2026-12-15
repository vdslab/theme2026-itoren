# 報告書の一覧

作業ごとに 1 つ。`tuning_*.md` と `results_*.md` は記録から自動生成する（手で編集しない）。
数値は自動生成の報告書と `results/eval/SUMMARY.md` にだけ書き、手書きの報告書には書かない。

| # | 報告書 | 内容 | PR |
|---|---|---|---|
| 01 | [01_baselines_pipeline.md](01_baselines_pipeline.md) | ベースラインをパイプラインから実行できるようにした | #2 |
| 02 | [02_baselines_rebuild.md](02_baselines_rebuild.md) | FDEB・KDEEB を原論文どおりに作り直した | #3 |
| 03 | [03_proposed_code.md](03_proposed_code.md) | 提案手法のコード：作り直し版を捨てて元のコードに切り替えた | #3 |
| 04 | [04_tuning.md](04_tuning.md) | パラメータ調整（eurosis のみ）の手順と結果 | #3 |
| 05 | [05_experiments.md](05_experiments.md) | 本番の実験・評価・論文への反映 | #3 |
| 06 | [06_japanese_version.md](06_japanese_version.md) | 確認用の日本語版の論文を作った | #3 |
| 07 | [07_fermat_criterion_change.md](07_fermat_criterion_change.md) | 提案手法の選ぶ基準を VCC_ex から Ink Reduction に変えた | #3 |
| 08 | [08_swap_dev_test.md](08_swap_dev_test.md) | データの役割を入れ替えた（eurosis = テスト、airlines = 開発）、全手法を airlines で調整し直した | （swap-dev-test の PR） |
| 09 | [09_related_lensing.md](09_related_lensing.md) | 関連研究に重力レンズ効果の段落を足した | （related-lensing の PR） |
| 10 | [10_new_baselines.md](10_new_baselines.md) | 比較手法を CUBu・FFTEB・EPB・S-EPB に入れ替え、VCC-tuned・ユーザ評価・計画の話を論文から外した | （new-baselines の PR） |
| 11 | [11_review_fixes.md](11_review_fixes.md) | 論文レビューの指摘（要旨の誤り、Ink をそろえた比較、曖昧さの取り違え、推奨値の行など）をすべて直した | （review-fixes の PR） |
| 12 | [12_epb_ambiguity.md](12_epb_ambiguity.md) | EPB の曖昧さを著者の実装どおりに実装し（著者の値を再現）、EPB・S-EPB の調整基準をそれに替えた。関連研究に評価手法の段落を足した | （review-fixes の PR） |
| 13 | [13_review2_fixes.md](13_review2_fixes.md) | 二回目のレビューの指摘（循環、位置づけと題名、Ink 比較の言いすぎ、下界違反の診断、CUBu の忠実さ、表の見出しなど）を直した | （review2 の PR） |
| 14 | [14_dedup_edges.md](14_dedup_edges.md) | 両方向に重複して載っていたエッジを 1 本にまとめ、調整・本番・評価・トレードオフ・本文をすべてやり直した | （dedup-edges の PR） |
| 16 | [16_exact_vcc.md](16_exact_vcc.md) | 伊藤のコメントに対応し（惑星のたとえ、迂回の条件、変数の説明、ルーティングの段落とパラメータ表の移動）、通過数を標本化せず正確に数え、ドロネー下界をやめた | （review3 の PR） |
| 17 | [17_official_baselines.md](17_official_baselines.md) | 比較手法を著者の公式の実装（EPB・S-EPB は OSF の Python、CUBu は GitHub の CUDA）に替え、FFTEB を外し、検定を符号検定（順序尺度）にして本文を書き直した | （official-baselines の PR） |
| 18 | [18_rectangle_and_figures.md](18_rectangle_and_figures.md) | 長方形の最低値 8d をなくして走らせ直し（調整し直しても同じ組）、R=2d の試し、VCC の図（提案手法の c(v)）、表の VCC を総数に、テスト用データの候補 | （official-baselines の PR） |
| 19 | [19_tidy_fermat_code.md](19_tidy_fermat_code.md) | fermat_grid_eb.py を論文の手法に要る部分だけにして 1 ファイルで完結させ、出力が整理前と同一であることを確かめた | （official-baselines の PR） |
