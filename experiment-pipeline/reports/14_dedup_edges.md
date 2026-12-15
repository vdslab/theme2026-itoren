# 14 重複エッジを除いて全部やり直した

ブランチ: `exp/dedup-edges`（`paper/review2` の上）

## 何をしたか・なぜ

airlines と eurosis のデータには、同じノードの組が向きを変えて 2 回入っていた（A→B と B→A）。
描画では同じ線が 2 本重なるだけだが、Ink Reduction、曖昧さ、$\VCCex$ の平均、エッジ単位の検定のどれにも、重複したエッジが 2 回数えられていた。
伊藤の指示（「重複をなくして全部やり直して」）で、重複を除いてから、調整・本番・評価・表・図・トレードオフ・標本化の確認をすべてやり直した。

1. `experiments/dedup_edges.py`（新規）
   - 元のファイルを一度だけ `airlines_directed.json` と `eurosis_directed.json` に退避する。
   - 毎回その退避ファイルから作り直す。
   - 順序を無視したノードの組ごとに、最初に出てきたエッジだけを残す。自己ループは捨てる（どちらのデータにもなかった）。
   - `"directed": false` にする。
   - 残ったエッジ数は `\Data<D>Edges` で本文に入る。
2. 調整のやり直し（airlines だけ）
   - `tune.py` に `--rerun REASON` を足した。
   - 古い調整で試した全部の組を、新しいデータでもう一度走らせる。
   - 古い調整フォルダには INVALID.md（理由）を置き、選ぶ対象から外す。
3. config の更新（手で写した）
   - 選ばれた値が変わったのは提案手法だけだった。
   - `configs/{airlines,eurosis}/fermat.yaml` の `rg_rel` と `screen_rel` を書き換え、`paper-folder/sections/params.tex` も合わせた。
   - 選ばれた値は格子の端ではなかった。
   - CUBu、FFTEB、EPB、S-EPB は前と同じ値が選ばれた。推奨値の config（decay）も変わらない。
   - 詳細は `reports/tuning_*.md`（`report_tuning.py` が自動で作る）。
4. 本番・評価・表・図：`run_all` → `evaluate_all` → `make_tables` / `make_figures` / `check_sampling` の順に作り直した。
5. トレードオフ
   - 古い `results/tradeoff/*/*/` に INVALID.md を置いた。`tradeoff.py` と `make_tradeoff.py` は、INVALID.md のあるフォルダを読まない。
   - 両データで掃引し直した。
   - eurosis の CUBu の 1 組がメモリ不足（1.35 GiB を確保できなかった）で落ちた。
     - `tradeoff.py` は失敗した組も「済み」と数えていたので、`ok` の組だけを済みとするよう直し、その 1 組だけを再実行した。
6. 本文（英語版と日本語版の両方）
   - データセットの段落に「両方向に載っている組を 1 本にまとめ、無向グラフとして扱った」と書いた。
   - 結果の妥当性の段落
     - 「airlines では CUBu と FFTEB の順位が入れ替わる」は、新しい結果では成り立たない（`sampling_check.json` の `same_order` が両データで True）。そのため「手法の順位も変わらない」に直した。
     - 下界違反の本数が変わったので、「On both」を「In every case」に直した。本数はマクロで入る。
   - 要旨の「約 2 倍」は、比を計算すると 2 倍にやや届かないので「2 倍近く」にした。

7. ついでに見つけた不具合（報告書 13 で入れたもの）
   - 標本化の確認のマクロ `\Check{...}` が amsmath の `\Check`（数式のアクセント）と名前がぶつかっていた。
   - `macros.tex` の定義がエラーになり、`paper/review2` の PDF では、妥当性の段落の数値が正しく出ていなかった（nonstopmode なので PDF はできていた）。
   - 本文側のマクロを `\Samp{...}` に改名した。生成されるマクロ名（`\CheckEurosis...`）は変えていない。
   - 両方の PDF でエラーがなく、数値が出ることを確かめた。

## 確かめたこと

- 重複の数（元のファイル → 除いた後）は `dedup_edges.py` の出力で確かめた。自己ループはどちらのデータにもない。
- exp_id には `dataset_sha` が入るので、新しいデータの run は新しい exp_id になった。古い run と eval は上書きしていない。
  - 新しい評価：`results/eval/airlines-fdce2443d2`、`results/eval/eurosis-1f9f091b00`
  - 古い評価：`results/eval/airlines-a5c0351cdd`、`results/eval/eurosis-90403d99fd`
- 本文の主張は、新しい `results/eval/SUMMARY.md` とマクロで一つずつ確かめた。
  - 比較手法の中で $\VCCex$ がいちばん低いのは提案手法。
  - eurosis では直線より少し悪く、airlines では直線と有意差がない。
  - 提案手法は膨らみ対照に両データで勝つ。EPB と S-EPB は両データで負ける。CUBu と FFTEB は eurosis だけで勝つ。
  - Ink Reduction は提案手法がいちばん小さい（eurosis）。
  - 曖昧さの順位は前と同じ。
  - Ink Reduction をそろえた比較では、提案手法より低い比較手法の設定は両データで 0 個。
  - 標本化を 4 分の 1 にすると下界違反は 0 になり、順位も変わらない。
- 結論は前と変わらない。

## 問題

- `report_tuning.py` は、eurosis の古い EPB の調整記録（役割を入れ替える前のもので、`amb_epb1` がない）で KeyError になる。airlines の報告書は作られる。今回の変更より前からある問題で、論文には関係しない。
- eurosis のトレードオフで、CUBu の 1 組（pR 0.15、decay 0.95、iterations 40）がメモリ不足で落ちた。
  - 単独で再実行しても、2.16 GiB を確保できずにまた落ちた。
  - 前のデータでも、同じ pR・decay の 1 組（iterations 30）が同じ理由で落ちている。
  - この PC では走らない設定なので、それ以上は試していない。
  - 図と `\Trade` マクロは、残りの組（ok のもの）だけから作った。
  - この組は Ink Reduction が大きく、$\VCCex$ も大きい側の設定なので、結論には影響しないと考える。ただし確かめてはいない。

## 判断してほしいこと

- この重複除去版を採用するか。採用する場合、この PR を `paper/review2` の上にマージする。採用しない場合はこの PR を閉じれば、元のデータの結果に戻る。

→ 伊藤の判断（2026-12-14）: 重複除去版を採用する。描画は前の版とほぼ同じで、変わったのは数値と提案手法の 2 つのパラメータだけであることを確かめたうえでの判断。
