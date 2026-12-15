# 01 ベースラインをパイプラインから実行できるようにした

- 日付: 2026-12-11
- ブランチ / PR: `feat/baselines-fdeb-kdeeb-epb`（PR #2）
- 状態: この時点の FDEB・KDEEB の実装は 02 で置き換えた。パイプライン側の変更は今も使っている

## 何をしたか
- 以前の比較実験（`theme2026-itoren/bundling_comparison/`）にあった FDEB・KDEEB・EPB の実装を、
  `--dataset` と `--out` を受け取るラッパーにして `baselines/` に置いた
- config の `runner: command` から呼べるようにし、eurosis と airlines の 6 件を実行した
- パイプラインの不具合を 2 つ直した
  - ラッパーのコードを変えても exp_id が変わらなかった → config の `code:` に書いたファイルを exp_id の材料に入れた
  - Windows で command の引数の引用が壊れていた → `cmd.exe` 向けの引用に直した
- 実行済みの手法を同じ描画条件で並べる `experiments/make_figures.py` を追加した

## 確かめたこと
- 6 件とも、theme2026 で以前作った結果と一致した（FDEB は浮動小数点の丸め程度の差だけ）。
  つまり実装の移し替えで結果は変わっていない

## 分かった問題（02 で対応）
- **FDEB がほとんど束ねていなかった。** d3 版ライブラリ（upphiminn/d3.ForceBundle）は、移動量を絶対座標で決めている。
  そのため 0〜10000 に拡大した座標を渡すと、相対的な移動量が小さくなる。元の座標で動かすと束ねるが、原論文の図ほどではない
- KDEEB は datashader の hammer_bundle（KDEEB の変種）で、原論文の手順そのものではなかった

## 結果ファイル
- `results/runs/` の 6 件（exp_id は PR #2 の本文）。ルールどおり消さずに残している。論文には使わない
