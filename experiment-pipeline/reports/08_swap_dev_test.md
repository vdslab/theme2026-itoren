# 08 データの役割を入れ替えた（eurosis = テスト、airlines = 開発）

- 日付: 2026-12-11〜12
- ブランチ: `feat/swap-dev-test`（`feat/rebuild-and-tune` の上に積んだ）
- 数値は `results/eval/SUMMARY.md` と `reports/tuning_*.md`（自動生成）を見ること。ここには手で数値を書かない

## 何をしたか
伊藤の指示（「eurosis がテストデータ。提案手法の真価が出るのはクラスタデータ」「役割入れ替えて」）で、
PLAN 4 節のデータの役割を入れ替えた。

| データ | 以前 | いま |
|---|---|---|
| eurosis | 調整用（開発） | テスト |
| airlines | テスト | 調整用（開発） |

1. 全手法（FDEB・KDEEB・EPB・提案手法）を airlines で調整し直した（`python experiments/tune.py all --replay`）
   - 試した組は、以前 eurosis で試した組（有効なものだけ）と**まったく同じ**。airlines の結果を見て範囲を広げることはしていない
   - 選ぶ基準も以前と同じ（FDEB・KDEEB・提案手法は Ink Reduction 最大、EPB は曖昧さを既定値以下に保った中で Ink Reduction 最大）
   - 結果: `reports/tuning_{fdeb,kdeeb,epb,fermat}.md`。以前の eurosis での調整は `reports/tuning_eurosis_*.md` に改名して残した
2. 選ばれた値を config に写し、両データで本番を走らせて、評価・表・図を作り直した
   - 選ばれた値は eurosis での値とほぼ同じ。変わったのは FDEB の threshold と、提案手法の rg_rel・screen_rel だけ。KDEEB と EPB は同じ値なので、前の結果をそのまま使った
3. 参考の行（Ours (VCC-tuned)）も、以前と同じ基準（VCC_ex 最小、Bulge に勝つ、下界違反 0）で airlines の試行から選び直した
4. 論文（英語版・日本語版）
   - 実験設定：データの役割、調整に使ったデータ、計画からの逸脱（入れ替えの経緯）
   - 結果：eurosis（テスト）を主に書き直した
   - 図 1 を eurosis の比較図にした
   - 要旨、考察、パラメータ表も合わせた

## コードの変更
- `tune.py`
  - 開発データを `DEV_DATASET = "airlines"` にした
  - `--replay` を足した
  - 記録の置き場所をデータごとにした（`results/tuning/airlines/`。eurosis だけは旧来の `results/tuning/` 直下）
  - データ名は試行の関数に引数で渡す（Windows の並列実行では、モジュールの変数が子プロセスに伝わらないため）
- `report_tuning.py`：開発データの報告書（`tuning_<method>.md`）と旧 eurosis の報告書（`tuning_eurosis_<method>.md`）を出す
- `make_tables.py`：`\Tune...` マクロは開発データの調整記録から作る
- `CLAUDE.md` ルール 5：「調整は airlines、eurosis はテスト」に変えた

## 分かったこと（論文の結果の節と同じ内容）
1. テスト（eurosis）でも、提案手法の VCC_ex は 3 つのバンドリング手法より小さい。差は Holm 補正後もすべて有意
2. eurosis では、提案手法も直線より悪い（有意）。「入り込みの増え方が最も小さいバンドリング手法」という主張のまま
3. 開発データ airlines では、提案手法の VCC_ex は直線とほぼ同じで、有意差はない
4. Bulge control には両方のデータで勝った
5. **eurosis で提案手法に下界違反が残る**ので、PLAN の妥当性チェックはテスト用データで満たされない。論文の結果の節と限界に書いた

## 問題・注意
- **eurosis は「まだ見ていないテストデータ」ではない。** 以前の調整（04、07）で何百回も結果を見ている。論文の「計画からの逸脱」と限界にそう書いた
- 入れ替えは、両方のデータの結果を見た後で行った。eurosis の結果が良く見える方向に役割を選んだ、と言われうる。それでも選ばれたパラメータはほぼ同じなので、結果への影響は小さいと考える

## 判断してほしいこと
- **PLAN.md 4 節の変更**（Claude は変更できない）：eurosis をテスト、airlines を開発に。理由は「提案手法が狙うのはクラスタ構造の強いデータなので、それをテストに使う」
- 一度も見ていない、クラスタ構造の強いテスト用データセットの追加（PLAN 4 節の【要決定】）。今の状態では、これが査読でいちばん突かれやすい
- eurosis の下界違反をどう扱うか（このまま限界として書く／標本化を細かくして評価し直す、など）
