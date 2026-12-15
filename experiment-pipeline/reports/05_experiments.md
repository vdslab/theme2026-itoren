# 05 本番の実験・評価・論文への反映

- 日付: 2026-12-11
- ブランチ: `feat/rebuild-and-tune`
- 数値は `results/eval/SUMMARY.md`（自動生成）と論文の表を見ること。ここには手で数値を書かない

## 実行したもの
| データ | 手法 | 役割 | exp_id |
|---|---|---|---|
| eurosis | 提案手法（Ink Reduction で調整） | proposed | eurosis-fermat-79947f638d |
| eurosis | 提案手法（VCC_ex で調整、参考） | control | eurosis-fermat-vcc-a0ce3d9f72 |
| eurosis | FDEB | baseline | eurosis-fdeb-8a1abbb5a4 |
| eurosis | KDEEB | baseline | eurosis-kdeeb-c8e512c767 |
| eurosis | EPB | baseline | eurosis-epb-50831894b9 |
| airlines | 提案手法（Ink Reduction で調整） | proposed | airlines-fermat-74fc4033f5 |
| airlines | 提案手法（VCC_ex で調整、参考） | control | airlines-fermat-vcc-2151e1ac6e |
| airlines | FDEB | baseline | airlines-fdeb-d5ce298620 |
| airlines | KDEEB | baseline | airlines-kdeeb-691c87b2cc |
| airlines | EPB | baseline | airlines-epb-8056d2d3e2 |

- 評価: `results/eval/eurosis-44f9951667/`、`results/eval/airlines-67ac071202/`
- 参考の行（control）は表に載せるが、検定（Holm 補正）の相手には入れない
- EPB はコードも設定も PR #2 と同じなので、パイプラインが同じ exp_id と判断し、前の結果をそのまま使った

## 分かったこと（論文の結果の節と同じ内容）
1. **バンドリング手法の中では、提案手法の VCC_ex が両方のデータで最も小さい。** 3 つのベースラインとの差は、Holm 補正後もすべて有意
2. **ただし直線よりは悪い。** 束ねる手法はすべて、直線より無関係なノードの領域を多く通る。提案手法は「増え方が最も小さいバンドリング手法」であって、「束ねない描画より良い」わけではない
   - PLAN 1 節の主張は「既存のバンドリング手法と比べて」なので、主張の範囲内では成り立っている
3. Bulge control には両方のデータで勝った（膨らんだだけでは説明できない）
4. **eurosis では提案手法に下界違反がある。** そのため PLAN の妥当性チェックが eurosis では満たされない。論文では主張を airlines に基づけると書いた
5. Ink Reduction は提案手法がいちばん小さい（想定したトレードオフ）
6. VCC_ex で調整した旧設定は直線を下回るが、airlines では曲線長の大きな割合が凸包の外に出る（07）
7. 見た目: Ink Reduction で調整した設定では、ノードが強い局所的な障害物になり、エッジが個々のノードを巻くように回る

## 論文への反映（英語版・日本語版の両方）
- 要旨、結果、考察、結論を、上の結果に合わせて書き直した（数値はすべて `\Res` マクロ）
- 実験設定の節に、選ぶ基準を変えたこと（計画からの逸脱）を書いた
- パラメータ表を確定値にした
- 図 1 を airlines の比較図（6 手法、同じ描画範囲）にした
- 表の手法名を表示名（Ours、FDEB など）にした

## パイプラインの修正
- `common.py`: 論文フォルダの既定値を `paper/` から `paper-folder/` に変えた（python を直接実行すると古い場所に書いていた）
- `make_tables.py`: 検定の相手を baseline だけにした。凸包の外の長さ、下界違反、Bulge の VCC_ex のマクロを足した。表示名をそろえた
- `make_figures.py`: 描画範囲を全手法の線が収まる大きさにした（はみ出した線を切って隠さない）。PNG を 300dpi にした

## 判断してほしいこと
- まだ見ていないテスト用データセットの追加（PLAN 4 節の【要決定】）。基準を変えたため、これがないと結果を確かめきれない
- PLAN.md の変更履歴への記入（基準の変更、比較手法の作り直しと調整）
- 描画そのもの（edges.json、合計約 240MB）を git に入れるか。今回は meta.json と run.log だけ入れた
