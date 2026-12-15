"""評価結果から論文用の表・数値マクロと、PR に貼る要約を作る。

    python experiments/make_tables.py

出力:
    paper/tables/results_<dataset>.tex  … 表（\\input で読む）
    paper/tables/numbers.tex            … 本文用の数値マクロ（例: \\ResEurosisFermatVcc）
    results/eval/SUMMARY.md             … PR 本文に貼る要約

本文に数値を手で書かず、必ずこのマクロを使うこと（CLAUDE.md のルール）。

検定（2026-12-14 から順序だけを使う。reports/17）:
  通過数は読みやすさの指標としては順序尺度とみなし、差の大きさや比には意味を持たせない
  （「2 倍多く通過する」は「2 倍読みにくい」を意味しない）。そこでエッジごとに良い・同じ・悪いだけを数え、
  ・各手法 vs 直線: 符号検定（両側の二項検定、同じ値のエッジは除く）
  ・提案手法 vs 各ベースライン: 同じく符号検定（補正なし。Holm 補正は 2026-12-15 に伊藤の指示でやめた。reports/18）
  平均の通過数は記述として表に残すが、直線との比は出さない
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from common import EVAL_DIR, PAPER_TABLES, RUNS_DIR as RUNS, resolve


DISPLAY = {"fermat": "Ours", "fdeb": "FDEB", "kdeeb": "KDEEB", "epb": "EPB", "sepb": "S-EPB",
           "cubu": "CUBu", "ffteb": "FFTEB",
 "mingle": "MINGLE", "winding_roads": "Winding Roads"}

DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def macro_part(s: str) -> str:
    """LaTeX のマクロ名は英字だけ。数字は英単語にする（curve0.1 → CurveZeroOne）"""
    s = re.sub(r"\d", lambda m: " " + DIGITS[int(m.group())] + " ", s)
    words = re.split(r"[^A-Za-z]+", s)
    return "".join(w[:1].upper() + w[1:] for w in words if w)


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """符号検定。a が b より少なく通過するエッジ（良い）と多く通過するエッジ（悪い）の数だけを使う"""
    d = a - b
    nb, nw = int(np.sum(d < 0)), int(np.sum(d > 0))
    p = float(binomtest(nb, nb + nw, 0.5).pvalue) if nb + nw > 0 else 1.0
    return {"p": p, "median_diff": float(np.median(d)),
            "frac_better": float(np.mean(d < 0)), "frac_worse": float(np.mean(d > 0)),
            "frac_tie": float(np.mean(d == 0))}


def fmt_p(p: float) -> str:
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


def main() -> int:
    pointers = sorted(EVAL_DIR.glob("*-latest.json"))
    if not pointers:
        print("評価結果がありません。evaluate_all.py を先に実行してください")
        return 1
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    macros, md = [], ["# 実験結果の要約（make_tables.py が自動生成）", ""]

    for ptr in pointers:
        d = EVAL_DIR / json.load(open(ptr))["dir"]
        man = json.load(open(d / "manifest.json"))
        label = man["label"]
        stem = label.rstrip("_")
        summary = json.load(open(d / f"{label}evaluate_result.json"))
        npz = np.load(d / f"{label}per_edge_vcc.npz")   # 正確に数えた通過数（下界は引かない。reports/16）
        per_edge = {str(l): npz[f"m{i}"] for i, l in enumerate(npz["labels"])}
        methods = man["methods"]
        straight_ex = per_edge["Straight"]
        base_ex = summary["Straight"]["vcc"]
        n_edges = len(straight_ex)
        # 表には通過の総数（全エッジの VCC の合計 = 全ノードの c(v) の合計）を載せる（伊藤の指示, 2026-12-15）。
        # 平均は順序尺度の値の平均になるので載せない。手法の比較はエッジごとの符号検定で行う
        base_total = int(round(straight_ex.sum()))

        rows = []
        for m in methods:
            s = summary[m["path"]]
            ex = per_edge[m["path"]]
            vs_straight = paired_test(ex, straight_ex)
            bulge = s["bulge_control"]["vcc"]
            rows.append({
                "name": m["name"], "role": m["role"], "exp_id": m["exp_id"],
                "ink": s["ink_reduction"], "dist": s["distortion"], "amb": s["ambiguity"],
                # 原論文（EPB）の曖昧さ。δ ごと（JSON のキーは文字列）
                "amb_epb": {int(k): v for k, v in s["ambiguity_epb"].items()},
                "vcc_ex": s["vcc"], "vcc_total": int(round(ex.sum())),
                # 直線と比べて多く通過する（悪い）・少なく通過する（良い）エッジの割合
                "worse_straight": vs_straight["frac_worse"], "better_straight": vs_straight["frac_better"],
                "bulge_ex": bulge, "beats_bulge": s["vcc"] < bulge,
                # 膨らみの対照はエッジごとの値を保存していないので、平均 × エッジ数で総数にする
                "bulge_total": int(round(bulge * n_edges)),
                "p_straight": vs_straight["p"], "out_len": s["len_outside_frac"],
                "bound_viol": s["bound_violations"],
            })

        # 並び: 提案手法 → 比較手法 → 参考の行（reference）。同じ役割の中は名前順のまま
        rows.sort(key=lambda r: {"proposed": 0, "baseline": 1}.get(r["role"], 2))

        # 提案手法 vs 各ベースライン（符号検定、補正なし）
        proposed = [m for m in methods if m["role"] == "proposed"]
        pair_rows = []
        if len(proposed) == 1:
            pm = proposed[0]
            # 検定の相手は比較手法（baseline）だけ。参考の行（control）は表に載せるが比較の数に入れない
            others = [m for m in methods if m["role"] == "baseline"]
            tests = [paired_test(per_edge[pm["path"]], per_edge[o["path"]]) for o in others]
            for o, t in zip(others, tests):
                pair_rows.append({"vs": o["name"], **t})
        elif len(proposed) > 1:
            print(f"[{stem}] role: proposed が複数あります。対比較は省略します")

        # ---- LaTeX 表
        sa = {int(k): v for k, v in summary["Straight"]["ambiguity_epb"].items()}
        # 列: 良い向き（大きいほど良い／小さいほど良い）は矢印でなく説明文に書く（伊藤の指示, 2026-12-14）。
        # 曖昧さは δ=1 だけ。直線より悪いエッジの割合と膨らみの対照との比較は本文に書くので表には入れない
        lines = [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lrrrrr}", r"\toprule",
                 r"Method & Ink & Dist. & Amb. & $\sum\VCC$ & Out \\", r"\midrule",
                 f"Straight & -- & 1.000 & {sa[1]:.3f} & "
                 f"{base_total:,} & 0.0\\% \\\\"]
        for i, r in enumerate(rows):
            if r["role"] == "reference" and (i == 0 or rows[i - 1]["role"] != "reference"):
                lines.append(r"\midrule")         # 原論文の推奨値で走らせた参考の行（検定には入れない）
            nm = tex_escape(DISPLAY.get(r["name"], r["name"]))   # 表示名は図（make_figures）とそろえる
            if r["role"] == "proposed":
                nm = rf"\textbf{{{nm}}}"
            lines.append(f"{nm} & {r['ink']:.3f} & {r['dist']:.3f} & {r['amb_epb'][1]:.3f} & "
                         f"{r['vcc_total']:,} & {r['out_len'] * 100:.1f}\\% \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (PAPER_TABLES / f"results_{stem}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

        # ---- 数値マクロ
        D = macro_part(stem)
        g = json.load(open(resolve(man["dataset"]), encoding="utf-8"))     # データの規模（本文の Datasets 段落）
        macros.append(rf"\newcommand{{\Data{D}Nodes}}{{{len(g['nodes']):,}}}")
        macros.append(rf"\newcommand{{\Data{D}Edges}}{{{len(g.get('edges', g.get('links', []))):,}}}")
        # クラスタ構造の強さ: Louvain 法（seed=0）で分けたときのモジュラリティ（本文で eurosis が
        # 「クラスタ構造が強い」と言う根拠。2026-12-13 レビューへの対応、reports/13）
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(str(n["id"]) for n in g["nodes"])
        G.add_edges_from((str(e["source"]), str(e["target"])) for e in g.get("edges", g.get("links", [])))
        comms = nx.community.louvain_communities(G, seed=0)
        macros.append(rf"\newcommand{{\Data{D}Modularity}}{{{nx.community.modularity(G, comms):.2f}}}")
        macros.append(rf"\newcommand{{\Data{D}Communities}}{{{len(comms)}}}")
        for r in rows:
            M = macro_part(r["name"])
            # 描画にかかった時間（run の meta.json の elapsed_sec、ワーカー数は config の workers）
            meta_p = RUNS / r["exp_id"] / "meta.json"
            if meta_p.exists():
                meta = json.load(open(meta_p, encoding="utf-8"))
                macros.append(rf"\newcommand{{\Res{D}{M}TimeSec}}{{{meta['elapsed_sec']:.0f}}}")
                w = (meta.get("config") or {}).get("workers")
                if w:
                    macros.append(rf"\newcommand{{\Res{D}{M}Workers}}{{{w}}}")
            for key, val, fmt in [("Ink", r["ink"], ".3f"), ("Dist", r["dist"], ".3f"),
                                  ("Ovl", r["amb"], ".3f"), ("Vcc", r["vcc_ex"], ".3f"),
                                  *[(f"Amb{DIGITS[k]}", v, ".3f") for k, v in r["amb_epb"].items()],
                                  ("WorseStraightPct", r["worse_straight"] * 100, ".1f"),
                                  ("BetterStraightPct", r["better_straight"] * 100, ".1f")]:
                macros.append(rf"\newcommand{{\Res{D}{M}{key}}}{{{val:{fmt}}}}")
            macros.append(rf"\newcommand{{\Res{D}{M}PStraight}}{{{fmt_p(r['p_straight'])}}}")
            macros.append(rf"\newcommand{{\Res{D}{M}OutLenPct}}{{{r['out_len'] * 100:.1f}}}")
            macros.append(rf"\newcommand{{\Res{D}{M}BulgeVcc}}{{{r['bulge_ex']:.3f}}}")
            macros.append(rf"\newcommand{{\Res{D}{M}VccTotal}}{{{r['vcc_total']:,}}}")
            macros.append(rf"\newcommand{{\Res{D}{M}BulgeVccTotal}}{{{r['bulge_total']:,}}}")
        macros.append(rf"\newcommand{{\Res{D}StraightVcc}}{{{base_ex:.3f}}}")
        macros.append(rf"\newcommand{{\Res{D}StraightVccTotal}}{{{base_total:,}}}")
        for k, v in sa.items():
            macros.append(rf"\newcommand{{\Res{D}StraightAmb{DIGITS[k]}}}{{{v:.3f}}}")
        for pr in pair_rows:
            V = macro_part(pr["vs"])
            macros.append(rf"\newcommand{{\Res{D}VsP{V}}}{{{fmt_p(pr['p'])}}}")
            macros.append(rf"\newcommand{{\Res{D}VsBetterPct{V}}}{{{pr['frac_better'] * 100:.1f}}}")
            macros.append(rf"\newcommand{{\Res{D}VsWorsePct{V}}}{{{pr['frac_worse'] * 100:.1f}}}")
            macros.append(rf"\newcommand{{\Res{D}VsTiePct{V}}}{{{pr['frac_tie'] * 100:.1f}}}")
            macros.append(rf"\newcommand{{\Res{D}VsMedianDiff{V}}}{{{pr['median_diff']:+.0f}}}")

        # ---- PR 用の要約
        md += [f"## {stem}", "", f"評価フォルダ: `results/eval/{d.name}`", "",
               "| 手法 | role | Ink↑ | Dist↓ | Overlap↓ | Amb δ1↓ | Amb δ2↓ | VCC↓（平均） | 直線より悪いエッジ | 直線より良いエッジ | Bulge | 膨らみに勝つ | p(vs直線, 符号検定) | 凸包外の長さ | 下界違反（確認用） |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
               f"| Straight | - | - | 1.000 | {summary['Straight']['ambiguity']:.3f} | {sa[1]:.3f} | {sa[2]:.3f} | {base_ex:.3f} | - | - | - | - | - | - | - |"]
        for r in rows:
            md.append(f"| {r['name']} | {r['role']} | {r['ink']:.3f} | {r['dist']:.3f} | {r['amb']:.3f} | "
                      f"{r['amb_epb'][1]:.3f} | {r['amb_epb'][2]:.3f} | "
                      f"{r['vcc_ex']:.3f} | {r['worse_straight'] * 100:.1f}% | {r['better_straight'] * 100:.1f}% | {r['bulge_ex']:.3f} | "
                      f"{'◯' if r['beats_bulge'] else '×'} | {r['p_straight']:.2e} | "
                      f"{r['out_len'] * 100:.1f}% | {r['bound_viol']} |")
        if pair_rows:
            md += ["", f"提案手法 `{proposed[0]['name']}` vs 各手法（エッジ単位の通過数, 符号検定）", "",
                   "| 相手 | 差の中央値 | 提案が良いエッジ | 同じエッジ | 提案が悪いエッジ | p |",
                   "|---|---|---|---|---|---|"]
            for pr in pair_rows:
                md.append(f"| {pr['vs']} | {pr['median_diff']:+.3f} | {pr['frac_better'] * 100:.1f}% | "
                          f"{pr['frac_tie'] * 100:.1f}% | {pr['frac_worse'] * 100:.1f}% | {pr['p']:.2e} |")
        warn = [r["name"] for r in rows if r["bound_viol"] > 0]
        if warn:
            md += ["", f"⚠ 数え方の誤りの疑い: {', '.join(warn)}（正確に数えているのに下界を下回った）"]
        md.append("")

    # ---- パラメータ調整（tune.py）の記録。開発データの、手法ごとに最新の chosen.json を使う
    from tune import DEV_DATASET, tuning_dir
    latest: dict[str, Path] = {}
    used = {m["name"] for ptr in pointers
            for m in json.load(open(EVAL_DIR / json.load(open(ptr))["dir"] / "manifest.json"))["methods"]}
    for f in sorted(tuning_dir(DEV_DATASET).glob("*/chosen.json")):
        if (f.parent / "INVALID.md").exists():
            continue
        name = f.parent.name.rsplit("-", 1)[0]
        if name in used:                                   # 今の比較に使っている手法だけ
            latest[name] = f                               # 名前は <method>-<UTC時刻> なので後が新しい
    if latest:
        md += [f"## パラメータ調整（{DEV_DATASET} のみ）", "",
               "| 手法 | 試行 | 成功 | 基準 | 選んだ値 |", "|---|---|---|---|---|"]
    for method, f in sorted(latest.items()):
        ch = json.load(open(f, encoding="utf-8"))
        M = macro_part(method)
        macros.append(rf"\newcommand{{\Tune{M}Trials}}{{{ch['n_trials']}}}")
        macros.append(rf"\newcommand{{\Tune{M}Ok}}{{{ch['n_ok']}}}")
        picked = {k: (ch["chosen"] or {}).get(k) for k in ch["grid"]}
        for k, v in picked.items():
            macros.append(rf"\newcommand{{\Tune{M}{macro_part(k)}}}{{{v:g}}}" if v is not None
                          else rf"\newcommand{{\Tune{M}{macro_part(k)}}}{{--}}")
        md.append(f"| {method} | {ch['n_trials']} | {ch['n_ok']} | {ch['criterion']} | "
                  + ", ".join(f"{k}={v}" for k, v in picked.items()) + " |")
    md.append("")

    names = [re.match(r"\\newcommand\{(\\\w+)\}", m).group(1) for m in macros]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        print("マクロ名が重複しています（手法の name を変えてください）:", *dup)
        return 1
    (PAPER_TABLES / "numbers.tex").write_text(
        "% make_tables.py が自動生成。手で編集しないこと\n" + "\n".join(macros) + "\n", encoding="utf-8")
    (EVAL_DIR / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
