"""VCC（ボロノイ領域の通過数）を説明する図（2026-12-15、伊藤の指示。reports/18）。
eurosis の 1 本のエッジについて、直線と提案手法の曲線が通過した無関係なノードの領域を塗る。

    python experiments/make_vcc_figure.py        # → <PAPER_DIR>/figures/vcc_example.pdf / .png

例のエッジの選び方（2026-12-15、伊藤の指示「束になってるやつ」）:
  提案手法の VCC が直線より小さいエッジのうち、曲線の中ほどに沿って走る他のエッジの数（束の太さ）が
  多い 8 本を描いて見比べ、束に合流する様子が最もよく見えるものを目で選んだ（EDGE）。
  代表的な例ではない。全エッジでの比較は本文 6 節。
  前の版は「直線の VCC が中央値」の規則で選んだエッジ 495（4 → 3）だった。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
import numpy as np
from scipy.spatial import Delaunay, Voronoi, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CODE_DIR, PAPER_DIR, RUNS_DIR  # noqa: E402
sys.path.insert(0, str(CODE_DIR))
import evaluate as ev  # noqa: E402

DATASET = "eurosis"
RUN = "eurosis-fermat-8ffd04ea49"     # 論文の提案手法の run（results/eval/eurosis-a214f70fcc と同じ）
EDGE = 2038                          # 例のエッジ（データセットでの順番）


def crossed_cells(P, tree, path, s, t, step):
    """折れ線を step 間隔で細かく取り、最も近いノード＝今いる領域の集合（端点以外）"""
    path = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    u = np.arange(0, cum[-1], step)
    X = np.stack([np.interp(u, cum, path[:, 0]), np.interp(u, cum, path[:, 1])], 1)
    v = set(tree.query(X)[1].tolist())
    return sorted(v - {s, t})


def main() -> int:
    nodes, edges = ev.load_nodes_edges(CODE_DIR / f"{DATASET}.json")
    ids = list(nodes)
    idx = {k: i for i, k in enumerate(ids)}
    P = np.array([nodes[k] for k in ids])
    src = np.array([idx[a] for a, _ in edges])
    tgt = np.array([idx[b] for _, b in edges])
    straight = ev.make_straight_edges(nodes, edges, ev.N_SAMPLES)
    ours = [np.asarray(p) for p in json.load(open(RUNS_DIR / RUN / "edges.json"))]
    tri = Delaunay(P)
    c_str = ev.voronoi_crossing_counts_exact(P, src, tgt, straight, tri)
    c_our = ev.voronoi_crossing_counts_exact(P, src, tgt, ours, tri)

    j = EDGE
    s, t = int(src[j]), int(tgt[j])

    tree = cKDTree(P)
    dnn = np.median(tree.query(P, k=2)[0][:, 1])
    cs = crossed_cells(P, tree, straight[j], s, t, 0.002 * dnn)
    co = crossed_cells(P, tree, ours[j], s, t, 0.002 * dnn)
    assert len(cs) == c_str[j] and len(co) == c_our[j], (len(cs), c_str[j], len(co), c_our[j])

    vor = Voronoi(P)
    pts = np.concatenate([straight[j], ours[j]])
    lo, hi = pts.min(0), pts.max(0)
    c = (lo + hi) / 2
    half = (hi - lo).max() / 2 + 2.5 * dnn
    box = (c - half, c + half)
    ridges = [vor.vertices[[a, b]] for a, b in vor.ridge_vertices if a >= 0 and b >= 0]

    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.85))
    for ax, path, ctx, cells, title in [(axes[0], straight[j], straight, cs, "Straight"),
                                        (axes[1], ours[j], ours, co, "Ours")]:
        for v in cells:
            reg = vor.regions[vor.point_region[v]]
            if -1 in reg or not reg:
                continue
            ax.add_patch(Polygon(vor.vertices[reg], closed=True, facecolor="#f2b5a7",
                                 edgecolor="none", zorder=1))
        ax.add_collection(LineCollection(ctx, colors="#1f4e9a", linewidths=0.3, alpha=0.18, zorder=2))
        ax.add_collection(LineCollection(ridges, colors="#555555", linewidths=0.35, zorder=3))
        ax.scatter(P[:, 0], P[:, 1], s=2.5, c="#222222", linewidths=0, zorder=4)
        ax.plot(path[:, 0], path[:, 1], color="#c0392b", lw=1.1, zorder=5)
        ax.scatter(P[[s, t], 0], P[[s, t], 1], s=10, c="#c0392b", linewidths=0, zorder=6)
        ax.set_title(f"{title}: $\\mathrm{{VCC}}={len(cells)}$", fontsize=7, pad=2)
        ax.set_xlim(box[0][0], box[1][0]); ax.set_ylim(box[0][1], box[1][1])
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
    fig.tight_layout(pad=0.2, w_pad=0.4)
    out = PAPER_DIR / "figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"vcc_example.{ext}", dpi=300)
    print(f"edge {j} ({ids[s]}-{ids[t]}): straight {len(cs)}, ours {len(co)} → {out / 'vcc_example.pdf'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
