"""各ノードのボロノイ領域を、そこを通過した無関係なエッジ（そのノードに接続していないエッジ）の本数 c(v) で塗る図
（2026-12-15、伊藤の指示）。上の段は全体、下の段は同じ枠の拡大。

    python experiments/make_vcc_map.py [--dataset eurosis]   # → <PAPER_DIR>/figures/vcc_map_<dataset>.pdf / .png

通過の判定は evaluate.voronoi_crossing_counts_exact と同じ計算（そのソースを読み、戻り値だけを
(エッジ, ノード) の組に替えて使う。evaluate.py を書き換えると評価の id が変わるため）。
手法と run は results/eval/ の最新の評価の manifest.json から取る（論文の表と同じ run）。
拡大する枠は規則で 2 つ決める（一辺 ZOOM_D·d の正方形、中心はノード）。各ノードの周り半径 5d
（15 ノード以上あるところだけ）で c(v) を合計し、
  A … 比較手法の中で最も少ない合計 − 提案手法の合計 が最大（提案手法が最もよく効いている所）
  B … 同じ差が最小（提案手法が最も悪い所）
の中心を使う（B は A の中心から 1.5·ZOOM_D·d より離れたノードから選ぶ）。良い所だけを見せないため、両方を載せる。
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np
from scipy.spatial import Delaunay, Voronoi, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CODE_DIR, PAPER_DIR, REPO_ROOT  # noqa: E402
sys.path.insert(0, str(CODE_DIR))
import evaluate as ev  # noqa: E402

LABEL = {"fermat": "Ours", "epb": "EPB", "sepb": "S-EPB", "cubu": "CUBu"}
ORDER = ["fermat", "epb", "sepb", "cubu"]
ZOOM_D = 12.0
WIN_D = 5.0

# evaluate.voronoi_crossing_counts_exact の戻り値だけを (エッジ, ノード) の組に替えた関数を作る
_src = inspect.getsource(ev.voronoi_crossing_counts_exact)
_old = "    return np.bincount(key // N, minlength=E).astype(float)"
assert _old in _src
_ns = dict(vars(ev))
exec(_src.replace("def voronoi_crossing_counts_exact", "def crossing_pairs").replace(_old, "    return key // N, key % N"), _ns)
crossing_pairs = _ns["crossing_pairs"]


def cell_polygons(P):
    """描画用のボロノイ領域の多角形。有界でない領域は、ノード群の外接矩形を 10% 広げた範囲で
    格子点の最近傍から近似する（描画のためだけ。数え方には使わない）"""
    from scipy.spatial import ConvexHull
    vor = Voronoi(P)
    lo, hi = P.min(0), P.max(0)
    span = (hi - lo).max()
    far = np.concatenate([lo - 0.1 * span, hi + 0.1 * span])
    polys = []
    for i in range(len(P)):
        reg = vor.regions[vor.point_region[i]]
        polys.append(None if (-1 in reg or not reg) else np.clip(vor.vertices[reg], far[:2], far[2:]))
    gx, gy = np.meshgrid(np.linspace(far[0], far[2], 800), np.linspace(far[1], far[3], 800))
    G = np.stack([gx.ravel(), gy.ravel()], 1)
    own = cKDTree(P).query(G)[1]
    for i in range(len(P)):
        if polys[i] is None:
            q = G[own == i]
            if len(q) >= 3:
                polys[i] = q[ConvexHull(q).vertices]
    ridges = [vor.vertices[[x, y]] for x, y in vor.ridge_vertices if x >= 0 and y >= 0]
    return polys, ridges


def latest_eval(ds: str) -> Path:
    cands = [p for p in (REPO_ROOT / "results" / "eval").glob(f"{ds}-*")
             if (p / "manifest.json").exists() and not (p / "INVALID.md").exists()]
    return max(cands, key=lambda p: p.stat().st_mtime)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eurosis")
    a = ap.parse_args()
    ds = a.dataset
    ev_dir = latest_eval(ds)
    man = json.load(open(ev_dir / "manifest.json"))
    nodes, edges = ev.load_nodes_edges(CODE_DIR / f"{ds}.json")
    ids = list(nodes)
    idx = {k: i for i, k in enumerate(ids)}
    P = np.array([nodes[k] for k in ids])
    src = np.array([idx[x] for x, _ in edges])
    tgt = np.array([idx[y] for _, y in edges])
    tri = Delaunay(P)
    panels = [("Straight", ev.make_straight_edges(nodes, edges, ev.N_SAMPLES))]
    meths = sorted(man["methods"], key=lambda m: ORDER.index(m["name"]) if m["name"] in ORDER else 99)
    for m in meths:
        panels.append((LABEL.get(m["name"], m["name"]),
                       [np.asarray(p) for p in json.load(open(REPO_ROOT / "results" / "runs" / m["exp_id"] / "edges.json"))]))
    loads = []
    for _, paths in panels:
        _, v = crossing_pairs(P, src, tgt, paths, tri)
        loads.append(np.bincount(v, minlength=len(P)))

    polys, ridges = cell_polygons(P)
    d = np.median(cKDTree(P).query(P, k=2)[0][:, 1])
    lo, hi = P.min(0), P.max(0)
    span = (hi - lo).max()
    ok = [i for i in range(len(P)) if polys[i] is not None]

    T = cKDTree(P)
    ours_k = [t for t, _ in panels].index("Ours")
    base_k = [k for k, (t, _) in enumerate(panels) if t not in ("Straight", "Ours")]
    score = np.full(len(P), np.nan)
    for i in range(len(P)):
        nb = T.query_ball_point(P[i], WIN_D * d)
        if len(nb) >= 15:
            score[i] = min(loads[k][nb].sum() for k in base_k) - loads[ours_k][nb].sum()
    ca = P[np.nanargmax(score)]
    far_a = np.linalg.norm(P - ca, axis=1) > 1.5 * ZOOM_D * d      # B は A と重ならない所から選ぶ
    cb = P[np.nanargmin(np.where(far_a, score, np.nan))]
    zooms = [("A", ca), ("B", cb)]
    zooms = [(nm, (c - ZOOM_D * d / 2, c + ZOOM_D * d / 2)) for nm, c in zooms]
    vmax = max(l.max() for l in loads)
    norm = LogNorm(vmin=1, vmax=vmax)
    cmap = plt.get_cmap("Oranges")

    n = len(panels)
    asp = (hi[1] - lo[1]) / (hi[0] - lo[0])
    fig, axes = plt.subplots(3, n, figsize=(7.0, 1.4 * asp + 2 * 1.4 + 0.45),
                             gridspec_kw={"height_ratios": [asp, 1.0, 1.0]})
    for k, ((title, paths), load) in enumerate(zip(panels, loads)):
        col = ["#ffffff" if load[i] == 0 else cmap(norm(load[i])) for i in ok]
        for row, ax in enumerate(axes[:, k]):
            ax.add_collection(PolyCollection([polys[i] for i in ok], facecolors=col,
                                             edgecolors="none", zorder=1))
            ax.add_collection(LineCollection(ridges, colors="#999999",
                                             linewidths=0.15 if row == 0 else 0.3, zorder=2))
            ax.add_collection(LineCollection(paths, colors="#1f4e9a",
                                             linewidths=0.15 if row == 0 else 0.35,
                                             alpha=0.35 if row == 0 else 0.45, zorder=3))
            ax.scatter(P[:, 0], P[:, 1], s=0.3 if row == 0 else 2, c="#111111", linewidths=0, zorder=4)
            if row == 0:
                ax.set_xlim(lo[0] - 0.02 * span, hi[0] + 0.02 * span)
                ax.set_ylim(lo[1] - 0.02 * span, hi[1] + 0.02 * span)
                for nm, zb in zooms:
                    ax.add_patch(Rectangle(zb[0], *(zb[1] - zb[0]), fill=False, lw=0.6, ec="k", zorder=5))
                    ax.text(zb[1][0], zb[1][1], nm, fontsize=5, ha="left", va="bottom", zorder=6)
                ax.set_title(title, fontsize=7, pad=2)
            else:
                nm, zb = zooms[row - 1]
                ax.set_xlim(zb[0][0], zb[1][0]); ax.set_ylim(zb[0][1], zb[1][1])
                if k == 0:
                    ax.set_ylabel(nm, fontsize=7, rotation=0, labelpad=6, va="center")
                inside = [i for i in range(len(P)) if np.all((P[i] >= zb[0]) & (P[i] <= zb[1]))]
                ax.text(0.03, 0.03, f"{int(load[inside].sum()):,}", transform=ax.transAxes,
                        fontsize=5.5, zorder=7, bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.85))
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
    fig.subplots_adjust(left=0.025, right=0.995, top=0.965, bottom=0.08, wspace=0.03, hspace=0.04)
    cax = fig.add_axes([0.3, 0.035, 0.4, 0.015])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("unrelated edges crossing the cell, $c(v)$", fontsize=6, labelpad=1)
    cb.ax.tick_params(labelsize=5, length=2, pad=1)
    out = PAPER_DIR / "figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"vcc_map_{ds}.{ext}", dpi=300)
    print(f"[{ds}] eval {ev_dir.name}; max c(v) " +
          ", ".join(f"{t} {int(l.max())}" for (t, _), l in zip(panels, loads)) + f" → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
