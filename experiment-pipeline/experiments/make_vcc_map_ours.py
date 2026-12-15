"""提案手法だけについて、各ボロノイ領域を、そこを通過した無関係なエッジの本数 c(v) で塗る図
（2026-12-15、伊藤の指示「自分たちのだけ表示で」）。上は全体、下は 1 か所の拡大。

    python experiments/make_vcc_map_ours.py [--dataset eurosis]   # → <PAPER_DIR>/figures/vcc_map_ours_<dataset>.pdf / .png

上の枠と下の拡大図は 2 本の線で結ぶ。
拡大する枠（規則で決める）: 提案手法で c(v) が最大のノードを中心に、一辺 ZOOM_D·d の正方形。
通過の判定と多角形は make_vcc_map.py と同じ関数を使う。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LogNorm
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np
from scipy.spatial import Delaunay, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CODE_DIR, PAPER_DIR, REPO_ROOT  # noqa: E402
from make_vcc_map import cell_polygons, crossing_pairs, latest_eval, ev  # noqa: E402

ZOOM_D = 12.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eurosis")
    ds = ap.parse_args().dataset
    ev_dir = latest_eval(ds)
    man = json.load(open(ev_dir / "manifest.json"))
    m = [x for x in man["methods"] if x["role"] == "proposed"][0]
    nodes, edges = ev.load_nodes_edges(CODE_DIR / f"{ds}.json")
    ids = list(nodes)
    idx = {k: i for i, k in enumerate(ids)}
    P = np.array([nodes[k] for k in ids])
    src = np.array([idx[x] for x, _ in edges])
    tgt = np.array([idx[y] for _, y in edges])
    paths = [np.asarray(p) for p in json.load(open(REPO_ROOT / "results" / "runs" / m["exp_id"] / "edges.json"))]
    _, v = crossing_pairs(P, src, tgt, paths, Delaunay(P))
    load = np.bincount(v, minlength=len(P))

    polys, ridges = cell_polygons(P)
    ok = [i for i in range(len(P)) if polys[i] is not None]
    d = np.median(cKDTree(P).query(P, k=2)[0][:, 1])
    lo, hi = P.min(0), P.max(0)
    span = (hi - lo).max()
    c = P[np.argmax(load)]
    zb = (c - ZOOM_D * d / 2, c + ZOOM_D * d / 2)
    norm = LogNorm(vmin=1, vmax=load.max())
    cmap = plt.get_cmap("Oranges")
    col = ["#ffffff" if load[i] == 0 else cmap(norm(load[i])) for i in ok]

    asp = (hi[1] - lo[1]) / (hi[0] - lo[0])
    W = 3.4
    fig = plt.figure(figsize=(W, W * asp + W * 0.62 + 0.75))
    H = fig.get_figheight()
    h1, h2 = W * asp / H, W * 0.62 / H
    ax1 = fig.add_axes([0.005, 1 - h1 - 0.005, 0.99, h1])
    ax2 = fig.add_axes([0.19, 1 - h1 - h2 - 0.02, 0.62, h2])
    for row, ax in enumerate((ax1, ax2)):
        ax.add_collection(PolyCollection([polys[i] for i in ok], facecolors=col, edgecolors="none", zorder=1))
        ax.add_collection(LineCollection(ridges, colors="#9a9a9a", linewidths=0.15 if row == 0 else 0.35, zorder=2))
        ax.add_collection(LineCollection(paths, colors="#1f4e9a", linewidths=0.2 if row == 0 else 0.5,
                                         alpha=0.4 if row == 0 else 0.6, zorder=3))
        ax.scatter(P[:, 0], P[:, 1], s=0.4 if row == 0 else 3, c="#111111", linewidths=0, zorder=4)
        if row == 0:
            ax.set_xlim(lo[0] - 0.02 * span, hi[0] + 0.02 * span)
            ax.set_ylim(lo[1] - 0.02 * span, hi[1] + 0.02 * span)
            ax.add_patch(Rectangle(zb[0], *(zb[1] - zb[0]), fill=False, lw=0.7, ec="k", zorder=5))
        else:
            ax.set_xlim(zb[0][0], zb[1][0]); ax.set_ylim(zb[0][1], zb[1][1])
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
    # 上の枠の下の 2 角と、下の拡大図の上の 2 角を線で結ぶ（2026-12-15、伊藤の指示）
    for xa, xb in ((zb[0][0], 0.0), (zb[1][0], 1.0)):
        fig.add_artist(ConnectionPatch(xyA=(xa, zb[0][1]), coordsA=ax1.transData,
                                       xyB=(xb, 1.0), coordsB=ax2.transAxes,
                                       lw=0.5, color="k", zorder=6))
    cax = fig.add_axes([0.2, 0.045, 0.6, 0.018])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("$c(v)$", fontsize=6, labelpad=1)
    cb.ax.tick_params(labelsize=5, length=2, pad=1)
    out = PAPER_DIR / "figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"vcc_map_ours_{ds}.{ext}", dpi=300)
    print(f"[{ds}] eval {ev_dir.name}, run {m['exp_id']}; max c(v) {int(load.max())} → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
