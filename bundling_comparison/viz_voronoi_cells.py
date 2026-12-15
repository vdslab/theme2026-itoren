"""
VCC(通過ボロノイ領域数)のボロノイ領域を、バンドリング後のグラフに重ねて可視化する。

各ノードvのボロノイ領域 Vor(v) = { x : ||x - p_v|| <= ||x - p_w|| ∀w } を、
その領域を通過した無関係なエッジ(vを端点としないエッジ)の本数 c(v) で塗る。
VCC = Σ_v c(v) / |E| なので、濃い領域が多いほどVCCが大きい。
上段は全体図、下段はノードが最も密な領域の拡大図(viz_exclusive_disks.py と同じ枠)。

外周ノードのボロノイ領域は外側へ無限に広がるが、描画は図の範囲で切っている(指標の計算は切らない)。

使い方:
    python viz_voronoi_cells.py 名前=結果.json ... --dataset ../eurosis.json --label eurosis
    (Straight は自動で先頭に追加される)
出力: results/<label>_voronoi_cells.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, to_rgba
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.spatial import cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import evaluate as ev  # noqa: E402
import cluster_passthrough_metrics as cm  # noqa: E402
from viz_exclusive_disks import SURFACE, INK, INK2, MUTED, EDGE_C, HIT_CMAP  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
BOUNDARY = "#c3c2b7"


def cell_hits(P, src, tgt, polylines, nn_dist):
    """各ノードのボロノイ領域を通過した無関係エッジの本数 c(v) と VCC を返す。
    曲線上のサンプル点の最近傍ノードが、その点の属するボロノイ領域を与える。
    サンプリング間隔は paramfree_metrics.py の VCC と同じ(median(δ_v)/8)。"""
    S, eid, _ = cm.densify(polylines, float(np.median(nn_dist)) / 8)
    _, nn = cKDTree(P).query(S, k=1)
    foreign = (nn != src[eid]) & (nn != tgt[eid])
    pairs = np.unique(eid[foreign] * len(P) + nn[foreign])
    c = np.bincount(pairs % len(P), minlength=len(P))
    return c, len(pairs) / len(src)


def draw(ax, tree, P, polylines, c, view, norm, lw, alpha, node_ms, res=900):
    """ボロノイ領域はラスタで描く: 各ピクセルの最近傍ノード = そのピクセルが属する領域。
    隣のピクセルと最近傍ノードが変わる所を境界線として描く。"""
    (x0, x1), (y0, y1) = view
    ny = max(int(res * (y1 - y0) / (x1 - x0)), 1)
    xs = np.linspace(x0, x1, res)
    ys = np.linspace(y0, y1, ny)
    gx, gy = np.meshgrid(xs, ys)
    _, lab = tree.query(np.stack([gx.ravel(), gy.ravel()], axis=1), k=1)
    lab = lab.reshape(ny, res)

    img = np.empty((ny, res, 4))
    img[:] = to_rgba(SURFACE)
    cv = c[lab]
    hit = cv > 0
    img[hit] = HIT_CMAP(norm(cv[hit]))
    img[hit, 3] = 0.85
    border = np.zeros_like(hit)
    border[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    border[1:, :] |= lab[1:, :] != lab[:-1, :]
    img[border] = to_rgba(BOUNDARY)

    ax.set_facecolor(SURFACE)
    ax.imshow(img, origin="lower", extent=(x0, x1, y0, y1), interpolation="nearest", zorder=0)
    ax.add_collection(LineCollection(polylines, colors=EDGE_C, linewidths=lw, alpha=alpha, zorder=1))
    ax.plot(P[:, 0], P[:, 1], ".", color=INK, ms=node_ms, zorder=4)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(BOUNDARY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="名前=結果ファイル")
    ap.add_argument("--dataset", default=str(ev.DEFAULT_DATASET))
    ap.add_argument("--label", default=None)
    ap.add_argument("--zoom", type=float, default=0.12, help="拡大図の一辺(全体の幅に対する比)")
    a = ap.parse_args()

    nodes, edges = ev.load_nodes_edges(a.dataset)
    ids = list(nodes)
    idx = {v: i for i, v in enumerate(ids)}
    P = np.array([nodes[v] for v in ids])
    src = np.array([idx[s] for s, t in edges])
    tgt = np.array([idx[t] for s, t in edges])
    tree = cKDTree(P)
    nn_dist = tree.query(P, k=2)[0][:, 1]

    layouts = {"Straight": [np.stack([P[s], P[t]]) for s, t in zip(src, tgt)]}
    for item in a.files:
        name, path = item.split("=", 1)
        with open(ev.resolve_result_path(path)) as f:
            raw = json.load(f)
        sc, tr = ev.fit_scale_transform(raw, nodes, edges)
        layouts[name] = [np.asarray(e, dtype=float) * sc + tr for e in raw]

    allpts = np.concatenate([P] + [np.concatenate(l) for l in layouts.values()])
    mn, mx = allpts.min(axis=0), allpts.max(axis=0)
    pad = 0.02 * (mx - mn).max()
    full = ((mn[0] - pad, mx[0] + pad), (mn[1] - pad, mx[1] + pad))
    side = a.zoom * (mx - mn).max()
    counts = tree.query_ball_point(P, side / 2, return_length=True)
    cx, cy = P[np.argmax(counts)]
    zoom = ((cx - side / 2, cx + side / 2), (cy - side / 2, cy + side / 2))

    n = len(layouts)
    asp = (full[1][1] - full[1][0]) / (full[0][1] - full[0][0])
    w = 4.6
    fig, axes = plt.subplots(2, n, figsize=(w * n, w * asp + w + 1.5), facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [asp, 1]}, squeeze=False)
    hits = {name: cell_hits(P, src, tgt, pl, nn_dist) for name, pl in layouts.items()}
    norm = LogNorm(vmin=1, vmax=max(c.max() for c, _ in hits.values()))   # 全手法で共通の色スケール
    for j, (name, pl) in enumerate(layouts.items()):
        c, vcc = hits[name]
        draw(axes[0, j], tree, P, pl, c, full, norm, lw=0.25, alpha=0.18, node_ms=1.0)
        axes[0, j].add_patch(Rectangle((zoom[0][0], zoom[1][0]), side, side, fill=False,
                                       edgecolor=INK, linewidth=1.2, zorder=5))
        axes[0, j].set_title(f"{name}\nVCC = {vcc:.2f}  (1領域あたり最大 {c.max()} 本が通過)",
                             color=INK, fontsize=12)
        draw(axes[1, j], tree, P, pl, c, zoom, norm, lw=0.5, alpha=0.35, node_ms=3.0)
        in_zoom = (np.abs(P[:, 0] - cx) < side / 2) & (np.abs(P[:, 1] - cy) < side / 2)
        axes[1, j].set_title(f"拡大 (枠内 {in_zoom.sum()} ノードの領域を通過したエッジ 延べ {int(c[in_zoom].sum())} 本)",
                             color=INK2, fontsize=10, pad=8)

    handles = [
        Line2D([], [], color=EDGE_C, lw=1.5, label="エッジ"),
        Patch(facecolor=SURFACE, edgecolor=MUTED, label="ボロノイ領域。白 = 無関係なエッジの通過なし"),
        Line2D([], [], marker=".", ls="", color=INK, ms=7, label="ノード"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.005), ncol=3, frameon=False,
               fontsize=10, labelcolor=INK2)
    cax = fig.add_axes([0.62, 0.022, 0.34, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=HIT_CMAP), cax=cax, orientation="horizontal")
    cb.set_label("領域を通過した無関係なエッジの本数 c(v)", color=INK2, fontsize=10, labelpad=2)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(colors=INK2, labelsize=9)
    cb.outline.set_visible(False)
    fig.suptitle("ボロノイ領域と、無関係なエッジによる通過  (VCC = エッジ1本あたりの通過領域数、小さいほど良い)",
                 color=INK, fontsize=13)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.085, wspace=0.03, hspace=0.1)
    label = a.label or Path(a.dataset).stem
    out = SCRIPT_DIR / "results" / f"{label}_voronoi_cells.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
