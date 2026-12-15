"""
EDH(専有円板ヒット数)の専有円板を可視化する。

各ノードvの専有円板 D_v = { x : ||x - p_v|| < δ_v/2 } (δ_v: 最近傍ノードまでの距離) を描き、
円板内を通った無関係なエッジ(vを端点としないエッジ)の本数 c(v) を色の濃さで示す
(EDH = Σ_v c(v) / |E| なので、濃い円板が多いほどEDHが大きい)。
上段は全体図、下段はノードが最も密な領域の拡大図。

使い方:
    python viz_exclusive_disks.py 名前=結果.json ... --dataset ../eurosis.json --label eurosis
    (Straight は自動で先頭に追加される)
出力: results/<label>_exclusive_disks.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, EllipseCollection
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from scipy.spatial import cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import evaluate as ev  # noqa: E402
import cluster_passthrough_metrics as cm  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
EDGE_C, HIT_C = "#2a78d6", "#eb6834"
# 1色相・明→暗の連続カラーマップ(通過本数用)。最も薄い側も地の色と見分けられる濃さから始める
HIT_CMAP = LinearSegmentedColormap.from_list("hits", ["#f6c3a8", "#eb6834", "#8f2f0c", "#3d1203"])


def disk_hits(P, src, tgt, polylines, nn_dist):
    """各ノードの専有円板を通過した無関係エッジの本数 c(v) と、EDH = Σ_v c(v) / |E| を返す。
    円板は互いに交わらないので、点xがD_vに入るならvはxの最近傍ノードである。"""
    S, eid, _ = cm.densify(polylines, float(np.min(nn_dist[nn_dist > 0])) / 4)
    dist, nn = cKDTree(P).query(S, k=1)
    inside = (nn != src[eid]) & (nn != tgt[eid]) & (dist < nn_dist[nn] / 2)
    pairs = np.unique(eid[inside] * len(P) + nn[inside])
    c = np.bincount(pairs % len(P), minlength=len(P))
    return c, len(pairs) / len(src)


def draw(ax, P, polylines, nn_dist, c, view, lw, alpha, node_ms, norm):
    (x0, x1), (y0, y1) = view
    ax.set_facecolor(SURFACE)
    ax.add_collection(LineCollection(polylines, colors=EDGE_C, linewidths=lw, alpha=alpha, zorder=1))
    hit = c > 0
    ax.add_collection(EllipseCollection(
        nn_dist[~hit], nn_dist[~hit], np.zeros((~hit).sum()), units="xy", offsets=P[~hit],
        transOffset=ax.transData, facecolors="none", edgecolors=MUTED, linewidths=0.6, zorder=2))
    order = np.where(hit)[0][np.argsort(c[hit])]          # 濃い円板を上に描く
    ax.add_collection(EllipseCollection(
        nn_dist[order], nn_dist[order], np.zeros(len(order)), units="xy", offsets=P[order],
        transOffset=ax.transData, facecolors=HIT_CMAP(norm(c[order])), edgecolors="none",
        alpha=0.8, zorder=3))
    ax.plot(P[:, 0], P[:, 1], ".", color=INK, ms=node_ms, zorder=4)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#c3c2b7")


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
    nn_dist = cKDTree(P).query(P, k=2)[0][:, 1]

    layouts = {"Straight": [np.stack([P[s], P[t]]) for s, t in zip(src, tgt)]}
    for item in a.files:
        name, path = item.split("=", 1)
        with open(ev.resolve_result_path(path)) as f:
            raw = json.load(f)
        sc, tr = ev.fit_scale_transform(raw, nodes, edges)
        layouts[name] = [np.asarray(e, dtype=float) * sc + tr for e in raw]

    # 全体図の範囲(全手法共通)と、拡大する領域(半径内のノード数が最大のノードを中心とする正方形)
    allpts = np.concatenate([P] + [np.concatenate(l) for l in layouts.values()])
    mn, mx = allpts.min(axis=0), allpts.max(axis=0)
    pad = 0.02 * (mx - mn).max()
    full = ((mn[0] - pad, mx[0] + pad), (mn[1] - pad, mx[1] + pad))
    side = a.zoom * (mx - mn).max()
    counts = cKDTree(P).query_ball_point(P, side / 2, return_length=True)
    cx, cy = P[np.argmax(counts)]
    zoom = ((cx - side / 2, cx + side / 2), (cy - side / 2, cy + side / 2))

    n = len(layouts)
    asp = (full[1][1] - full[1][0]) / (full[0][1] - full[0][0])
    w = 4.6
    fig, axes = plt.subplots(2, n, figsize=(w * n, w * asp + w + 1.5), facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [asp, 1]}, squeeze=False)
    hits = {name: disk_hits(P, src, tgt, pl, nn_dist) for name, pl in layouts.items()}
    norm = LogNorm(vmin=1, vmax=max(c.max() for c, _ in hits.values()))   # 全手法で共通の色スケール
    for j, (name, pl) in enumerate(layouts.items()):
        c, edh = hits[name]
        draw(axes[0, j], P, pl, nn_dist, c, full, lw=0.25, alpha=0.18, node_ms=1.0, norm=norm)
        axes[0, j].add_patch(Rectangle((zoom[0][0], zoom[1][0]), side, side, fill=False,
                                       edgecolor=INK, linewidth=1.2, zorder=5))
        axes[0, j].set_title(f"{name}\nEDH = {edh:.2f}  (1円板あたり最大 {c.max()} 本が通過)",
                             color=INK, fontsize=12)
        draw(axes[1, j], P, pl, nn_dist, c, zoom, lw=0.5, alpha=0.35, node_ms=3.0, norm=norm)
        in_zoom = (np.abs(P[:, 0] - cx) < side / 2) & (np.abs(P[:, 1] - cy) < side / 2)
        axes[1, j].set_title(f"拡大 (枠内 {in_zoom.sum()} ノードの円板を通過したエッジ 延べ {int(c[in_zoom].sum())} 本)",
                             color=INK2, fontsize=10, pad=8)

    handles = [
        Line2D([], [], color=EDGE_C, lw=1.5, label="エッジ"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=MUTED, ms=11,
               label="専有円板 (半径 δ_v/2)。白抜き = 無関係なエッジの通過なし"),
        Line2D([], [], marker=".", ls="", color=INK, ms=7, label="ノード"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.005), ncol=3, frameon=False,
               fontsize=10, labelcolor=INK2)
    cax = fig.add_axes([0.62, 0.022, 0.34, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=HIT_CMAP), cax=cax, orientation="horizontal")
    cb.set_label("円板を通過した無関係なエッジの本数 c(v)", color=INK2, fontsize=10, labelpad=2)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(colors=INK2, labelsize=9)
    cb.outline.set_visible(False)
    fig.suptitle("専有円板と、無関係なエッジによるヒット  (EDH = エッジ1本あたりのヒット数、小さいほど良い)",
                 color=INK, fontsize=13)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.085, wspace=0.03, hspace=0.1)
    label = a.label or Path(a.dataset).stem
    out = SCRIPT_DIR / "results" / f"{label}_exclusive_disks.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
