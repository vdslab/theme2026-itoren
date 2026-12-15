"""EPB / S-EPB の公式の実装（Wallinger et al.、S-EPB 補足資料 osf.io/t4h6j の Code/Python）を呼ぶラッパー。

公式のコードには手を加えない。external/sepb_osf/code を import し（baselines/fetch_official.sh で取得）、
  EPB:   epb.EPB(G, weightFactor=kappa, distortion=t)
  S-EPB: sepb.SpannerBundling(G, weightFactor=kappa, distortion=t)   # docstring "S-EPB. Implementation"
で束ね、公式の approxBezier（端点と経路上のノードを制御点とするベジエ曲線）で点列にする。
公式の Reader と同じく、各エッジに属性 dist（ユークリッド長）とノードに X, Y を与える。
Reader は横幅 1200 に拡大するが、dist の比と κ 乗の大小関係、ベジエ曲線は相似変換で変わらないので、
ここでは common_io の座標をそのまま使う。

    python baselines/epb_official.py --method sepb --dataset airlines.json --out out.json --kappa 2 --t 2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
OFFICIAL = HERE.parent / "external" / "sepb_osf" / "code"
sys.path[:0] = [str(HERE / "_shims"), str(OFFICIAL)]

from common_io import N_SAMPLES, load_dataset, save  # noqa: E402


def run(pos: np.ndarray, edges: list[tuple[int, int]], method: str, kappa: float, t: float):
    if not (OFFICIAL / "epb.py").exists():
        sys.exit("公式の実装がない。bash baselines/fetch_official.sh を実行する")
    from epb import EPB            # noqa: E402  公式
    from sepb import SpannerBundling  # noqa: E402  公式

    G = nx.Graph()
    for i, (x, y) in enumerate(pos):
        G.add_node(i, X=float(x), Y=float(y))
    for u, v in edges:
        if u != v:
            G.add_edge(u, v, dist=float(np.hypot(*(pos[u] - pos[v]))))

    cls = EPB if method == "epb" else SpannerBundling
    b = cls(G, weightFactor=kappa, distortion=t)
    sec = b.bundle()
    H = b.G
    nb = sum(1 for _, _, d in H.edges(data=True) if "Spline" in d)
    print(f"{method}: bundled {nb}/{H.number_of_edges()} edges, process_time {sec:.1f}s")

    # 公式の drawTrl と同じく、H.edges() が返す向き (a, c) で「a, 経路上のノード, c」を制御点にする
    # （bundle() は H のコピーの edges() を同じ向きで回して Spline を作るので、向きが一致する）
    curves = {}
    for a, c, d in H.edges(data=True):
        if "Spline" in d:
            pts = [(H.nodes[a]["X"], H.nodes[a]["Y"])] + d["Spline"].points + [(H.nodes[c]["X"], H.nodes[c]["Y"])]
            X, Y = b.approxBezier(pts, N_SAMPLES)
            curves[(a, c)] = np.stack([X, Y], axis=1)
    out = []
    for u, v in edges:
        if (u, v) in curves:
            P = curves[(u, v)]
        elif (v, u) in curves:
            P = curves[(v, u)][::-1]
        else:
            P = np.linspace(pos[u], pos[v], N_SAMPLES)
        out.append(P)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["epb", "sepb"], required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kappa", type=float, default=2.0, help="weightFactor κ（公式の既定値 2）")
    ap.add_argument("--t", type=float, default=2.0, help="distortion t（公式の既定値 2）")
    a = ap.parse_args()
    _, pos, edges = load_dataset(a.dataset)
    print(f"nodes={len(pos)}, edges={len(edges)}, method={a.method}, kappa={a.kappa}, t={a.t}")
    t0 = time.perf_counter()
    paths = run(pos, edges, a.method, a.kappa, a.t)
    print(f"done in {time.perf_counter() - t0:.1f}s")
    save(paths, a.out)


if __name__ == "__main__":
    main()
