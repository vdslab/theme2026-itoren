"""Edge-Path Bundling（Wallinger et al., IEEE TVCG 2022）のベースライン。

アルゴリズム（原論文どおり）:
  1. 各エッジの重み w(e) = |e|^d。重みの大きい順に処理する
  2. e を一時的に外し、端点間の最短路 P を重み w で探す
  3. P があり w(P) <= k·w(e) なら、P のノード列を制御点とする Bezier 曲線で e を描き、
     e はグラフから外したまま、P 上のエッジを lock（以後それ自身は束ねない）
  4. それ以外（経路なし・迂回が長すぎる・lock 済み）は直線のまま
パラメータ: 原論文の既定値 k = 2.0, d = 2.0。

    python baselines/epb.py --dataset eurosis.json --out out.json

元: theme2026-itoren/bundling_comparison/run_edge_path_bundling.py（自前の再実装。
    入出力だけパイプラインに合わせた）
"""
from __future__ import annotations

import argparse
import time

import networkx as nx
import numpy as np
from scipy.special import comb

from common_io import N_SAMPLES, load_dataset, save


def bezier(cp: np.ndarray, n: int = N_SAMPLES) -> np.ndarray:
    deg = len(cp) - 1
    t = np.linspace(0, 1, n)[:, None]
    i = np.arange(deg + 1)[None, :]
    return (comb(deg, i) * t ** i * (1 - t) ** (deg - i)) @ cp


def edge_path_bundling(pos: np.ndarray, edges: list[tuple[int, int]], k: float, d: float):
    G = nx.Graph()
    G.add_nodes_from(range(len(pos)))
    for u, v in edges:
        if u != v:
            G.add_edge(u, v, weight=float(np.linalg.norm(pos[u] - pos[v])) ** d)

    order = sorted(G.edges(), key=lambda e: G.edges[e]["weight"], reverse=True)
    locked, paths = set(), {}
    stats = {"bundled": 0, "too_long": 0, "no_path": 0, "locked": 0}
    for u, v in order:
        key = frozenset((u, v))
        if key in locked:
            stats["locked"] += 1
            continue
        w = G.edges[u, v]["weight"]
        G.remove_edge(u, v)
        try:
            length, path = nx.single_source_dijkstra(G, u, v, weight="weight")
        except nx.NetworkXNoPath:
            length, path = None, None
        if path is None or length > k * w:
            G.add_edge(u, v, weight=w)
            stats["no_path" if path is None else "too_long"] += 1
            continue
        locked.update(frozenset(p) for p in zip(path[:-1], path[1:]))
        paths[key] = path
        stats["bundled"] += 1
    print(f"unique edges={len(order)}: {stats}")

    out = []
    for u, v in edges:          # 並行エッジは同じ制御点列を共有する
        p = paths.get(frozenset((u, v)))
        p = [u, v] if p is None else (p if p[0] == u else p[::-1])
        out.append(bezier(pos[p]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=float, default=2.0, help="許容する迂回率（原論文の既定値 2.0）")
    ap.add_argument("--d", type=float, default=2.0, help="重み |e|^d の指数（原論文の既定値 2.0）")
    a = ap.parse_args()

    _, pos, edges = load_dataset(a.dataset)
    print(f"nodes={len(pos)}, edges={len(edges)}, k={a.k}, d={a.d}")
    t0 = time.perf_counter()
    paths = edge_path_bundling(pos, edges, a.k, a.d)
    print(f"EPB done in {time.perf_counter() - t0:.1f}s")
    save(paths, a.out)


if __name__ == "__main__":
    main()
