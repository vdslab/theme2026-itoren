"""S-EPB: Spanner Edge-Path Bundling（Wallinger et al., "Faster Edge-Path Bundling through
Graph Spanners", Computer Graphics Forum 42(6), 2023）の実装。

アルゴリズム（原論文 Algorithm 1, 2 / Sec. 3.2, 3.3 どおり）:
  1. 貪欲スパナ（Algorithm 1）: エッジをユークリッド長の昇順に処理し、いまのスパナ H の上で
     端点間の最短路（重みはユークリッド長）が無いか、長さが t·|e| を超えるときだけ e を H に加える
  2. スパナのエッジに重み |e|^ρ を付ける
  3. スパナに入らなかった各エッジ e=(u,v) について、H 上で重み |e|^ρ の最短路 p を求める。
     p のユークリッド長が t·|e| 以下なら、p のノード列を制御点として e を描く。超えたら直線のまま
  4. スパナのエッジは直線のまま
パラメータ: 原論文の実験の値 t = 2, ρ = 2（Table 2, 3 の注記）。
曲線: 制御点列から Bezier 曲線を作る（epb.py と同じ描き方）。
2 連結成分への分解（Sec. 3.1）は結果を変えない高速化なので省いた。
Dijkstra の探索は、長さが t·|e| を超えた時点で打ち切ってよい（Sec. 3.2 の最後の段落）。

    python baselines/sepb.py --dataset airlines.json --out out.json [--t 2 --rho 2]
"""
from __future__ import annotations

import argparse
import time

import networkx as nx
import numpy as np

from common_io import load_dataset, save
from epb import bezier


def greedy_spanner(pos: np.ndarray, pairs: list[tuple[int, int]], t: float) -> nx.Graph:
    H = nx.Graph()
    H.add_nodes_from(range(len(pos)))
    length = {e: float(np.linalg.norm(pos[e[0]] - pos[e[1]])) for e in pairs}
    for u, v in sorted(pairs, key=lambda e: length[e]):
        w = length[(u, v)]
        # 長さ t·w を超える路は不要なので、探索をそこで打ち切る（cutoff）。
        # 打ち切りの内側に v が無い ＝ 路が無いか t·w より長い ＝ e をスパナに加える
        dist = nx.single_source_dijkstra_path_length(H, u, cutoff=t * w, weight="len")
        if v not in dist:
            H.add_edge(u, v, len=w)
    return H


def spanner_edge_path_bundling(pos: np.ndarray, edges: list[tuple[int, int]], t: float, rho: float):
    pairs = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
    H = greedy_spanner(pos, pairs, t)
    for u, v in H.edges():
        H.edges[u, v]["w"] = H.edges[u, v]["len"] ** rho
    paths, stats = {}, {"spanner": H.number_of_edges(), "bundled": 0, "too_long": 0}
    for u, v in pairs:
        if H.has_edge(u, v):
            continue
        path = nx.dijkstra_path(H, u, v, weight="w")     # H は G の t-スパナなので必ず路がある
        L = sum(H.edges[a, b]["len"] for a, b in zip(path[:-1], path[1:]))
        if L <= t * float(np.linalg.norm(pos[u] - pos[v])):
            paths[(u, v)] = path
            stats["bundled"] += 1
        else:
            stats["too_long"] += 1
    print(f"unique edges={len(pairs)}: {stats}")
    out = []
    for u, v in edges:          # 並行エッジは同じ制御点列を共有する
        p = paths.get((min(u, v), max(u, v)))
        p = [u, v] if p is None else (p if p[0] == u else p[::-1])
        out.append(bezier(pos[p]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t", type=float, default=2.0, help="スパナの伸び率＝許容する迂回率（原論文の実験 2）")
    ap.add_argument("--rho", type=float, default=2.0, help="束ねる路の重み |e|^ρ の指数（原論文の実験 2）")
    a = ap.parse_args()
    _, pos, edges = load_dataset(a.dataset)
    print(f"nodes={len(pos)}, edges={len(edges)}, t={a.t}, rho={a.rho}")
    t0 = time.perf_counter()
    paths = spanner_edge_path_bundling(pos, edges, a.t, a.rho)
    print(f"S-EPB done in {time.perf_counter() - t0:.1f}s")
    save(paths, a.out)


if __name__ == "__main__":
    main()
