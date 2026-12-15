"""
voronoi_metric_pros_cons.md に載せた定理・数値を再現する検証スクリプト。

    python voronoi_theory_check.py

(1) 一様ポアソン点過程で、長さLの線分が通過するボロノイ領域数の期待値 = 1 + 4L√λ/π (定理2)
    EDH(専有円板ヒット数)の期待値 = λE[δ]・L = (√λ/2)・L
(2) 一様ポアソン点過程で、専有円板(半径δ_v/2)が平面を覆う割合の期待値 = 1/4 (定理3)、eurosis での実測値
(3) 密度λ_inの円形クラスタを貫通する場合と、外側(密度λ_out)を迂回する場合の通過数 (系2)
(4) eurosis でのドロネー下界 d_Del(s,t)-1 と、各手法の VCC・余剰通過数 (定理4)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import ConvexHull, Delaunay, cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import evaluate as ev  # noqa: E402
import cluster_passthrough_metrics as cm  # noqa: E402


def n_cells(tree, curve):
    return len(np.unique(tree.query(curve)[1]))


def check_poisson(rng, lam=1.0, W=200.0, L=20.0, trials=3000):
    P = rng.uniform(0, W, size=(rng.poisson(lam * W * W), 2))
    tree = cKDTree(P)
    nnd = tree.query(P, k=2)[0][:, 1]
    t = np.linspace(0, 1, 4000)[:, None]
    vcc, edh = [], []
    for _ in range(trials):
        a = rng.uniform(0.2 * W, 0.8 * W, 2)
        th = rng.uniform(0, np.pi)
        b = a + L * np.array([np.cos(th), np.sin(th)])
        vcc.append(n_cells(tree, a + t * (b - a)))
        ab = b - a
        u = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
        edh.append(np.sum(np.linalg.norm(P - (a + u[:, None] * ab), axis=1) < nnd / 2))
    inner = (P > 0.1 * W).all(1) & (P < 0.9 * W).all(1)
    cover = np.sum(np.pi * (nnd[inner] / 2) ** 2) / (0.8 * W) ** 2
    print("(1) ポアソン点過程 (λ=1, L=20)")
    print(f"    通過ボロノイ領域数  実測 {np.mean(vcc):.2f}  理論 1+4L√λ/π = {1 + 4 * L * np.sqrt(lam) / np.pi:.2f}")
    print(f"    EDHヒット数         実測 {np.mean(edh):.2f}  理論 (√λ/2)L = {np.sqrt(lam) / 2 * L:.2f} (+線分端の寄与)")
    print(f"(2) 専有円板の被覆率    実測 {cover:.4f}  理論 1/4")


def check_detour(rng, a=15.0, W=140.0, reps=100):
    """外側の密度λ_out=1。クラスタは半径aの円板で密度 k・λ_out。
    貫通: 直径(長さ2a)の線分 / 迂回: 半径a+mの半円(+端点からの水平な接続)"""
    c = np.array([W / 2, W / 2])
    t = np.linspace(0, 1, 8000)[:, None]
    through = c + np.array([-a, 0]) + t * np.array([2 * a, 0])

    def detour(R):
        ang = np.pi * (1 - t[:, 0])
        arc = c + R * np.stack([np.cos(ang), np.sin(ang)], 1)
        s = np.linspace(0, 1, 500)[:, None]
        left = c + np.array([-a, 0]) + s * np.array([-(R - a), 0])
        right = c + np.array([R, 0]) - s * np.array([R - a, 0])
        return np.vstack([left, arc, right])

    margins = [0, 1, 2, 3]
    print(f"(3) 貫通 vs 迂回 (クラスタ半径 a={a:.0f}、外側の平均間隔≈1)")
    print("    密度比   貫通(実測/理論)   " + "  ".join(f"迂回 m={m}" for m in margins))
    for k in [1, 2, np.pi ** 2 / 4, 3, 4, 10, 30]:
        th, de = [], {m: [] for m in margins}
        for _ in range(reps):
            Po = rng.uniform(0, W, (rng.poisson(W * W), 2))
            Po = Po[np.linalg.norm(Po - c, axis=1) > a]
            n_in = rng.poisson(k * np.pi * a * a)
            r, ph = a * np.sqrt(rng.uniform(0, 1, n_in)), rng.uniform(0, 2 * np.pi, n_in)
            tree = cKDTree(np.vstack([Po, c + np.stack([r * np.cos(ph), r * np.sin(ph)], 1)]))
            th.append(n_cells(tree, through))
            for m in margins:
                de[m].append(n_cells(tree, detour(a + m)))
        theory = 1 + 4 * 2 * a * np.sqrt(k) / np.pi
        print(f"    {k:6.2f}   {np.mean(th):6.1f} / {theory:6.1f}    "
              + "  ".join(f"{np.mean(de[m]):8.1f}" for m in margins))


def check_eurosis():
    nodes, edges = ev.load_nodes_edges(SCRIPT_DIR.parent / "eurosis.json")
    ids = list(nodes)
    idx = {v: i for i, v in enumerate(ids)}
    P = np.array([nodes[v] for v in ids])
    src = np.array([idx[s] for s, t in edges])
    tgt = np.array([idx[t] for s, t in edges])
    tree = cKDTree(P)
    nnd = tree.query(P, k=2)[0][:, 1]
    print(f"(2') eurosis: 専有円板の被覆率(凸包内) = {np.sum(np.pi * (nnd / 2) ** 2) / ConvexHull(P).volume:.4f}")

    U, inv = np.unique(P, axis=0, return_inverse=True)
    inv = inv.ravel()
    ia, ja = Delaunay(U).vertex_neighbor_vertices
    rows = np.repeat(np.arange(len(U)), np.diff(ia))
    D = shortest_path(csr_matrix((np.ones(len(ja)), (rows, ja)), shape=(len(U), len(U))),
                      unweighted=True, directed=False)
    lb = np.maximum(D[inv[src], inv[tgt]] - 1, 0)
    print(f"(4) eurosis: ドロネー下界 mean(d_Del(s,t)-1) = {lb.mean():.3f}")
    print(f"    {'手法':<10}{'VCC':>8}{'余剰':>8}{'下界ちょうどの割合':>20}{'下界違反':>10}")
    for name, f in [("Straight", None), ("Ours", "results/eurosis_gravity_eb_step856_scaled_result.json"),
                    ("FDEB", "results/eurosis_fdeb_result.json"),
                    ("FDEB_tuned", "results/eurosis_fdeb_tuned_result.json"),
                    ("KDEEB", "results/eurosis_kdeeb_result.json"), ("HEB", "results/eurosis_heb_result.json")]:
        if f is None:
            pl = [np.stack([P[s], P[t]]) for s, t in zip(src, tgt)]
        else:
            with open(SCRIPT_DIR / f) as fh:
                raw = json.load(fh)
            sc, tr = ev.fit_scale_transform(raw, nodes, edges)
            pl = [np.asarray(e) * sc + tr for e in raw]
        S, eid, _ = cm.densify(pl, float(np.median(nnd)) / 8)
        nn = tree.query(S)[1]
        fo = (nn != src[eid]) & (nn != tgt[eid])
        pairs = np.unique(eid[fo] * len(P) + nn[fo])
        cnt = np.bincount(pairs // len(P), minlength=len(src))
        print(f"    {name:<10}{cnt.mean():>8.3f}{(cnt - lb).mean():>8.3f}{np.mean(cnt <= lb) * 100:>19.1f}%"
              f"{int(np.sum(cnt < lb)):>10}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    check_poisson(rng)
    check_detour(rng)
    check_eurosis()
