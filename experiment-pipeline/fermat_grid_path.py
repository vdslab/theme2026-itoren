"""
屈折率グリッド上の「通過時間が最小の経路」を数値的に求める。

フェルマーの原理：光は 2 点間の通過時間 ∫ n ds を最小にする経路を通る。
各セルに屈折率（= 光の遅さ）n >= 1 を置き、A→B の最小時間経路を

  1. ダイクストラ法（4 / 8 / 16 近傍、グラフ最短路）
  2. Fast Marching 法（アイコナール方程式 |∇T| = n、skfmm.travel_time）

の 2 通りで解く。直線経路の通過時間も計算して比較する。

重力レンズでは n = 1 + Σ r_g / √(r² + b_c²) 型の場を使う
（fermat_lens_eb.py と同じ見立て）。このファイルは折れ線の勾配降下ではなく
**グリッド上の大域最小**を求めるので、局所最小に落ちる心配がない代わりに
メトリケーション誤差（マス目に沿ったカクつき）が出る。近傍数を増やすと減る。

注意：ダイクストラ / FMM はどちらも大域最小の 1 本しか返さない。
重力レンズの複数像（質量の上側を回る像・下側を回る像）が欲しい場合は
片側をマスクして 2 回解く。`multi_image_paths()` がそれ。

Python 3.11 / numpy, scipy, matplotlib, scikit-fmm
実行: python fermat_grid_path.py   → results/fermat_grid_*.png を保存
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra as _csgraph_dijkstra

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import skfmm
except ImportError:  # pragma: no cover
    skfmm = None

Cell = tuple[int, int]            # (row, col)
Connectivity = Literal[4, 8, 16]

RESULT_DIR = "results"


# ----------------------------------------------------------------------
# 0. 共通ユーティリティ
# ----------------------------------------------------------------------

def sample_field(f: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """場を双線形補間でサンプルする（セル座標 = 格子点座標）。"""
    rows = np.asarray(rows, float)
    cols = np.asarray(cols, float)
    coords = np.stack([rows.ravel(), cols.ravel()])
    out = map_coordinates(f, coords, order=1, mode="nearest")
    return out.reshape(rows.shape)


def path_time(n: np.ndarray, path: np.ndarray, h: float = 1.0,
              samples_per_segment: int = 8) -> float:
    """折れ線 path（(M,2) のセル座標）に沿った ∫ n ds を台形則で評価する。"""
    path = np.asarray(path, float)
    total = 0.0
    for p0, p1 in zip(path[:-1], path[1:]):
        length = h * float(np.hypot(*(p1 - p0)))
        if length == 0.0:
            continue
        t = np.linspace(0.0, 1.0, samples_per_segment)
        pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
        vals = sample_field(n, pts[:, 0], pts[:, 1])
        total += length * float(np.trapz(vals, t))
    return total


def straight_line_time(n: np.ndarray, start: Cell, goal: Cell, h: float = 1.0,
                       samples: int = 512) -> float:
    """A→B をまっすぐ進んだ場合の通過時間（直線に沿った n の線積分）。"""
    p0 = np.array(start, float)
    p1 = np.array(goal, float)
    return path_time(n, np.stack([p0, p1]), h=h, samples_per_segment=samples)


def neighbor_offsets(connectivity: Connectivity) -> list[Cell]:
    """4 / 8 / 16 近傍のオフセット。16 近傍 = 8 近傍 + (±1,±2),(±2,±1)。"""
    four: list[Cell] = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    diag: list[Cell] = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    knight: list[Cell] = [(-1, -2), (-1, 2), (1, -2), (1, 2),
                          (-2, -1), (-2, 1), (2, -1), (2, 1)]
    if connectivity == 4:
        return four
    if connectivity == 8:
        return four + diag
    if connectivity == 16:
        return four + diag + knight
    raise ValueError(f"connectivity must be 4, 8 or 16 (got {connectivity})")


@dataclass
class PathResult:
    """経路・通過時間・到着時間の場。"""
    method: str
    path: np.ndarray                      # (M, 2) セル座標 (row, col)
    time: float                           # A→B の通過時間
    straight_time: float                  # 直線の通過時間
    T: np.ndarray | None = None           # 到着時間の場（H, W）
    info: dict = field(default_factory=dict)

    @property
    def reduction(self) -> float:
        """直線に対する短縮率（正なら曲がった方が速い）。"""
        if self.straight_time == 0:
            return 0.0
        return 1.0 - self.time / self.straight_time

    def __str__(self) -> str:
        return (f"{self.method:<16s} t={self.time:9.4f}  "
                f"straight={self.straight_time:9.4f}  "
                f"reduction={100 * self.reduction:+6.2f}%")


# ----------------------------------------------------------------------
# 1. ダイクストラ法
# ----------------------------------------------------------------------

def _edge_costs(n: np.ndarray, offsets: Sequence[Cell], h: float, samples: int,
                blocked: np.ndarray | None) -> np.ndarray:
    """
    各オフセットについて、セル (r,c) から (r+dr,c+dc) へ移るコストを
    (K, H, W) 配列で一括計算する（Python の三重ループを避ける）。

    コスト = 移動距離 h·|d| × 区間上の n の平均（区間を samples 点サンプル）。
    範囲外、または区間が blocked を通る場合は inf。
    """
    H, W = n.shape
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ts = np.linspace(0.0, 1.0, max(2, samples))
    costs = np.full((len(offsets), H, W), np.inf)
    occ = None if blocked is None else blocked.astype(float)

    for k, (dr, dc) in enumerate(offsets):
        r1, c1 = rr + dr, cc + dc
        valid = (r1 >= 0) & (r1 < H) & (c1 >= 0) & (c1 < W)
        acc = np.zeros((H, W))
        for t in ts:
            sr, sc = rr + t * dr, cc + t * dc
            acc += sample_field(n, sr, sc)
            if occ is not None:
                valid &= sample_field(occ, sr, sc) < 0.5
        nbar = acc / len(ts)                      # 区間上の n の平均
        seg = nbar * (h * math.hypot(dr, dc))
        costs[k][valid] = seg[valid]
    return costs


def dijkstra_path(n: np.ndarray, start: Cell, goal: Cell, h: float = 1.0,
                  connectivity: Connectivity = 16, samples: int = 5,
                  blocked: np.ndarray | None = None) -> PathResult:
    """
    ダイクストラ法で最小通過時間の経路を求める。

    n           : (H, W) の屈折率（>= 1）
    start, goal : (row, col)
    h           : セルの一辺の長さ
    connectivity: 4 / 8 / 16（16 = 8 近傍 + (±1,±2),(±2,±1)）
    samples     : 区間上で n を平均するサンプル点数
    blocked     : True のセルを通れなくする（複数像を分けるマスクなど）

    返り値 PathResult: path（セル座標の列）、time（B までの通過時間）、T（到着時間の場）

    実装：辺コストを (K,H,W) で一括計算 → CSR 疎行列 →
    scipy.sparse.csgraph.dijkstra（C 実装）。Python のループは辺の構築だけ。
    """
    H, W = n.shape
    for name, p in (("start", start), ("goal", goal)):
        if not (0 <= p[0] < H and 0 <= p[1] < W):
            raise ValueError(f"{name} {p} is outside the grid")
    if blocked is not None and (blocked[start] or blocked[goal]):
        raise ValueError("start or goal is inside the blocked region")

    offsets = neighbor_offsets(connectivity)
    costs = _edge_costs(n, offsets, h, samples, blocked).reshape(len(offsets), -1)

    size = H * W
    idx = np.arange(size)
    src_l, dst_l, val_l = [], [], []
    for k, (dr, dc) in enumerate(offsets):
        c = costs[k]
        m = np.isfinite(c)
        src_l.append(idx[m])
        dst_l.append(idx[m] + (dr * W + dc))
        val_l.append(c[m])
    graph = coo_matrix((np.concatenate(val_l),
                        (np.concatenate(src_l), np.concatenate(dst_l))),
                       shape=(size, size)).tocsr()

    si = start[0] * W + start[1]
    gi = goal[0] * W + goal[1]
    dist, pred = _csgraph_dijkstra(graph, directed=True, indices=si,
                                   return_predecessors=True)

    if not np.isfinite(dist[gi]):
        raise RuntimeError("goal is unreachable (the blocked region separates A and B)")

    cells: list[Cell] = []
    i = gi
    while i >= 0:
        cells.append((i // W, i % W))
        if i == si:
            break
        i = int(pred[i])
    path = np.array(cells[::-1], float)

    return PathResult(
        method=f"dijkstra-{connectivity}",
        path=path,
        time=float(dist[gi]),
        straight_time=straight_line_time(n, start, goal, h),
        T=dist.reshape(H, W),
        info={"connectivity": connectivity, "samples": samples},
    )


# ----------------------------------------------------------------------
# 2. Fast Marching 法（|∇T| = n）
# ----------------------------------------------------------------------

def trace_gradient_path(T: np.ndarray, start: Cell, goal: Cell, h: float = 1.0,
                        step: float = 0.5, tol: float = 2.0,
                        max_iter: int = 20_000, stall_limit: int = 200) -> np.ndarray:
    """
    B から到着時間の場 T の勾配を逆にたどって（勾配降下で）A まで戻す。
    特性曲線 dx/ds = −∇T/|∇T| を前進オイラーで積分する。返り値は A→B 順。

    打ち切り条件は 3 つ：
      ・始点まで tol セル以内に入った（初期波面の円の内側に入れば十分）
      ・T がもう下がらない（勾配が消えた／初期円の内部に入った）
      ・始点への距離が stall_limit 回更新されない（円の周りを回り続けた場合）
    """
    finite = np.isfinite(T)
    fill = float(np.max(T[finite])) * 10.0 if finite.any() else 0.0
    Tf = np.where(finite, T, fill)
    t0 = float(np.min(Tf))
    gr, gc = np.gradient(Tf, h)

    p = np.array(goal, float)
    target = np.array(start, float)
    pts = [p.copy()]
    best = float("inf")
    stall = 0
    for _ in range(max_iter):
        d = float(np.hypot(*(p - target)))
        if d <= max(tol, step):
            break
        if float(sample_field(Tf, p[0], p[1])) <= t0 + 1e-9:
            break                         # 初期波面の内側に入った
        g = np.array([float(sample_field(gr, p[0], p[1])),
                      float(sample_field(gc, p[0], p[1]))])
        norm = float(np.hypot(*g))
        if norm < 1e-12:                  # 勾配が消えたら打ち切って直結する
            break
        p = p - step * g / norm
        p[0] = min(max(p[0], 0.0), T.shape[0] - 1.0)
        p[1] = min(max(p[1], 0.0), T.shape[1] - 1.0)
        pts.append(p.copy())
        if d < best - 1e-9:
            best, stall = d, 0
        else:
            stall += 1
            if stall > stall_limit:
                break
    pts.append(target.copy())
    return np.array(pts[::-1])


def fast_marching_path(n: np.ndarray, start: Cell, goal: Cell, h: float = 1.0,
                       init_radius: float = 1.5, step: float = 0.5,
                       blocked: np.ndarray | None = None) -> PathResult:
    """
    アイコナール方程式 |∇T| = n を Fast Marching 法で解く（速度 = 1/n）。

    始点のまわり半径 init_radius·h の小円を T = 0 の初期波面とし、
    報告する通過時間にはその分 n(A)·init_radius·h を足し戻す。
    経路は B から T の勾配降下で A まで戻して求める。
    """
    if skfmm is None:
        raise RuntimeError("scikit-fmm が必要です: pip install scikit-fmm")
    H, W = n.shape
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    phi = np.hypot(rr - start[0], cc - start[1]) - init_radius   # 符号付き距離
    phi_in = np.ma.MaskedArray(phi, blocked) if blocked is not None else phi

    T = skfmm.travel_time(phi_in, speed=1.0 / n, dx=h)
    T = np.ma.filled(np.ma.masked_invalid(T), np.inf)

    offset = float(n[start]) * init_radius * h   # 初期円の内側の分を補正
    path = trace_gradient_path(T, start, goal, h, step=step,
                               tol=init_radius + step)

    return PathResult(
        method="fast-marching",
        path=path,
        time=float(T[goal]) + offset,
        straight_time=straight_line_time(n, start, goal, h),
        T=T + offset,
        info={"init_radius": init_radius,
              "path_integral_time": path_time(n, path, h)},
    )


# ----------------------------------------------------------------------
# 3. 複数像（局所最小経路）：片側をマスクして解く
# ----------------------------------------------------------------------

def half_plane_mask(shape: tuple[int, int], point: Cell, direction: Cell,
                    width: float = 0.0) -> np.ndarray:
    """
    point を通り direction を法線とする半平面を blocked にするマスク。
    direction·(x − point) > width の側を塞ぐ。
    """
    H, W = shape
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    s = direction[0] * (rr - point[0]) + direction[1] * (cc - point[1])
    return s > width


def multi_image_paths(n: np.ndarray, start: Cell, goal: Cell, center: Cell,
                      h: float = 1.0, connectivity: Connectivity = 16,
                      axis: Literal["row", "col"] = "row",
                      method: Literal["dijkstra", "fmm"] = "dijkstra") -> list[PathResult]:
    """
    質量（center）の両側を回る 2 本の局所最小経路を求める
    ＝重力レンズの 2 つの像に相当。

    center を通る直線で領域を上下（axis="row"）または左右（"col"）に分け、
    片側を blocked にして 2 回解く。大域最小は片方に一致する。
    """
    normal: Cell = (1, 0) if axis == "row" else (0, 1)
    out: list[PathResult] = []
    for sign, name in ((+1, "image+ (one side)"), (-1, "image- (other side)")):
        d: Cell = (sign * normal[0], sign * normal[1])
        blocked = half_plane_mask(n.shape, center, d, width=0.0)
        blocked[start] = False
        blocked[goal] = False
        if method == "dijkstra":
            res = dijkstra_path(n, start, goal, h=h, connectivity=connectivity,
                                samples=7, blocked=blocked)
        else:
            res = fast_marching_path(n, start, goal, h=h, blocked=blocked)
        res.method = name
        res.info["blocked_side"] = name
        out.append(res)
    return out


# ----------------------------------------------------------------------
# 4. 可視化
# ----------------------------------------------------------------------

def plot_result(n: np.ndarray, start: Cell, goal: Cell,
                results: Sequence[PathResult], title: str, outfile: str,
                T_field: np.ndarray | None = None, n_contours: int = 24) -> None:
    """n を背景、到着時間 T の等高線（波面）、最適経路（太線）と直線（点線）。"""
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(n, origin="upper", cmap="magma_r", interpolation="bilinear")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("refractive index n (slowness)")

    field_T = T_field
    if field_T is None:
        for r in results:
            if r.T is not None:
                field_T = r.T
                break
    if field_T is not None:
        finite = np.isfinite(field_T)
        if finite.any():
            levels = np.linspace(0.0, float(np.max(field_T[finite])), n_contours + 2)[1:-1]
            ax.contour(np.where(finite, field_T, np.nan), levels=levels,
                       colors="white", linewidths=0.6, alpha=0.85)

    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]
    for i, r in enumerate(results):
        ax.plot(r.path[:, 1], r.path[:, 0], "-", lw=2.6,
                color=colors[i % len(colors)],
                label=f"{r.method}: t={r.time:.3f} ({100 * r.reduction:+.2f}%)")
    st = results[0].straight_time if results else straight_line_time(n, start, goal)
    ax.plot([start[1], goal[1]], [start[0], goal[0]], ":", lw=2.0, color="black",
            label=f"straight: t={st:.3f}")

    ax.plot(start[1], start[0], "o", ms=8, mfc="white", mec="black", zorder=5)
    ax.plot(goal[1], goal[0], "s", ms=8, mfc="white", mec="black", zorder=5)
    ax.annotate("A", (start[1], start[0]), xytext=(6, 6), textcoords="offset points")
    ax.annotate("B", (goal[1], goal[0]), xytext=(6, 6), textcoords="offset points")

    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    fig.tight_layout()
    os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    print(f"  -> {outfile}")


# ----------------------------------------------------------------------
# 5. 屈折率場のサンプル
# ----------------------------------------------------------------------

def uniform_field(shape: tuple[int, int] = (200, 200)) -> np.ndarray:
    return np.ones(shape)


def two_layer_field(shape: tuple[int, int] = (200, 200), n1: float = 1.0,
                    n2: float = 1.33, boundary: float | None = None) -> np.ndarray:
    """上半分 n1、下半分 n2（境界は行 boundary）。"""
    H, _ = shape
    b = H / 2 if boundary is None else boundary
    n = np.full(shape, float(n1))
    n[int(round(b)):, :] = float(n2)
    return n


def point_mass_field(shape: tuple[int, int] = (200, 200), center: Cell | None = None,
                     k: float = 300.0, eps: float = 6.0) -> np.ndarray:
    """点質量：n = 1 + k / (r + eps)（r は中心からの距離）。"""
    H, W = shape
    c = (H // 2, W // 2) if center is None else center
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    r = np.hypot(rr - c[0], cc - c[1])
    return 1.0 + k / (r + eps)


# ----------------------------------------------------------------------
# 6. 検証用のテストケース
# ----------------------------------------------------------------------

def test_uniform() -> None:
    """一様（n = 1）：経路は直線、通過時間 ≈ ユークリッド距離。"""
    print("\n[1] uniform field (n = 1): path should be straight, t ~ |AB|")
    n = uniform_field((200, 200))
    start, goal = (30, 25), (170, 180)
    euclid = math.hypot(goal[0] - start[0], goal[1] - start[1])
    print(f"  euclidean distance |AB| = {euclid:.4f}")

    results = [dijkstra_path(n, start, goal, connectivity=c) for c in (4, 8, 16)]
    fm = fast_marching_path(n, start, goal)
    results.append(fm)

    p0 = np.array(start, float)
    u = np.array(goal, float) - p0
    u /= np.hypot(*u)
    for r in results:
        err = 100 * (r.time - euclid) / euclid
        v = r.path - p0
        off = np.abs(v[:, 0] * u[1] - v[:, 1] * u[0]).max()
        print(f"  {r.method:<16s} t={r.time:9.4f}  err vs |AB|={err:+6.2f}%  "
              f"max deviation from the straight line={off:5.2f} cells")

    plot_result(n, start, goal, [results[2], fm],
                "Test 1: uniform n = 1 (expect a straight ray)",
                f"{RESULT_DIR}/fermat_grid_test1_uniform.png", T_field=fm.T)


def test_snell() -> None:
    """2 層（上 n=1 / 下 n=1.33）：n1 sinθ1 ≈ n2 sinθ2 を角度で確認。"""
    print("\n[2] two layers (n1 = 1.00 top, n2 = 1.33 bottom): check Snell's law")
    H = W = 200
    n1, n2 = 1.00, 1.33
    boundary = H // 2
    n = two_layer_field((H, W), n1, n2, boundary)
    start, goal = (20, 30), (180, 170)

    res = dijkstra_path(n, start, goal, connectivity=16, samples=7)
    fm = fast_marching_path(n, start, goal)

    def incidence_sin(path: np.ndarray, lo: float, hi: float) -> float:
        """境界から離れた区間で col = a·row + b を当て、法線（行方向）からの sinθ。"""
        m = (path[:, 0] >= lo) & (path[:, 0] <= hi)
        seg = path[m]
        if len(seg) < 3:
            return float("nan")
        a = float(np.polyfit(seg[:, 0], seg[:, 1], 1)[0])      # d(col)/d(row)
        return abs(a) / math.hypot(1.0, a)

    for r in (res, fm):
        s1 = incidence_sin(r.path, 25, boundary - 20)
        s2 = incidence_sin(r.path, boundary + 20, 175)
        lhs, rhs = n1 * s1, n2 * s2
        print(f"  {r.method:<16s} theta1={math.degrees(math.asin(s1)):5.2f} deg  "
              f"theta2={math.degrees(math.asin(s2)):5.2f} deg  "
              f"n1*sin1={lhs:.4f}  n2*sin2={rhs:.4f}  "
              f"rel.err={100 * abs(lhs - rhs) / rhs:+.2f}%  t={r.time:.4f}")

    plot_result(n, start, goal, [res, fm],
                "Test 2: two layers, Snell's law  n1 sin1 = n2 sin2",
                f"{RESULT_DIR}/fermat_grid_test2_snell.png", T_field=fm.T)


def test_point_mass() -> None:
    """点質量 n = 1 + k/(r+eps)：質量を挟んで A, B を置き、回り込みを見る。"""
    print("\n[3] point mass n = 1 + k/(r+eps): the ray should bend around the mass")
    H = W = 200
    center = (100, 100)
    n = point_mass_field((H, W), center, k=30.0, eps=6.0)
    start, goal = (100, 15), (100, 185)      # 質量の真向かい（直線は質量を貫く）

    res = dijkstra_path(n, start, goal, connectivity=16, samples=7)
    fm = fast_marching_path(n, start, goal)
    for r in (res, fm):
        dmin = float(np.hypot(r.path[:, 0] - center[0],
                              r.path[:, 1] - center[1]).min())
        print(f"  {r}  closest approach={dmin:6.2f} cells (straight passes 0.00)")

    plot_result(n, start, goal, [res, fm],
                "Test 3: point mass (gravitational-lens analogue)",
                f"{RESULT_DIR}/fermat_grid_test3_point_mass.png", T_field=fm.T)

    print("  multiple images (mask one half-plane and solve twice).")
    print("  the field is symmetric about the mass, so both images take the same "
          "time (an Einstein-ring-like degeneracy):")
    imgs = multi_image_paths(n, start, goal, center, connectivity=16, axis="row")
    for r in imgs:
        print(f"  {r}")
    plot_result(n, start, goal, imgs,
                "Test 3b: two local minima = two lensed images",
                f"{RESULT_DIR}/fermat_grid_test3b_two_images.png",
                T_field=fm.T)      # 波面はマスク無しの場を描く


def test_method_agreement() -> None:
    """ダイクストラ(4/8/16) と Fast Marching の通過時間を比べ、誤差を表示する。"""
    print("\n[4] Dijkstra (4/8/16) vs Fast Marching: travel times and errors")
    cases: list[tuple[str, np.ndarray, Cell, Cell]] = [
        ("uniform", uniform_field((200, 200)), (30, 25), (170, 180)),
        ("two-layer", two_layer_field((200, 200)), (20, 30), (180, 170)),
        ("point-mass", point_mass_field((200, 200), (100, 100), 30.0, 6.0),
         (100, 15), (100, 185)),
    ]
    print(f"  {'case':<12s}{'dijkstra-4':>12s}{'dijkstra-8':>12s}"
          f"{'dijkstra-16':>12s}{'fast-march':>12s}{'straight':>12s}")
    notes: list[str] = []
    for name, n, s, g in cases:
        ts = {c: dijkstra_path(n, s, g, connectivity=c, samples=7).time
              for c in (4, 8, 16)}
        fm = fast_marching_path(n, s, g)
        print(f"  {name:<12s}{ts[4]:12.4f}{ts[8]:12.4f}{ts[16]:12.4f}"
              f"{fm.time:12.4f}{fm.straight_time:12.4f}")
        notes.append(f"  {name:<12s} vs fast-marching: " + "  ".join(
            f"d{c}={100 * (ts[c] - fm.time) / fm.time:+6.2f}%" for c in (4, 8, 16)))
    print("  (Dijkstra overestimates: metrication error. It shrinks as the "
          "neighborhood grows.)")
    for line in notes:
        print(line)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs(RESULT_DIR, exist_ok=True)
    test_uniform()
    test_snell()
    test_point_mass()
    test_method_agreement()
    print("\ndone.")


if __name__ == "__main__":
    main()
