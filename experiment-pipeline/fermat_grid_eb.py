"""
重力レンズ型エッジバンドリング（論文 sections/method.tex の手法そのもの）。

2026-12-15 に、論文の設定で通らないコード（遮蔽なしの場、シュバルツシルト由来の ε、
次数に比例する質量、近傍まで除外、長方形の余白の最低値、CLI）を消し、
gravity_lens_eb.py / schwarzschild_eb.py / fermat_grid_path.py への依存をなくして
このファイルだけで完結させた（伊藤の指示「論文通りに」。reports/19）。
計算の中身（式・数値の型・処理の順番）は前の版と同じで、出力が一致することを確かめてある。

論文の記号との対応（長さはすべて d = 最近傍ノード間距離の中央値 の倍数で指定する）
    rg_rel     … m / d       ノードの質量
    eps_rel    … ε / d       山の幅（K の頭を丸める長さ）
    screen_rel … R / d       ノードの影響が届く長さ
    grid_rel   … h / d       グリッドのセル幅
    margin_rel … 長方形を各辺に広げる量 / エッジの長さ ‖q_t − q_s‖（論文は 1）
    n_samples, smooth_iters, smooth_lambda … 取り直しの点数と平滑化の回数・係数

手順（method.tex の 1〜4）
  1. n = 1 + Σ_i m K(|p − q_i|),  K(r) = e^{−r/R} / √(r² + ε²) をグリッド全体に 1 回だけ作る。
     質量は近い 4 セルに距離に応じて配り（CIC）、K との畳み込みを FFT で計算する。
  2. エッジごとに、q_s と q_t を対角とする長方形を各辺エッジの長さだけ広げて切り出し、
     端点 s, t の寄与を解析式で引いて n_st を作る。グリッドの誤差で n_st < 1 になったセルは 1 にする。
  3. 長方形の中で Fast Marching（速度 1/n_st）で q_s からの到着時間 T を求め、
     q_t から ∇T を下って q_s まで戻る。
  4. 弧長で等間隔に取り直し、端点を固定したラプラシアン平滑化をかける。
     端点が 2 セルほどしか離れていないエッジは直線にする。
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import skfmm
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

WINDOW_SIZE = 10000.0   # 座標は長い辺がこの長さになるように正規化する（evaluate.py と同じ）
GRID_PAD = 0.15         # グリッド全体はレイアウトを各辺この割合だけ広げた正方形
INIT_RADIUS = 1.5       # Fast Marching の出発点: q_s を中心とするこの半径（セル）の円
STEP = 0.5              # ∇T を下るときの刻み（セル）


# ---------------------------------------------------------------- 入出力
def load_dataset(path):
    """データセット JSON を読み、座標を原点合わせ + WINDOW_SIZE に正規化する。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw_x = [n["x"] for n in data["nodes"]]
    raw_y = [n["y"] for n in data["nodes"]]
    min_x, max_x = min(raw_x), max(raw_x)
    min_y, max_y = min(raw_y), max(raw_y)
    scale = WINDOW_SIZE / max(max_x - min_x, max_y - min_y)
    node_ids = [str(n["id"]) for n in data["nodes"]]
    pos = np.array([[(n["x"] - min_x) * scale, (n["y"] - min_y) * scale]
                    for n in data["nodes"]], dtype=float)
    idx_of = {nid: i for i, nid in enumerate(node_ids)}
    json_edges = data.get("edges", data.get("links", []))
    src = [idx_of[str(e["source"])] for e in json_edges]
    tgt = [idx_of[str(e["target"])] for e in json_edges]
    return node_ids, pos, np.array(src), np.array(tgt)


def save_result(P, path):
    """エッジごとの点列を evaluate.py の形式で書く。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([[[round(float(x), 2), round(float(y), 2)] for x, y in e] for e in P], f)


# ---------------------------------------------------------------- 場
def layout_scale(pos):
    """d = 最近傍ノード間距離の中央値。重なったノード（距離 0）は除く。"""
    d = cKDTree(pos).query(pos, k=min(2, len(pos)))[0][:, -1]
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 1.0


def kernel(r2, eps, screen):
    """質量 1 のノードが距離 r で屈折率を上げる量 K(r) = e^{−r/R} / √(r² + ε²)。r2 = r²。"""
    k = 1.0 / np.sqrt(r2 + eps * eps)
    k *= np.exp(-np.sqrt(r2) / screen)
    return k


def cic_deposit(pos, mass, origin, grid, n):
    """各ノードの質量を、近い 4 セルに距離に応じて配る（cloud-in-cell）。"""
    fx = (pos[:, 0] - origin) / grid - 0.5
    fy = (pos[:, 1] - origin) / grid - 0.5
    i0 = np.floor(fx).astype(np.int64)
    j0 = np.floor(fy).astype(np.int64)
    tx, ty = fx - i0, fy - j0
    M = np.zeros((n, n))
    for di in (0, 1):
        for dj in (0, 1):
            wx = tx if di else 1.0 - tx
            wy = ty if dj else 1.0 - ty
            np.add.at(M, (np.clip(j0 + dj, 0, n - 1), np.clip(i0 + di, 0, n - 1)),
                      mass * wx * wy)
    return M


def build_n_grid(pos, m, eps, screen, grid):
    """手順 1: n = 1 + Σ_i m K(|p − q_i|) をグリッド全体に作る。n[row, col]、row が y。"""
    pad = GRID_PAD * WINDOW_SIZE
    origin = -pad
    ncell = int(math.ceil((WINDOW_SIZE + 2 * pad) / grid))
    M = cic_deposit(pos, np.full(len(pos), m), origin, grid, ncell).astype(np.float32)
    off = ((np.arange(2 * ncell - 1) - (ncell - 1)) * grid).astype(np.float32)
    ker = kernel(off[None, :] ** 2 + off[:, None] ** 2, eps, screen).astype(np.float32)
    sl = slice(ncell - 1, 2 * ncell - 1)
    n = 1.0 + fftconvolve(M, ker, mode="full")[sl, sl].astype(np.float64)
    return {"n": n, "origin": origin, "grid": grid}


# ---------------------------------------------------------------- 1 エッジ
def sample(f, r, c):
    """格子の値を双線形補間で読む（セル座標）。"""
    return float(map_coordinates(f, np.array([[r], [c]], float), order=1, mode="nearest")[0])


def descend(T, start, goal, h):
    """手順 3 の後半: goal から到着時間 T の勾配を STEP セルずつ下って start まで戻る。start→goal 順で返す。"""
    finite = np.isfinite(T)
    fill = float(np.max(T[finite])) * 10.0 if finite.any() else 0.0
    Tf = np.where(finite, T, fill)
    t0 = float(np.min(Tf))
    gr, gc = np.gradient(Tf, h)
    tol = INIT_RADIUS + STEP

    p = np.array(goal, float)
    target = np.array(start, float)
    pts = [p.copy()]
    best, stall = float("inf"), 0
    for _ in range(20_000):
        d = float(np.hypot(*(p - target)))
        if d <= max(tol, STEP):
            break
        if sample(Tf, p[0], p[1]) <= t0 + 1e-9:
            break                         # 出発点の円の内側に入った
        g = np.array([sample(gr, p[0], p[1]), sample(gc, p[0], p[1])])
        norm = float(np.hypot(*g))
        if norm < 1e-12:
            break
        p = p - STEP * g / norm
        p[0] = min(max(p[0], 0.0), T.shape[0] - 1.0)
        p[1] = min(max(p[1], 0.0), T.shape[1] - 1.0)
        pts.append(p.copy())
        if d < best - 1e-9:
            best, stall = d, 0
        else:
            stall += 1
            if stall > 200:               # 円の周りを回り続けたら打ち切る
                break
    pts.append(target.copy())
    return np.array(pts[::-1])


def solve_edge(ps, pt, m, eps, screen, G, margin_rel):
    """手順 2〜3: 1 本のエッジの最小時間経路を世界座標の点列 (k, 2) で返す。"""
    origin, grid, n = G["origin"], G["grid"], G["n"]
    H, W = n.shape

    # 長方形: q_s, q_t を対角とし、各辺をエッジの長さだけ広げる（グリッドの外は切る）
    margin = margin_rel * float(np.hypot(*(pt - ps)))
    lo_x, hi_x = min(ps[0], pt[0]) - margin, max(ps[0], pt[0]) + margin
    lo_y, hi_y = min(ps[1], pt[1]) - margin, max(ps[1], pt[1]) + margin
    c0 = int(np.clip(math.floor((lo_x - origin) / grid - 0.5), 0, W - 1))
    c1 = int(np.clip(math.ceil((hi_x - origin) / grid - 0.5), 0, W - 1))
    r0 = int(np.clip(math.floor((lo_y - origin) / grid - 0.5), 0, H - 1))
    r1 = int(np.clip(math.ceil((hi_y - origin) / grid - 0.5), 0, H - 1))
    n_st = n[r0:r1 + 1, c0:c1 + 1].copy()
    hw, ww = n_st.shape

    # n_st = n − m K(|p − q_s|) − m K(|p − q_t|)。グリッドの誤差で 1 を下回ったセルは 1 にする
    X = (origin + (np.arange(c0, c1 + 1) + 0.5) * grid)[None, :]
    Y = (origin + (np.arange(r0, r1 + 1) + 0.5) * grid)[:, None]
    for q in (ps, pt):
        dx, dy = X - q[0], Y - q[1]
        n_st -= m * kernel(dx * dx + dy * dy, eps, screen)
    n_st[n_st < 1.0] = 1.0

    def cell(p):
        r, c = (p[1] - origin) / grid - 0.5, (p[0] - origin) / grid - 0.5
        return (int(np.clip(int(round(r)) - r0, 0, hw - 1)), int(np.clip(int(round(c)) - c0, 0, ww - 1)))
    start, goal = cell(ps), cell(pt)
    if math.hypot(goal[0] - start[0], goal[1] - start[1]) <= INIT_RADIUS + STEP:
        return np.stack([ps, pt])         # 2 セルほどしか離れていないエッジは直線

    # Fast Marching: ‖∇T‖ = n_st、q_s を中心とする半径 INIT_RADIUS セルの円から出発
    rr, cc = np.meshgrid(np.arange(hw), np.arange(ww), indexing="ij")
    phi = np.hypot(rr - start[0], cc - start[1]) - INIT_RADIUS
    T = skfmm.travel_time(phi, speed=1.0 / n_st, dx=grid)
    T = np.ma.filled(np.ma.masked_invalid(T), np.inf)
    rc = descend(T, start, goal, grid)

    P = np.empty_like(rc)
    P[:, 0] = origin + (rc[:, 1] + c0 + 0.5) * grid
    P[:, 1] = origin + (rc[:, 0] + r0 + 0.5) * grid
    P[0], P[-1] = ps, pt
    return P


# ---------------------------------------------------------------- 後処理
def resample_path(P, n_samples):
    """弧長で等間隔に n_samples 点へ取り直す。端点は固定。"""
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(d)])
    if arc[-1] < 1e-12:
        return np.repeat(P[:1], n_samples, axis=0)
    u = arc / arc[-1]
    t = np.linspace(0.0, 1.0, n_samples)
    out = np.stack([np.interp(t, u, P[:, 0]), np.interp(t, u, P[:, 1])], axis=1)
    out[0], out[-1] = P[0], P[-1]
    return out


def smooth_paths(P, iters, lam):
    """端点を固定したラプラシアン平滑化。グリッド由来の階段状の折れを均す。"""
    Q = P.copy()
    for _ in range(iters):
        Q[:, 1:-1, :] += lam * (Q[:, :-2, :] - 2 * Q[:, 1:-1, :] + Q[:, 2:, :])
    return Q


# ---------------------------------------------------------------- 全エッジ
_W: dict = {}


def _init_worker(payload):
    _W.update(payload)


def _run_edge(j):
    return solve_edge(_W["pos"][_W["src"][j]], _W["pos"][_W["tgt"][j]],
                      _W["m"], _W["eps"], _W["screen"], _W["G"], _W["margin_rel"])


def run_bundling(pos, src, tgt, *, rg_rel, eps_rel, screen_rel, grid_rel, margin_rel,
                 n_samples, smooth_iters, smooth_lambda, limit=None, workers=1, verbose=True):
    """全エッジの経路を (E, n_samples, 2) で返す。パラメータは既定値を持たない（config に全部書く）。"""
    d = layout_scale(pos)
    m, eps, screen, grid = rg_rel * d, eps_rel * d, screen_rel * d, grid_rel * d
    G = build_n_grid(pos, m, eps, screen, grid)
    E = len(src) if limit is None else min(limit, len(src))
    if verbose:
        print(f"   d = {d:.1f}px → m = {m:.1f}, ε = {eps:.1f}px, R = {screen:.1f}px, "
              f"h = {grid:.1f}px ({G['n'].shape[0]}×{G['n'].shape[1]})")

    payload = dict(pos=pos, src=src, tgt=tgt, m=m, eps=eps, screen=screen, G=G, margin_rel=margin_rel)
    t0 = time.perf_counter()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(payload,)) as ex:
            paths = list(ex.map(_run_edge, range(E), chunksize=32))
    else:
        _init_worker(payload)
        paths = [_run_edge(j) for j in range(E)]

    P = np.stack([resample_path(p, n_samples) for p in paths])
    P = smooth_paths(P, smooth_iters, smooth_lambda)
    P[:, 0, :] = pos[src[:E]]
    P[:, -1, :] = pos[tgt[:E]]
    if verbose:
        print(f"   {E} edges in {time.perf_counter() - t0:.1f}s")
    return P
