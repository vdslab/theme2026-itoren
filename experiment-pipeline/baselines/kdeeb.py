"""KDEEB: Graph Bundling by Kernel Density Estimation（Hurter, Ersoy & Telea, EuroVis 2012）の実装。

原論文の手順どおり、各反復で:
  1. 全エッジの標本点から密度 ρ を作る（カーネル密度推定。核は Epanechnikov、帯域幅 h）
  2. 各標本点を ∇ρ の向きに動かす（端点は固定）。移動量は h に比例させる
  3. エッジに沿ってラプラシアン平滑化をかけ、弧長で等間隔に取り直す
  4. h ← λ·h（帯域幅を縮める）
密度は描画範囲を GRID × GRID の画像にして、点のヒストグラムと核の FFT 畳み込みで求める
（原論文の GPU 実装と同じく画像空間で計算する）。

既定値: h0 = 描画範囲の 5%、λ = 0.7、反復 10 回、移動量 = h·step_rel、平滑化 0.5、
標本間隔 = 描画範囲の 0.5%。

    python baselines/kdeeb.py --dataset eurosis.json --out out.json [--h0 0.05 --decay 0.7 ...]

datashader の hammer_bundle（KDEEB の変種）を使っていた前の版は、原論文どおりでないため置き換えた。
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.signal import fftconvolve

from common_io import load_dataset, resample, save

GRID = 512


def epanechnikov(h_cells: float) -> np.ndarray:
    r = int(np.ceil(h_cells))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    q = (x * x + y * y) / max(h_cells * h_cells, 1e-12)
    k = np.where(q < 1, 1 - q, 0.0)
    return k / max(k.sum(), 1e-12)


def bilinear(F: np.ndarray, X: np.ndarray) -> np.ndarray:
    """F の (x, y) = (col, row) 位置の双線形補間。X は (..., 2) のセル座標"""
    H, W = F.shape
    x = np.clip(X[..., 0], 0, W - 1.001)
    y = np.clip(X[..., 1], 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    return ((1 - fx) * (1 - fy) * F[y0, x0] + fx * (1 - fy) * F[y0, x0 + 1]
            + (1 - fx) * fy * F[y0 + 1, x0] + fx * fy * F[y0 + 1, x0 + 1])


def resample_spacing(p: np.ndarray, spacing: float) -> np.ndarray:
    L = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    return resample(p, max(int(np.ceil(L / spacing)) + 1, 2))


def kdeeb(A, B, h0=0.05, decay=0.7, iterations=10, step_rel=1.0, smooth=0.5,
          spacing=0.005, verbose=True):
    """A, B: (E,2) 端点（0〜1 の座標）。返り値はエッジごとの折れ線（0〜1 の座標）"""
    paths = [resample_spacing(np.stack([a, b]), spacing) for a, b in zip(A, B)]
    h = h0
    t0 = time.perf_counter()
    for it in range(iterations):
        lens = [len(p) for p in paths]
        pts = np.concatenate(paths)
        cells = pts * (GRID - 1)
        hist, _, _ = np.histogram2d(cells[:, 1], cells[:, 0], bins=GRID,
                                    range=[[0, GRID - 1], [0, GRID - 1]])
        rho = fftconvolve(hist, epanechnikov(h * (GRID - 1)), mode="same")
        gy, gx = np.gradient(rho)
        g = np.stack([bilinear(gx, cells), bilinear(gy, cells)], axis=-1)
        norm = np.linalg.norm(g, axis=1, keepdims=True)
        move = np.where(norm > 1e-12, g / np.maximum(norm, 1e-12), 0.0) * (h * step_rel)
        new, k = [], 0
        for p, n in zip(paths, lens):
            q = p + move[k:k + n]
            k += n
            q[0], q[-1] = p[0], p[-1]                         # 端点は固定
            if n > 2:                                          # ラプラシアン平滑化
                q[1:-1] = (1 - smooth) * q[1:-1] + smooth * 0.5 * (q[:-2] + q[2:])
            new.append(resample_spacing(q, spacing))
        paths = new
        if verbose:
            print(f"iter {it + 1}/{iterations}: h={h:.4g}, points={len(pts)} "
                  f"({time.perf_counter() - t0:.1f}s)")
        h *= decay
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h0", type=float, default=0.05)
    ap.add_argument("--decay", type=float, default=0.7)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--step-rel", type=float, default=1.0)
    ap.add_argument("--smooth", type=float, default=0.5)
    a = ap.parse_args()

    _, pos, edges = load_dataset(a.dataset)
    lo, ext = pos.min(axis=0), (pos.max(axis=0) - pos.min(axis=0)).max()
    unit = (pos - lo) / ext
    src = np.array([s for s, _ in edges])
    tgt = np.array([t for _, t in edges])
    print(f"nodes={len(pos)}, edges={len(edges)}, h0={a.h0}, decay={a.decay}, "
          f"iterations={a.iterations}, step_rel={a.step_rel}, smooth={a.smooth}")
    paths = kdeeb(unit[src], unit[tgt], a.h0, a.decay, a.iterations, a.step_rel, a.smooth)
    save([resample(p * ext + lo) for p in paths], a.out)


if __name__ == "__main__":
    main()
