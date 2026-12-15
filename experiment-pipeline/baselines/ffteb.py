"""FFTEB: Edge Bundling of Huge Graphs by the Fast Fourier Transform（Lhuillier, Hurter & Telea,
IEEE PacificVis 2017）の無向バンドリングを CPU で実装したもの。

原論文 Sec. 3.1–3.3 の手順を I 回くり返す:
  1. 密度勾配: 標本点の個数マップ D と、核 K の勾配 ∂xK, ∂yK との畳み込みを、フーリエ変換の積で
     求める（式 6 の勾配版。Sec. 3.3「the kernel gradient DFT F[∂K] is computed once」）。
     核は Epanechnikov（式 2「typically Gaussian or Epanechnikov」）、半径 h。ゼロ詰めの線形畳み込み
  2. 移流: 各標本点を正規化勾配の向きへ小さな距離 ε = h·step_rel だけ動かす（式 3）。端点は固定
  3. エッジに沿って 1D ラプラシアン平滑化（Sec. 3.1）
  4. 毎反復、弧長で等間隔に取り直す（Sec. 3.1「resampled at each iteration」）
  5. h を λ 倍に縮める（KDEEB [19] と同じ。率は原論文に書かれていないので --decay で与える）
既定値（原論文 Sec. 4.2）: h = R/10（描画の 10%）、標本間隔 = 約 3 ピクセル、画像 R = 1000、反復 I ≈ 10。
勾配を有限差分ではなく核の勾配との畳み込みで求める点が、kdeeb.py（KDEEB）と違う。

    python baselines/ffteb.py --dataset airlines.json --out out.json [--h0 0.1 --decay 0.8 ...]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.signal import fftconvolve

from common_io import load_dataset, resample, save
from kdeeb import bilinear, resample_spacing


def epanechnikov_grad(h_cells: float) -> tuple[np.ndarray, np.ndarray]:
    """K(x, y) = 1 - (x²+y²)/h²（台の内側）の勾配 ∂xK = -2x/h², ∂yK = -2y/h²"""
    r = int(np.ceil(h_cells))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    h2 = max(h_cells * h_cells, 1e-12)
    inside = (x * x + y * y) < h2
    return np.where(inside, -2 * x / h2, 0.0), np.where(inside, -2 * y / h2, 0.0)


def ffteb(A, B, h0=0.1, decay=0.8, iterations=10, step_rel=1.0, smooth=0.5, image=1000,
          spacing=None, verbose=True):
    """A, B: (E,2) 端点（0〜1 の座標）。返り値はエッジごとの折れ線（0〜1 の座標）"""
    spacing = 3.0 / image if spacing is None else spacing
    paths = [resample_spacing(np.stack([a, b]), spacing) for a, b in zip(A, B)]
    h = h0
    t0 = time.perf_counter()
    for it in range(iterations):
        lens = [len(p) for p in paths]
        pts = np.concatenate(paths)
        cells = pts * (image - 1)
        D, _, _ = np.histogram2d(cells[:, 1], cells[:, 0], bins=image,
                                 range=[[0, image - 1], [0, image - 1]])
        kx, ky = epanechnikov_grad(h * (image - 1))
        # ρ = D * K なので ∇ρ = D * ∇K。FFT で畳み込む（fftconvolve はゼロ詰めの線形畳み込み）
        gx = fftconvolve(D, kx, mode="same")
        gy = fftconvolve(D, ky, mode="same")
        g = np.stack([bilinear(gx, cells), bilinear(gy, cells)], axis=-1)
        norm = np.linalg.norm(g, axis=1, keepdims=True)
        move = np.where(norm > 1e-12, g / np.maximum(norm, 1e-12), 0.0) * (h * step_rel)
        new, k = [], 0
        for p, n in zip(paths, lens):
            q = p + move[k:k + n]
            k += n
            q[0], q[-1] = p[0], p[-1]
            if n > 2:
                q[1:-1] = (1 - smooth) * q[1:-1] + smooth * 0.5 * (q[:-2] + q[2:])
            new.append(resample_spacing(q, spacing))
        paths = new
        if verbose:
            print(f"iter {it + 1}/{iterations}: h={h:.4g}, points={len(pts)} ({time.perf_counter() - t0:.1f}s)")
        h *= decay
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h0", type=float, default=0.1, help="初期の核半径（描画に対する比。原論文 R/10）")
    ap.add_argument("--decay", type=float, default=0.8, help="反復ごとの h の縮小率（原論文に値なし）")
    ap.add_argument("--iterations", type=int, default=10, help="反復回数 I（原論文「約 10」）")
    ap.add_argument("--step-rel", type=float, default=1.0, help="移流距離 ε = h·step_rel")
    ap.add_argument("--smooth", type=float, default=0.5, help="ラプラシアン平滑化の強さ")
    ap.add_argument("--image", type=int, default=1000, help="画像の解像度 R")
    a = ap.parse_args()

    _, pos, edges = load_dataset(a.dataset)
    lo, ext = pos.min(axis=0), (pos.max(axis=0) - pos.min(axis=0)).max()
    unit = (pos - lo) / ext
    src = np.array([s for s, _ in edges])
    tgt = np.array([t for _, t in edges])
    print(f"nodes={len(pos)}, edges={len(edges)}, h0={a.h0}, decay={a.decay}, iterations={a.iterations}, "
          f"step_rel={a.step_rel}, smooth={a.smooth}, image={a.image}")
    paths = ffteb(unit[src], unit[tgt], a.h0, a.decay, a.iterations, a.step_rel, a.smooth, a.image)
    save([resample(p * ext + lo) for p in paths], a.out)


if __name__ == "__main__":
    main()
