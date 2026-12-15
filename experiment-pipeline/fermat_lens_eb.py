"""
フェルマーの原理による重力レンズ・エッジバンドリング。

参考: 福江純「目で視る相対論 6. 光の路」天文月報 1988年11月 (相対性理論.pdf)
      §4 末尾「経路を、光の発射点と到達点を決めた境界値問題として考えることもできる」

----------------------------------------------------------------------
1. 何を解いているか
----------------------------------------------------------------------
CLAUDE.md の土台そのもの。エッジは端点が固定された光線なので、光路長

        L[γ] = ∫ n ds        n = 1 - 2Φ/c²

を最小にする経路を求める問題になる。シュバルツシルト半径 r_g = 2GM/c² を使うと、
ソフトニング（= 臨界衝突パラメータ b_c = √(27/4) r_g, PDF p.310）込みで

        n(p) = 1 + Σ_i  r_g,i / √(|p - q_i|² + b_c,i²)                 … (★)

となる。n は無次元で、r_g と b_c だけで決まる。質量もポテンシャルの単位も出てこない。

----------------------------------------------------------------------
2. schwarzschild_eb.py との決定的な違い
----------------------------------------------------------------------
schwarzschild_eb.py は「場の力」と「バネ張力」を別々に足して釣り合わせていた。
そのため kp（バネ係数）と gain（場の強さ）という2つの自由パラメータがあり、
出来上がる形はその比で決まってしまう。物理が決めてくれるのは場の形だけで、
最終的な曲がり具合は人間が選んだ比に依存していた。

ここでは L[γ] を直接勾配降下する。折れ線 p_0..p_{N-1} に対し
ℓ_k = |p_{k+1} - p_k|、n̄_k = (n(p_k) + n(p_{k+1}))/2 として

        L = Σ_k n̄_k ℓ_k

        ∂L/∂p_k = n̄_{k-1} û_{k-1} - n̄_k û_k  +  ∇n(p_k) (ℓ_{k-1} + ℓ_k)/2
                  └──── 張力（曲率を減らす）────┘   └──── 偏向（場）────┘

        û_k = (p_{k+1} - p_k) / ℓ_k

張力項と場の項の比は (★) から自動的に決まる。**kp も gain も無い。**
残る自由度は r_g だけで、ステップ幅 η は収束の速さを変えるだけで
固定点（= 測地線）は動かさない。

副産物として、短いエッジが膨らみにくくなる。場の項は ℓ に比例するのに対し
張力項は û の差（長さに依存しない）なので、ℓ が小さいほど張力が相対的に強くなる。
これは押し付けた細工ではなく、光路長を最小にすることの結果である。

----------------------------------------------------------------------
3. パラメータ
----------------------------------------------------------------------
    rg_rel  : r_g / d_nn（d_nn = 最近傍ノード間距離の中央値）。唯一の物理パラメータ。
              最近傍間隔での偏向角は δφ = 2·rg_rel [rad]。
    eta     : 降下ステップ / 各エッジのサンプル間隔。n で前処理するので
              安定限界はデータの密度によらない。momentum と合わせて
              eta*(1/(1-momentum)) が実効ステップになる点に注意。
    momentum: 重球法の係数。収束を速めるだけで固定点（測地線）は変えない。
              固定点は変えないので、収束したかどうかだけを見ればよい。

長さを持つ量はすべて d_nn の倍数で与える。特定のデータの縮尺に合わせた
決め打ちの定数を実装に埋め込まないため。
"""
import argparse
import json
from pathlib import Path

import numpy as np

from gravity_lens_eb import (
    WINDOW_SIZE, SCRIPT_DIR, load_dataset, build_exclusion,
    build_potential_field, sample_grad, edge_density_grad, total_length,
    save_result, save_png,
)
from schwarzschild_eb import (
    B_CRIT_OVER_RG, node_schwarzschild_radii, layout_scale, resample_uniform,
)
from scipy.ndimage import map_coordinates


def sample_scalar(field, P, key):
    """グリッド上のスカラー場を (E,N) の点列位置で双線形補間する。"""
    fx = (P[..., 0] - field["origin"]) / field["grid"] - 0.5
    fy = (P[..., 1] - field["origin"]) / field["grid"] - 0.5
    v = map_coordinates(field[key], np.stack([fy.ravel(), fx.ravel()]),
                        order=1, mode="nearest")
    return v.reshape(fx.shape)


def exclusion_n_and_grad(P, pos, rg_arr, excl_flat, counts, offsets):
    """除外ノードが n と ∇n に与える寄与を解析式で合計して返す。

        n_v(p)  = r_g,v / √(|p-q_v|² + b_c,v²)
        ∇n_v(p) = -r_g,v (p-q_v) / (|p-q_v|² + b_c,v²)^{3/2}

    グリッド側（FFT）と同じ式なので、差し引いた後に食い違いが残らない。
    戻り値は (n_excl (E,N), D_excl (E,N,2))。D は「ノードから離れる向き」= -∇n。
    """
    E, N, _ = P.shape
    n_out = np.empty((E, N))
    d_out = np.empty((E, N, 2))
    qpos = pos[excl_flat]
    qrg = rg_arr[excl_flat]
    qc = (B_CRIT_OVER_RG * qrg) ** 2
    qrg2 = qrg[:, None]
    starts = offsets[:-1]
    for k in range(N):
        diff = np.repeat(P[:, k, :], counts, axis=0) - qpos
        # 端点は自分自身が除外集合に入るので diff=0 になりうる
        r2 = np.maximum(diff[:, 0] ** 2 + diff[:, 1] ** 2 + qc, 1e-12)
        r = np.sqrt(r2)
        n_out[:, k] = np.add.reduceat(qrg / r, starts)
        d_out[:, k, :] = np.add.reduceat(qrg2 * diff / (r2 * r)[:, None],
                                         starts, axis=0)
    return n_out, d_out


def fermat_gradient(P, n_node, D):
    """-∂L/∂p_k を (E,N,2) で返す（降下方向）。

    n_node : 各サンプル点での n   (E,N)
    D      : 各サンプル点での -∇n (E,N,2)（ノードから離れる向き）
    """
    seg = np.diff(P, axis=1)                                  # (E,N-1,2)
    ell = np.linalg.norm(seg, axis=-1, keepdims=True)         # (E,N-1,1)
    u = np.divide(seg, ell, out=np.zeros_like(seg), where=ell > 1e-12)
    nbar = 0.5 * (n_node[:, :-1] + n_node[:, 1:])[..., None]  # (E,N-1,1)

    g = np.zeros_like(P)
    # 張力: -(n̄_{k-1} û_{k-1} - n̄_k û_k) = n̄_k û_k - n̄_{k-1} û_{k-1}
    g[:, 1:-1, :] = nbar[:, 1:, :] * u[:, 1:, :] - nbar[:, :-1, :] * u[:, :-1, :]
    # 場: -∇n(p_k)·(ℓ_{k-1}+ℓ_k)/2 = +D·(ℓ_{k-1}+ℓ_k)/2
    ds = np.zeros_like(n_node)
    ds[:, 1:-1] = 0.5 * (ell[:, :-1, 0] + ell[:, 1:, 0])
    g += D * ds[..., None]
    g[:, 0, :] = 0.0
    g[:, -1, :] = 0.0
    return g, ds


def run_bundling(pos, src, tgt,
                 rg_rel=0.12, eta=0.3, n_iterations=300, n_samples=50,
                 grid_rel=0.25, grid_max=1400, rg_mode="uniform",
                 jitter_rel=0.02, exclusion=True, exclusion_hops=1,
                 dens_step_rel=0.0, dens_bw_rel=3.0, dens_grid_rel=0.6,
                 dens_bw_decay=0.97, dens_sign=1.0, resample=True,
                 momentum=0.9, seed=0, verbose=True, track=False):
    """光路長 ∫n ds を勾配降下で最小化する。戻り値は (E, n_samples, 2)。"""
    rng = np.random.default_rng(seed)
    d_nn = layout_scale(pos)
    rg = rg_rel * d_nn
    span = WINDOW_SIZE * 1.3
    grid_size = max(grid_rel * d_nn, span / grid_max)
    dens_grid = max(dens_grid_rel * d_nn, span / grid_max)
    rg_arr = node_schwarzschild_radii(len(pos), src, tgt, rg, rg_mode)

    t = np.linspace(0.0, 1.0, n_samples)[None, :, None]
    P = pos[src][:, None, :] * (1 - t) + pos[tgt][:, None, :] * t
    w = np.sin(np.pi * t)
    if jitter_rel > 0:
        P = P + rng.normal(scale=jitter_rel * d_nn, size=P.shape) * w
    P[:, 0, :] = pos[src]
    P[:, -1, :] = pos[tgt]

    # ステップ幅は各エッジのサンプル間隔に比例させる（折れ線の鎖としての安定限界）。
    # さらに実行時に n で割る（下の前処理）。張力項は展開すると
    #   disp ≈ eta · n · (離散ラプラシアン)
    # なので実効的なバネ係数が eta·n になり、密な領域では n >> 1 で発散する。
    # n で割れば実効係数が eta に揃う。正の対角スケーリングなので
    # 勾配がゼロになる点（= 測地線）は動かさない。
    step = eta * (np.linalg.norm(pos[tgt] - pos[src], axis=1) / (n_samples - 1))
    step = np.maximum(step, 1e-9)[:, None, None]

    field = build_potential_field(pos, rg_arr, B_CRIT_OVER_RG * rg,
                                  grid_size, with_phi=True)
    excl = build_exclusion(src, tgt, exclusion_hops) if exclusion else None
    if verbose:
        print(f"   d_nn = {d_nn:.1f}px → r_g = {rg:.2f}px, "
              f"b_c = {B_CRIT_OVER_RG * rg:.1f}px, grid = {grid_size:.1f}px")
        print(f"   最近傍間隔での偏向角 δφ = 2·rg_rel = {2 * rg_rel:.3f} rad")
        if excl is not None:
            print(f"   除外集合の平均サイズ: {excl[1].mean():.1f} ノード/エッジ")

    bw = dens_bw_rel * d_nn
    dens_step = dens_step_rel * d_nn
    hist = []
    # 重球法。素の勾配降下は収束が遅く（eta を変えると途中の形が変わってしまう）、
    # 実用的な反復回数で測地線まで到達しないため。固定点は変わらない。
    vel = np.zeros_like(P)
    for it in range(n_iterations):
        # n = 1 - Φ（Φ はグリッド上で負）。∇n = -∇Φ なので D = +∇Φ。
        n_node = 1.0 - sample_scalar(field, P, "phi")
        D = sample_grad(field, P)
        if excl is not None:
            n_ex, d_ex = exclusion_n_and_grad(P, pos, rg_arr, *excl)
            n_node -= n_ex
            D -= d_ex
        if track or (verbose and (it + 1) % 20 == 0):
            # L は「更新前の P と、その P で評価した n」で測る（整合させるため）
            ell_now = np.linalg.norm(np.diff(P, axis=1), axis=2)
            nbar_now = 0.5 * (n_node[:, :-1] + n_node[:, 1:])
            opt = float((nbar_now * ell_now).sum())
            hist.append(opt)
            if verbose and (it + 1) % 20 == 0:
                print(f"   iter {it+1}/{n_iterations}  光路長 L = {opt:.6g}  "
                      f"幾何長 = {total_length(P):.0f}")
        g, ds = fermat_gradient(P, n_node, D)
        vel = momentum * vel + g / np.maximum(n_node, 1e-9)[..., None]
        disp = step * vel
        if dens_step > 0:
            disp += (dens_sign * dens_step) * edge_density_grad(P, bw, dens_grid) * w
            bw = max(bw * dens_bw_decay, dens_grid)
        P = P + disp
        P[:, 0, :] = pos[src]
        P[:, -1, :] = pos[tgt]
        if resample:
            P = resample_uniform(P, pos[src], pos[tgt])
    return (P, hist) if track else P


def main():
    p = argparse.ArgumentParser(
        description="フェルマーの原理による重力レンズ・エッジバンドリング")
    p.add_argument("--dataset", default=str(SCRIPT_DIR / "eurosis.json"))
    p.add_argument("--out", default=None)
    p.add_argument("--png", default=None)
    p.add_argument("--rg-rel", type=float, default=0.12,
                   help="r_g / d_nn。δφ = 2*rg_rel [rad]")
    p.add_argument("--eta", type=float, default=0.3, help="降下ステップ / サンプル間隔")
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--samples", type=int, default=50)
    p.add_argument("--grid-rel", type=float, default=0.25)
    p.add_argument("--rg-mode", default="uniform", choices=["uniform", "degree"])
    p.add_argument("--jitter-rel", type=float, default=0.02)
    p.add_argument("--no-exclusion", action="store_true")
    p.add_argument("--exclusion-hops", type=int, default=1)
    p.add_argument("--no-resample", action="store_true")
    p.add_argument("--dens-step-rel", type=float, default=0.0)
    p.add_argument("--dens-bw-rel", type=float, default=3.0)
    p.add_argument("--dens-sign", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    ids, pos, src, tgt = load_dataset(a.dataset)
    print(f"{Path(a.dataset).name}: {len(pos)} nodes, {len(src)} edges")
    P = run_bundling(pos, src, tgt, rg_rel=a.rg_rel, eta=a.eta,
                     n_iterations=a.iterations, n_samples=a.samples,
                     grid_rel=a.grid_rel, rg_mode=a.rg_mode,
                     jitter_rel=a.jitter_rel, exclusion=not a.no_exclusion,
                     exclusion_hops=a.exclusion_hops, resample=not a.no_resample,
                     dens_step_rel=a.dens_step_rel, dens_bw_rel=a.dens_bw_rel,
                     dens_sign=a.dens_sign, momentum=a.momentum, seed=a.seed)
    L0 = float(np.linalg.norm(pos[tgt] - pos[src], axis=1).sum())
    print(f"Total edge length: {total_length(P):.2f}  (直線の {total_length(P)/L0:.4f} 倍)")

    tag = f"rg{a.rg_rel:g}_eta{a.eta:g}"
    if a.dens_step_rel > 0:
        tag += f"_d{a.dens_step_rel:g}b{a.dens_bw_rel:g}"
    out = a.out or str(SCRIPT_DIR / "results" /
                       f"{Path(a.dataset).stem}_fermat_{tag}_result.json")
    save_result(P, out)
    print(f"{out} に保存しました。")
    if a.png:
        save_png(P, pos, a.png, title=f"Fermat  {tag}")
        print(f"{a.png} に保存しました。")


if __name__ == "__main__":
    main()
