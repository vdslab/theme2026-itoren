"""
シュバルツシルト半径によるエッジバンドリング。

参考: 福江純「目で視る相対論 6. 光の路」天文月報 1988年11月 (相対性理論.pdf)

----------------------------------------------------------------------
1. 物理
----------------------------------------------------------------------
弱い重力場で、質量 M の天体から最短距離 p を通る光の曲がる角は (PDF 式(1))

        δφ = 4GM / (c² p)

シュバルツシルト半径 r_g = 2GM/c² を使うと、これは

        δφ = 2 r_g / p                                            … (★)

となり、天体の性質が r_g ただ1つに縮約される。これが本実装の出発点。

経路に沿った偏向率（単位弧長あたりに曲がる角）は、衝突パラメータ b、
光線に沿った座標 s（最近接点が s=0）として

        dθ/ds = r_g · b / r³        ,  r² = b² + s²

で、これを s について -∞〜∞ で積分すると ∫ r_g b/(b²+s²)^{3/2} ds = 2 r_g / b
となり (★) に一致する。ベクトルで書けば、位置 p にある光線が星 q から受ける
偏向ベクトル場は

        D(p) = r_g (p - q) / |p - q|³                              … (☆)

の「光線の進行方向に垂直な成分」である（平行成分は光線を曲げない）。

----------------------------------------------------------------------
2. gravity_lens_eb.py (ソフトニング版) との違い
----------------------------------------------------------------------
(a) パラメータが減る。
    旧: 質量 m と ソフトニング長 ε が独立の2つ。
    新: r_g ただ1つ。場の強さの係数も r_g、発散を止める長さも r_g から決まる。

(b) 発散対策が物理的に決まる。
    PDF p.310-311 より、衝突パラメータには臨界値

        b_c = √(27/4) · r_g ≈ 2.598 r_g

    があり、b < b_c の光は近星点が光子半径 1.5 r_g の内側に入ってブラックホールに
    落ちる。つまり b_c より内側では (★) の弱場近似はそもそも成り立たない。
    そこで軟化を

        D(p) = r_g (p - q) / (|p - q|² + b_c²)^{3/2}

    と置く。ε は任意に選ぶ数ではなく、落ちるか落ちないかの境目そのものになる。

(c) 偏向は進行方向に垂直な成分だけを使う。
    (☆) の平行成分は光線を曲げず、離散化した曲線の上では
    「線をその向きに引き伸ばす」偽の効果しか生まない。
    垂直成分だけを使うことで、エッジが無駄に伸びるのを防ぐ。

(d) 偏向量を局所弧長 ds で重み付けする。
    δφ は経路に沿った積分なので、長いエッジほど多く曲がり、
    短いエッジ（＝クラスタ内のエッジ）はほとんど曲がらない。これは
    「クラスタ内のエッジを膨らませたくない」という要求と物理が一致する点。

(e) 除外方式・バネ張力・端点重み sin(πt)・初期の揺らぎは gravity_lens_eb.py と同じ。
    力の向きは +∇Φ（反発）のまま。

----------------------------------------------------------------------
3. パラメータ
----------------------------------------------------------------------
    rg    : シュバルツシルト半径 [px]。唯一の物理パラメータ。
            レイアウト上の典型的なノード間隔 d に対して δφ ≈ 2 rg/d なので、
            rg ≈ 0.05 d で約 0.1 rad の曲がりになる。
    gain  : 緩和ステップ [px]。偏向場と張力の釣り合い点を決める（kp との比だけが効く）。
    kp    : バネ係数（ラプラシアン平滑化）。0.5 が安定限界。
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from gravity_lens_eb import (
    WINDOW_SIZE, SCRIPT_DIR, load_dataset, build_adjacency, build_exclusion,
    build_potential_field, sample_grad, edge_density_grad, total_length,
    save_result, save_png,
)

# PDF p.310: 臨界衝突パラメータ b_c = √(27/4) r_g ≈ 2.60 r_g
B_CRIT_OVER_RG = math.sqrt(27.0 / 4.0)
# PDF p.310: 光子半径 1.5 r_g
PHOTON_SPHERE_OVER_RG = 1.5


# ---------------------------------------------------------------- r_g の決め方
def node_schwarzschild_radii(n_nodes, src, tgt, rg, mode="uniform", rg_max_ratio=4.0):
    """各ノードのシュバルツシルト半径 [px] を返す。

    uniform : 全ノード同じ r_g（既定。CLAUDE.md の「質量は一律」に対応）。
    degree  : r_g ∝ 次数。r_g = 2GM/c² なので次数を質量とみなすと r_g は次数に比例する。
              ハブほど大きな星になる。最大 rg_max_ratio 倍で頭打ちにする
              （1つのハブだけが場を支配するのを防ぐため）。
    """
    if mode == "uniform":
        return np.full(n_nodes, float(rg))
    if mode == "degree":
        deg = np.zeros(n_nodes)
        for s, t in zip(src, tgt):
            if s != t:
                deg[s] += 1
                deg[t] += 1
        mean = max(deg.mean(), 1e-9)
        scale = np.clip(deg / mean, 1.0 / rg_max_ratio, rg_max_ratio)
        return float(rg) * scale
    raise ValueError(f"unknown rg mode: {mode}")


def build_deflection_field(pos, rg_arr, grid_size, pad_frac=0.15, n_bins=8,
                           with_phi=False):
    """偏向場 D(p) = Σ_i r_g,i (p-q_i)/(|p-q_i|²+b_c,i²)^{3/2} をグリッド上に作る。

    gravity_lens_eb.build_potential_field は「係数 m、軟化長 ε」の場を FFT で作るので、
    m=r_g、ε=b_c=2.598 r_g を渡せばそのまま偏向場になる。
    r_g がノードごとに違う場合は b_c も違ってカーネルが1つに決まらないため、
    r_g を対数ビンに量子化し、ビンごとに1枚ずつ場を作って足し合わせる。"""
    if rg_arr.max() <= 0:
        # r_g = 0 は「重力を切る」設定（密度項だけの対照実験など）。
        return [build_potential_field(pos, rg_arr, 0.0, grid_size, pad_frac,
                                      with_phi=with_phi)]
    uniq = np.unique(rg_arr)
    if len(uniq) == 1:
        f = build_potential_field(pos, rg_arr, B_CRIT_OVER_RG * uniq[0],
                                  grid_size, pad_frac, with_phi=with_phi)
        return [f]
    lo, hi = np.log(uniq.min()), np.log(uniq.max())
    edges = np.linspace(lo, hi + 1e-12, n_bins + 1)
    which = np.clip(np.digitize(np.log(rg_arr), edges) - 1, 0, n_bins - 1)
    fields = []
    for b in range(n_bins):
        m = which == b
        if not m.any():
            continue
        rg_b = float(np.exp(0.5 * (edges[b] + edges[b + 1])))
        masses = np.zeros(len(pos))
        masses[m] = rg_arr[m]
        fields.append(build_potential_field(pos, masses, B_CRIT_OVER_RG * rg_b,
                                            grid_size, pad_frac,
                                            with_phi=with_phi and b == 0))
    return fields


def sample_deflection(fields, P):
    D = sample_grad(fields[0], P)
    for f in fields[1:]:
        D += sample_grad(f, P)
    return D


def exclusion_deflection(P, pos, rg_arr, excl_flat, counts, offsets):
    """除外ノードの偏向場を解析式で合計して返す（これを差し引く）。
    各ノードが自分の b_c を持つので、gravity_lens_eb.exclusion_grad と違い
    軟化長もノードごとに引く。"""
    E, N, _ = P.shape
    out = np.empty((E, N, 2))
    qpos = pos[excl_flat]
    qrg = rg_arr[excl_flat]
    qc = (B_CRIT_OVER_RG * qrg) ** 2
    qrg = qrg[:, None]
    starts = offsets[:-1]
    for k in range(N):
        diff = np.repeat(P[:, k, :], counts, axis=0) - qpos
        # 端点は自分自身が除外集合に入っているので diff=0 になりうる。
        # r_g=0（重力を切る対照）だと軟化項 qc も 0 になり 0/0 で NaN が出るため床を入れる。
        r2 = np.maximum(diff[:, 0] ** 2 + diff[:, 1] ** 2 + qc, 1e-12)
        g = qrg * diff / (r2 * np.sqrt(r2))[:, None]
        out[:, k, :] = np.add.reduceat(g, starts, axis=0)
    return out


def tangents_and_arclength(P):
    """各サンプル点での単位接ベクトル t̂ と局所弧長 ds を返す。
    ds は中央差分（前後の半分ずつ）。端点は片側のみ。"""
    d = np.empty_like(P)
    d[:, 1:-1, :] = P[:, 2:, :] - P[:, :-2, :]
    d[:, 0, :] = P[:, 1, :] - P[:, 0, :]
    d[:, -1, :] = P[:, -1, :] - P[:, -2, :]
    L = np.linalg.norm(d, axis=-1, keepdims=True)
    that = np.divide(d, L, out=np.zeros_like(d), where=L > 1e-12)
    ds = L[..., 0].copy()
    ds[:, 1:-1] *= 0.5          # 中央差分は前後2区間ぶんなので半分にする
    return that, ds


# ---------------------------------------------------------------- スケールの基準
def layout_scale(pos):
    """レイアウト固有の長さの単位 d_nn [px] = 最近傍ノード間距離の中央値。

    パラメータを px で直接持つと、その値は特定のデータセットの縮尺に合わせた
    決め打ちになってしまう（＝データにそった実装）。長さを持つパラメータは
    すべて d_nn の倍数（無次元）で指定し、実行時にここで px に直す。
    こうすると、ノード数も座標の縮尺も違うデータに同じ設定をそのまま使える。

    中央値を使うのは、外れ値（極端に孤立したノード／完全に重なったノード）に
    引きずられないため。"""
    from scipy.spatial import cKDTree
    d = cKDTree(pos).query(pos, k=min(2, len(pos)))[0][:, -1]
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 1.0


def resample_uniform(P, src_pos, tgt_pos):
    """各エッジを弧長で等間隔に取り直す（KDEEB と同じ）。

    反復のあいだに制御点が曲率の高い所へ偏ると、その付近だけ刻みが細かくなって
    弧長 ds の重みと平滑化の効きが点ごとに不均一になる。毎回取り直して防ぐ。
    端点は厳密に元のノード位置へ戻す。"""
    E, N, _ = P.shape
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    arc = np.concatenate([np.zeros((E, 1)), np.cumsum(seg, axis=1)], axis=1)
    total = arc[:, -1]
    bad = total < 1e-12                              # 長さ0の退化エッジ
    u = arc / np.where(bad, 1.0, total)[:, None]     # 0..1
    target = np.linspace(0.0, 1.0, N)

    # 行ごとの searchsorted を一括で。u は行内で単調増加なので
    # 「target 以下の要素数 - 1」が左側の区間 index になる。
    idx = np.clip((u[:, None, :] <= target[None, :, None]).sum(axis=2) - 1, 0, N - 2)
    rows = np.arange(E)[:, None]
    u0 = u[rows, idx]
    u1 = u[rows, idx + 1]
    wgt = np.divide(target[None, :] - u0, u1 - u0,
                    out=np.zeros_like(u0), where=(u1 - u0) > 1e-15)[..., None]
    out = P[rows, idx] * (1.0 - wgt) + P[rows, idx + 1] * wgt
    out[bad] = P[bad]
    out[:, 0, :] = src_pos
    out[:, -1, :] = tgt_pos
    return out


# ---------------------------------------------------------------- 本体
def run_bundling(pos, src, tgt,
                 rg_rel=0.12, gain_rel=0.35, kp=0.3, spring_substeps=3,
                 n_iterations=50, n_samples=50, grid_rel=0.25, grid_max=1400,
                 rg_mode="uniform", perpendicular=True, arclength=True,
                 step_decay=1.0, jitter_rel=0.02, exclusion=True, exclusion_hops=1,
                 dens_step_rel=0.0, dens_bw_rel=3.0, dens_grid_rel=0.6,
                 dens_bw_decay=0.97, dens_sign=1.0, dens_arclength=True,
                 resample=True,
                 max_step_frac=1.0, seed=0, verbose=True):
    """シュバルツシルト半径版。戻り値は (E, n_samples, 2)。

    長さを持つパラメータはすべて d_nn = layout_scale(pos) の倍数（無次元）:
      rg_rel        r_g / d_nn。最近傍間隔で見た偏向角は δφ = 2·rg_rel [rad]。
                    弱場近似が効くのは rg_rel <~ 0.25（δφ <~ 0.5 rad）まで。
      gain_rel      緩和ステップ / d_nn。1 反復あたり「偏向角 1 rad につき
                    gain_rel·d_nn [px] 動かす」という意味。
      jitter_rel    初期の揺らぎ / d_nn。
      grid_rel      場のグリッド間隔 / d_nn（b_c より十分細かくする）。
      dens_step_rel エッジ密度項の 1 反復あたりの移動量 / d_nn。0 で無効。
      dens_bw_rel   エッジ密度のバンド幅 / d_nn。
      dens_arclength True で密度項の移動量も局所弧長 ds に比例させる。
                    KDEEB の素の形（単位ベクトル x 固定幅）は 1 反復の移動量が
                    エッジの長さに依存しないため、短いクラスタ内エッジほど
                    相対的に大きく歪み、束ねたい長いエッジにはほとんど効かない
                    （実測: defl_intra が defl_through の 2.5〜3.6 倍）。
                    ds を掛けると本実装の他の項と扱いが揃い、長いエッジが主に動く。
                    向き（+∇ρ = 密な方へ寄る引力）と大きさの決め方は変えない。
    """
    rng = np.random.default_rng(seed)
    d_nn = layout_scale(pos)
    rg = rg_rel * d_nn
    gain = gain_rel * d_nn
    jitter = jitter_rel * d_nn
    # グリッドは b_c より十分細かく。ただし総セル数が爆発しないよう下限を設ける。
    span = WINDOW_SIZE * 1.3
    grid_size = max(grid_rel * d_nn, span / grid_max)
    dens_grid = max(dens_grid_rel * d_nn, span / grid_max)
    dens_step = dens_step_rel * d_nn
    dens_bandwidth = dens_bw_rel * d_nn

    rg_arr = node_schwarzschild_radii(len(pos), src, tgt, rg, rg_mode)

    t = np.linspace(0.0, 1.0, n_samples)[None, :, None]
    P = pos[src][:, None, :] * (1 - t) + pos[tgt][:, None, :] * t
    w = np.sin(np.pi * t)
    if jitter > 0:
        P = P + rng.normal(scale=jitter, size=P.shape) * w
    P[:, 0, :] = pos[src]
    P[:, -1, :] = pos[tgt]

    seg = np.linalg.norm(pos[tgt] - pos[src], axis=1) / (n_samples - 1)
    max_step = (max_step_frac * np.maximum(seg, 1e-9))[:, None]

    fields = build_deflection_field(pos, rg_arr, grid_size)
    excl = build_exclusion(src, tgt, exclusion_hops) if exclusion else None
    if verbose:
        print(f"   d_nn = {d_nn:.1f} px  →  r_g = {rg:.1f} px, "
              f"b_c = {B_CRIT_OVER_RG * rg:.1f} px, gain = {gain:.1f} px, "
              f"grid = {grid_size:.1f} px")
        print(f"   最近傍間隔での偏向角 δφ = 2·rg_rel = {2 * rg_rel:.3f} rad")
        if excl is not None:
            print(f"   除外集合の平均サイズ: {excl[1].mean():.1f} ノード/エッジ")
    mult = 1.0
    bw = dens_bandwidth

    for it in range(n_iterations):
        D = sample_deflection(fields, P)
        if excl is not None:
            D -= exclusion_deflection(P, pos, rg_arr, *excl)
        that, ds = tangents_and_arclength(P)
        if perpendicular:
            # 偏向は進行方向に垂直な成分だけ。平行成分は光線を曲げない。
            D -= np.sum(D * that, axis=-1, keepdims=True) * that
        if arclength:
            # δφ は経路に沿った積分。長いエッジほど曲がり、短いエッジは曲がらない。
            D = D * ds[..., None]
        disp = (gain * mult) * D
        if dens_step > 0:
            dg = edge_density_grad(P, bw, dens_grid)
            if dens_arclength:
                dg = dg * (ds / np.maximum(ds.mean(), 1e-9))[..., None]
            disp += (dens_sign * dens_step * mult) * dg
            bw = max(bw * dens_bw_decay, dens_grid)
        disp *= w
        mag = np.linalg.norm(disp, axis=-1)
        over = mag > max_step
        if np.any(over):
            disp *= np.where(over, max_step / np.maximum(mag, 1e-12), 1.0)[..., None]
        P = P + disp

        for _ in range(spring_substeps):
            P[:, 1:-1, :] += kp * (P[:, :-2, :] + P[:, 2:, :] - 2 * P[:, 1:-1, :])
        P[:, 0, :] = pos[src]
        P[:, -1, :] = pos[tgt]
        if resample:
            P = resample_uniform(P, pos[src], pos[tgt])

        mult *= step_decay
        if verbose and (it + 1) % 10 == 0:
            print(f"   iter {it+1}/{n_iterations}  total length = {total_length(P):.0f}")
    return P


# ---------------------------------------------------------------- 弱場近似の妥当性
def weak_field_report(P, pos, src, tgt, rg_arr, sample_every=5):
    """弱場近似 (★) がどれだけ成り立っているかを報告する。

    b < b_c の点は本来「ブラックホールに落ちる」領域で、δφ = 2r_g/b は使えない。
    そういう点がどれだけあるか、また最大の偏向角がいくらかを見る。
    自分の端点に接続しているノードは除いて数える（そこは必ず b→0 になるため）。"""
    from scipy.spatial import cKDTree
    adj = build_adjacency(src, tgt)
    tree = cKDTree(pos)
    bc = B_CRIT_OVER_RG * rg_arr
    pts = P[:, ::sample_every, :]
    n_inside, n_total, worst = 0, 0, 0.0
    for j in range(len(P)):
        own = {int(src[j]), int(tgt[j])} | adj[int(src[j])] | adj[int(tgt[j])]
        for p in pts[j]:
            idx = tree.query_ball_point(p, r=float(bc.max()))
            idx = [i for i in idx if i not in own]
            n_total += 1
            if any(np.linalg.norm(p - pos[i]) < bc[i] for i in idx):
                n_inside += 1
        d, i = tree.query(pts[j], k=min(8, len(pos)))
        for dd, ii in zip(d, i):
            m = [q for q, nid in enumerate(ii) if nid not in own and dd[q] > 1e-9]
            if m:
                worst = max(worst, float(np.max(2 * rg_arr[ii[m]] / dd[m])))
    return {
        "frac_inside_b_crit": n_inside / max(n_total, 1),
        "max_deflection_rad": worst,
        "b_crit_px": float(bc.mean()),
    }


def main():
    p = argparse.ArgumentParser(
        description="シュバルツシルト半径によるエッジバンドリング（無次元パラメータ）")
    p.add_argument("--dataset", default=str(SCRIPT_DIR / "eurosis.json"))
    p.add_argument("--out", default=None)
    p.add_argument("--png", default=None)
    p.add_argument("--rg-rel", type=float, default=0.12,
                   help="r_g / d_nn。最近傍間隔での偏向角は 2*rg_rel [rad]")
    p.add_argument("--gain-rel", type=float, default=0.35,
                   help="緩和ステップ / d_nn")
    p.add_argument("--kp", type=float, default=0.3)
    p.add_argument("--rg-mode", default="uniform", choices=["uniform", "degree"])
    p.add_argument("--spring-substeps", type=int, default=3)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--samples", type=int, default=50)
    p.add_argument("--grid-rel", type=float, default=0.25)
    p.add_argument("--step-decay", type=float, default=1.0)
    p.add_argument("--jitter-rel", type=float, default=0.02)
    p.add_argument("--no-perpendicular", action="store_true",
                   help="偏向を垂直成分に限らず、力の全成分を使う")
    p.add_argument("--no-arclength", action="store_true",
                   help="局所弧長での重み付けをしない")
    p.add_argument("--no-resample", action="store_true",
                   help="毎反復の等間隔リサンプルをしない")
    p.add_argument("--no-exclusion", action="store_true")
    p.add_argument("--exclusion-hops", type=int, default=1)
    p.add_argument("--dens-step-rel", type=float, default=0.0,
                   help="エッジ密度引力項の移動量 / d_nn。0 で無効")
    p.add_argument("--dens-bw-rel", type=float, default=3.0,
                   help="エッジ密度のバンド幅 / d_nn")
    p.add_argument("--dens-bw-decay", type=float, default=0.97)
    p.add_argument("--dens-sign", type=float, default=1.0,
                   help="+1 で KDEEB と同じ引力（密な方へ寄る）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report-weak-field", action="store_true")
    a = p.parse_args()

    ids, pos, src, tgt = load_dataset(a.dataset)
    print(f"{Path(a.dataset).name}: {len(pos)} nodes, {len(src)} edges")
    P = run_bundling(pos, src, tgt, rg_rel=a.rg_rel, gain_rel=a.gain_rel, kp=a.kp,
                     rg_mode=a.rg_mode, spring_substeps=a.spring_substeps,
                     n_iterations=a.iterations, n_samples=a.samples,
                     grid_rel=a.grid_rel, step_decay=a.step_decay,
                     jitter_rel=a.jitter_rel,
                     perpendicular=not a.no_perpendicular,
                     arclength=not a.no_arclength,
                     resample=not a.no_resample,
                     exclusion=not a.no_exclusion, exclusion_hops=a.exclusion_hops,
                     dens_step_rel=a.dens_step_rel, dens_bw_rel=a.dens_bw_rel,
                     dens_bw_decay=a.dens_bw_decay, dens_sign=a.dens_sign,
                     seed=a.seed)
    L = total_length(P)
    L0 = float(np.linalg.norm(pos[tgt] - pos[src], axis=1).sum())
    print(f"Total edge length: {L:.2f}  (直線の {L / L0:.4f} 倍)")

    if a.report_weak_field:
        rg_arr = node_schwarzschild_radii(len(pos), src, tgt,
                                          a.rg_rel * layout_scale(pos), a.rg_mode)
        r = weak_field_report(P, pos, src, tgt, rg_arr)
        print(f"弱場近似の確認: b < b_c({r['b_crit_px']:.1f}px) の点 "
              f"{r['frac_inside_b_crit']*100:.2f}% / 最大偏向角 "
              f"{r['max_deflection_rad']:.3f} rad")

    tag = f"rg{a.rg_rel:g}_g{a.gain_rel:g}_k{a.kp:g}"
    if a.dens_step_rel > 0:
        tag += f"_d{a.dens_step_rel:g}b{a.dens_bw_rel:g}"
    out = a.out or str(SCRIPT_DIR / "results" /
                       f"{Path(a.dataset).stem}_schwarz_{tag}_result.json")
    save_result(P, out)
    print(f"{out} に保存しました。")
    if a.png:
        save_png(P, pos, a.png, title=f"Schwarzschild  {tag}")
        print(f"{a.png} に保存しました。")


if __name__ == "__main__":
    main()
