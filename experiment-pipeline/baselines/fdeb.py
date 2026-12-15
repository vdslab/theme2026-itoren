"""FDEB: Force-Directed Edge Bundling（Holten & van Wijk, EuroVis 2009）の実装。

原論文の手順どおり:
  ・エッジを分割点の列として持ち、各サイクルで分割数 P を倍にする（P0 = 1）
  ・分割点に働く力 = 自エッジのばね（隣の分割点へ、係数 kP = K / (|P|·(P+1))）
                  + 互換なエッジ Q の同じ番号の分割点への引力 Ce(P,Q) / |p_i − q_i|
  ・互換性 Ce = 角度 Ca × 長さ Cs × 位置 Cp × 可視性 Cv。Ce が閾値以上の組だけが相互作用する
  ・各サイクルで移動量 S を半分、反復回数 I を 2/3 倍
既定値は原論文の値: K=0.1, S0=0.04, I0=50, P0=1, C=6, 反復の減衰 2/3。

力の式はばね項（無次元）と引力項（1/長さ）の次元が異なるため、結果は座標の大きさに依存する。
そこで描画範囲を DRAW_SIZE = 1000 単位（画面の画素の大きさ）に正規化して固定し、
S0 と K は eurosis での調整の対象にする（d3 版は 0〜10000 の座標をそのまま渡していたため、
ほとんど束ねていなかった）。
グラフは無向として扱い、向きが逆の互換エッジは分割点の対応を反転させる。

    python baselines/fdeb.py --dataset eurosis.json --out out.json [--K 0.1 --S0 0.04 ...]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from common_io import load_dataset, resample, save

DRAW_SIZE = 1000.0
R_MIN = 1.0      # 引力の距離の下限（DRAW_SIZE の 0.1%）。数値の安定のためだけに使う


def compatibility(A: np.ndarray, B: np.ndarray, threshold: float, chunk: int = 256):
    """全エッジ対の互換性 Ce を計算し、閾値以上の (i, j, Ce, flip) を返す（i < j）。

    A, B: (E,2) 各エッジの端点。flip は Q の向きを反転して対応させるかどうか。"""
    E = len(A)
    V = B - A
    L = np.linalg.norm(V, axis=1)
    L = np.where(L < 1e-12, 1e-12, L)
    M = 0.5 * (A + B)
    out_i, out_j, out_c, out_f = [], [], [], []
    for s in range(0, E, chunk):
        sl = slice(s, min(s + chunk, E))
        Vi, Li, Mi, Ai = V[sl, None, :], L[sl, None], M[sl, None, :], A[sl, None, :]
        dot = np.einsum("ijk,jk->ij", Vi, V)
        Ca = np.abs(dot) / (Li * L[None, :])
        lavg = 0.5 * (Li + L[None, :])
        Cs = 2.0 / (lavg / np.minimum(Li, L[None, :]) + np.maximum(Li, L[None, :]) / lavg)
        Cp = lavg / (lavg + np.linalg.norm(Mi - M[None, :, :], axis=2))
        # 可視性: Q の両端を P の直線に射影した区間 I と P の中点の関係（と逆向き）
        def vis(Ap, Vp, Lp, Mp, Aq, Bq):
            u = Vp / Lp[..., None]
            t0 = np.einsum("...k,...k->...", Aq - Ap, u)
            t1 = np.einsum("...k,...k->...", Bq - Ap, u)
            I0 = Ap + t0[..., None] * u
            I1 = Ap + t1[..., None] * u
            Im = 0.5 * (I0 + I1)
            den = np.linalg.norm(I0 - I1, axis=-1)
            v = 1.0 - 2.0 * np.linalg.norm(Mp - Im, axis=-1) / np.where(den < 1e-12, 1e-12, den)
            return np.where(den < 1e-12, 0.0, np.maximum(v, 0.0))
        shape = (Vi.shape[0], E, 2)
        Cv = np.minimum(
            vis(np.broadcast_to(Ai, shape), np.broadcast_to(Vi, shape), np.broadcast_to(Li, shape[:2]),
                np.broadcast_to(Mi, shape), np.broadcast_to(A[None], shape), np.broadcast_to(B[None], shape)),
            vis(np.broadcast_to(A[None], shape), np.broadcast_to(V[None], shape), np.broadcast_to(L[None], shape[:2]),
                np.broadcast_to(M[None], shape), np.broadcast_to(Ai, shape), np.broadcast_to(B[sl][:, None], shape)))
        Ce = Ca * Cs * Cp * Cv
        ii, jj = np.nonzero(Ce >= threshold)
        keep = (ii + s) < jj
        ii, jj = ii[keep], jj[keep]
        out_i.append(ii + s)
        out_j.append(jj)
        out_c.append(Ce[ii, jj])
        out_f.append(dot[ii, jj] < 0)
    return (np.concatenate(out_i), np.concatenate(out_j),
            np.concatenate(out_c), np.concatenate(out_f))


def subdivide(P: np.ndarray, n_seg: int) -> np.ndarray:
    """(E, m, 2) の折れ線を、弧長で等間隔に n_seg 区間（n_seg+1 点）へ取り直す。"""
    E, m, _ = P.shape
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    arc = np.concatenate([np.zeros((E, 1)), np.cumsum(seg, axis=1)], axis=1)
    tot = np.where(arc[:, -1:] < 1e-12, 1.0, arc[:, -1:])
    u = arc / tot
    t = np.linspace(0.0, 1.0, n_seg + 1)
    out = np.empty((E, n_seg + 1, 2))
    for e in range(E):
        out[e, :, 0] = np.interp(t, u[e], P[e, :, 0])
        out[e, :, 1] = np.interp(t, u[e], P[e, :, 1])
    return out


def fdeb(A, B, K=0.1, S0=0.04, I0=50, P0=1, C=6, I_rate=2 / 3, threshold=0.6, verbose=True):
    E = len(A)
    L0 = np.linalg.norm(B - A, axis=1)
    L0 = np.where(L0 < 1e-12, 1e-12, L0)
    t0 = time.perf_counter()
    ci, cj, cw, cf = compatibility(A, B, threshold)
    if verbose:
        print(f"compatible pairs: {len(ci)} ({time.perf_counter() - t0:.1f}s)")

    def pull(d):
        """引力（原論文: 大きさ Ce / r、向きは相手の点へ）。
        r → 0 で発散して陽解法が壊れるので、r < R_MIN では大きさを Ce / R_MIN で頭打ちにする。
        距離 0 の組（重なった点）は向きが決まらないので力なし。"""
        r = np.sqrt(np.einsum("pnk,pnk->pn", d, d))[..., None]
        return np.where(r > 1e-12, d / np.maximum(r, 1e-12) / np.maximum(r, R_MIN), 0.0) * cw[:, None, None]

    P = np.stack([A, B], axis=1)            # (E, 2, 2)
    n_sub, S, I = P0, S0, float(I0)          # n_sub = 分割点の数（端点を除く）
    flip = cf[:, None, None]
    for cyc in range(C):
        P = subdivide(P, n_sub + 1)         # (E, n_sub+2, 2)
        kP = K / (L0 * (n_sub + 1))         # 区間ごとのばね係数
        for _ in range(int(round(I))):
            inner = P[:, 1:-1, :]
            spring = kP[:, None, None] * (P[:, :-2, :] + P[:, 2:, :] - 2 * inner)
            Pi, Pj = P[ci][:, 1:-1, :], P[cj][:, 1:-1, :]
            Pj_al = np.where(flip, Pj[:, ::-1, :], Pj)   # i の k 番目に対応する j の点
            Pi_al = np.where(flip, Pi[:, ::-1, :], Pi)   # j の k 番目に対応する i の点
            elec = np.zeros_like(inner)
            np.add.at(elec, ci, pull(Pj_al - Pi))
            np.add.at(elec, cj, pull(Pi_al - Pj))
            P[:, 1:-1, :] = inner + S * (spring + elec)
        if verbose:
            print(f"cycle {cyc + 1}/{C}: P={n_sub}, S={S:.4g}, I={int(round(I))} "
                  f"({time.perf_counter() - t0:.1f}s)")
        n_sub *= 2
        S *= 0.5
        I *= I_rate
    return P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=float, default=0.1)
    ap.add_argument("--S0", type=float, default=0.04)
    ap.add_argument("--I0", type=int, default=50)
    ap.add_argument("--C", type=int, default=6)
    ap.add_argument("--threshold", type=float, default=0.6)
    a = ap.parse_args()

    _, pos, edges = load_dataset(a.dataset)
    lo, ext = pos.min(axis=0), (pos.max(axis=0) - pos.min(axis=0)).max()
    unit = (pos - lo) / ext * DRAW_SIZE     # 描画範囲を DRAW_SIZE に正規化
    src = np.array([s for s, _ in edges])
    tgt = np.array([t for _, t in edges])
    print(f"nodes={len(pos)}, edges={len(edges)}, K={a.K}, S0={a.S0}, I0={a.I0}, "
          f"C={a.C}, threshold={a.threshold}")
    P = fdeb(unit[src], unit[tgt], K=a.K, S0=a.S0, I0=a.I0, C=a.C, threshold=a.threshold)
    save([resample(p / DRAW_SIZE * ext + lo) for p in P], a.out)


if __name__ == "__main__":
    main()
