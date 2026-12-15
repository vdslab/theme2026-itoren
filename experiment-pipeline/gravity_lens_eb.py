"""
重力レンズ着想のエッジバンドリング（改良版 / 除外方式）

ノード = 質量を持つ星、エッジ = 光。エッジは端点が固定されているので、
光路長 ∫n ds (n = 1 - 2Φ/c²) を最小にする光線と同じ問題になる。
→ 力は反発 (force = +∇Φ, Φ = -Σ m/√(r²+ε²))。符号は変えない。

test2.py からの変更点:
  1. 近傍密度での質量の割り算 (DENSITY_RADIUS / GRAVITY_DECAY) を廃止。
     場は全ノードの合計で作り、エッジごとに「自分の端点 s,t にグラフ上で隣接する
     ノード (1-hop 近傍) + s,t 自身」の寄与だけを解析的に差し引く（除外方式）。
     → クラスタ内のエッジは弾き出されず、通り抜けるエッジにはクラスタが重いまま残る。
  2. 場のクリップ (MAX_POTENTIAL) を廃止し、星ごとのソフトニング -m/√(r²+ε²) にする。
  3. 力はタイルの値ではなく双線形補間 (map_coordinates order=1) で取る。
  4. 端点付近は重み sin(πt) で力を弱める。
  5. 全エッジを (E, N, 2) 配列にまとめてベクトル化（Python の三重ループを廃止）。
  6. DEFAULT_NODE_MASS と STEP_SIZE は積でしか効かないので STEP=1 固定、mass が強さの唯一の軸。
  7. 直線がノードの真上を通ると横に動けないので、初期値に小さな揺らぎを入れる。
  8. (任意) KDEEB と同じエッジ密度による引力項。

勾配の整合性について:
  グリッドには Φ を置いて有限差分を取るのではなく、∇Φ の解析式そのものを
  FFT 畳み込みで評価して置いている。差し引く側（除外ノード）も同じ解析式なので、
  グリッド側と補正側で式が食い違わない。残る誤差は双線形補間の分だけで、
  eurosis では実測で中央値 0.03%（GRID_SIZE=25, ε=100）。
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.signal import fftconvolve

SCRIPT_DIR = Path(__file__).resolve().parent
WINDOW_SIZE = 10000.0   # evaluate.py と同じ座標系


# ---------------------------------------------------------------- データ読み込み
def load_dataset(path):
    """データセット JSON を読み、ノード座標を原点合わせ + WINDOW_SIZE スケールに正規化。
    evaluate.py の load_nodes_edges と同じ正規化なので座標系が一致する。"""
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
    src, tgt = [], []
    for e in json_edges:
        src.append(idx_of[str(e["source"])])
        tgt.append(idx_of[str(e["target"])])
    return node_ids, pos, np.array(src), np.array(tgt)


def build_adjacency(src, tgt):
    adj = defaultdict(set)
    for s, t in zip(src, tgt):
        if s != t:
            adj[int(s)].add(int(t))
            adj[int(t)].add(int(s))
    return adj


def build_exclusion(src, tgt, hops=1):
    """エッジごとの除外集合を ragged 配列として組む。
    hops=1 なら {s, t} ∪ N(s) ∪ N(t)、hops=2 ならさらにその隣接まで広げる。

    hops を上げる理由: 1-hop だけだと、大きくて疎なクラスタでは
    「自分のクラスタなのに除外されないノード」が多数残り、クラスタ内のエッジが
    その残りの質量に外へ押し出されてしまう。クラスタの広がりに対して
    除外の届く範囲が足りないときは 2-hop にする。
    ただし hops を上げるほど除外集合が膨らみ（計算量が増え）、
    通り抜けエッジ側でも避けるべき質量を消してしまうので、効果と副作用は実測で見る。

    reduceat で (E,2) に畳み込めるよう、エッジ順に並べた平坦配列 + オフセットで返す。"""
    adj = build_adjacency(src, tgt)
    flat = []
    counts = np.empty(len(src), dtype=np.int64)
    for j, (s, t) in enumerate(zip(src, tgt)):
        ex = {int(s), int(t)} | adj[int(s)] | adj[int(t)]
        for _ in range(hops - 1):
            ex = ex | {u for v in ex for u in adj[v]}
        flat.extend(ex)
        counts[j] = len(ex)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    return np.asarray(flat, dtype=np.int64), counts, offsets


# ---------------------------------------------------------------- ポテンシャル場
_FIELD_CACHE = {}


def _cic_deposit(pos, mass, origin, grid_size, n):
    """ノードの質量をグリッドに双線形(CIC)で配分する。最近傍セルに丸めるのと違い
    誤差が格子幅の2次になるので、ソフトニング長 ε より格子が粗くても場がほとんど狂わない。"""
    fx = (pos[:, 0] - origin) / grid_size - 0.5
    fy = (pos[:, 1] - origin) / grid_size - 0.5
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


def build_potential_field(pos, mass, eps, grid_size, pad_frac=0.15, with_phi=True):
    """Φ = -Σ m/√(r²+ε²) の勾配 ∇Φ をグリッド上に作る。
    場は全ノードの合計（質量を近傍密度で割らない）。クリップもしない。
    エッジが外へ膨らんでも力が定義されるよう、キャンバスの外に pad_frac の余白を取る。

    有限差分 (np.gradient) ではなく、∇Φ の解析式そのものを畳み込みで評価する:
        ∇Φ(p) = Σ_i m_i (p - p_i) / (|p - p_i|² + ε²)^{3/2}
    これは差し引く側（除外ノードの解析式）と同じ式なので、グリッドの値と
    解析的な補正の食い違いが残らない。1/r は長距離なので FFT 畳み込みで一括計算する
    （ノード単位の素朴なループより ~50 倍速い）。"""
    key = (float(eps), float(grid_size), float(pad_frac), pos.shape[0],
           float(mass[0]), float(np.sum(mass)), float(pos[0, 0]), bool(with_phi))
    if key in _FIELD_CACHE:
        return _FIELD_CACHE[key]
    pad = pad_frac * WINDOW_SIZE
    origin = -pad
    n = int(math.ceil((WINDOW_SIZE + 2 * pad) / grid_size))
    if eps <= 0:
        # ε=0 だとカーネルの中心が 1/0 = inf になり、畳み込み全体が NaN になる。
        # 質量ゼロ（場を無効にしたい）の場合も含め、ゼロ場を返す。
        z = np.zeros((n, n))
        return {"phi": z.copy() if with_phi else None, "gx": z, "gy": z.copy(),
                "origin": origin, "grid": grid_size, "n": n}
    # 畳み込みは float32 で行う。カーネルは (2n-1)² と大きく、その作業領域が
    # メモリのピークを決めるため。双線形補間で入る誤差（実測 中央値 0.03%）のほうが
    # float32 の丸め（~1e-6）よりずっと大きいので、精度は実質落ちない。
    Mg = _cic_deposit(pos, mass, origin, grid_size, n).astype(np.float32)

    off = ((np.arange(2 * n - 1) - (n - 1)) * grid_size).astype(np.float32)
    sl = slice(n - 1, 2 * n - 1)
    R2 = off[None, :] ** 2 + off[:, None] ** 2 + np.float32(eps * eps)
    inv = R2 * np.sqrt(R2)
    np.reciprocal(inv, out=inv)                   # inv = 1/(r²+ε²)^{3/2}

    # カーネルは1枚ずつ作って畳み込み、すぐ捨てる（2枚同時に持たない）
    ker = off[None, :] * inv                      # DX * inv
    gx = fftconvolve(Mg, ker, mode="full")[sl, sl].astype(np.float64)
    ker = off[:, None] * inv                      # DY * inv
    gy = fftconvolve(Mg, ker, mode="full")[sl, sl].astype(np.float64)
    del ker, inv
    if with_phi:                                  # phi は可視化にしか使わない
        np.sqrt(R2, out=R2)
        np.reciprocal(R2, out=R2)
        phi = -fftconvolve(Mg, R2, mode="full")[sl, sl].astype(np.float64)
    else:
        phi = None
    del R2

    out = {"phi": phi, "gx": gx, "gy": gy, "origin": origin, "grid": grid_size, "n": n}
    # 掃引では設定ごとに別の場を作るので、放っておくとキャッシュが積み上がる。
    if len(_FIELD_CACHE) >= 4:
        _FIELD_CACHE.clear()
    _FIELD_CACHE[key] = out
    return out


def sample_grad(field, P):
    """(E,N,2) の点列位置で ∇Φ を双線形補間して (E,N,2) で返す。"""
    fx = (P[..., 0] - field["origin"]) / field["grid"] - 0.5
    fy = (P[..., 1] - field["origin"]) / field["grid"] - 0.5
    coords = np.stack([fy.ravel(), fx.ravel()])
    gx = map_coordinates(field["gx"], coords, order=1, mode="nearest")
    gy = map_coordinates(field["gy"], coords, order=1, mode="nearest")
    return np.stack([gx.reshape(fx.shape), gy.reshape(fy.shape)], axis=-1)


def exclusion_grad(P, pos, mass, eps, excl_flat, counts, offsets, out=None):
    """除外ノードの ∇Φ を解析式で合計し (E,N,2) で返す（これを差し引く）。
    Φ_q(p) = -m/√(|p-q|²+ε²) なので ∇Φ_q(p) = m (p-q) / (|p-q|²+ε²)^{3/2}。
    サンプル index ごとに (M,2) で処理してメモリを抑える（M = Σ|除外集合|）。"""
    E, N, _ = P.shape
    if out is None:
        out = np.empty((E, N, 2))
    qpos = pos[excl_flat]
    qm = mass[excl_flat][:, None]
    e2 = eps * eps
    starts = offsets[:-1]
    for k in range(N):
        diff = np.repeat(P[:, k, :], counts, axis=0) - qpos
        # 端点は自分自身が除外集合に入るので diff=0 になりうる（ε=0 のとき 0/0）
        r2 = np.maximum(diff[:, 0] ** 2 + diff[:, 1] ** 2 + e2, 1e-12)
        g = qm * diff / (r2 * np.sqrt(r2))[:, None]
        out[:, k, :] = np.add.reduceat(g, starts, axis=0)
    return out


# ---------------------------------------------------------------- エッジ密度項
def edge_density_grad(P, bandwidth, grid_size, pad_frac=0.15):
    """KDEEB と同じエッジ密度 ρ の勾配（単位ベクトル化して返す）。
    サンプル点をグリッドに積んでガウシアンで平滑化したものを ρ とする。"""
    pad = pad_frac * WINDOW_SIZE
    origin = -pad
    span = WINDOW_SIZE + 2 * pad
    n = int(math.ceil(span / grid_size))
    ix = np.clip(((P[..., 0] - origin) / grid_size).astype(np.int64), 0, n - 1).ravel()
    iy = np.clip(((P[..., 1] - origin) / grid_size).astype(np.int64), 0, n - 1).ravel()
    rho = np.bincount(iy * n + ix, minlength=n * n).astype(float).reshape(n, n)
    rho = gaussian_filter(rho, sigma=max(bandwidth / grid_size, 0.5), mode="constant")
    gy, gx = np.gradient(rho)
    fx = (P[..., 0] - origin) / grid_size - 0.5
    fy = (P[..., 1] - origin) / grid_size - 0.5
    coords = np.stack([fy.ravel(), fx.ravel()])
    sx = map_coordinates(gx, coords, order=1, mode="nearest").reshape(fx.shape)
    sy = map_coordinates(gy, coords, order=1, mode="nearest").reshape(fy.shape)
    g = np.stack([sx, sy], axis=-1)
    norm = np.linalg.norm(g, axis=-1, keepdims=True)
    return np.divide(g, norm, out=np.zeros_like(g), where=norm > 1e-12)


# ---------------------------------------------------------------- 本体
def run_bundling(pos, src, tgt,
                 mass=3000.0, eps=100.0, kp=0.3, spring_substeps=3,
                 n_iterations=50, n_samples=50, grid_size=25.0,
                 step_decay=1.0, jitter=2.0, exclusion=True, exclusion_hops=1,
                 dens_step=0.0, dens_bandwidth=300.0, dens_grid=50.0,
                 dens_bandwidth_decay=1.0, dens_sign=1.0,
                 max_step_frac=1.0, seed=0, verbose=True):
    """除外方式の重力レンズバンドリング。戻り値は (E, n_samples, 2)。

    mass        : ノード質量。STEP_SIZE は積でしか効かないので STEP=1 固定、ここが強さの唯一の軸。
    eps         : 星ごとのソフトニング長（星の半径に相当）。発散対策はここだけで行う。
    kp          : バネ（ラプラシアン平滑化）係数。0.5 が Jacobi 更新の安定限界。
    exclusion   : True で近傍の寄与を差し引く（除外方式）。False で全ノード合計のまま。
    exclusion_hops: 除外を何ホップ先まで広げるか。1 = {s,t} と 1-hop 近傍のみ。
    dens_step   : エッジ密度項の 1 iteration あたりの移動量 [px]。0 で無効。
    dens_sign   : +1 で ∇ρ 方向（= KDEEB と同じ、密な所へ寄る引力）。-1 で逆向き。
    max_step_frac: 1 ステップの移動量をサンプル間隔の何倍までに制限するか（安定化）。
    """
    rng = np.random.default_rng(seed)
    mass_arr = np.full(len(pos), float(mass))

    # --- 初期化: 直線 + 小さな揺らぎ（真上を通ると横に動けないため）
    t = np.linspace(0.0, 1.0, n_samples)[None, :, None]
    P = pos[src][:, None, :] * (1 - t) + pos[tgt][:, None, :] * t
    w = np.sin(np.pi * t)                                    # 端点重み (1,N,1)
    if jitter > 0:
        P = P + rng.normal(scale=jitter, size=P.shape) * w
    P[:, 0, :] = pos[src]
    P[:, -1, :] = pos[tgt]

    seg = np.linalg.norm(pos[tgt] - pos[src], axis=1) / (n_samples - 1)
    max_step = (max_step_frac * np.maximum(seg, 1e-9))[:, None]

    field = build_potential_field(pos, mass_arr, eps, grid_size)
    excl = build_exclusion(src, tgt, exclusion_hops) if exclusion else None
    if verbose and excl is not None:
        print(f"   除外集合の平均サイズ: {excl[1].mean():.1f} ノード/エッジ")
    mult = 1.0
    bw = dens_bandwidth

    for it in range(n_iterations):
        disp = sample_grad(field, P)                          # +∇Φ = 反発
        if excl is not None:
            disp -= exclusion_grad(P, pos, mass_arr, eps, *excl)
        disp *= mult
        if dens_step > 0:
            disp += (dens_sign * dens_step * mult) * edge_density_grad(P, bw, dens_grid)
            bw *= dens_bandwidth_decay
        disp *= w                                             # 端点付近は弱める
        mag = np.linalg.norm(disp, axis=-1)
        over = mag > max_step
        if np.any(over):
            disp *= np.where(over, max_step / np.maximum(mag, 1e-12), 1.0)[..., None]
        P = P + disp

        # --- バネ張力（ラプラシアン平滑化）。kp<=0.5 の安定した一手を複数回。
        for _ in range(spring_substeps):
            P[:, 1:-1, :] += kp * (P[:, :-2, :] + P[:, 2:, :] - 2 * P[:, 1:-1, :])
        P[:, 0, :] = pos[src]
        P[:, -1, :] = pos[tgt]

        mult *= step_decay
        if verbose and (it + 1) % 10 == 0:
            print(f"   iter {it+1}/{n_iterations}  total length = {total_length(P):.0f}")
    return P


def total_length(P):
    return float(np.linalg.norm(np.diff(P, axis=1), axis=2).sum())


# ---------------------------------------------------------------- 可視化・保存
def save_result(P, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([[[round(float(x), 2), round(float(y), 2)] for x, y in e] for e in P], f)


def save_png(P, pos, path, title="", field=None, dpi=110):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    fig, ax = plt.subplots(figsize=(9, 9))
    if field is not None:
        n, g, o = field["n"], field["grid"], field["origin"]
        ax.imshow(np.log1p(-field["phi"]), cmap="bone_r", origin="lower",
                  extent=[o, o + n * g, o, o + n * g], alpha=0.35)
    lc = np.stack([P[:, :-1, :], P[:, 1:, :]], axis=2).reshape(-1, 2, 2)
    ax.add_collection(LineCollection(lc, colors="cyan", linewidths=0.4, alpha=0.35))
    ax.scatter(pos[:, 0], pos[:, 1], s=4, c="magenta", zorder=10)
    m = 0.08 * WINDOW_SIZE
    ax.set_xlim(-m, WINDOW_SIZE + m)
    ax.set_ylim(-m, WINDOW_SIZE + m)
    ax.set_aspect("equal")
    ax.set_facecolor("black")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="重力レンズ着想のエッジバンドリング（除外方式）")
    p.add_argument("--dataset", default=str(SCRIPT_DIR / "eurosis.json"))
    p.add_argument("--out", default=str(SCRIPT_DIR / "results" / "eurosis_gravlens_result.json"))
    p.add_argument("--png", default=None)
    p.add_argument("--mass", type=float, default=3000.0)
    p.add_argument("--eps", type=float, default=100.0)
    p.add_argument("--kp", type=float, default=0.3)
    p.add_argument("--spring-substeps", type=int, default=3)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--samples", type=int, default=50)
    p.add_argument("--grid", type=float, default=25.0)
    p.add_argument("--step-decay", type=float, default=1.0)
    p.add_argument("--jitter", type=float, default=2.0)
    p.add_argument("--no-exclusion", action="store_true", help="近傍の差し引きをしない")
    p.add_argument("--exclusion-hops", type=int, default=1, help="除外を広げるホップ数")
    p.add_argument("--dens-step", type=float, default=0.0)
    p.add_argument("--dens-bandwidth", type=float, default=300.0)
    p.add_argument("--dens-grid", type=float, default=50.0)
    p.add_argument("--dens-bandwidth-decay", type=float, default=1.0)
    p.add_argument("--dens-sign", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    node_ids, pos, src, tgt = load_dataset(a.dataset)
    print(f"{Path(a.dataset).name}: {len(pos)} nodes, {len(src)} edges")
    P = run_bundling(pos, src, tgt, mass=a.mass, eps=a.eps, kp=a.kp,
                     spring_substeps=a.spring_substeps, n_iterations=a.iterations,
                     n_samples=a.samples, grid_size=a.grid, step_decay=a.step_decay,
                     jitter=a.jitter, exclusion=not a.no_exclusion,
                     exclusion_hops=a.exclusion_hops,
                     dens_step=a.dens_step, dens_bandwidth=a.dens_bandwidth,
                     dens_grid=a.dens_grid, dens_bandwidth_decay=a.dens_bandwidth_decay,
                     dens_sign=a.dens_sign, seed=a.seed)
    print(f"Total edge length: {total_length(P):.2f}")
    save_result(P, a.out)
    print(f"{a.out} に保存しました。")
    if a.png:
        f = build_potential_field(pos, np.full(len(pos), a.mass), a.eps, a.grid)
        save_png(P, pos, a.png,
                 title=f"mass={a.mass} eps={a.eps} kp={a.kp} dens_step={a.dens_step}", field=f)
        print(f"{a.png} に保存しました。")


if __name__ == "__main__":
    main()
