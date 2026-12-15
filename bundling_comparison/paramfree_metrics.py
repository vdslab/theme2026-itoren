"""
「エッジの束がノードクラスタを通過し、始点・終点が区別しにくくなる」問題を測る、
調整パラメータを一切持たない評価指標の候補8つを比較するスクリプト。
(半径・閾値・クラスタ定義・カーネル幅など、利用者が決める値がない指標だけを扱う)

使い方:
    python paramfree_metrics.py synthetic
    python paramfree_metrics.py real 名前=結果.json ... --dataset ../eurosis.json --label eurosis

記法
----
G=(V,E)、ノードvの座標 p_v、エッジ e=(s_e,t_e) の描画曲線 γ_e:[0,1]→R^2。
    d(v,e)   = min_u ||p_v - γ_e(u)||                 ノードとエッジ曲線の最短距離
    d_end(v,e) = min(||p_v - p_{s_e}||, ||p_v - p_{t_e}||)   ノードとエッジ端点の距離
    δ_v      = min_{w≠v} ||p_v - p_w||                 vの最近傍ノードまでの距離
    D_v      = { x : ||x - p_v|| < δ_v/2 }             vの専有円板。全ノードで互いに交わらない最大の円板
    Vor(v)   = { x : ||x - p_v|| ≤ ||x - p_w|| ∀w }    vのボロノイ領域
    P        = {(v,e) : v∉{s_e,t_e}}                   非接続な(ノード,エッジ)ペア全体
    L0       = Σ_e ||p_{s_e} - p_{t_e}||               直線描画時の総エッジ長

候補指標 (すべて「小さいほど良い」。いずれも相似変換で不変=無次元)
----
P1 VCC  通過ボロノイ領域数   VCC = (1/|E|) Σ_e |{v∉e : γ_e ∩ Vor(v) ≠ ∅}|
P2 EDH  専有円板ヒット数     EDH = (1/|E|) Σ_e |{v∉e : d(v,e) < δ_v/2}|
P3 EDL  専有円板内の長さ率   EDL = (1/L0) Σ_e ∫ 1[γ_e(u) ∈ ∪_{v∉e} D_v] ||γ_e'(u)|| du
P4 LPR  対数近接比           LPR = (1/|P|) Σ_{(v,e)∈P} log( d_end(v,e) / d(v,e) )
P5 GP1  1/距離ポテンシャル   GP1 = (1/|E|) Σ_e ∫ Σ_{v∉e} 1/||γ_e(u) - p_v||   ||γ_e'(u)|| du
P6 GP2  1/距離^2ポテンシャル GP2 = (1/L0) Σ_e ∫ Σ_{v∉e} δ_v/||γ_e(u) - p_v||^2 ||γ_e'(u)|| du
P7 NNH  最近傍割り込み数     NNH = (1/|E|) Σ_e |{v∉e : d(v,e) < δ_v}|
                             (vから見て、最も近い他ノードよりも無関係なエッジeの方が近い、というペアの数)
P8 NNL  対数最近傍割り込み量 NNL = (1/|E|) Σ_e Σ_{v∉e, d(v,e)<δ_v} log( δ_v / d(v,e) )
                             (NNHを、割り込みの深さで重み付けしたもの)

数値計算: 各曲線は evaluate.py と同じ100点の折れ線に揃える。d(v,e)・GP1・GP2 は線分ごとの
閉形式で厳密に計算する(GP1: asinh、GP2: ノードから線分を見込む角/垂線距離)。
VCC・EDL のみ折れ線を細かくサンプリングして最近傍ノードを引く(間隔hは数値精度であり、
hを半分にしても値が変わらないことを real モードで確認して表示する)。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import evaluate as ev  # noqa: E402
import cluster_passthrough_metrics as cm  # noqa: E402  合成データと densify を再利用

RESULTS_DIR = SCRIPT_DIR / "results"
METRICS = ["VCC", "EDH", "EDL", "LPR", "GP1", "GP2", "NNH", "NNL"]


def voronoi_metrics(P, src, tgt, R, nn_dist, h):
    """VCC と EDL。サンプル点の最近傍ノードがその点の属するボロノイ領域を与える。
    専有円板は互いに交わらないので、点xがD_vに入るなら必ずvがxの最近傍ノードである。"""
    S, eid, w = cm.densify(list(R), h)
    dist, nn = cKDTree(P).query(S, k=1)
    foreign = (nn != src[eid]) & (nn != tgt[eid])
    N = len(P)
    vcc = len(np.unique(eid[foreign] * N + nn[foreign])) / len(src)
    inside = foreign & (dist < nn_dist[nn] / 2)
    edl = float(np.sum(w[inside])) / float(np.sum(np.linalg.norm(P[src] - P[tgt], axis=1)))
    return vcc, edl


def compute_metrics(P, src, tgt, polylines, batch=16, check_h=False):
    N, E = len(P), len(src)
    nn_dist = cKDTree(P).query(P, k=2)[0][:, 1]
    L0 = float(np.sum(np.linalg.norm(P[src] - P[tgt], axis=1)))
    R = np.stack([ev.resample_to_n_points(pl, ev.N_SAMPLES) for pl in polylines])   # (E, n, 2)

    edh = lpr = gp1 = gp2 = nnh = nnl = 0.0
    for a in range(0, E, batch):
        Rb = R[a:a + batch]
        s_, t_ = src[a:a + batch], tgt[a:a + batch]
        A, B = Rb[:, :-1], Rb[:, 1:]
        AB = B - A
        ln = np.linalg.norm(AB, axis=2)                       # (b, m)
        u = AB / np.maximum(ln, 1e-12)[..., None]
        AP = P[None, None] - A[:, :, None]                    # (b, m, N, 2)
        t = AP[..., 0] * u[:, :, None, 0] + AP[..., 1] * u[:, :, None, 1]     # 線分方向の射影
        d0 = np.abs(AP[..., 0] * u[:, :, None, 1] - AP[..., 1] * u[:, :, None, 0])  # 直線への垂線距離
        del AP
        s1, s2 = -t, ln[..., None] - t
        tc = np.clip(t, 0, ln[..., None])
        dmin = np.sqrt(d0 ** 2 + (t - tc) ** 2).min(axis=1)   # (b, N) = d(v,e)

        d0 = np.maximum(d0, 1e-9)
        valid = (ln > 1e-12)[..., None]
        i1 = np.where(valid, np.arcsinh(s2 / d0) - np.arcsinh(s1 / d0), 0.0).sum(axis=1)       # ∫ds/dist
        i2 = np.where(valid, (np.arctan(s2 / d0) - np.arctan(s1 / d0)) / d0, 0.0).sum(axis=1)  # ∫ds/dist^2

        own = np.zeros((len(Rb), N), dtype=bool)
        own[np.arange(len(Rb)), s_] = True
        own[np.arange(len(Rb)), t_] = True
        d_end = np.minimum(np.linalg.norm(P[None] - P[s_][:, None], axis=2),
                           np.linalg.norm(P[None] - P[t_][:, None], axis=2))
        ok = ~own & (d_end > 1e-9)      # 端点と同一座標のノードは区別不能なので除く
        edh += float(np.sum(ok & (dmin < nn_dist[None] / 2)))
        cut = ok & (dmin < nn_dist[None])
        nnh += float(np.sum(cut))
        nnl += float(np.sum(np.log((np.broadcast_to(nn_dist[None], dmin.shape)[cut]) / np.maximum(dmin[cut], 1e-9))))
        lpr += float(np.sum(np.log(d_end[ok] / np.maximum(dmin[ok], 1e-9))))
        gp1 += float(np.sum(i1[ok]))
        gp2 += float(np.sum((i2 * nn_dist[None])[ok]))

    h = float(np.median(nn_dist)) / 8
    vcc, edl = voronoi_metrics(P, src, tgt, R, nn_dist, h)
    out = {"VCC": vcc, "EDH": edh / E, "EDL": edl, "LPR": lpr / (N * E - 2 * E),
           "GP1": gp1 / E, "GP2": gp2 / L0, "NNH": nnh / E, "NNL": nnl / E}
    if check_h:
        v2, l2 = voronoi_metrics(P, src, tgt, R, nn_dist, h / 2)
        out["_h_check"] = {"VCC": v2 / vcc - 1, "EDL": l2 / edl - 1 if edl > 0 else 0.0}
    return out


def run_synthetic():
    P, src, tgt, n_intra, jitter = cm.synthetic_scene()
    offsets = [0, 150, 300, 450, 600, 800, 1000, 1300, 1600, 2000, 2500]
    widths = [0, 25, 50, 100, 200, 400]

    def collect(layouts):
        vals = {m: [] for m in METRICS}
        for pl in layouts:
            r = compute_metrics(P, src, tgt, pl)
            for m in METRICS:
                vals[m].append(r[m])
        return vals

    lay = lambda o, w: cm.synthetic_layout(P, src, tgt, n_intra, jitter, o, w)  # noqa: E731
    rec = {"offsets": offsets, "widths": widths,
           "sweep_offset": collect([lay(o, 50) for o in offsets]),
           "sweep_width_through": collect([lay(0, w) for w in widths]),
           "sweep_width_around": collect([lay(1600, w) for w in widths])}

    i_in = [i for i, o in enumerate(offsets) if o <= 1000]
    i_out = [i for i, o in enumerate(offsets) if o >= 1000]
    print("\n=== 合成データ検証 ===")
    print(f"{'指標':<6}{'T1 単調性ρ':>12}{'T2 貫通/迂回比':>16}{'T3 迂回後の変動':>16}"
          f"{'T4 束の太さ依存(貫通)':>22}{'T5 束の太さ依存(迂回)':>22}")
    rec["summary"] = {}
    for m in METRICS:
        a = np.array(rec["sweep_offset"][m])
        rho = spearmanr(np.array(offsets)[i_in], a[i_in])[0]
        base = a[i_out].mean()
        span = a[0] - base
        wt, wa = np.array(rec["sweep_width_through"][m]), np.array(rec["sweep_width_around"][m])
        s = {"T1_monotonic_rho": float(rho), "T2_through_over_around": float(a[0] / base),
             "T3_plateau_drift": float((a[i_out].max() - a[i_out].min()) / span),
             "T4_width_dep_through": float((wt.max() - wt.min()) / span),
             "T5_width_dep_around": float((wa.max() - wa.min()) / span)}
        rec["summary"][m] = s
        print(f"{m:<6}{s['T1_monotonic_rho']:>12.3f}{s['T2_through_over_around']:>16.2f}"
              f"{s['T3_plateau_drift']:>16.3f}{s['T4_width_dep_through']:>22.3f}{s['T5_width_dep_around']:>22.3f}")
    with open(RESULTS_DIR / "paramfree_synthetic_result.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)


def run_real(dataset, label, named_files):
    nodes, edges = ev.load_nodes_edges(dataset)
    ids = list(nodes.keys())
    idx = {v: i for i, v in enumerate(ids)}
    P = np.array([nodes[v] for v in ids])
    src = np.array([idx[s] for s, t in edges])
    tgt = np.array([idx[t] for s, t in edges])

    layouts = {"Straight": [np.stack([P[s], P[t]]) for s, t in zip(src, tgt)]}
    for name, path in named_files:
        with open(ev.resolve_result_path(path)) as f:
            raw = json.load(f)
        sc, tr = ev.fit_scale_transform(raw, nodes, edges)
        layouts[name] = [np.asarray(e, dtype=float) * sc + tr for e in raw]

    res = {}
    for name, pl in layouts.items():
        print(f"  {name} ...", flush=True)
        res[name] = compute_metrics(P, src, tgt, pl, check_h=True)

    names = list(layouts)
    print(f"\n=== {label} ===")
    print("Straightに対する比。1より大きい=直線描画より悪化")
    print(f"{'手法':<14}" + "".join(f"{m:>9}" for m in METRICS))
    for n in names:
        print(f"{n:<14}" + "".join(f"{res[n][m] / res['Straight'][m]:>9.2f}" for m in METRICS))
    print("\n絶対値")
    for n in names:
        print(f"{n:<14}" + "".join(f"{res[n][m]:>11.4g}" for m in METRICS))
    print("\nサンプリング間隔hを半分にしたときの相対変化 (数値誤差の確認。0に近ければhは結果に影響しない)")
    for n in names:
        c = res[n]["_h_check"]
        print(f"{n:<14} VCC {c['VCC']:+.4f}  EDL {c['EDL']:+.4f}")
    with open(RESULTS_DIR / f"paramfree_{label}_result.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["synthetic", "real"])
    ap.add_argument("files", nargs="*", help="名前=結果ファイル の形式で複数指定")
    ap.add_argument("--dataset", default=str(ev.DEFAULT_DATASET))
    ap.add_argument("--label", default=None)
    a = ap.parse_args()
    if a.mode == "synthetic":
        run_synthetic()
    else:
        run_real(a.dataset, a.label or Path(a.dataset).stem, [tuple(x.split("=", 1)) for x in a.files])


if __name__ == "__main__":
    main()
