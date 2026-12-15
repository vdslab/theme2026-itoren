"""
「エッジの束がノードクラスタを通過し、始点・終点が区別しにくくなる」問題を測る
評価指標の候補を9つ実装し、(1) 正解が分かっている合成データ と (2) 実データ×複数手法
で比較して、どの指標が最も適しているかを判定するスクリプト。

使い方:
    python cluster_passthrough_metrics.py synthetic
    python cluster_passthrough_metrics.py real --dataset ../eurosis.json --label eurosis \
        Ours=results/xxx.json FDEB=results/yyy.json ...

記法
----
G=(V,E)、ノードvの座標 p_v、エッジ e=(s_e,t_e) の描画曲線 γ_e:[0,1]→R^2 (γ_e(0)=p_s, γ_e(1)=p_t)。
    d(v,e)  = min_u ||p_v - γ_e(u)||                  ノードとエッジ曲線の最短距離
    δ       = median_v min_{w≠v} ||p_v - p_w||         最近傍ノード間距離の中央値(レイアウトの長さ単位)
    r       = κδ                                       「近い」とみなす半径 (κは無次元。既定 κ=1)
    P       = {(v,e) : v∉{s_e,t_e}}                    非接続な(ノード,エッジ)ペア全体
    c_r(v)  = |{e : (v,e)∈P, d(v,e)≤r}|               vの近傍を通過する無関係エッジ数
    L0      = Σ_e ||p_{s_e} - p_{t_e}||                直線描画時の総エッジ長(手法によらない定数)

候補指標 (すべて「小さいほど良い」)
----
M1 NEP  近接ペア率         NEP(r) = |{(v,e)∈P : d(v,e)≤r}| / |P|
M2 CONF 既存の紛らわしさ   CONF   = Σ_{(v,e)∈P, d(v,e)≤10} max(0, δ-d(v,e)) ・ min(||p_v-p_s||, ||p_v-p_t||)
M3 FEC  偽端点候補数       FEC(r) = (1/|E|) Σ_e |{v : (v,e)∈P, d(v,e)≤r, min(||p_v-p_s||,||p_v-p_t||) > 2r}|
M4 EAR  端点曖昧率         EAR(r) = 1 - (1/|V+|) Σ_{v∈V+} deg(v) / (deg(v) + c_r(v)),  V+={v: deg(v)>0}
M5 CTR  他クラスタ通過率   CTR(r) = (1/L0) Σ_e ∫_0^1 1[γ_e(u) ∈ ∪_{k∉{κ(s_e),κ(t_e)}} R_k] ||γ_e'(u)|| du
                           C_k: ノード座標のDBSCANクラスタ、κ(v): vの所属クラスタ、R_k = ∪_{v∈C_k} B(p_v, r)
M6 DFO  密度場の重なり     DFO(r) = <ρ_V, ρ_E> / (||ρ_V|| ||ρ_E||)
                           ρ_V = Σ_v K_r(x-p_v), ρ_E = Σ_e ∫ K_r(x-γ_e(u)) ||γ_e'(u)|| du  (K_r: 標準偏差rのガウス核)
M7 FNE  無関係ノード暴露量 FNE(r) = (1/L0) Σ_e ∫_0^1 |{v∉{s_e,t_e} : ||p_v-γ_e(u)||≤r}| ||γ_e'(u)|| du
M8 BRN  被覆ノード率       BRN(r) = |{v∈V+ : c_r(v) > deg(v)}| / |V+|
M9 XFC  他クラスタ偽端点数 XFC(r) = (1/|E|) Σ_e |{v : d(v,e)≤r, κ(v)∉{κ(s_e),κ(t_e)}, vはノイズでない}|
                           (M3の「端点から2r以上」の条件を「端点と別のクラスタに属する」に置き換えたもの)

数値計算: 各曲線を弧長間隔 h ≤ r_min/4 で折れ線サンプリングし、線積分は台形則、
d(v,e)≤r はサンプル点との距離で判定する(誤差は高々 sqrt(r^2+(h/2)^2)-r < 0.008r)。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, kendalltau
from sklearn.cluster import DBSCAN

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import evaluate as ev  # noqa: E402  既存の読み込み・座標補正・CONFの実装を再利用する

RESULTS_DIR = SCRIPT_DIR / "results"
KAPPAS = [0.5, 1.0, 2.0, 4.0]
METRICS = ["NEP", "CONF", "FEC", "EAR", "CTR", "DFO", "FNE", "BRN", "XFC"]
CLUSTER_CONFIGS = [(2.0, 5), (2.5, 5), (3.0, 5), (2.5, 10), (3.0, 10)]  # CTR/XFCのクラスタ定義への感度確認用
DBSCAN_EPS, DBSCAN_MIN = 2.5, 5   # クラスタ定義: eps=2.5δ, minPts=5


def typical_spacing(P):
    d, _ = cKDTree(P).query(P, k=2)
    return float(np.median(d[:, 1]))


def densify(polylines, h):
    """各折れ線を弧長間隔<=hで再サンプリング。戻り値: 点S, 所属エッジeid, 台形則の重みw"""
    S, eid, w = [], [], []
    for i, pl in enumerate(polylines):
        pl = np.asarray(pl, dtype=float)
        seg = np.linalg.norm(np.diff(pl, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        L = arc[-1]
        n = max(int(np.ceil(L / h)) + 1, 2)
        t = np.linspace(0, L, n)
        S.append(np.stack([np.interp(t, arc, pl[:, 0]), np.interp(t, arc, pl[:, 1])], axis=1))
        eid.append(np.full(n, i))
        wi = np.full(n, L / (n - 1))
        wi[0] *= 0.5
        wi[-1] *= 0.5
        w.append(wi)
    return np.concatenate(S), np.concatenate(eid), np.concatenate(w)


def compute_metrics(P, src, tgt, polylines, kappas=KAPPAS, bounds=None,
                    dbscan_eps=DBSCAN_EPS, dbscan_min=DBSCAN_MIN, with_conf=True, cluster_sens=False):
    """P:(N,2)ノード座標, src/tgt:(E,)ノード添字, polylines: エッジごとの点列。
    戻り値: {指標名: {κ: 値}} (CONFはκに依存しないので全κに同じ値を入れる)"""
    N, E = len(P), len(src)
    delta = typical_spacing(P)
    L0 = float(np.sum(np.linalg.norm(P[src] - P[tgt], axis=1)))
    deg = np.bincount(src, minlength=N) + np.bincount(tgt, minlength=N)
    vplus = deg > 0
    labels = DBSCAN(eps=dbscan_eps * delta, min_samples=dbscan_min).fit_predict(P)

    h = min(kappas) * delta / 4
    S, eid, w = densify(polylines, h)
    rmax = max(kappas) * delta

    # (サンプル点i, ノードv) の近傍ペアを一括列挙し、自分の端点とのペアは除く
    nb = cKDTree(P).query_ball_point(S, rmax, return_sorted=False)
    cnt = np.fromiter((len(x) for x in nb), dtype=np.int64, count=len(nb))
    pi = np.repeat(np.arange(len(S)), cnt)
    pv = np.fromiter((v for x in nb for v in x), dtype=np.int64, count=int(cnt.sum()))
    del nb
    pe = eid[pi]
    keep = (pv != src[pe]) & (pv != tgt[pe])
    pi, pv, pe = pi[keep], pv[keep], pe[keep]
    pd_ = np.linalg.norm(S[pi] - P[pv], axis=1)

    if bounds is None:
        mn = np.minimum(P.min(axis=0), S.min(axis=0))
        ext = float(np.max(np.maximum(P.max(axis=0), S.max(axis=0)) - mn))
        bounds = (mn - 0.02 * ext, ext * 1.04)
    bmin, bext = bounds
    cell = min(kappas) * delta / 2
    G = int(np.ceil(bext / cell))
    rng2 = [[bmin[0], bmin[0] + bext], [bmin[1], bmin[1] + bext]]
    hV = np.histogram2d(P[:, 0], P[:, 1], bins=G, range=rng2)[0]
    hE = np.histogram2d(S[:, 0], S[:, 1], bins=G, range=rng2, weights=w)[0]

    out = {m: {} for m in METRICS}
    sens = {}
    for k in kappas:
        r = k * delta
        m = pd_ <= r
        mi, mv, me = pi[m], pv[m], pe[m]
        ev_pairs = np.unique(me * N + mv)          # d(v,e)<=r を満たす(v,e)ペア
        e_u, v_u = ev_pairs // N, ev_pairs % N
        c = np.bincount(v_u, minlength=N)

        out["NEP"][k] = len(ev_pairs) / (N * E - 2 * E)
        d_end = np.minimum(np.linalg.norm(P[v_u] - P[src[e_u]], axis=1),
                           np.linalg.norm(P[v_u] - P[tgt[e_u]], axis=1))
        out["FEC"][k] = float(np.sum(d_end > 2 * r)) / E
        out["EAR"][k] = float(1 - np.mean(deg[vplus] / (deg[vplus] + c[vplus])))
        out["BRN"][k] = float(np.mean(c[vplus] > deg[vplus]))
        out["FNE"][k] = float(np.sum(w[mi])) / L0
        foreign = (labels[mv] >= 0) & (labels[mv] != labels[src[me]]) & (labels[mv] != labels[tgt[me]])
        out["CTR"][k] = float(np.sum(w[np.unique(mi[foreign])])) / L0
        fv = (labels[v_u] >= 0) & (labels[v_u] != labels[src[e_u]]) & (labels[v_u] != labels[tgt[e_u]])
        out["XFC"][k] = float(np.sum(fv)) / E
        if k == 1.0 and cluster_sens:
            for eps_c, mp in CLUSTER_CONFIGS:
                lb = DBSCAN(eps=eps_c * delta, min_samples=mp).fit_predict(P)
                fo = (lb[mv] >= 0) & (lb[mv] != lb[src[me]]) & (lb[mv] != lb[tgt[me]])
                fv2 = (lb[v_u] >= 0) & (lb[v_u] != lb[src[e_u]]) & (lb[v_u] != lb[tgt[e_u]])
                sens[f"{eps_c},{mp}"] = {"CTR": float(np.sum(w[np.unique(mi[fo])])) / L0,
                                         "XFC": float(np.sum(fv2)) / E, "k": int(lb.max() + 1)}
        sig = r / cell
        rv, re_ = gaussian_filter(hV, sig), gaussian_filter(hE, sig)
        out["DFO"][k] = float(np.sum(rv * re_) / (np.linalg.norm(rv) * np.linalg.norm(re_)))

    if with_conf:
        ids = [str(i) for i in range(N)]
        nd = {ids[i]: P[i] for i in range(N)}
        keys = [(ids[a], ids[b]) for a, b in zip(src, tgt)]
        res = [ev.resample_to_n_points(pl, ev.N_SAMPLES) for pl in polylines]
        cut = ev.CONFUSION_DIST_CUTOFF
        if min(kappas) * delta >= cut + 2 * h:
            # evaluate.node_confusion_scores と同じ値を、近傍ペア候補だけに絞って高速に計算する
            # (全ノード×全線分の総当たりだと1手法あたり数分かかるため)
            cand = np.unique((pe * N + pv)[pd_ <= min(kappas) * delta])
            ce, cv = cand // N, cand % N
            R = np.stack(res)                                   # (E, n, 2)
            conf = 0.0
            for a in range(0, len(cand), 20000):
                e_, v_ = ce[a:a + 20000], cv[a:a + 20000]
                A, B, p = R[e_, :-1], R[e_, 1:], P[v_][:, None, :]
                AB = B - A
                l2 = np.maximum(np.sum(AB ** 2, axis=2), 1e-12)
                t = np.clip(np.sum((p - A) * AB, axis=2) / l2, 0, 1)
                dmin = np.linalg.norm(p - (A + t[..., None] * AB), axis=2).min(axis=1)
                y = np.minimum(np.linalg.norm(P[v_] - P[src[e_]], axis=1),
                               np.linalg.norm(P[v_] - P[tgt[e_]], axis=1))
                ok = dmin <= cut
                conf += float(np.sum(np.maximum(0.0, delta - dmin[ok]) * y[ok]))
        else:
            conf = float(np.sum(list(ev.node_confusion_scores(nd, ids, keys, res, delta).values())))
    else:
        conf = float("nan")
    for k in kappas:
        out["CONF"][k] = conf
    return out, {"delta": delta, "n_clusters": int(labels.max() + 1), "noise_frac": float(np.mean(labels < 0)), "cluster_sens": sens}


# ---------------------------------------------------------------------------
# 合成データ: 正解が分かっている状況で指標の振る舞いを検証する
# ---------------------------------------------------------------------------
def synthetic_scene(seed=0):
    """左A・中央B・右Cの3クラスタ。A-C間のエッジ束がBを「通る/避ける」を制御できる。"""
    rng = np.random.default_rng(seed)
    centers = np.array([[2000, 5000], [5000, 5000], [8000, 5000]], dtype=float)
    P = np.concatenate([c + rng.normal(0, 350, size=(60, 2)) for c in centers])
    cl = np.repeat([0, 1, 2], 60)
    src, tgt = [], []
    for k in range(3):                      # クラスタ内エッジ(常に直線。どの条件でも不変)
        idx = np.where(cl == k)[0]
        for _ in range(100):
            a, b = rng.choice(idx, 2, replace=False)
            src.append(a); tgt.append(b)
    n_intra = len(src)
    for _ in range(150):                    # A-C間エッジ(これを束ねる)
        src.append(rng.choice(np.where(cl == 0)[0])); tgt.append(rng.choice(np.where(cl == 2)[0]))
    return P, np.array(src), np.array(tgt), n_intra, rng.normal(0, 1, size=len(src))


def synthetic_layout(P, src, tgt, n_intra, jitter, offset, width):
    """A-C間エッジを、Bの中心から縦にoffsetずらした位置を通る束(太さwidth)として描く。
    offset=0: 束がBの真ん中を貫通 / offset>クラスタ半径: 束がBを迂回"""
    from run_heb import bspline_curve
    out = []
    for i, (s, t) in enumerate(zip(src, tgt)):
        if i < n_intra:
            out.append(np.stack([P[s], P[t]]))
            continue
        y = 5000 + offset + width * jitter[i]
        ctrl = [P[s], [3200, y], [4100, y], [5000, y], [5900, y], [6800, y], P[t]]
        out.append(bspline_curve(ctrl, 200))
    return out


def run_synthetic():
    P, src, tgt, n_intra, jitter = synthetic_scene()
    offsets = [0, 150, 300, 450, 600, 800, 1000, 1300, 1600, 2000, 2500]
    widths = [0, 25, 50, 100, 200, 400]
    K = [1.0]
    rec = {"offsets": offsets, "widths": widths, "sweep_offset": {}, "sweep_width_through": {},
           "sweep_width_around": {}}

    def collect(layouts):
        vals = {m: [] for m in METRICS}
        for pl in layouts:
            r, _ = compute_metrics(P, src, tgt, pl, kappas=K)
            for m in METRICS:
                vals[m].append(r[m][1.0])
        return vals

    rec["sweep_offset"] = collect([synthetic_layout(P, src, tgt, n_intra, jitter, o, 50) for o in offsets])
    rec["sweep_width_through"] = collect([synthetic_layout(P, src, tgt, n_intra, jitter, 0, w) for w in widths])
    rec["sweep_width_around"] = collect([synthetic_layout(P, src, tgt, n_intra, jitter, 1600, w) for w in widths])

    # Bのクラスタ半径(2σ=700)を越えたoffset>=1000は「完全に迂回」= 指標は底を打って一定になるべき
    i_out = [i for i, o in enumerate(offsets) if o >= 1000]
    print(f"\n=== 合成データ検証 (κ=1) ===")
    print(f"{'指標':<6}{'T1 単調性ρ':>12}{'T2 貫通/迂回比':>16}{'T3 迂回後の変動':>16}"
          f"{'T4 束の太さ依存(貫通)':>22}{'T5 束の太さ依存(迂回)':>22}")
    summary = {}
    for m in METRICS:
        a = np.array(rec["sweep_offset"][m])
        i_in = [i for i, o in enumerate(offsets) if o <= 1000]
        rho = spearmanr(np.array(offsets)[i_in], a[i_in])[0]
        base = a[i_out].mean()
        ratio = a[0] / base if base > 1e-12 else float("inf")
        # T3: 迂回済み区間での変動幅を、貫通→迂回の全変化幅で割る (0が理想)
        plateau = (a[i_out].max() - a[i_out].min()) / (a[0] - base) if a[0] != base else float("nan")
        wt = np.array(rec["sweep_width_through"][m])
        wa = np.array(rec["sweep_width_around"][m])
        # T4/T5: 束の太さだけ変えたときの変動幅を同じく全変化幅で割る (0が理想)
        span = a[0] - base if abs(a[0] - base) > 1e-12 else float("nan")
        plateau = (a[i_out].max() - a[i_out].min()) / span
        cv_t = (wt.max() - wt.min()) / span
        cv_a = (wa.max() - wa.min()) / span
        summary[m] = {"T1_monotonic_rho": rho, "T2_through_over_around": ratio, "T3_plateau_drift": plateau,
                      "T4_width_dep_through": cv_t, "T5_width_dep_around": cv_a}
        print(f"{m:<6}{rho:>12.3f}{ratio:>16.2f}{plateau:>16.3f}{cv_t:>22.3f}{cv_a:>22.3f}")
    rec["summary"] = summary
    with open(RESULTS_DIR / "passthrough_synthetic_result.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    return rec


# ---------------------------------------------------------------------------
# 実データ
# ---------------------------------------------------------------------------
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

    allpts = np.concatenate([P] + [np.concatenate(l) for l in layouts.values()])
    mn = allpts.min(axis=0)
    ext = float(np.max(allpts.max(axis=0) - mn))
    bounds = (mn - 0.02 * ext, ext * 1.04)   # DFOのラスタ範囲は全手法共通にする

    res, info, sens = {}, None, {}
    for name, pl in layouts.items():
        print(f"  {name} ...", flush=True)
        res[name], info = compute_metrics(P, src, tgt, pl, bounds=bounds, cluster_sens=True)
        sens[name] = info.pop("cluster_sens")
        res[name]["distortion"] = float(
            sum(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) for p in pl)
            / np.sum(np.linalg.norm(P[src] - P[tgt], axis=1)))

    names = list(layouts)
    print(f"\n=== {label}: δ={info['delta']:.1f}, DBSCANクラスタ数={info['n_clusters']}, "
          f"ノイズ率={info['noise_frac']:.2f} ===")
    print("Straightに対する比 (κ=1)。1より大きい=直線描画より悪化")
    print(f"{'手法':<14}" + "".join(f"{m:>9}" for m in METRICS) + f"{'総長比':>9}")
    for n in names:
        print(f"{n:<14}" + "".join(f"{res[n][m][1.0] / res['Straight'][m][1.0]:>9.2f}" for m in METRICS)
              + f"{res[n]['distortion']:>9.2f}")
    print("\n絶対値 (κ=1)")
    for n in names:
        print(f"{n:<14}" + "".join(f"{res[n][m][1.0]:>11.4g}" for m in METRICS))

    # κ(=半径)を変えても手法の順位が保たれるか: κ=1の順位との Kendall τ の最小値
    print("\nκを{0.5,1,2,4}に変えたときの順位安定性 (κ=1との Kendall τ の最小値。1が理想)")
    stab = {}
    for m in METRICS:
        ref = [res[n][m][1.0] for n in names]
        taus = [kendalltau(ref, [res[n][m][k] for n in names])[0] for k in KAPPAS if k != 1.0]
        stab[m] = float(np.nanmin(taus)) if not np.all(np.isnan(taus)) else float("nan")
    print("".join(f"{m:>9}" for m in METRICS))
    print("".join(f"{stab[m]:>9.2f}" for m in METRICS))

    # CTR/XFCはクラスタ定義(DBSCANのeps, minPts)に依存するので、定義を変えたときの順位安定性も見る
    print("\nクラスタ定義(eps[δ], minPts)を変えたときの Straight比 と、既定(2.5,5)との順位相関 Kendall τ")
    for m in ["CTR", "XFC"]:
        ref = [sens[n]["2.5,5"][m] for n in names]
        for cfg in sens["Straight"]:
            vals = [sens[n][cfg][m] for n in names]
            ratios = " ".join(f"{n}={v / vals[0]:.2f}" for n, v in zip(names[1:], vals[1:]))
            print(f"  {m} ({cfg}) k={sens['Straight'][cfg]['k']:>3} τ={kendalltau(ref, vals)[0]:.2f}  {ratios}")

    with open(RESULTS_DIR / f"passthrough_{label}_result.json", "w", encoding="utf-8") as f:
        json.dump({"info": info, "metrics": res, "rank_stability": stab, "cluster_sensitivity": sens}, f, indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["synthetic", "real"])
    ap.add_argument("--dataset", default=str(ev.DEFAULT_DATASET))
    ap.add_argument("--label", default=None)
    ap.add_argument("files", nargs="*", help="名前=結果ファイル の形式で複数指定")
    a = ap.parse_args()
    if a.mode == "synthetic":
        run_synthetic()
    else:
        named = [tuple(x.split("=", 1)) for x in a.files]
        run_real(a.dataset, a.label or Path(a.dataset).stem, named)


if __name__ == "__main__":
    main()
