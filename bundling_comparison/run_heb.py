"""
階層型エッジバンドリング(HEB, Holten 2006)を、他手法と同じ入出力規約で実行するランナー。

HEBは本来ノードに階層構造が与えられていることを前提とする。ここでは一般のグラフに
適用するため、ノード座標をk-meansでクラスタリングした2階層(root -> クラスタ -> ノード)を
階層として使う。各エッジ(s, t)の制御多角形は階層木上のs-t経路:

    クラスタが異なる場合: s, c(s), c(t), t      (LCA=rootはHolten論文の通り経路から除く)
    クラスタが同じ場合:   s, c(s), t

で、これを3次B-スプラインで滑らかにし、バンドル強度βで直線と補間する:

    S'(u) = β・S(u) + (1-β)・(P0 + u(P_{n-1} - P0))

クラスタ重心(=ノードが最も密な場所)へ束を集める手法なので、「束がノードクラスタを
通過する」従来手法の典型例として比較に使う。

使い方:
    python run_heb.py [データセット.json] [--k クラスタ数] [--beta 0.85]
出力: results/<データセット名>_heb_result.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.interpolate import BSpline

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = SCRIPT_DIR / "results"
WINDOW_SIZE = 10000
N_SAMPLES = 100


def load_nodes_edges(dataset_path):
    with open(dataset_path, "r") as f:
        data = json.load(f)
    xy = np.array([[n["x"], n["y"]] for n in data["nodes"]], dtype=float)
    mn = xy.min(axis=0)
    scale = WINDOW_SIZE / float(np.max(xy.max(axis=0) - mn))
    pos = (xy - mn) * scale
    idx = {str(n["id"]): i for i, n in enumerate(data["nodes"])}
    raw = data.get("edges", data.get("links", []))
    edges = [(idx[str(e["source"])], idx[str(e["target"])]) for e in raw]
    return pos, edges


def bspline_curve(ctrl, n_samples, degree=3):
    """クランプ(端点を通る)一様B-スプラインをn_samples点で評価する"""
    ctrl = np.asarray(ctrl, dtype=float)
    k = min(degree, len(ctrl) - 1)
    n_inner = len(ctrl) - k - 1
    knots = np.concatenate([np.zeros(k + 1), np.linspace(0, 1, n_inner + 2)[1:-1], np.ones(k + 1)])
    u = np.linspace(0, 1, n_samples)
    return np.stack([BSpline(knots, ctrl[:, d], k)(u) for d in range(2)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default=str(PROJECT_ROOT / "airlines.json"))
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--beta", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    path = Path(args.dataset)
    pos, edges = load_nodes_edges(path)
    centroids, labels = kmeans2(pos, args.k, minit="++", seed=args.seed)

    u = np.linspace(0, 1, N_SAMPLES)[:, None]
    out = []
    for s, t in edges:
        cs, ct = labels[s], labels[t]
        if cs == ct:
            ctrl = [pos[s], centroids[cs], pos[t]]
        else:
            ctrl = [pos[s], centroids[cs], centroids[ct], pos[t]]
        curve = bspline_curve(ctrl, N_SAMPLES)
        straight = pos[s] + u * (pos[t] - pos[s])
        out.append((args.beta * curve + (1 - args.beta) * straight).tolist())

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{path.stem}_heb_result.json"
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"nodes={len(pos)}, edges={len(out)}, k={args.k}, beta={args.beta} -> {out_path}")


if __name__ == "__main__":
    main()
