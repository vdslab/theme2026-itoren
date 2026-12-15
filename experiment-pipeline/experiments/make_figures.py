"""results/runs の結果を並べて描く。論文の図と PR に貼る比較画像に使う。

    python experiments/make_figures.py                       # 全データセット
    python experiments/make_figures.py --dataset airlines    # 1 つだけ
    python experiments/make_figures.py --out some/dir        # 出力先（既定は EB_PAPER_DIR/figures）

各データセットについて、論文用 config（configs/<dataset>/）の手法のうち実行済みのものを
Straight の右に並べる。どの手法も同じ色・線幅・透明度・描画範囲で描く。
未実行の手法は空欄にせず省く（何を省いたかは標準出力に出す）。
出力: <out>/compare_<dataset>.pdf と .png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PAPER_DIR, RUNS_DIR, experiment_id, paper_configs, resolve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "baselines"))
from common_io import load_dataset  # noqa: E402

LABEL = {"fermat": "Ours", "fdeb": "FDEB", "kdeeb": "KDEEB", "epb": "EPB", "sepb": "S-EPB",
         "cubu": "CUBu", "ffteb": "FFTEB",
 "mingle": "MINGLE", "winding_roads": "Winding Roads"}
# 並び: Straight → 提案手法 → グラフ型 → 画像型
ORDER = ["fermat", "epb", "sepb", "cubu",
         "fdeb", "kdeeb", "mingle", "winding_roads"]


def draw(ax, paths, pos, title):
    ax.add_collection(LineCollection(paths, colors="#1f4e9a", linewidths=0.35, alpha=0.35))
    ax.scatter(pos[:, 0], pos[:, 1], s=1.2, c="#c0392b", linewidths=0, zorder=3)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out", default=str(PAPER_DIR / "figures"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    by_ds: dict[str, list[dict]] = {}
    for c in paper_configs():
        by_ds.setdefault(Path(c["dataset"]).stem, []).append(c)

    for ds, cfgs in sorted(by_ds.items()):
        if a.dataset and ds != a.dataset:
            continue
        _, pos, edges = load_dataset(resolve(cfgs[0]["dataset"]))
        panels = [("Straight", [pos[[s, t]] for s, t in edges])]
        for c in sorted(cfgs, key=lambda c: ORDER.index(c["name"]) if c["name"] in ORDER else 99):
            f = RUNS_DIR / experiment_id(c) / "edges.json"
            if not f.exists():
                print(f"[{ds}] {c['name']} は未実行なので省きます")
                continue
            with open(f) as fh:
                panels.append((LABEL.get(c["name"], c["name"]), [np.asarray(p) for p in json.load(fh)]))

        # 4 枚までは 1 行、それより多いときは 2 行に分けて 1 枚を大きくする
        ncol = len(panels) if len(panels) <= 4 else int(np.ceil(len(panels) / 2))
        nrow = int(np.ceil(len(panels) / ncol))
        # 描画範囲は全手法の線がすべて収まる大きさにそろえる（はみ出した線を切って隠さない）
        allpts = np.concatenate([np.concatenate(p) for _, p in panels] + [pos])
        lo, hi = allpts.min(axis=0), allpts.max(axis=0)
        pad = 0.02 * (hi - lo).max()
        # パネルの高さをデータの縦横比に合わせる（横長のレイアウトで上下に余白が出ないように）
        aspect = (hi[1] - lo[1] + 2 * pad) / (hi[0] - lo[0] + 2 * pad)
        fig, axes = plt.subplots(nrow, ncol, figsize=(2.2 * ncol, (2.2 * aspect + 0.25) * nrow),
                                 squeeze=False)
        for ax in axes.flat[len(panels):]:
            ax.axis("off")
        for ax, (title, paths) in zip(axes.flat, panels):
            draw(ax, paths, pos, title)
            ax.set_xlim(lo[0] - pad, hi[0] + pad)
            ax.set_ylim(lo[1] - pad, hi[1] + pad)
        fig.tight_layout(pad=0.3)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"compare_{ds}.{ext}", dpi=300)
        plt.close(fig)
        print(f"[{ds}] {', '.join(t for t, _ in panels)} → {out / f'compare_{ds}.pdf'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
