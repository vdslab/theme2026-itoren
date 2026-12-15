import sys, json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "experiments"); sys.path.insert(0, "baselines")
from make_figures import draw
from common_io import load_dataset
out = Path(sys.argv[1])
runs = {"airlines": ("airlines-fermat-021dd66f88", "airlines-fermat-R2-e5288e6996"),
        "eurosis": ("eurosis-fermat-8ffd04ea49", "eurosis-fermat-R2-7b8e9b46d0")}
for ds, (a, b) in runs.items():
    _, pos, edges = load_dataset(f"{ds}.json")
    panels = [("Straight", [pos[[s, t]] for s, t in edges])]
    for title, r in [("R = 0.2d (paper)", a), ("R = 2d", b)]:
        panels.append((title, [np.asarray(p) for p in json.load(open(f"results/runs/{r}/edges.json"))]))
    allpts = np.concatenate([np.concatenate(p) for _, p in panels] + [pos])
    lo, hi = allpts.min(0), allpts.max(0); pad = 0.02 * (hi - lo).max()
    asp = (hi[1] - lo[1] + 2 * pad) / (hi[0] - lo[0] + 2 * pad)
    fig, axes = plt.subplots(1, 3, figsize=(4.5 * 3, 4.5 * asp + 0.4))
    for ax, (t, p) in zip(axes, panels):
        draw(ax, p, pos, t); ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad)
    fig.tight_layout(pad=0.3); fig.savefig(out / f"R2_{ds}.png", dpi=200); plt.close(fig)
    print(out / f"R2_{ds}.png")
