"""2 つの run の経路をエッジごとに比べる（最大のずれを d で割った値）。
    python experiments/explore_tools/compare_paths.py <dataset.json> <run_a> <run_b>
"""
import json, sys
import numpy as np
sys.path.insert(0, '.')
from gravity_lens_eb import load_dataset
from fermat_grid_eb import layout_scale
ds, a, b = sys.argv[1:4]
_, pos, _, _ = load_dataset(ds); d = layout_scale(pos)
A = json.load(open(f'results/runs/{a}/edges.json')); B = json.load(open(f'results/runs/{b}/edges.json'))
dev = np.array([np.abs(np.asarray(p) - np.asarray(q)).max() if len(p) == len(q) else np.inf
                for p, q in zip(A, B)]) / d
print(f'{ds}: {a} vs {b}: edges={len(A)}  identical={100*np.mean(dev == 0):.1f}%  '
      f'>0.25d={100*np.mean(dev > 0.25):.1f}%  max={dev.max():.3g}d')
