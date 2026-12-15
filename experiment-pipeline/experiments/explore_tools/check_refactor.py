"""整理した fermat_grid_eb.py の出力が、整理前のコードで作った論文の run と一致するかを確かめる（2026-12-15、reports/19）。
    python -P experiments/explore_tools/check_refactor.py
"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fermat_grid_eb import load_dataset, run_bundling, save_result

OLD = {"eurosis": "eurosis-fermat-0297914c90", "airlines": "airlines-fermat-7ba74ba5e6"}
P = dict(rg_rel=64.0, eps_rel=0.3, screen_rel=0.2, grid_rel=0.25, margin_rel=1.0,
         n_samples=100, smooth_iters=8, smooth_lambda=0.25)
if __name__ == "__main__":
    for ds, old in OLD.items():
        _, pos, src, tgt = load_dataset(str(ROOT / f"{ds}.json"))
        new = run_bundling(pos, src, tgt, workers=8, **P)
        out = Path(tempfile.mkdtemp()) / "edges.json"
        save_result(new, out)
        a = np.array(json.load(open(out)))
        b = np.array(json.load(open(ROOT / "results" / "runs" / old / "edges.json")))
        diff = np.abs(a - b).max(axis=(1, 2))
        same_file = out.read_bytes() == (ROOT / "results" / "runs" / old / "edges.json").read_bytes()
        print(f"[{ds}] {old}: ファイルが同一 {same_file}、点の最大差 {diff.max():.3g}、"
              f"差のあるエッジ {int((diff > 0).sum())}/{len(diff)}", flush=True)
