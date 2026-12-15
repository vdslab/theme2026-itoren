"""eval_fullgrid.py の結果から、長方形あり（論文）と長方形なしの提案手法を比べる表を出す（2026-12-15）。
    python -P experiments/explore_tools/compare_fullgrid.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
for ds in ("eurosis", "airlines"):
    d = ROOT / "results" / "explore_eval" / f"{ds}-fullgrid"
    r = json.load(open(d / f"{ds}_evaluate_result.json", encoding="utf-8"))
    z = np.load(d / f"{ds}_per_edge_vcc.npz", allow_pickle=True)
    keys = list(r)                      # Straight, fermat, cubu, epb, sepb, fermat-fullgrid
    names = ["straight", "fermat(rect)", "cubu", "epb", "sepb", "fermat(full)"]
    per = [z[f"m{i}"] for i in range(len(z.files) - 1)]
    labels = list(z["labels"])
    print(f"\n== {ds}  (npz labels: {[Path(str(l)).parent.name or l for l in labels]})")
    print(f"{'method':14s} {'Ink':>6s} {'Dist':>6s} {'Amb1':>6s} {'SumVCC':>8s} {'Out%':>6s}")
    for i, (k, n) in enumerate(zip(keys, names)):
        m = r[k]
        print(f"{n:14s} {m.get('ink_reduction', float('nan')):6.3f} {m['distortion']:6.3f} "
              f"{m['ambiguity_epb']['1']:6.3f} {int(per[i].sum()):8d} {100*m['len_outside_frac']:6.1f}")
    # 1 本ずつの比較（per の並びは npz の labels の順。fermat(rect)=m0, fermat(full)=最後）
    idx = {Path(str(l)).parent.name: i for i, l in enumerate(labels)}
    full = [i for n, i in idx.items() if "fullgrid" in n][0]
    rect = [i for n, i in idx.items() if "fermat" in n and "fullgrid" not in n][0]
    for n, i in idx.items():
        if i in (full,):
            continue
        for tag, me in (("rect", rect), ("full", full)):
            if i == me:
                continue
            b = int((per[me] < per[i]).sum()); w = int((per[me] > per[i]).sum()); t = len(per[me]) - b - w
            p = binomtest(b, b + w, 0.5).pvalue if b + w else 1.0
            print(f"  fermat({tag}) vs {n:32s} fewer {100*b/len(per[me]):5.1f}%  more {100*w/len(per[me]):5.1f}%  tie {100*t/len(per[me]):5.1f}%  p={p:.3g}")
    same = int((per[rect] == per[full]).sum())
    print(f"  rect と full で通過数が同じエッジ: {100*same/len(per[rect]):.1f}%")
