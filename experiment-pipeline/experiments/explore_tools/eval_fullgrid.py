"""長方形なし（グリッド全体で解いた）提案手法を、論文と同じ評価にかけて比べる（2026-12-15、伊藤の指示「長方形じゃないやつもまわしといて」）。

論文の評価（results/eval/<ds>-<key>）には触れない。論文用の 4 手法の run に
*-fermat-fullgrid-* の run を加えた 5 本を 1 回の evaluate.py に渡し、
results/explore_eval/<ds>-fullgrid/ に書く（Ink・曖昧さは描画範囲をそろえて比べるため 1 回で渡す）。

    python -P experiments/explore_tools/eval_fullgrid.py
"""
import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs"
FULL = {"eurosis": "eurosis-fermat-fullgrid-e247076735", "airlines": "airlines-fermat-fullgrid-9b6e9acfea"}

for ds, full in FULL.items():
    ptr = json.load(open(ROOT / "results" / "eval" / f"{ds}-latest.json"))["dir"]
    man = json.load(open(ROOT / "results" / "eval" / ptr / "manifest.json", encoding="utf-8"))
    out = ROOT / "results" / "explore_eval" / f"{ds}-fullgrid"
    if (out / "manifest.json").exists():
        print(f"[{ds}] 評価済み: {out}"); continue
    out.mkdir(parents=True, exist_ok=True)
    paths = [m["path"] for m in man["methods"]] + [str(RUNS / full / "edges.json")]
    cmd = [sys.executable, str(ROOT / "evaluate.py"), "--dataset", str(ROOT / f"{ds}.json"),
           "--label", f"{ds}_", "--out-dir", str(out)] + paths
    print(f"[{ds}] 評価中（論文の評価 {ptr} の 4 手法 + {full}）", flush=True)
    with open(out / "evaluate.log", "w", encoding="utf-8") as log:
        r = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print(f"[{ds}] 失敗: {out / 'evaluate.log'}"); sys.exit(1)
    json.dump({"paper_eval": ptr, "methods": man["methods"] + [{"exp_id": full, "name": "fermat-fullgrid", "role": "explore"}]},
              open(out / "manifest.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"[{ds}] 完了: {out}", flush=True)
