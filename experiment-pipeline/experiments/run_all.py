"""論文用の config（configs/explore/ 以外）のうち、まだ結果がないものだけを実行する。

    python experiments/run_all.py                 # 全部
    python experiments/run_all.py --only eurosis  # パスに "eurosis" を含む config だけ
    python experiments/run_all.py --dry-run       # 何が走るかだけ表示

止まっても、もう一度実行すれば続きから再開する（完了済みはスキップ）。
"""
from __future__ import annotations

import argparse
import sys

from common import RUNS_DIR, experiment_id, paper_configs
from run import run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cfgs = [c for c in paper_configs() if a.only is None or a.only in c["_path"]]
    todo = [c for c in cfgs if not (RUNS_DIR / experiment_id(c)).exists()]
    print(f"config {len(cfgs)} 件のうち未実行 {len(todo)} 件")
    for c in todo:
        print(f"  - {experiment_id(c)}  ({c['_path']})")
    if a.dry_run:
        return 0

    failed = [c["_path"] for c in todo if run(c["_path"]) is None]
    if failed:
        print("\n失敗した config:")
        for p in failed:
            print(f"  - {p}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
