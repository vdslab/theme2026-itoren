"""データセットごとに、論文用の全手法の結果をまとめて evaluate.py にかける。

    python experiments/evaluate_all.py

Ink / Ambiguity は全手法を同じ描画範囲（ノード + 全手法の座標の外接正方形）で
ラスタ化して比べる設計なので、手法を 1 つずつ別々に評価してはいけない。
そのためデータセット単位で、そのデータセットの全手法を 1 回の evaluate.py に渡す。

出力: results/eval/<dataset>-<key>/
    <dataset>_evaluate_result.json, <dataset>_per_edge_vcc.npz, 図
    manifest.json … どの exp_id を、どの表示名・役割で評価したか
  results/eval/<dataset>-latest.json … 最新の評価フォルダへのポインタ（make_tables が読む）
入力の組（exp_id の集合 + evaluate.py の中身）が同じなら再評価しない。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from common import (CODE_DIR, EVAL_DIR, RUNS_DIR, append_log, experiment_id,
                    paper_configs, resolve, sha256_file)


def main() -> int:
    by_dataset = defaultdict(list)
    for c in paper_configs():
        by_dataset[c["dataset"]].append(c)

    missing = []
    for dataset, cfgs in sorted(by_dataset.items()):
        stem = Path(dataset).stem
        entries, local_missing = [], []
        for c in cfgs:
            eid = experiment_id(c)
            if not (RUNS_DIR / eid / "edges.json").exists():
                local_missing.append(eid)
                continue
            entries.append({"exp_id": eid, "name": c["name"], "role": c["role"],
                            "path": str(RUNS_DIR / eid / "edges.json")})
        if local_missing:
            missing += local_missing
            print(f"[{stem}] 未実行の手法があるので評価しません（run_all.py を先に）")
            continue

        entries.sort(key=lambda e: (e["role"] != "proposed", e["name"]))
        key_src = json.dumps({"runs": sorted(e["exp_id"] for e in entries),
                              "evaluate": sha256_file(CODE_DIR / "evaluate.py")}, sort_keys=True)
        key = hashlib.sha256(key_src.encode()).hexdigest()[:10]
        out = EVAL_DIR / f"{stem}-{key}"
        pointer = EVAL_DIR / f"{stem}-latest.json"
        if not (out / "manifest.json").exists():
            out.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(CODE_DIR / "evaluate.py"),
                   "--dataset", str(resolve(dataset)), "--label", f"{stem}_",
                   "--out-dir", str(out)] + [e["path"] for e in entries]
            print(f"[{stem}] 評価中: {len(entries)} 手法")
            with open(out / "evaluate.log", "w", encoding="utf-8") as log:
                proc = subprocess.run(cmd, cwd=CODE_DIR, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                append_log(f"- EVAL FAIL {stem} → {out / 'evaluate.log'}")
                print(f"[{stem}] evaluate.py が失敗しました。{out / 'evaluate.log'} を参照")
                return 1
            with open(out / "manifest.json", "w", encoding="utf-8") as f:
                json.dump({"dataset": dataset, "label": f"{stem}_", "methods": entries},
                          f, indent=2, ensure_ascii=False)
            append_log(f"- EVAL OK {stem} ({len(entries)} methods) → {out.name}")
        else:
            print(f"[{stem}] 評価済み: {out.name}")
        with open(pointer, "w", encoding="utf-8") as f:
            json.dump({"dir": out.name}, f)

    if missing:
        print("未実行:", *missing, sep="\n  - ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
