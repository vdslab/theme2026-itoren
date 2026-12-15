"""両方向のエッジ（A→B と B→A）を 1 本にまとめる（2026-12-13 伊藤の指示、reports/14）。

元のデータ（eurosis はウェブのリンク、airlines は路線）には向きがあり、同じノードの組を結ぶ
エッジが 2 本入っていることがある。描画も評価も向きを区別しないので、同じ線を 2 回描き、
2 回数えていた。ファイル順で最初に出てくる 1 本だけを残す（エッジの順序はそのまま）。

    python experiments/dedup_edges.py            # airlines.json と eurosis.json を書き換える

元のファイルは <name>_directed.json として残す（すでにあれば上書きしない）。
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import resolve  # noqa: E402


def main() -> int:
    for name in ("airlines", "eurosis"):
        p = resolve(f"{name}.json")
        backup = p.with_name(f"{name}_directed.json")
        if not backup.exists():
            shutil.copyfile(p, backup)
        g = json.load(open(backup, encoding="utf-8"))          # 常に元のファイルから作る
        key = "edges" if "edges" in g else "links"
        seen, kept, loops = set(), [], 0
        for e in g[key]:
            s, t = str(e["source"]), str(e["target"])
            if s == t:
                loops += 1
                continue
            k = frozenset((s, t))
            if k in seen:
                continue
            seen.add(k)
            kept.append(e)
        print(f"{name}: {len(g[key])} → {len(kept)} エッジ（重複 {len(g[key]) - len(kept) - loops}、自己ループ {loops}）")
        g[key] = kept
        if "directed" in g:
            g["directed"] = False                              # 向きはもう区別しない
        with open(p, "w", encoding="utf-8") as f:
            json.dump(g, f, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
