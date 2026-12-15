"""パラメータ調整の記録（results/tuning/）から報告書を自動で作る。数値は手で書かない。

    python experiments/report_tuning.py      → reports/tuning_<method>.md（開発データ airlines）
                                             reports/tuning_eurosis_<method>.md（旧：eurosis での調整）

手法ごとに、有効な全試行（INVALID.md のある調整は除く）を 1 つの表にまとめ、
tune.py と同じ基準で選んだ組を示す。無効にした調整があれば、その一覧も出す。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT  # noqa: E402
from tune import (DEV_DATASET, GRID, GRID2, GRID3, GRID4, GRID5, GRID6, GRID7, previous_trials,  # noqa: E402
                  select, tuning_dir)  # noqa: E402

REPORT_DIR = REPO_ROOT / "reports"
COLS = {
    "fdeb": ["ink_reduction", "distortion", "overshoot", "run_sec"],
    "kdeeb": ["ink_reduction", "distortion", "overshoot", "run_sec"],
    "epb": ["ink_reduction", "ambiguity", "distortion", "run_sec"],
    "sepb": ["ink_reduction", "ambiguity", "distortion", "run_sec"],
    "cubu": ["ink_reduction", "distortion", "overshoot", "run_sec"],
    "ffteb": ["ink_reduction", "distortion", "overshoot", "run_sec"],
    "fermat": ["ink_reduction", "distortion", "overshoot", "len_outside_frac",
               "vcc", "bulge_vcc", "vcc_excess", "bulge_vcc_excess", "bound_violations", "run_sec"],
}
SORT = {"fdeb": ("ink_reduction", True), "kdeeb": ("ink_reduction", True),
        "epb": ("ink_reduction", True), "fermat": ("ink_reduction", True),
        "sepb": ("ink_reduction", True), "cubu": ("ink_reduction", True), "ffteb": ("ink_reduction", True)}


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.0f}" if v.is_integer() and abs(v) >= 1 else f"{v:.4g}"
    return "" if v is None else str(v)


def report(method: str, dataset: str) -> Path | None:
    rows = previous_trials(method, dataset)
    if not rows:
        return None
    params = list(GRID[method])
    best, why = select(method, rows)
    key, desc = SORT[method]
    ok = sorted([r for r in rows if r["status"] == "ok"], key=lambda r: r[key], reverse=desc)
    bad = [r for r in rows if r["status"] != "ok"]
    tdir = tuning_dir(dataset)
    rel = tdir.relative_to(tuning_dir("eurosis").parent).as_posix()
    dirs = sorted(d.name for d in tdir.glob(f"{method}-*") if not (d / "INVALID.md").exists())
    invalid = sorted(d.name for d in tdir.glob(f"{method}-*") if (d / "INVALID.md").exists())

    if dataset == DEV_DATASET:
        head = [f"# パラメータ調整: {method}（自動生成。手で編集しない）", "",
                f"- 調整に使ったデータ: {dataset} だけ（テスト用データ eurosis は使っていない）",
                "- 調べた組は、以前 eurosis で調べた組と同じ（tune.py --replay。reports/08）。"
                "以下の「調べた値」は eurosis で範囲を広げていったときの経緯"]
    else:
        head = [f"# 旧：eurosis でのパラメータ調整: {method}（自動生成。手で編集しない）", "",
                "- 2026-12-11 にデータの役割を入れ替えたため、この調整は論文に使っていない（reports/08）。"
                "eurosis はいまテスト用データ",
                f"- 調整に使ったデータ: {dataset}"]
    L = head + [
         f"- 調べた値: 1 回目 {GRID[method]}" + (f"、2 回目 {GRID2[method]}" if method in GRID2 else "")
         + (f"、3 回目 {GRID3[method]}" if method in GRID3 else "")
         + (f"、4 回目 {GRID4[method]}" if method in GRID4 else "")
         + (f"、5 回目 {GRID5[method]}" if method in GRID5 else "")
         + (f"、6 回目 {GRID6[method]}" if method in GRID6 else "")
         + (f"、7 回目 {GRID7[method]}" if method in GRID7 else ""),
         f"- 試行: {len(rows)} 回（成功 {len(ok)}、失敗 {len(bad)}）",
         f"- 選ぶ基準: {why}",
         "- 選んだ組: " + (", ".join(f"{p}={fmt(best[p])}" for p in params) if best else "なし（条件を満たす試行がない）"),
         f"- 記録: " + ", ".join(f"`results/{rel}/{d}/`" for d in dirs)]
    if invalid:
        L.append("- 無効にした調整（比べる対象から外した。理由は各フォルダの INVALID.md）: "
                 + ", ".join(f"`{d}`" for d in invalid))
    if best:
        edge = [p for p in params if best[p] in (min(float(r[p]) for r in rows), max(float(r[p]) for r in rows))
                and len({float(r[p]) for r in rows}) > 1]
        if edge:
            L.append(f"- ⚠ 選んだ値が調べた範囲の端にある軸: {', '.join(edge)}（範囲の外にもっと良い値がありうる）")
    L += ["", "## 成功した試行（基準の指標で並べた）", "",
          "| " + " | ".join(params + COLS[method]) + " | 選んだ |",
          "|" + "---|" * (len(params) + len(COLS[method]) + 1)]
    for r in ok:
        mark = "◯" if best is not None and all(r[p] == best[p] for p in params) else ""
        L.append("| " + " | ".join(fmt(r.get(c)) for c in params + COLS[method]) + f" | {mark} |")
    if bad:
        L += ["", "## 失敗した試行", "", "| " + " | ".join(params) + " | 内容 |",
              "|" + "---|" * (len(params) + 1)]
        for r in bad:
            L.append("| " + " | ".join(fmt(r.get(c)) for c in params) + f" | {r['status']} |")
    REPORT_DIR.mkdir(exist_ok=True)
    out = REPORT_DIR / (f"tuning_{method}.md" if dataset == DEV_DATASET else f"tuning_{dataset}_{method}.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main() -> int:
    for ds in (DEV_DATASET, "eurosis"):
        for m in GRID:
            p = report(m, ds)
            print(f"{ds} {m}: {p if p else '記録なし'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
