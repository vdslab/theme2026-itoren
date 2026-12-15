"""Ink Reduction と VCC_ex のトレードオフ（論文の散布図用）。

    python experiments/tradeoff.py --dataset eurosis            # 全手法
    python experiments/tradeoff.py --dataset airlines --method cubu

調整（tune.py）で airlines に対して試した全パラメータの組（成功したもの）を、指定したデータで
もう一度走らせ、Ink Reduction・Ambiguity・VCC_ex・Bulge control などをすべて記録する。
目的は「同じ Ink Reduction で比べたとき、どの手法が無関係なノードに入り込まないか」を見ること。

・パラメータを選び直すことはしない。論文の表に使う値は tune.py が airlines で選んだもののまま。
  eurosis（テスト用）でこのスクリプトを走らせても、その結果を見て config を変えてはいけない
  （CLAUDE.md ルール 5）。2026-12-13 伊藤の指示（「全部やって」、reports/11）
・組の集合は airlines の調整の記録から機械的に決める（ここで新しい組を足さない）
・Ink はこの試行の描画と直線だけの外接範囲でラスタ化する（tune.py と同じ）。論文の表は
  全手法共通の範囲なので、同じ組でも値は少し違う

出力: results/tradeoff/<dataset>/<method>-<UTC時刻>/trials.csv（上書きしない）。
途中で止まっても、走らせ直せば済んだ組を飛ばして続きから行う。
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, append_log  # noqa: E402
from tune import DEV_DATASET, GRID, previous_trials, run_trial  # noqa: E402

TRADEOFF_DIR = REPO_ROOT / "results" / "tradeoff"
METHODS = ["sepb", "epb", "ffteb", "cubu", "fermat"]
WORKERS = {"cubu": 4}          # CUBu は標本点が多くメモリを食うので並列を減らす


def combos_from_tuning(method: str) -> list[dict]:
    keys = list(GRID[method])
    seen, out = set(), []
    for r in previous_trials(method, DEV_DATASET):
        if r["status"] != "ok" or not all(k in r for k in keys):
            continue
        v = tuple(float(r[k]) for k in keys)
        if v in seen:
            continue
        seen.add(v)
        out.append({k: (int(x) if k == "iterations" else x) for k, x in zip(keys, v)})
    return out


def done_combos(method: str, dataset: str) -> set:
    keys = list(GRID[method])
    done = set()
    for f in (TRADEOFF_DIR / dataset).glob(f"{method}-*/trials.csv"):
        if (f.parent / "INVALID.md").exists():        # 無効にした記録（理由はそのファイル）
            continue
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r.get("status") != "ok":                  # 失敗した組（メモリ不足など）はやり直す
                continue
            done.add(tuple(float(r[k]) for k in keys))
    return done


def write_rows(path: Path, rows: list[dict]) -> None:
    cols = sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def sweep(method: str, dataset: str, workers: int) -> None:
    keys = list(GRID[method])
    done = done_combos(method, dataset)
    todo = [c for c in combos_from_tuning(method) if tuple(float(c[k]) for k in keys) not in done]
    if not todo:
        print(f"[{method}/{dataset}] すべて済み")
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = TRADEOFF_DIR / dataset / f"{method}-{stamp}"
    out_dir.mkdir(parents=True)
    print(f"[{method}/{dataset}] {len(todo)} 組 → {out_dir}", flush=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        if method == "fermat":                    # 内部で並列化するので 1 組ずつ
            for c in todo:
                rows.append(run_trial(method, c, tmp, dataset, True, True))
                print(f"  {rows[-1]}", flush=True)
                write_rows(out_dir / "trials.csv", rows)      # 1 組ごとに書く（止まっても残る）
        else:
            n = len(todo)
            with ProcessPoolExecutor(max_workers=WORKERS.get(method, workers)) as ex:
                for r in ex.map(run_trial, [method] * n, todo, [tmp] * n, [dataset] * n,
                                [True] * n, [True] * n):
                    rows.append(r)
                    print(f"  {r}", flush=True)
                    write_rows(out_dir / "trials.csv", rows)
    ok = sum(r["status"] == "ok" for r in rows)
    append_log(f"- {stamp} TRADEOFF {method} on {dataset}: {len(rows)} settings ({ok} ok) "
               f"→ {out_dir.relative_to(REPO_ROOT).as_posix()}/trials.csv")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["airlines", "eurosis"])
    ap.add_argument("--method", default="all", choices=[*METHODS, "all"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for m in (METHODS if a.method == "all" else [a.method]):
        sweep(m, a.dataset, a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
