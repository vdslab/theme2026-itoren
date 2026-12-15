"""提案手法の調整（airlines）の全試行を、長方形の広げ方を変えてやり直し、選ばれる組が変わるかを見る
（2026-12-15、伊藤の指示。reports/18）。
    python experiments/explore_tools/tune_fullgrid.py nomin     # 各辺をエッジの長さだけ広げる（最低値 8d なし）
    python experiments/explore_tools/tune_fullgrid.py fullgrid  # 長方形なし（グリッド全体で解く）
元の試行: results/tuning/airlines/fermat-20261213T141429Z/trials.csv（上書きしない）
出力: results/tuning/airlines/fermat-<mode>-<UTC時刻>/trials.csv と chosen.json
"""
import csv, json, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tune

SRC = tune.TUNING_DIR / "airlines" / "fermat-20261213T141429Z"
MODES = {"nomin": {"margin_rel": 1.0, "min_margin_rel": 0.0},
         "fullgrid": {"margin_rel": 100.0, "min_margin_rel": 10000.0}}


def main() -> int:
    mode = sys.argv[1]
    tune.FERMAT_FIXED = {**tune.FERMAT_FIXED, **MODES[mode]}
    rows_old = list(csv.DictReader(open(SRC / "trials.csv", encoding="utf-8")))
    out = tune.TUNING_DIR / "airlines" / f"fermat-{mode}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in enumerate(rows_old):
            p = {k: float(r[k]) for k in ("rg_rel", "screen_rel", "eps_rel")}
            rec = tune.run_trial("fermat", p, tmp, "airlines", with_vcc=False, with_amb=False)
            rec["ink_reduction_before"] = float(r["ink_reduction"]) if r["status"] == "ok" else None
            rows.append(rec)
            print(i + 1, len(rows_old), p, rec["status"], rec.get("ink_reduction"), rec["ink_reduction_before"], flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(out / "trials.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    best, why = tune.select("fermat", rows)
    old = json.load(open(SRC / "chosen.json", encoding="utf-8"))["chosen"]
    json.dump({"mode": mode, "chosen": best, "why": why, "fixed": tune.FERMAT_FIXED, "chosen_before": old},
              open(out / "chosen.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"[{mode}] 選ばれた組:", {k: best[k] for k in ("rg_rel", "screen_rel", "eps_rel")}, best["ink_reduction"])
    print("[元]   選ばれた組:", {k: old[k] for k in ("rg_rel", "screen_rel", "eps_rel")}, old["ink_reduction"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
