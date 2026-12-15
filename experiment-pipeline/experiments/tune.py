"""パラメータ調整（開発データ airlines だけで行う。テスト用データ eurosis は使わない）。

    python experiments/tune.py fdeb --replay   # eurosis で試した全組をそのまま airlines で試す
    python experiments/tune.py all --replay

2026-12-11 伊藤の指示でデータの役割を入れ替えた（eurosis = テスト、airlines = 開発）。
それ以前は eurosis で調整していた（記録は results/tuning/<method>-*/ に残す。reports/08）。
--replay は、eurosis で試した全組み合わせ（有効なものだけ）を同じ順に airlines で走らせる。
探索範囲を airlines の結果を見て広げることはせず、選ぶ基準も変えない。

各手法について組み合わせを実行し、選ぶ基準（SELECT）で 1 つ選ぶ。
全試行の指標は results/tuning/<dataset>/<method>-<UTC時刻>/trials.csv に残し（上書きしない。
eurosis だけは旧来の results/tuning/<method>-<UTC時刻>/）、
選んだ組と理由を chosen.json に書く。描画そのもの（edges.json）は大きいので残さない。
選んだ値は configs/<dataset>/<method>.yaml に手で写し、通常の make results で走らせる。

選ぶ基準（伊藤の指示 2026-12-11：各手法の原論文の目的で選ぶ）:
  fdeb, kdeeb … Ink Reduction 最大（束ねて線の量を減らすのが目的）。
                 ただし発散した描画（ノードの外接矩形から描画範囲の 25% 以上はみ出す）は除く
  epb         … Ambiguity が原論文の既定値（k=2, d=2）以下の中で Ink Reduction 最大
                 （曖昧さを増やさずに束ねるのが目的）
  sepb        … EPB と同じ考え方。Ambiguity が原論文の値（t=2, ρ=2）以下の中で Ink Reduction 最大
  cubu, ffteb … FDEB・KDEEB と同じ（Ink Reduction 最大、発散した描画は除く）
  fermat      … FDEB・KDEEB と同じ（Ink Reduction 最大）。主指標 VCC_ex は選ぶのに使わない
                 （2026-12-11 に変更。以前は VCC_ex 最小。経緯は reports/07）
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hashlib  # noqa: E402

from common import CODE_DIR, CODE_FILES, REPO_ROOT, append_log, sha256_text  # noqa: E402

DEV_DATASET = "airlines"                 # 調整に使うデータ（2026-12-11 に eurosis から変更）
TUNING_DIR = REPO_ROOT / "results" / "tuning"


def tuning_dir(dataset: str) -> Path:
    """eurosis の記録は旧来の場所（results/tuning 直下）、それ以外は results/tuning/<dataset>/"""
    return TUNING_DIR if dataset == "eurosis" else TUNING_DIR / dataset

GRID = {
    "fdeb": {"S0": [0.3, 1, 3, 10, 30], "K": [0.1, 1.0], "threshold": [0.4, 0.6]},
    "kdeeb": {"h0": [0.02, 0.05, 0.1], "decay": [0.6, 0.8], "iterations": [5, 10, 15],
              "smooth": [0.3, 0.6]},
    "epb": {"k": [1.5, 2.0, 3.0, 4.0], "d": [1.0, 2.0, 3.0]},
    "fermat": {"rg_rel": [1.0, 2.0, 4.0], "screen_rel": [1.0, 1.5, 3.0], "eps_rel": [0.3, 0.6]},
    # 2026-12-13 に比較手法を新しめのものへ入れ替えた（伊藤の指示、reports/10）。airlines で 1 回目から調整する
    "sepb": {"t": [1.5, 2.0, 2.5, 3.0, 4.0], "rho": [1.0, 1.5, 2.0, 3.0]},
    # CUBu は公式の実装（reports/17）。核を縮める率は公式のコードで固定（h から 2 px まで一定比）なので調整しない。
    # 核の半径の上限は公式の MAX_KERNEL_LENGTH（半径 128 px）。画像 1024 px では pR <= 0.125
    "cubu": {"pR": [0.02, 0.03, 0.05, 0.08, 0.1, 0.12], "iterations": [5, 10, 15, 20, 30]},
    "ffteb": {"h0": [0.05, 0.1, 0.15], "decay": [0.7, 0.8, 0.9], "step_rel": [0.1, 0.25, 0.5, 1.0],
              "iterations": [10, 15]},
}
# 2 回目（--round 2）：1 回目で選ばれた値が格子の端にあった軸を外側へ広げる。
# 選ぶときは 1 回目と 2 回目の全試行をまとめて比べる
GRID2 = {
    "fdeb": {"S0": [30, 100, 300], "K": [0.01, 0.1], "threshold": [0.2, 0.3, 0.4]},
    "kdeeb": {"h0": [0.03, 0.05], "decay": [0.8, 0.9], "iterations": [15, 20, 30],
              "smooth": [0.6, 0.8]},
    "fermat": {"rg_rel": [0.5, 1.0], "screen_rel": [1.5, 2.0, 3.0, 5.0], "eps_rel": [0.6, 1.0]},
    # 新しい比較手法（airlines）：1 回目で端だった軸を広げる（CUBu は iterations、FFTEB は h0 の上側と decay の下側）
    "ffteb": {"h0": [0.15, 0.2, 0.25], "decay": [0.5, 0.6, 0.7], "step_rel": [0.25, 0.5], "iterations": [10, 15]},
}
# 3 回目（--round 3）：2 回目でも端だった軸をさらに広げる
GRID3 = {
    "fermat": {"rg_rel": [0.5, 1.0, 2.0], "screen_rel": [1.5, 2.0, 3.0], "eps_rel": [1.5, 2.0]},
    # CUBu：2 回目でも端だった pR と iterations の上側を広げる
}
# 4 回目（--round 4）：提案手法の選ぶ基準を Ink Reduction 最大に変えた（下の SELECT の注記）ため、
# その基準で端になった軸（screen_rel と eps_rel の下側）を広げる
GRID4 = {
    "fermat": {"rg_rel": [0.5, 1.0, 2.0], "screen_rel": [0.5, 0.75, 1.0], "eps_rel": [0.1, 0.2, 0.3]},
}
# 5 回目（--round 5）：4 回目でも端だった screen_rel と eps_rel の下側、rg_rel の上側を広げる
GRID5 = {
    "fermat": {"rg_rel": [2.0, 4.0, 8.0], "screen_rel": [0.25, 0.35, 0.5], "eps_rel": [0.05, 0.1]},
}
# 6 回目（--round 6）：5 回目で端だった rg_rel の上側を広げる。
# 打ち切りの規則（6 回目の前に決めた）：選んだ値がまだ端でも、前回からの Ink Reduction の改善が 0.005 未満なら止める
GRID6 = {
    "fermat": {"rg_rel": [16.0, 32.0], "screen_rel": [0.25, 0.35, 0.5], "eps_rel": [0.1, 0.2]},
}
# 7 回目（--round 7）：6 回目で端だった rg_rel の上側と screen_rel の下側を広げる（打ち切りの規則に達していないため）
GRID7 = {
    "fermat": {"rg_rel": [32.0, 64.0, 128.0], "screen_rel": [0.15, 0.2, 0.25], "eps_rel": [0.2, 0.3]},
}
# fermat の固定パラメータ（調整しない）
FERMAT_FIXED = {"grid_rel": 0.25, "margin_rel": 1.0, "n_samples": 100,  # 最低値 8d は 2026-12-15 になくした（reports/18）。使わない引数も消した（reports/19）
                "smooth_iters": 8, "smooth_lambda": 0.25}
COMMAND = {
    "fdeb": "python baselines/fdeb.py --dataset {dataset} --out {out} --K {K} --S0 {S0} --threshold {threshold}",
    "kdeeb": ("python baselines/kdeeb.py --dataset {dataset} --out {out} --h0 {h0} --decay {decay} "
              "--iterations {iterations} --smooth {smooth}"),
    # EPB / S-EPB は著者の公式の実装（osf.io/t4h6j、baselines/epb_official.py から呼ぶ。reports/17）。
    # 引数名は前の自前の実装のまま: EPB の k = 迂回の上限 t、d = 重みの指数 κ。S-EPB の rho = κ
    "epb": "python baselines/epb_official.py --method epb --dataset {dataset} --out {out} --t {k} --kappa {d}",
    "sepb": "python baselines/epb_official.py --method sepb --dataset {dataset} --out {out} --t {t} --kappa {rho}",
    "cubu": "python baselines/cubu_official.py --dataset {dataset} --out {out} --pR {pR} --iterations {iterations}",
    "ffteb": ("python baselines/ffteb.py --dataset {dataset} --out {out} --h0 {h0} --decay {decay} "
              "--step-rel {step_rel} --iterations {iterations}"),
}


# ---------------------------------------------------------------- 評価（evaluate.py の関数をそのまま使う）
def evaluate_file(path: str, dataset: str, with_vcc: bool, with_amb: bool) -> dict:
    sys.path.insert(0, str(CODE_DIR))
    import evaluate as ev
    nodes, edges = ev.load_nodes_edges(CODE_DIR / f"{dataset}.json")
    straight = ev.make_straight_edges(nodes, edges, ev.N_SAMPLES)
    bundled = ev.load_result_file(path, len(edges), nodes, edges)
    data_min, data_extent = ev.compute_data_bounds(nodes, [straight, bundled])
    P = np.array(list(nodes.values()))
    lo, hi = P.min(axis=0), P.max(axis=0)
    ext = float((hi - lo).max())
    allpts = np.concatenate(bundled)
    overshoot = float(max(0.0, (lo - allpts).max(), (allpts - hi).max()) / ext)
    out = {"ink_reduction": ev.ink_reduction(bundled, straight, data_min, data_extent)[0],
           "distortion": ev.distortion(bundled, straight), "overshoot": overshoot}
    if with_amb:
        out["ambiguity"] = ev.ambiguity(bundled, data_min, data_extent)      # 重なり（ピクセルあたりのエッジ数）
        # EPB の曖昧さ（偽の隣接ノードの割合、δ=1, 2）。2026-12-13 から EPB・S-EPB の選ぶ基準はこれ（reports/12）
        ids = list(nodes.keys())
        Pn, src, tgt = ev.node_index_arrays(nodes, ids, edges)
        amb = ev.epb_ambiguity(Pn, src, tgt, bundled, deltas=(1, 2))
        out["amb_epb1"], out["amb_epb2"] = amb[1], amb[2]
    if with_vcc:
        ids = list(nodes.keys())
        Pn, src, tgt = ev.node_index_arrays(nodes, ids, edges)
        bound, tri = ev.delaunay_hop_bound(Pn, src, tgt)
        h = ev.compute_typical_spacing(nodes) / ev.VCC_SAMPLE_DIV
        v = ev.voronoi_metrics(Pn, src, tgt, bundled, tri, bound, h)
        _, bulge, _ = ev.match_bulge_distortion(straight, Pn.mean(axis=0), out["distortion"])
        vb = ev.voronoi_metrics(Pn, src, tgt, bulge, tri, bound, h)
        # 通過数は正確に数えた値（2026-12-14 から。下界は引かない。reports/16）
        out.update({"vcc": v["vcc"], "bulge_vcc": vb["vcc"],
                    "bound_violations": v["bound_violations"],
                    "len_outside_frac": v["len_outside_frac"]})
    return out


# ---------------------------------------------------------------- 1 試行
def run_trial(method: str, params: dict, tmpdir: str, dataset: str,
              with_vcc: bool | None = None, with_amb: bool | None = None) -> dict:
    """with_vcc / with_amb を省くと調整のときの既定（VCC は提案手法だけ、Ambiguity は EPB・S-EPB だけ）。
    tradeoff.py は両方 True で呼ぶ"""
    out = str(Path(tmpdir) / (f"{method}-" + "-".join(f"{k}{v}" for k, v in params.items()) + ".json"))
    t0 = time.perf_counter()
    rec = {"method": method, **params, "code_sha": code_sha(method)}
    try:
        if method == "fermat":
            sys.path.insert(0, str(CODE_DIR))
            from fermat_grid_eb import load_dataset, run_bundling, save_result
            _, pos, src, tgt = load_dataset(str(CODE_DIR / f"{dataset}.json"))
            P = run_bundling(pos, src, tgt, workers=max(1, (os.cpu_count() or 2) - 1),
                             verbose=False, **FERMAT_FIXED, **params)
            save_result(P, out)
        else:
            cmd = COMMAND[method].format(dataset=CODE_DIR / f"{dataset}.json", out=out, **params)
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
            p = subprocess.run(cmd, shell=True, cwd=CODE_DIR, capture_output=True, text=True, env=env)
            if p.returncode != 0:
                raise RuntimeError(p.stderr[-2000:])
        rec["run_sec"] = round(time.perf_counter() - t0, 1)
        rec.update(evaluate_file(out, dataset,
                                with_vcc=(method == "fermat") if with_vcc is None else with_vcc,
                                with_amb=(method in ("epb", "sepb")) if with_amb is None else with_amb))
        rec["status"] = "ok"
    except Exception as e:  # 失敗も記録する（隠さない）
        rec["status"] = f"fail: {str(e).strip().splitlines()[-1][:200] if str(e).strip() else type(e).__name__}"
    finally:
        Path(out).unlink(missing_ok=True)
    return rec


# ---------------------------------------------------------------- 選ぶ
def select(method: str, rows: list[dict]) -> tuple[dict | None, str]:
    ok = [r for r in rows if r["status"] == "ok"]
    if method in ("fdeb", "kdeeb", "cubu", "ffteb"):
        cand = [r for r in ok if r["overshoot"] < 0.25]
        why = "Ink Reduction 最大（overshoot < 0.25 の中で）"
        return (max(cand, key=lambda r: r["ink_reduction"]) if cand else None), why
    if method in ("epb", "sepb"):
        a, b = ("k", "d") if method == "epb" else ("t", "rho")
        ref = [r for r in ok if r[a] == 2.0 and r[b] == 2.0]
        if not ref:
            return None, f"原論文の既定値 {a}=2, {b}=2 の試行が失敗したので選べない"
        # 2026-12-13 に基準の「曖昧さ」を、重なり（evaluate.ambiguity）から原論文の曖昧さ
        # （evaluate.epb_ambiguity の δ=1、偽の隣接ノードの割合）に替えた（伊藤の指示、reports/12）
        cand = [r for r in ok if r["amb_epb1"] <= ref[0]["amb_epb1"] + 1e-12]
        why = f"曖昧さ（EPB の定義, δ=1）<= 既定値の {ref[0]['amb_epb1']:.4f} の中で Ink Reduction 最大"
        return max(cand, key=lambda r: r["ink_reduction"]), why
    # 提案手法も FDEB・KDEEB と同じ基準で選ぶ（2026-12-11 伊藤の指示：「新しい評価手法抜きで調整する」）。
    # 主指標 VCC_ex は選ぶのに使わない（記録だけ残す）。自分の指標に合わせ込むことを避けるため。
    # それ以前は「VCC_ex 最小（Bulge control に勝ち、下界違反 0）」で選んでいた（reports/07）
    cand = [r for r in ok if r["overshoot"] < 0.25]
    why = "Ink Reduction 最大（overshoot < 0.25 の中で）。VCC_ex は使わない"
    return (max(cand, key=lambda r: r["ink_reduction"]) if cand else None), why


DEPENDS = {"ffteb": ["baselines/kdeeb.py"]}
# 公式の実装を呼ぶ手法は、ラッパーと公式のコードそのもののハッシュで試行を区別する
OFFICIAL_EPB = ["baselines/epb_official.py", "baselines/common_io.py",
                "baselines/_shims/nx2ipe/nx2ipe.py", "baselines/_shims/cmcrameri/__init__.py",
                "external/sepb_osf/code/epb.py", "external/sepb_osf/code/sepb.py",
                "external/sepb_osf/code/abstractBundling.py"]
OFFICIAL_CUBU = ["baselines/cubu_official.py", "baselines/common_io.py",
                 "baselines/cubu_official/cubu_batch.cpp", "baselines/cubu_official/Dockerfile",
                 "external/cubu/cpubundling.cpp", "external/cubu/gpubundling.cu",
                 "external/cubu/gdrawing.cpp", "external/cubu/polyline.cpp"]
CODE_OVERRIDE = {"epb": OFFICIAL_EPB, "sepb": OFFICIAL_EPB, "cubu": OFFICIAL_CUBU}


def code_sha(method: str) -> str:
    """試行に使ったコードのハッシュ（CRLF/LF の違いは無視）"""
    files = (CODE_FILES["fermat_grid"] if method == "fermat"
             else CODE_OVERRIDE.get(method)
             or [f"baselines/{method}.py", "baselines/common_io.py", *DEPENDS.get(method, [])])
    h = hashlib.sha256()
    for f in files:
        h.update(sha256_text(CODE_DIR / f).encode())
    return h.hexdigest()[:12]


def previous_trials(method: str, dataset: str = DEV_DATASET) -> list[dict]:
    """同じ手法・同じデータの過去の試行（<tuning_dir>/<method>-*/trials.csv）をすべて読む"""
    rows = []
    for f in sorted(tuning_dir(dataset).glob(f"{method}-*/trials.csv")):
        if (f.parent / "INVALID.md").exists():      # 無効にした調整（理由はそのファイル）
            continue
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if method in ("fermat", *CODE_OVERRIDE) and r.get("code_sha") != code_sha(method):
                continue                             # 別のコードで行った試行は比べない
            for k, v in r.items():
                if k not in ("method", "status", "code_sha") and v not in ("", None):
                    r[k] = float(v)
            rows.append(r)
    return rows


def tune(method: str, workers: int, round_: int = 1, replay: bool = False,
         dataset: str = DEV_DATASET, rerun: list[tuple] | None = None) -> None:
    keys = list(GRID[method])
    done = {tuple(float(r[k]) for k in keys) for r in previous_trials(method, dataset)
            if all(k in r for k in keys)}
    if rerun is not None:   # 無効にした調整の全組（失敗した組も）をそのまま走らせ直す
        todo = rerun
    elif replay:   # eurosis で試した組（有効なものだけ）をそのまま
        src = [tuple(float(r[k]) for k in keys) for r in previous_trials(method, "eurosis")]
        todo = list(dict.fromkeys(src))
    else:
        grid = {1: GRID, 2: GRID2, 3: GRID3, 4: GRID4, 5: GRID5, 6: GRID6, 7: GRID7}[round_][method]
        todo = [tuple(float(x) for x in v) for v in itertools.product(*grid.values())]
    combos = [{k: (int(x) if k == "iterations" else x) for k, x in zip(keys, v)}
              for v in todo if v not in done]                # 試した組は走らせ直さない
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = tuning_dir(dataset) / f"{method}-{stamp}"
    out_dir.mkdir(parents=True)
    print(f"[{method}] {len(combos)} 試行 → {out_dir}")
    with tempfile.TemporaryDirectory() as tmp:
        if method == "fermat":           # fermat は内部で並列化するので 1 試行ずつ
            rows = []
            for c in combos:
                rows.append(run_trial(method, c, tmp, dataset))
                print(f"  {rows[-1]}")
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                rows = list(ex.map(run_trial, [method] * len(combos), combos, [tmp] * len(combos),
                                   [dataset] * len(combos)))
            for r in rows:
                print(f"  {r}")
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ["method", *keys], k))
    with open(out_dir / "trials.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    allrows = previous_trials(method, dataset)          # いま書いた分も含む、これまでの全試行
    best, why = select(method, allrows)
    chosen = {"method": method, "dataset": f"{dataset}.json", "round": "rerun" if rerun is not None else ("replay" if replay else round_),
              "grid": {k: sorted({float(r[k]) for r in allrows if k in r}) for k in keys},
              "n_trials": len(allrows),
              "n_ok": sum(r["status"] == "ok" for r in allrows), "criterion": why,
              "chosen": best, "fixed": FERMAT_FIXED if method == "fermat" else None}
    with open(out_dir / "chosen.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2, ensure_ascii=False)
    print(f"[{method}] 選んだ組: {best}\n  基準: {why}")
    append_log(f"- {stamp} TUNE {method} on {dataset}: {len(rows)} trials "
               f"({chosen['n_ok']} ok) → {out_dir.relative_to(REPO_ROOT).as_posix()}/chosen.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=[*GRID, "all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--round", type=int, default=1, choices=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--replay", action="store_true", help="eurosis で試した全組を開発データで走らせる")
    ap.add_argument("--rerun", metavar="REASON",
                    help="いまの有効な調整をすべて無効にし（INVALID.md に REASON を書く）、"
                         "そこで試した全組（失敗も含む）を同じ基準で走らせ直す。データを直したとき用")
    a = ap.parse_args()
    if a.rerun:
        for m in (["fermat", "cubu", "epb", "sepb"] if a.method == "all" else [a.method]):
            keys = list(GRID[m])
            dirs = [d for d in sorted(tuning_dir(DEV_DATASET).glob(f"{m}-*"))
                    if (d / "trials.csv").exists() and not (d / "INVALID.md").exists()]
            combos = []
            for d in dirs:
                for r in csv.DictReader(open(d / "trials.csv", encoding="utf-8")):
                    if m in ("fermat", *CODE_OVERRIDE) and r.get("code_sha") != code_sha(m):
                        continue
                    if all(r.get(k) not in ("", None) for k in keys):
                        combos.append(tuple(float(r[k]) for k in keys))
            combos = list(dict.fromkeys(combos))
            if not combos:
                print(f"[{m}] 走らせ直す組がない（すでに済んだか、調整の記録がない）")
                continue
            for d in dirs:
                (d / "INVALID.md").write_text(f"# 無効\n\n{a.rerun}\n\n同じ組を tune.py --rerun で走らせ直した。\n",
                                              encoding="utf-8")
            tune(m, a.workers, rerun=combos)
        return 0
    for m in (GRID if a.method == "all" else [a.method]):
        if not a.replay and m not in {1: GRID, 2: GRID2, 3: GRID3, 4: GRID4, 5: GRID5, 6: GRID6, 7: GRID7}[a.round]:
            continue
        tune(m, a.workers, a.round, a.replay)
    return 0


if __name__ == "__main__":
    sys.exit(main())
