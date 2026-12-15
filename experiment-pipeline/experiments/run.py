"""config を 1 つ実行して results/runs/<exp_id>/ に保存する。

    python experiments/run.py experiments/configs/eurosis/fermat.yaml

出力（完了したものだけが残る。途中で落ちたら何も残らない）:
    edges.json  … evaluate.py 形式（エッジごとの [x, y] 点列）
    meta.json   … config・exp_id の材料・git commit・実行時間・マシン
    run.log     … 実行中の標準出力

すでに同じ exp_id のフォルダがあれば何もしない（上書きしない）。
runner の種類:
    fermat_grid … fermat_grid_eb.run_bundling を params で呼ぶ（提案手法）
    command     … 外部コマンド。{dataset} {out} を置き換えて実行し、{out} に結果 JSON を書かせる
    file        … 既にある結果ファイルを取り込む（他実装で作ったベースラインなど）
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from common import (CODE_DIR, RUNS_DIR, append_log, experiment_id, experiment_key,
                    git_info, load_config, resolve, sha256_file)


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)


def run_fermat_grid(cfg: dict, dataset: Path, out: Path) -> None:
    sys.path.insert(0, str(CODE_DIR))
    from fermat_grid_eb import load_dataset, run_bundling, save_result
    _, pos, src, tgt = load_dataset(str(dataset))
    # workers は速度だけに効くので params（= exp_id の材料）には入れない
    workers = cfg.get("workers", max(1, (os.cpu_count() or 2) - 1))
    P = run_bundling(pos, src, tgt, workers=workers, **cfg["params"])
    save_result(P, str(out))


def quote_arg(s: str) -> str:
    """シェルに渡す引数の引用。Windows（cmd.exe）は ' を引用符と見なさないので " で囲む"""
    if os.name == "nt":
        return subprocess.list2cmdline([s])
    return shlex.quote(s)


def run_command(cfg: dict, dataset: Path, out: Path) -> None:
    cmd = cfg["command"].format(dataset=quote_arg(str(dataset)), out=quote_arg(str(out)))
    print(f"$ {cmd}")
    proc = subprocess.run(cmd, shell=True, cwd=CODE_DIR, capture_output=True, text=True)
    print(proc.stdout)
    print(proc.stderr, file=sys.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"コマンドが終了コード {proc.returncode} で失敗しました")


def run_file(cfg: dict, dataset: Path, out: Path) -> None:
    src = resolve(cfg["file"])
    shutil.copyfile(src, out)
    print(f"{src} を取り込みました（sha256 {sha256_file(src)[:12]}）")


RUNNERS = {"fermat_grid": run_fermat_grid, "command": run_command, "file": run_file}


def check_edges(out: Path, dataset: Path) -> int:
    """エッジ数がデータセットと一致するかだけ確かめる（取り違え防止）"""
    with open(out) as f:
        edges = json.load(f)
    with open(dataset) as f:
        data = json.load(f)
    n = len(data.get("edges", data.get("links", [])))
    if len(edges) != n:
        raise ValueError(f"結果のエッジ数 {len(edges)} がデータセットの {n} と一致しません")
    return n


def run(config_path: str) -> Path | None:
    cfg = load_config(Path(config_path))
    exp_id = experiment_id(cfg)
    final = RUNS_DIR / exp_id
    if final.exists():
        print(f"[skip] {exp_id} は実行済み")
        return final
    if cfg["runner"] not in RUNNERS:
        raise ValueError(f"未知の runner: {cfg['runner']}")

    tmp = RUNS_DIR / f".tmp-{exp_id}"
    if tmp.exists():
        shutil.rmtree(tmp)          # 前回途中で落ちた残骸（完了していないので消してよい）
    tmp.mkdir(parents=True)
    dataset = resolve(cfg["dataset"])
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    print(f"[run] {exp_id}  ({cfg['_path']})")

    with open(tmp / "run.log", "w", encoding="utf-8") as log, \
            contextlib.redirect_stdout(Tee(sys.stdout, log)):
        try:
            RUNNERS[cfg["runner"]](cfg, dataset, tmp / "edges.json")
            n_edges = check_edges(tmp / "edges.json", dataset)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            elapsed = time.perf_counter() - t0
            append_log(f"- {started} FAIL {exp_id} ({elapsed:.0f}s) config={cfg['_path']} "
                       f"→ {tmp / 'run.log'} を参照")
            print(f"[fail] {exp_id}。ログは {tmp / 'run.log'}")
            return None

    elapsed = time.perf_counter() - t0
    meta = {
        "exp_id": exp_id,
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "config_path": cfg["_path"],
        "explore": cfg["_explore"],
        "key": experiment_key(cfg),
        "git": git_info(),
        "started_utc": started,
        "elapsed_sec": round(elapsed, 1),
        "n_edges": n_edges,
        "machine": {"host": platform.node(), "python": platform.python_version(),
                    "platform": platform.platform()},
    }
    with open(tmp / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    tmp.rename(final)
    append_log(f"- {started} OK   {exp_id} ({elapsed:.0f}s, {n_edges} edges) config={cfg['_path']}")
    print(f"[done] {exp_id} ({elapsed:.0f}s)")
    return final


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    a = ap.parse_args()
    sys.exit(0 if run(a.config) else 1)
