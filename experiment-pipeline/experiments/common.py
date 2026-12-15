"""実験パイプライン共通の設定と小道具。

ディレクトリの前提（違う場合は環境変数で上書き）:
    REPO_ROOT/                  … このリポジトリのルート（experiments/ の親）
    CODE_DIR/                   … fermat_grid_eb.py, evaluate.py などがある場所
                                  既定は REPO_ROOT。環境変数 EB_CODE_DIR で変更可
    REPO_ROOT/results/runs/     … 1 実験 = 1 フォルダ（上書き禁止）
    REPO_ROOT/results/eval/     … データセットごとの評価結果
    EB_PAPER_DIR/tables/        … 論文用の表と数値マクロ（論文フォルダが別ならそこを指す）
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import yaml

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
CODE_DIR = Path(os.environ.get("EB_CODE_DIR", REPO_ROOT)).resolve()
CONFIG_DIR = EXP_DIR / "configs"
RUNS_DIR = REPO_ROOT / "results" / "runs"
EVAL_DIR = REPO_ROOT / "results" / "eval"
# 論文フォルダ（別リポジトリ可）。環境変数 EB_PAPER_DIR で指定。既定は REPO_ROOT/paper-folder
PAPER_DIR = Path(os.environ.get("EB_PAPER_DIR", REPO_ROOT / "paper-folder")).expanduser().resolve()
PAPER_TABLES = PAPER_DIR / "tables"
LOG_PATH = EXP_DIR / "LOG.md"

# 手法ごとに「結果に影響するコード」。ここに挙げたファイルが変わると exp_id が変わり、再実行される
CODE_FILES = {
    "fermat_grid": ["fermat_grid_eb.py"],   # 2026-12-15 から 1 ファイルで完結（reports/19）
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("name", "dataset", "runner"):
        if key not in cfg:
            raise ValueError(f"{path}: '{key}' がありません")
    cfg.setdefault("params", {})
    cfg.setdefault("role", "baseline")      # proposed / baseline / reference（表と図に載せるが検定に入れない）
    cfg["_path"] = str(path)
    cfg["_explore"] = "explore" in Path(path).parts
    if not cfg["_explore"] and "limit" in cfg["params"]:
        raise ValueError(f"{path}: 本番の config に limit は使えません（全エッジで走らせる）。"
                         "試しは configs/explore/ に置いてください")
    return cfg


def resolve(p: str) -> Path:
    """config 内のパスを REPO_ROOT → CODE_DIR の順で解決する"""
    for base in (REPO_ROOT, CODE_DIR):
        q = (base / p).resolve()
        if q.exists():
            return q
    raise FileNotFoundError(f"{p} が REPO_ROOT にも CODE_DIR にもありません")


def experiment_key(cfg: dict) -> dict:
    """exp_id を決める材料。config の中身 + データセットの中身 + 手法コードの中身。"""
    key = {
        "name": cfg["name"],
        "runner": cfg["runner"],
        "params": cfg["params"],
        "command": cfg.get("command"),
        "dataset_sha": sha256_file(resolve(cfg["dataset"])),
    }
    if cfg["runner"] == "file":
        key["file_sha"] = sha256_file(resolve(cfg["file"]))
    for f in CODE_FILES.get(cfg["runner"], []):
        p = CODE_DIR / f
        key[f"code:{f}"] = sha256_file(p) if p.exists() else "missing"
    # command runner のラッパーなど、config の code: に挙げたファイル（変われば exp_id も変わる）。
    # 改行コードの違い（git の autocrlf）で exp_id が変わらないよう、CRLF を LF にそろえてから計算する
    for f in cfg.get("code", []):
        key[f"code:{f}"] = sha256_text(resolve(f))
    return key


def experiment_id(cfg: dict) -> str:
    key = experiment_key(cfg)
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    return f"{Path(cfg['dataset']).stem}-{cfg['name']}-{digest}"


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:
            return None
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def paper_configs() -> list[dict]:
    """論文に載せる config（configs/explore/ 以外）をすべて読む"""
    cfgs = [load_config(p) for p in sorted(CONFIG_DIR.rglob("*.yaml")) if "explore" not in p.parts]
    seen = {}
    for c in cfgs:
        k = (c["dataset"], c["name"])
        if k in seen:
            raise ValueError(f"同じデータセット・同じ name の config が 2 つあります: {seen[k]} と {c['_path']}")
        seen[k] = c["_path"]
    return cfgs


def append_log(line: str) -> None:
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")
