"""ベースラインのラッパーが共通で使う入出力。

入力: データセット JSON（{"nodes":[{id,x,y}], "edges":[{source,target}]}）
出力: evaluate.py 形式。エッジごとの [x, y] 点列の JSON 配列。エッジ順はデータセットどおり。
座標: 生の座標を原点合わせし、広いほうの幅が WINDOW_SIZE になるよう縦横比を保って拡大する
      （evaluate.py の load_nodes_edges と同じ正規化）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WINDOW_SIZE = 10000
N_SAMPLES = 100


def load_dataset(path: str | Path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    xs = np.array([n["x"] for n in data["nodes"]], dtype=float)
    ys = np.array([n["y"] for n in data["nodes"]], dtype=float)
    scale = WINDOW_SIZE / max(xs.max() - xs.min(), ys.max() - ys.min())
    pos = np.stack([(xs - xs.min()) * scale, (ys - ys.min()) * scale], axis=1)
    ids = [str(n["id"]) for n in data["nodes"]]
    idx = {nid: i for i, nid in enumerate(ids)}
    raw = data.get("edges", data.get("links", []))
    edges = [(idx[str(e["source"])], idx[str(e["target"])]) for e in raw]
    return ids, pos, edges


def resample(points: np.ndarray, n: int = N_SAMPLES) -> np.ndarray:
    """折れ線を弧長で等間隔に n 点へ取り直す。端点は保つ。"""
    p = np.asarray(points, dtype=float)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    if arc[-1] < 1e-9:
        return np.repeat(p[:1], n, axis=0)
    t = np.linspace(0.0, arc[-1], n)
    return np.stack([np.interp(t, arc, p[:, 0]), np.interp(t, arc, p[:, 1])], axis=1)


def save(paths: list[np.ndarray], out: str | Path) -> None:
    with open(out, "w", encoding="utf-8") as f:
        json.dump([np.asarray(p).tolist() for p in paths], f)
