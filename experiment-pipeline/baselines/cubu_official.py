"""CUBu の公式の実装（https://github.com/AlexTelea/CUBu, 6b7a073）を Docker の中で動かすラッパー。

公式のコードは GUI のデモなので、GUI を使わずに同じ手順を踏む起動部分
（baselines/cubu_official/cubu_batch.cpp）を足して、Docker（CUDA 11.8）でビルドし、実行ファイルと
共有ライブラリを external/cubu_bin に取り出してある（bash baselines/cubu_official/build.sh）。
Docker Desktop のコンテナからは GPU の CUDA が使えなかった（cudaGetDeviceCount が named symbol not found）ので、
実行は WSL の Ubuntu で直接行う（GPU が要る）。束ねる計算には手を加えていない。

入力は公式の .trl 形式（1 行 1 エッジ「i: x0 y0 x1 y1」）。公式の normalize() は描画を
fbo×fbo の画像の 90% に収めるよう拡大・平行移動するので、出力（ピクセル座標）を同じ式の逆で元の座標に戻す。
エッジの順は入力どおり（readTrails / saveTrails は行の順を保つ）。

パラメータ: pR（核の初期半径、画像の大きさに対する比。h = pR × fbo）と反復回数 pN。
それ以外は公式の GUI の既定値（移流 0.5、平滑化 λ=0.2、標本間隔 15 px、jitter 0.25、
核は反復ごとに h から 2 px まで一定比で縮める、後処理で各点の移動を元のエッジ長の 20% までに制限）。

    python baselines/cubu_official.py --dataset airlines.json --out out.json --pR 0.05 --iterations 15
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from common_io import load_dataset, resample, save

HERE = Path(__file__).resolve().parent
BIN = HERE.parent / "external" / "cubu_bin"
WSL_DISTRO = "Ubuntu-24.04"


def wsl_path(p: Path) -> str:
    p = Path(p).resolve()
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


def run(pos: np.ndarray, edges: list[tuple[int, int]], pR: float, iterations: int, fbo: int,
        max_displacement: float) -> list[np.ndarray]:
    A = np.array([pos[u] for u, _ in edges])
    B = np.array([pos[v] for _, v in edges])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with open(tmp / "in.trl", "w") as f:
            for i, (a, b) in enumerate(zip(A, B)):
                f.write(f"{i}: {a[0]:.6f} {a[1]:.6f} {b[0]:.6f} {b[1]:.6f}\n")
        if not (BIN / "cubu_batch").exists():
            raise SystemExit("external/cubu_bin がない。bash baselines/cubu_official/build.sh を実行する")
        w = wsl_path(tmp)
        sh = (f"cd '{wsl_path(BIN)}' && LD_LIBRARY_PATH=$PWD/lib:/usr/lib/wsl/lib ./cubu_batch "
              f"-f '{w}/in.trl' -o '{w}/out.trl' -i {fbo} -h {pR * fbo:.6f} -niter {iterations} "
              f"-max_displacement {max_displacement}")
        p = subprocess.run(["wsl", "-d", WSL_DISTRO, "-e", "bash", "-c", sh], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-2000:] + p.stdout[-2000:])
        print([l for l in p.stdout.splitlines() if l.startswith(("params", "Total time", "Read"))])
        lines = (tmp / "out.trl").read_text().splitlines()
    # 公式の GraphDrawing::normalize(Point2d(fbo, fbo), 0.1) と同じ変換（の逆）
    allp = np.concatenate([A, B])
    lo = allp.min(axis=0)
    rng = allp.max(axis=0) - lo
    scale = (1 - 0.1) * fbo / (rng[0] if rng[0] > rng[1] else rng[1])
    trans = (fbo - scale * rng) / 2
    paths = []
    for i, line in enumerate(lines):
        head, _, rest = line.partition(":")
        assert int(head) == i, (head, i)
        xy = np.array(rest.split(), dtype=float).reshape(-1, 2)
        P = (xy - trans) / scale + lo
        P[0], P[-1] = A[i], B[i]      # 端点は動かない（block_endpoints）。丸め誤差だけ戻す
        paths.append(resample(P))
    if len(paths) != len(edges):
        raise RuntimeError(f"出力のエッジ数 {len(paths)} != 入力 {len(edges)}")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pR", type=float, default=0.05, help="核の初期半径（画像に対する比。原論文 5%%）")
    ap.add_argument("--iterations", type=int, default=15, help="反復回数 pN（原論文 15）")
    ap.add_argument("--image", type=int, default=1024, help="画像の大きさ fbo（原論文 pI = 1024）")
    ap.add_argument("--max-displacement", type=float, default=0.2,
                    help="後処理での各点の移動の上限（元のエッジ長に対する比。公式 GUI の既定 0.2）")
    a = ap.parse_args()
    _, pos, edges = load_dataset(a.dataset)
    print(f"nodes={len(pos)}, edges={len(edges)}, pR={a.pR}, iterations={a.iterations}, image={a.image}")
    t0 = time.perf_counter()
    paths = run(pos, edges, a.pR, a.iterations, a.image, a.max_displacement)
    print(f"done in {time.perf_counter() - t0:.1f}s")
    save(paths, a.out)


if __name__ == "__main__":
    main()
