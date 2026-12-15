"""Ink Reduction と VCC のトレードオフの図と数値マクロ（tradeoff.py の結果から）。

    python experiments/make_tradeoff.py

出力:
    <EB_PAPER_DIR>/figures/tradeoff.png / .pdf（論文は .png を読む。.pdf は git に入れない）  … データセットごとの散布図（横 Ink↑、縦 VCC↓）
    <EB_PAPER_DIR>/tables/tradeoff_numbers.tex  … 本文用マクロ（\\Trade...）
    results/tradeoff/SUMMARY.md                 … PR に貼る要約

各点は airlines の調整で試した 1 組。大きい縁取りの点が、表に使った（airlines で選んだ）組。
同じ Ink で比べるための数値:
  ・提案手法の選んだ組の Ink を x0 とし、各比較手法について「Ink >= x0 の組の中で VCC が最小の値」
  ・その値が提案手法の VCC より小さい組があるかどうか
パラメータを選び直すものではない（tradeoff.py の注記）。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_DIR, PAPER_DIR, PAPER_TABLES, REPO_ROOT  # noqa: E402
from make_tables import macro_part  # noqa: E402
from tune import DEV_DATASET, GRID, tuning_dir  # noqa: E402

TRADEOFF_DIR = REPO_ROOT / "results" / "tradeoff"
DATASETS = ["airlines", "eurosis"]
# 色は dataviz の既定パレットの 1〜5 番（validate_palette.js で確認済み）。形も変えて色だけに頼らない
STYLE = {"fermat": ("Ours", "#257de0", "o"), "cubu": ("CUBu", "#f47230", "s"),
         "ffteb": ("FFTEB", "#00b894", "^"), "epb": ("EPB", "#f2a600", "D"),
         "sepb": ("S-EPB", "#ee7fac", "v")}
TITLE = {"airlines": "airlines (tuning)", "eurosis": "eurosis (evaluation)"}


def load(ds: str, method: str) -> list[dict]:
    rows = []
    for f in sorted((TRADEOFF_DIR / ds).glob(f"{method}-*/trials.csv")):
        if (f.parent / "INVALID.md").exists():        # 無効にした記録（理由はそのファイル）
            continue
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["status"] != "ok":
                continue
            rows.append({k: (float(v) if k not in ("method", "status", "code_sha") and v != "" else v)
                         for k, v in r.items()})
    return rows


def chosen_params(method: str) -> dict:
    files = sorted(tuning_dir(DEV_DATASET).glob(f"{method}-*/chosen.json"))
    ch = json.load(open(files[-1], encoding="utf-8"))["chosen"]
    return {k: float(ch[k]) for k in GRID[method]}


def find(rows: list[dict], params: dict) -> dict | None:
    for r in rows:
        if all(abs(r[k] - v) < 1e-9 for k, v in params.items()):
            return r
    return None


def straight_vcc(ds: str) -> float:
    d = EVAL_DIR / json.load(open(EVAL_DIR / f"{ds}-latest.json"))["dir"]
    label = json.load(open(d / "manifest.json"))["label"]
    return json.load(open(d / f"{label}evaluate_result.json"))["Straight"]["vcc"]


def main() -> int:
    macros, md = [], ["# Ink と VCC のトレードオフ（make_tradeoff.py が自動生成）", "",
                      "各点は airlines の調整で試した 1 組。パラメータは選び直していない。", ""]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(7.0, 2.3))
    for ax, ds in zip(axes, DATASETS):
        data = {m: load(ds, m) for m in STYLE}
        if not data["fermat"]:
            print(f"[{ds}] 提案手法の結果がまだないので省きます")
            ax.axis("off")
            continue
        base = straight_vcc(ds)
        ax.axhline(base, color="#666666", lw=0.8, ls="--", zorder=1)
        ax.text(0.99, base, "straight lines", color="#666666", fontsize=6.5,
                ha="right", va="bottom", transform=ax.get_yaxis_transform())
        ours = find(data["fermat"], chosen_params("fermat"))
        x0, y0 = ours["ink_reduction"], ours["vcc"]
        D = macro_part(ds)
        macros += [rf"\newcommand{{\Trade{D}FermatInk}}{{{x0:.3f}}}",
                   rf"\newcommand{{\Trade{D}FermatVcc}}{{{y0:.3f}}}"]
        md += [f"## {ds}", "", f"提案手法（選んだ組）: Ink {x0:.3f}, VCC {y0:.3f}。直線の VCC {base:.3f}", "",
               "| 手法 | 組の数 | Ink >= 提案の組の数 | その中の VCC 最小 | 提案より小さい組 |",
               "|---|---|---|---|---|"]
        for m, (label, color, marker) in STYLE.items():
            rows = data[m]
            if not rows:
                print(f"[{ds}] {m} の結果がまだありません")
                continue
            x = np.array([r["ink_reduction"] for r in rows])
            y = np.array([r["vcc"] for r in rows])
            ax.scatter(x, y, s=10, c=color, marker=marker, alpha=0.55, linewidths=0, zorder=2,
                       label=label)
            c = find(rows, chosen_params(m))
            if c is not None:
                ax.scatter([c["ink_reduction"]], [c["vcc"]], s=42, c=color, marker=marker,
                           edgecolors="#191919", linewidths=0.9, zorder=4)
            M = macro_part(m)
            macros.append(rf"\newcommand{{\Trade{D}{M}N}}{{{len(rows)}}}")
            if m == "fermat":
                below = x[y < base]
                macros += [rf"\newcommand{{\Trade{D}FermatNBelowStraight}}{{{len(below)}}}",
                           rf"\newcommand{{\Trade{D}FermatMaxInkBelowStraight}}{{{below.max():.3f}}}" if len(below)
                           else rf"\newcommand{{\Trade{D}FermatMaxInkBelowStraight}}{{--}}"]
                md.append(f"| (提案手法で直線より VCC が小さい組) | {len(below)} | その最大 Ink "
                          f"{below.max() if len(below) else float('nan'):.3f} | | |")
                continue
            macros.append(rf"\newcommand{{\Trade{D}{M}NBelowAny}}{{{int((y < y0).sum())}}}")
            ge = y[x >= x0]
            best = float(ge.min()) if len(ge) else float("nan")
            nbelow = int((ge < y0).sum())
            macros += [rf"\newcommand{{\Trade{D}{M}NAtInk}}{{{len(ge)}}}",
                       rf"\newcommand{{\Trade{D}{M}MinVccAtInk}}{{{best:.3f}}}" if len(ge)
                       else rf"\newcommand{{\Trade{D}{M}MinVccAtInk}}{{--}}",
                       rf"\newcommand{{\Trade{D}{M}NBelow}}{{{nbelow}}}"]
            md.append(f"| {m} | {len(rows)} | {len(ge)} | {best:.3f} | {nbelow} |")
        md.append("")
        ax.axvline(x0, color="#257de0", lw=0.6, ls=":", zorder=1)
        ax.set_title(TITLE[ds], fontsize=8)
        ax.set_xlabel("ink reduction (higher = more bundled)", fontsize=7)
        ax.set_ylabel(r"VCC (lower is better)", fontsize=7)
        ax.set_yscale("log")
        ticks = [1, 1.5, 2, 3, 4, 6, 10, 15, 20, 30, 40, 60]
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(labelsize=6.5)
        ax.grid(True, color="#e6e6e6", lw=0.5, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 1.02), markerscale=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.92), pad=0.3)
    out = PAPER_DIR / "figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"tradeoff.{ext}", dpi=300)
    (PAPER_TABLES / "tradeoff_numbers.tex").write_text(
        "% make_tradeoff.py が自動生成。手で編集しないこと\n" + "\n".join(macros) + "\n", encoding="utf-8")
    (TRADEOFF_DIR / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
