#!/usr/bin/env python3
"""Charts from a sweep's results.csv (needs matplotlib).

    python bench/plot.py results/qwen2.5-3b/results.csv

Writes three PNGs next to the CSV:
  tg_vs_ngl.png    generation speed vs GPU layers offloaded, one line per quant
  pp_vs_ngl.png    prompt processing speed vs GPU layers
  quality_size.png perplexity vs file size, one point per quant (the trade-off view)
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def num(v):
    return float(v) if v not in ("", "None", None) else None


def main(path: str) -> None:
    rows = [r for r in csv.DictReader(open(path)) if not r["error"]]
    out = Path(path).parent
    by_quant = defaultdict(list)
    for r in rows:
        by_quant[r["quant"]].append(r)

    for metric, label, fname in [("tg_tok_s", "generation tokens/s", "tg_vs_ngl.png"),
                                 ("pp_tok_s", "prompt tokens/s", "pp_vs_ngl.png")]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for q, rs in sorted(by_quant.items()):
            rs = sorted(rs, key=lambda r: int(r["ngl"]))
            ax.plot([int(r["ngl"]) for r in rs], [num(r[metric]) for r in rs], marker="o", label=q)
        ax.set_xlabel("GPU layers offloaded (-ngl)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)

    pts = {q: (num(rs[0]["file_gb"]), num(rs[0]["ppl"])) for q, rs in by_quant.items() if num(rs[0]["ppl"])}
    if pts:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for q, (gb, ppl) in pts.items():
            ax.scatter(gb, ppl)
            ax.annotate(q, (gb, ppl), textcoords="offset points", xytext=(5, 5))
        ax.set_xlabel("file size (GB)")
        ax.set_ylabel("perplexity (lower is better)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "quality_size.png", dpi=150)
        plt.close(fig)
    print(f"charts written to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
