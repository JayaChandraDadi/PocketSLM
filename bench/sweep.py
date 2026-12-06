#!/usr/bin/env python3
"""Quantization x GPU-offload sweep for llama.cpp.

For every GGUF file and every ``-ngl`` value it records:

* prompt processing and generation speed (``llama-bench -o json``)
* peak RSS (``/usr/bin/time``; on Apple silicon this includes the Metal buffers, since memory is
  unified) and peak VRAM on NVIDIA cards (polling ``nvidia-smi``)
* perplexity on a text file (``llama-perplexity``), once per quant, as the quality signal

and writes ``results.csv`` plus a markdown table you can paste into the README.

    python bench/sweep.py --models ~/models/qwen2.5-3b-*.gguf \\
        --ngl 0,8,16,24,99 --ppl-file wikitext-2-raw/wiki.test.raw --out results/qwen2.5-3b

Binaries are looked up on PATH, or pass ``--llama-bin path/to/llama.cpp/build/bin``.
Only the standard library is needed; ``bench/plot.py`` draws charts if matplotlib is installed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

QUANT_RE = re.compile(r"(IQ\d_[A-Z0-9_]+|Q\d_K_[SML]|Q\d_K|Q\d_\d|Q\d_[A-Z]|F16|BF16|F32)", re.I)


@dataclass
class Row:
    model: str
    quant: str
    file_gb: float
    ngl: int
    pp_tok_s: float | None = None     # prompt processing, tokens/s
    pp_std: float | None = None
    tg_tok_s: float | None = None     # token generation, tokens/s
    tg_std: float | None = None
    peak_rss_gb: float | None = None
    peak_vram_gb: float | None = None
    ppl: float | None = None
    ppl_err: float | None = None
    error: str = ""


# ---------------------------------------------------------------- parsing

def quant_of(path: str) -> str:
    m = QUANT_RE.search(Path(path).name)
    return m.group(1).upper() if m else "?"


def parse_bench_json(text: str) -> dict[str, tuple[float, float]]:
    """llama-bench -o json -> {"pp": (avg, std), "tg": (avg, std)}.
    A test with n_gen == 0 is prompt processing; n_prompt == 0 is generation."""
    start = text.find("[")
    if start < 0:
        raise ValueError("no JSON array in llama-bench output")
    out: dict[str, tuple[float, float]] = {}
    for t in json.loads(text[start:]):
        kind = "pp" if t.get("n_gen", 0) == 0 else "tg" if t.get("n_prompt", 0) == 0 else None
        if kind:
            out[kind] = (float(t["avg_ts"]), float(t.get("stddev_ts", 0.0)))
    return out


_PPL = re.compile(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)")


def parse_ppl(text: str) -> tuple[float, float] | None:
    m = _PPL.search(text)
    return (float(m.group(1)), float(m.group(2))) if m else None


_RSS = re.compile(r"Maximum resident set size \(kbytes\): (\d+)")          # GNU time -v (Linux), kB
_RSS_BSD = re.compile(r"^\s*(\d+)\s+maximum resident set size", re.M)        # BSD time -l (macOS), bytes


def parse_time_v(text: str) -> float | None:
    """Peak RSS in GB from GNU `time -v` (Linux) or BSD `time -l` (macOS) output."""
    if m := _RSS.search(text):
        return int(m.group(1)) / 1e6
    if m := _RSS_BSD.search(text):
        return int(m.group(1)) / 1e9
    return None


# ---------------------------------------------------------------- running

class VramPoller:
    """Samples nvidia-smi every 200 ms and keeps the max used memory (GB)."""

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.peak: float | None = None
        self._stop = threading.Event()
        self._t: threading.Thread | None = None
        self.available = shutil.which("nvidia-smi") is not None

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                used = sum(float(x) for x in out.split() if x.strip()) / 1024
                self.peak = used if self.peak is None else max(self.peak, used)
            except (subprocess.SubprocessError, ValueError):
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.available:
            self._t = threading.Thread(target=self._run, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._t:
            self._t.join()


def tool(bin_dir: str | None, name: str) -> str:
    path = os.path.join(bin_dir, name) if bin_dir else shutil.which(name)
    if not path or not os.path.exists(path):
        sys.exit(f"cannot find {name}; build llama.cpp and pass --llama-bin")
    return path


def run_bench(args, model: str, ngl: int) -> Row:
    row = Row(Path(model).stem, quant_of(model), round(os.path.getsize(model) / 1e9, 2), ngl)
    cmd = [tool(args.llama_bin, "llama-bench"), "-m", model, "-ngl", str(ngl), "-p", str(args.n_prompt),
           "-n", str(args.n_gen), "-r", str(args.reps), "-t", str(args.threads), "-o", "json"]
    if args.flash_attn:
        cmd += ["-fa", "1"]
    # /usr/bin/time, not the shell builtin: GNU on Linux takes -v, BSD on macOS takes -l
    if os.path.exists("/usr/bin/time"):
        cmd = ["/usr/bin/time", "-l" if sys.platform == "darwin" else "-v", *cmd]
    with VramPoller() as vram:
        p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        row.error = (p.stderr.strip().splitlines() or ["llama-bench failed"])[-1][:200]
        return row
    try:
        res = parse_bench_json(p.stdout)
    except (ValueError, json.JSONDecodeError) as e:
        row.error = f"parse: {e}"
        return row
    if "pp" in res:
        row.pp_tok_s, row.pp_std = (round(x, 2) for x in res["pp"])
    if "tg" in res:
        row.tg_tok_s, row.tg_std = (round(x, 2) for x in res["tg"])
    row.peak_rss_gb = parse_time_v(p.stderr)
    row.peak_vram_gb = round(vram.peak, 2) if vram.peak is not None else None
    return row


def run_ppl(args, model: str) -> tuple[float, float] | None:
    cmd = [tool(args.llama_bin, "llama-perplexity"), "-m", model, "-f", args.ppl_file, "-c", str(args.ppl_ctx),
           "--chunks", str(args.ppl_chunks), "-ngl", str(max(args.ngl)), "-t", str(args.threads)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    return parse_ppl(p.stdout + p.stderr)


# ---------------------------------------------------------------- output

def markdown_table(rows: list[Row]) -> str:
    def f(v, nd=2):
        return "-" if v is None else f"{v:.{nd}f}"
    lines = ["| model | quant | size GB | -ngl | pp t/s | tg t/s | peak RSS GB | peak VRAM GB | PPL |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.error:
            lines.append(f"| {r.model} | {r.quant} | {r.file_gb} | {r.ngl} | error: {r.error} | | | | |")
            continue
        ppl = "-" if r.ppl is None else f"{r.ppl:.3f} ± {r.ppl_err:.3f}"
        lines.append(f"| {r.model} | {r.quant} | {r.file_gb} | {r.ngl} | {f(r.pp_tok_s, 1)} | {f(r.tg_tok_s, 1)} | "
                     f"{f(r.peak_rss_gb)} | {f(r.peak_vram_gb)} | {ppl} |")
    return "\n".join(lines)


def write_outputs(rows: list[Row], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[f.name for f in fields(Row)])
        w.writeheader()
        w.writerows(asdict(r) for r in rows)
    (out / "results.md").write_text(markdown_table(rows) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="GGUF files (one per quant format)")
    ap.add_argument("--ngl", default="0,99", help="comma-separated GPU layer counts")
    ap.add_argument("--n-prompt", type=int, default=512)
    ap.add_argument("--n-gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--flash-attn", action="store_true")
    ap.add_argument("--ppl-file", help="text file for llama-perplexity (e.g. wiki.test.raw); skipped if absent")
    ap.add_argument("--ppl-ctx", type=int, default=512)
    ap.add_argument("--ppl-chunks", type=int, default=100)
    ap.add_argument("--llama-bin", help="directory containing llama-bench / llama-perplexity")
    ap.add_argument("--out", default="results/sweep")
    args = ap.parse_args(argv)
    args.ngl = [int(x) for x in args.ngl.split(",")]

    rows: list[Row] = []
    for model in args.models:
        ppl = run_ppl(args, model) if args.ppl_file else None
        for ngl in args.ngl:
            t0 = time.time()
            row = run_bench(args, model, ngl)
            if ppl:
                row.ppl, row.ppl_err = ppl
            rows.append(row)
            status = row.error or f"pp {row.pp_tok_s} t/s, tg {row.tg_tok_s} t/s"
            print(f"{row.quant:8} ngl={ngl:<3} {status}  ({time.time() - t0:.0f}s)", flush=True)
    write_outputs(rows, Path(args.out))
    print(f"\n{markdown_table(rows)}\n\nwrote {args.out}/results.csv and results.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
