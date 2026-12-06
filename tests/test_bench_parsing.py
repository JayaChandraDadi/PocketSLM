"""Tests for bench/sweep.py parsing. The strings below are hand-written in the
shape of llama-bench / llama-perplexity / GNU time output; the numbers in them
are placeholders, not measurements."""

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("sweep", Path(__file__).resolve().parent.parent / "bench" / "sweep.py")
sweep = importlib.util.module_from_spec(spec)
sys.modules["sweep"] = sweep  # dataclasses look the module up by name
spec.loader.exec_module(sweep)

BENCH_JSON = """build: abc (1)
[
  {"model_type": "qwen2 3B Q4_K - Medium", "n_gpu_layers": 99, "n_prompt": 512, "n_gen": 0,
   "avg_ts": 1000.5, "stddev_ts": 10.25},
  {"model_type": "qwen2 3B Q4_K - Medium", "n_gpu_layers": 99, "n_prompt": 0, "n_gen": 128,
   "avg_ts": 50.0, "stddev_ts": 0.5}
]
"""


def test_parse_bench_json():
    res = sweep.parse_bench_json(BENCH_JSON)
    assert res == {"pp": (1000.5, 10.25), "tg": (50.0, 0.5)}


def test_parse_ppl_and_rss():
    assert sweep.parse_ppl("...\nFinal estimate: PPL = 9.1234 +/- 0.05678\n") == (9.1234, 0.05678)
    assert sweep.parse_ppl("no estimate") is None
    assert sweep.parse_time_v("\tMaximum resident set size (kbytes): 2500000\n") == 2.5
    assert sweep.parse_time_v("        0.52 real\n  2500000000  maximum resident set size\n") == 2.5  # macOS


def test_quant_of():
    assert sweep.quant_of("Qwen2.5-3B-Instruct-Q4_K_M.gguf") == "Q4_K_M"
    assert sweep.quant_of("llama-3.2-3b-instruct-q8_0.gguf") == "Q8_0"
    assert sweep.quant_of("phi-3.5-mini-F16.gguf") == "F16"
    assert sweep.quant_of("model.gguf") == "?"


def test_markdown_table(tmp_path):
    rows = [sweep.Row("m", "Q4_K_M", 1.9, 99, 1000.0, 1.0, 50.0, 0.1, 2.0, 1.5, 9.1, 0.05),
            sweep.Row("m", "Q8_0", 3.3, 0, error="out of memory")]
    md = sweep.markdown_table(rows)
    assert "| m | Q4_K_M | 1.9 | 99 | 1000.0 | 50.0 | 2.00 | 1.50 | 9.100 ± 0.050 |" in md
    assert "error: out of memory" in md
    sweep.write_outputs(rows, tmp_path)
    assert (tmp_path / "results.csv").read_text().count("\n") == 3
