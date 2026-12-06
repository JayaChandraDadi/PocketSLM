#!/usr/bin/env bash
# Produce Q4_K_M, Q5_K_M and Q8_0 GGUFs from an F16 GGUF.
#   ./scripts/quantize_all.sh ~/models/Qwen2.5-3B-Instruct-F16.gguf [Q4_K_M Q5_K_M Q8_0]
# Make the F16 file with llama.cpp's convert_hf_to_gguf.py, or download one.
set -euo pipefail
SRC=${1:?usage: $0 model-F16.gguf [QUANT ...]}; shift
if [[ $# -gt 0 ]]; then QUANTS=("$@"); else QUANTS=(Q4_K_M Q5_K_M Q8_0); fi
BIN=${LLAMA_BIN:-$(dirname "$(command -v llama-quantize)")}
for q in "${QUANTS[@]}"; do
  out="${SRC%-F16.gguf}-$q.gguf"
  [[ "$out" == "$SRC" ]] && out="${SRC%.gguf}-$q.gguf"
  if [[ -f "$out" ]]; then echo "exists: $out"; continue; fi
  "$BIN/llama-quantize" "$SRC" "$out" "$q"
  ls -lh "$out"
done
