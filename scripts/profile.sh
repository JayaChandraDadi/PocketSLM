#!/usr/bin/env bash
# CPU profile with perf. Two targets:
#   ./scripts/profile.sh sampler                 # the sampler micro-benchmark
#   ./scripts/profile.sh server model.gguf       # pocket-server under a cache_replay run
# Needs: linux-tools (perf); kernel.perf_event_paranoid <= 1 or sudo.
# Builds use RelWithDebInfo + -fno-omit-frame-pointer, so call graphs are readable.
set -euo pipefail
mode=${1:-sampler}
mkdir -p results/perf
case "$mode" in
  sampler)
    perf record -g -o results/perf/sampler.data ./build/bench-sampler 151936 5000
    perf report -i results/perf/sampler.data --stdio --no-children | head -60
    ;;
  server)
    model=${2:?model.gguf}
    ./build-llama/pocket-server -m "$model" --port 8090 &
    pid=$!; trap 'kill $pid 2>/dev/null || true' EXIT
    until curl -sf localhost:8090/health >/dev/null; do sleep 1; done
    perf record -g -p "$pid" -o results/perf/server.data &
    perf_pid=$!
    python3 bench/cache_replay.py --url http://127.0.0.1:8090 --label perf
    kill -INT "$perf_pid"; wait "$perf_pid" || true
    perf report -i results/perf/server.data --stdio --no-children | head -80
    ;;
  *) echo "usage: $0 sampler | server model.gguf"; exit 1 ;;
esac
