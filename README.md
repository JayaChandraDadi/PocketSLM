# PocketSLM

llama.cpp inference tuning for small language models on consumer GPUs.

Two parts:

1. **A benchmark harness** that sweeps GGUF quantization formats (Q4_K_M, Q5_K_M, Q8_0, …)
   against GPU layer offload (`-ngl`) and records prompt speed, generation speed, peak host
   and GPU memory, and perplexity, so the speed / memory / quality trade-off for a given
   card can be read off one table.
2. **`pocket-server`**, a small completion server built on the llama.cpp C API with two
   changes in its request path: a sampler that never sorts the full vocabulary, and a
   host-memory **prefix cache** that restores a returning conversation's KV state instead
   of prefilling its whole history again.

```
request ─▶ tokenize ─▶ live KV prefix? ──no──▶ prefix cache lookup ──hit──▶ restore state, trim tail
                             │ yes                                              │
                             ▼                                                  ▼
                       prefill only the uncached tokens (n_batch chunks) ◀──────┘
                             │
                             ├─▶ snapshot prompt state into the cache (LRU, byte budget)
                             ▼
                       decode loop: pocketslm::Sampler → EOG / n_predict / stop string
```

## Build

```bash
# core library, tests, sampler micro-benchmark (no llama.cpp needed)
cmake -S . -B build && cmake --build build -j
./build/pocketslm-tests
./build/bench-sampler            # n_vocab defaults to 151936 (Qwen2.5)

# pocket-server, fetching and building llama.cpp (pinned tag, see CMakeLists.txt)
cmake -S . -B build-llama -DPOCKET_WITH_LLAMA=ON -DPOCKET_CUDA=ON
cmake --build build-llama -j --target pocket-server
```

Drop `-DPOCKET_CUDA=ON` for a CPU or Metal build (Metal is on by default on macOS). To build
against an existing checkout: `-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/path/to/llama.cpp`.

## 1. Quantization × offload sweep

```bash
./scripts/quantize_all.sh ~/models/Qwen2.5-3B-Instruct-F16.gguf          # Q4_K_M, Q5_K_M, Q8_0
python bench/sweep.py \
    --models ~/models/Qwen2.5-3B-Instruct-{Q4_K_M,Q5_K_M,Q8_0}.gguf \
    --ngl 0,8,16,24,99 --ppl-file wikitext-2-raw/wiki.test.raw \
    --llama-bin ~/llama.cpp/build/bin --out results/qwen2.5-3b
python bench/plot.py results/qwen2.5-3b/results.csv
```

For each file and each `-ngl`:

| column | source |
|---|---|
| `pp t/s`, `tg t/s` | `llama-bench -o json` (prompt 512, gen 128, 3 reps by default) |
| `peak RSS GB` | `/usr/bin/time -v` around llama-bench |
| `peak VRAM GB` | `nvidia-smi` polled every 200 ms during the run |
| `PPL` | `llama-perplexity` on the given text (once per quant, at the highest `-ngl`) |

Outputs `results.csv`, a ready-to-paste `results.md`, and charts for generation speed vs.
offload and perplexity vs. file size. Partial offload is where the interesting behaviour is:
on a card that can't hold the whole model, the curve shows how many layers fit before
speed collapses, and how much a smaller quant buys back.

## 2. pocket-server

```bash
./build-llama/pocket-server -m Qwen2.5-3B-Instruct-Q4_K_M.gguf -c 8192 -ngl 99 --port 8090 --cache-mb 2048

curl -s localhost:8090/completion -d '{"prompt": "The capital of France is", "n_predict": 16}' | jq
curl -s localhost:8090/metrics | jq
```

Every response reports `tokens_prompt`, `tokens_reused`, where the reuse came from
(`live`, `prefix-cache` or `none`) and timings for restore, prefill, cache save and decode.

### Checking it works without downloading a model

`scripts/make_tiny_model.py` writes a ~3 MB random-weight Llama GGUF with gguf-py.
It talks gibberish, but it goes through the real llama.cpp load, tokenize, prefill,
state save/restore and decode paths, and greedy decoding is deterministic, so
`tests/server_smoke.py` can require that every reuse path (live KV prefix,
prefix-cache restore, restore + trim of a branched conversation) produces **exactly**
the same tokens as a from-scratch prefill. CI runs this on every push.

```bash
python scripts/make_tiny_model.py /tmp/tiny.gguf
./build-llama/pocket-server -m /tmp/tiny.gguf -ngl 0 --port 8090 --cache-min 16 &
python tests/server_smoke.py
```

### Prefix cache (`src/prefix_cache.cpp`)

llama.cpp keeps one KV cache per sequence. When two chats share a server, every switch
evicts the other chat's KV, and the next request resends and re-prefills the full history.
The prefix cache keeps serialized sequence states (`llama_state_seq_get_data`) in host RAM
under a byte budget:

* **lookup**: the entry with the longest common token prefix wins; matches shorter than
  `--cache-min` tokens are ignored, since restoring copies the whole sequence state.
* **restore**: `llama_state_seq_set_data`, then `llama_memory_seq_rm` trims KV positions past
  the shared prefix, so a conversation that branched still reuses the common part.
* **insert**: entries whose tokens are a prefix of the new prompt are dropped (the new entry
  covers them), then LRU eviction keeps the budget.

Measure it with a multi-conversation replay, once with the cache and once with `--no-cache`:

```bash
python bench/cache_replay.py --url http://127.0.0.1:8090 --label cache-on
```

The replay runs three conversations of six turns each, taking turns. With the cache on,
86% of prompt tokens were reused instead of prefilled (18,245 of 21,205 on the tiny test
model; the share depends on the conversation pattern, not the model). What that saves in
milliseconds depends on the model and GPU, so measure it on yours.

### Sampler (`src/sampler.cpp`)

Filter order: penalties → top-k → temperature → top-p → min-p → draw. (llama.cpp's default
chain applies temperature after top-p/min-p, so the two can keep slightly different tails
at the same settings.) What matters here is how it touches the vocabulary:

* repetition / frequency / presence penalties are applied to a sparse side table holding
  only the tokens in the penalty window, not to a copy of the full logit vector;
* top-k is one streaming pass with a k-sized min-heap, where almost every token is
  rejected by a single comparison against the heap minimum;
* only the k survivors are sorted, and the candidate buffer is reused between tokens.

The tests check it against a straightforward full-sort reference: same survivor set, same
probabilities, and the same draws for the same seed, across 200 random configurations.

`bench-sampler` compares the two on synthetic logits. Note the baseline is that naive
full-sort reference, **not** llama.cpp's own sampler chain. On the 2-core cloud VM this repo
was built on, with defaults (top-k 40, 64-token penalty window):

| n_vocab | full-sort reference | pocketslm sampler |
|---|---|---|
| 151,936 (Qwen2.5) | 14.7 ms/token | 0.23 ms/token |
| 32,064 (Phi-3.5) | 2.6 ms/token | 0.06 ms/token |

Run it on your own machine; absolute numbers depend heavily on the CPU.

### Profiling

```bash
./scripts/profile.sh sampler                 # perf record on the micro-benchmark
./scripts/profile.sh server model.gguf       # perf on pocket-server during a cache replay
```

Builds default to `RelWithDebInfo` with `-fno-omit-frame-pointer`, so `perf report` call
graphs resolve to function names.

## Results

Fill this in from `results/<model>/results.md` after running the sweep on your hardware;
no numbers are checked in, because they're only meaningful for the GPU they were measured on.

## Layout

```
include/pocketslm/   sampler.h, prefix_cache.h
src/                 sampler.cpp, prefix_cache.cpp
tools/               pocket_server.cpp (llama.cpp C API + cpp-httplib), bench_sampler.cpp
tests/               test_main.cpp (C++ unit tests), server_smoke.py, test_bench_parsing.py
bench/               sweep.py, plot.py, cache_replay.py
scripts/             quantize_all.sh, profile.sh, make_tiny_model.py
```

## Limits

* One context, one sequence, requests serialized by a mutex: built for a single user's
  machine, not for concurrent serving. llama-server is the right tool for that.
* The cache is in-process and lost on restart.
* `/completion` takes a raw prompt; apply the model's chat template on the client side
  (`bench/cache_replay.py` shows ChatML).

## License

MIT
