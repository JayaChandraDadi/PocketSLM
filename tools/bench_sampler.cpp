// Micro-benchmark: fast sampler vs the full-sort reference on synthetic logits.
//
//   ./build/bench-sampler [n_vocab=151936] [iters=2000]
//
// 151936 is Qwen2.5's vocabulary size; Llama 3.2 is 128256, Phi-3.5 32064.
// Run it under `perf record -g` to see where the time goes (scripts/profile.sh).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "pocketslm/sampler.h"

using namespace pocketslm;
using clk = std::chrono::steady_clock;

int main(int argc, char ** argv) {
    const int n_vocab = argc > 1 ? std::atoi(argv[1]) : 151936;
    const int iters   = argc > 2 ? std::atoi(argv[2]) : 2000;

    std::mt19937_64 rng(1);
    std::normal_distribution<float> d(0.0f, 3.0f);
    std::vector<float> logits(n_vocab);
    for (auto & x : logits) x = d(rng);
    std::vector<int32_t> recent;
    for (int i = 0; i < 64; ++i) recent.push_back(static_cast<int32_t>(rng() % n_vocab));

    SamplerParams p;  // defaults: T=0.8, top_k=40, top_p=0.95, min_p=0.05, repeat 1.1 over 64
    volatile int32_t sink = 0;

    Sampler fast(p);
    for (int i = 0; i < 50; ++i) sink = fast.sample(logits.data(), n_vocab, recent);  // warm-up
    auto t0 = clk::now();
    for (int i = 0; i < iters; ++i) sink = fast.sample(logits.data(), n_vocab, recent);
    const double fast_us = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / iters;

    std::mt19937_64 ref_rng(p.seed);
    const int ref_iters = std::max(1, iters / 10);
    t0 = clk::now();
    for (int i = 0; i < ref_iters; ++i) sink = sample_reference(p, ref_rng, logits.data(), n_vocab, recent);
    const double ref_us = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / ref_iters;

    (void)sink;
    std::printf("n_vocab=%d  top_k=%d\n", n_vocab, p.top_k);
    std::printf("reference (full sort): %9.1f us/token\n", ref_us);
    std::printf("pocketslm sampler:     %9.1f us/token\n", fast_us);
    std::printf("speedup:               %9.1fx\n", ref_us / fast_us);
    return 0;
}
