// Token sampler for llama.cpp-style logits.
//
// Pipeline:
//   penalties -> top-k -> temperature -> softmax -> top-p -> min-p -> draw
//
// The point of this implementation is that it never sorts the whole vocabulary.
// Penalties touch only the recently generated tokens, top-k uses nth_element on
// a candidate buffer that is reused between calls, and only the k survivors are
// sorted. With a 150k-token vocabulary (Qwen2.5) that is the difference between
// sorting 150k floats per token and sorting 40.
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace pocketslm {

struct SamplerParams {
    float    temperature       = 0.8f;   // <= 0 means greedy (argmax)
    int32_t  top_k             = 40;     // <= 0 disables
    float    top_p             = 0.95f;  // >= 1 disables
    float    min_p             = 0.05f;  // <= 0 disables; relative to the top token's probability
    float    repeat_penalty    = 1.10f;  // 1 disables (CTRL-style: divide positive logits, multiply negative)
    float    presence_penalty  = 0.0f;   // subtracted once if a token appeared in the window
    float    frequency_penalty = 0.0f;   // subtracted per occurrence in the window
    int32_t  penalty_last_n    = 64;     // window of recent tokens the penalties look at
    uint64_t seed              = 42;
};

struct Candidate {
    int32_t id;
    float   logit;
    float   p;
};

class Sampler {
public:
    explicit Sampler(SamplerParams params = {});

    // Draws the next token. `recent` is the generated history (most recent last);
    // only the last penalty_last_n entries are used. `logits` is read, not modified.
    int32_t sample(const float * logits, int32_t n_vocab, std::span<const int32_t> recent);

    // The candidates that survived filtering on the last call, sorted by probability
    // (descending), probabilities renormalised. Useful for logging and tests.
    const std::vector<Candidate> & last_candidates() const { return cand_; }

    const SamplerParams & params() const { return params_; }
    void reseed(uint64_t seed) { rng_.seed(seed); }

private:
    SamplerParams          params_;
    std::mt19937_64        rng_;
    std::vector<Candidate> cand_;       // reused scratch buffer, no per-token allocation
    std::vector<float>     penalised_;  // sparse overrides for penalised tokens
    std::vector<int32_t>   touched_;
};

// Straightforward reference: copy the whole vocabulary, full std::sort, same
// filters. Used by the tests to check the fast path and by the micro-benchmark
// as the baseline.
int32_t sample_reference(const SamplerParams & params, std::mt19937_64 & rng,
                         const float * logits, int32_t n_vocab, std::span<const int32_t> recent,
                         std::vector<Candidate> * survivors = nullptr);

}  // namespace pocketslm
