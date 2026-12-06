#include "pocketslm/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace pocketslm {

namespace {

// Counts occurrences of each token in the penalty window.
std::unordered_map<int32_t, int32_t> window_counts(std::span<const int32_t> recent, int32_t last_n, int32_t n_vocab) {
    std::unordered_map<int32_t, int32_t> counts;
    if (last_n <= 0 || recent.empty()) return counts;
    const size_t n = std::min<size_t>(recent.size(), static_cast<size_t>(last_n));
    counts.reserve(n);
    for (size_t i = recent.size() - n; i < recent.size(); ++i) {
        const int32_t t = recent[i];
        if (t >= 0 && t < n_vocab) ++counts[t];
    }
    return counts;
}

float apply_penalty(const SamplerParams & p, float logit, int32_t count) {
    if (p.repeat_penalty != 1.0f) {
        logit = logit > 0 ? logit / p.repeat_penalty : logit * p.repeat_penalty;
    }
    logit -= static_cast<float>(count) * p.frequency_penalty + p.presence_penalty;
    return logit;
}

bool penalties_active(const SamplerParams & p) {
    return p.penalty_last_n > 0 &&
           (p.repeat_penalty != 1.0f || p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f);
}

bool by_logit_desc(const Candidate & a, const Candidate & b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);  // id tiebreak keeps both paths identical
}

// Softmax with temperature over cand (already sorted desc), then top-p and min-p
// truncation, then renormalise. Shared by the fast and reference paths so both
// produce bit-identical survivor sets.
void filter_sorted(const SamplerParams & p, std::vector<Candidate> & cand) {
    const float inv_t = 1.0f / p.temperature;
    const float max_l = cand.front().logit;
    double sum = 0.0;
    for (auto & c : cand) {
        c.p = std::exp((c.logit - max_l) * inv_t);
        sum += c.p;
    }
    for (auto & c : cand) c.p = static_cast<float>(c.p / sum);

    size_t keep = cand.size();
    if (p.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += cand[i].p;
            if (cum >= p.top_p) { keep = i + 1; break; }
        }
    }
    if (p.min_p > 0.0f) {
        const float floor_p = cand.front().p * p.min_p;
        size_t i = 1;
        while (i < keep && cand[i].p >= floor_p) ++i;
        keep = i;
    }
    cand.resize(keep);

    double s = 0.0;
    for (const auto & c : cand) s += c.p;
    for (auto & c : cand) c.p = static_cast<float>(c.p / s);
}

int32_t draw(std::vector<Candidate> & cand, std::mt19937_64 & rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double r = u(rng);
    double cum = 0.0;
    for (const auto & c : cand) {
        cum += c.p;
        if (r < cum) return c.id;
    }
    return cand.back().id;  // rounding
}

}  // namespace

Sampler::Sampler(SamplerParams params) : params_(params), rng_(params.seed) {}

int32_t Sampler::sample(const float * logits, int32_t n_vocab, std::span<const int32_t> recent) {
    const SamplerParams & p = params_;

    // 1. Penalties: only tokens in the window change. Store the adjusted values in a
    //    sparse side table instead of copying the full logit vector.
    if (penalised_.size() != static_cast<size_t>(n_vocab)) {
        penalised_.assign(n_vocab, std::numeric_limits<float>::quiet_NaN());
    }
    for (int32_t t : touched_) penalised_[t] = std::numeric_limits<float>::quiet_NaN();
    touched_.clear();
    if (penalties_active(p)) {
        for (const auto & [tok, cnt] : window_counts(recent, p.penalty_last_n, n_vocab)) {
            penalised_[tok] = apply_penalty(p, logits[tok], cnt);
            touched_.push_back(tok);
        }
    }
    auto logit_of = [&](int32_t i) {
        const float v = penalised_[i];
        return std::isnan(v) ? logits[i] : v;
    };

    // 2. Greedy: single pass argmax, no buffers.
    if (p.temperature <= 0.0f) {
        int32_t best = 0;
        float best_l = logit_of(0);
        for (int32_t i = 1; i < n_vocab; ++i) {
            const float l = logit_of(i);
            if (l > best_l) { best_l = l; best = i; }
        }
        cand_.assign(1, Candidate{best, best_l, 1.0f});
        return best;
    }

    // 3. Top-k in one streaming pass: keep a k-sized min-heap; most tokens are rejected
    //    by a single compare against the heap's smallest element, so the vocabulary is
    //    never copied or sorted. Without top-k, fall back to building the full list.
    auto heap_cmp = [](const Candidate & a, const Candidate & b) { return by_logit_desc(a, b); };  // min-heap on top
    cand_.clear();
    if (p.top_k > 0 && p.top_k < n_vocab) {
        const size_t k = static_cast<size_t>(p.top_k);
        cand_.reserve(k);
        auto offer = [&](int32_t i, float l) {
            if (cand_.size() < k) {
                cand_.push_back(Candidate{i, l, 0.0f});
                std::push_heap(cand_.begin(), cand_.end(), heap_cmp);
            } else if (by_logit_desc(Candidate{i, l, 0.0f}, cand_.front())) {
                std::pop_heap(cand_.begin(), cand_.end(), heap_cmp);
                cand_.back() = Candidate{i, l, 0.0f};
                std::push_heap(cand_.begin(), cand_.end(), heap_cmp);
            }
        };
        if (touched_.empty()) {
            for (int32_t i = 0; i < n_vocab; ++i) {
                if (cand_.size() == k && logits[i] < cand_.front().logit) continue;  // fast reject
                offer(i, logits[i]);
            }
        } else {
            for (int32_t i = 0; i < n_vocab; ++i) {
                const float l = logit_of(i);
                if (cand_.size() == k && l < cand_.front().logit) continue;
                offer(i, l);
            }
        }
    } else {
        cand_.resize(n_vocab);
        for (int32_t i = 0; i < n_vocab; ++i) cand_[i] = Candidate{i, logit_of(i), 0.0f};
    }
    std::sort(cand_.begin(), cand_.end(), by_logit_desc);

    filter_sorted(p, cand_);
    return draw(cand_, rng_);
}

int32_t sample_reference(const SamplerParams & p, std::mt19937_64 & rng, const float * logits, int32_t n_vocab,
                         std::span<const int32_t> recent, std::vector<Candidate> * survivors) {
    std::vector<float> l(logits, logits + n_vocab);
    if (penalties_active(p)) {
        for (const auto & [tok, cnt] : window_counts(recent, p.penalty_last_n, n_vocab)) {
            l[tok] = apply_penalty(p, l[tok], cnt);
        }
    }
    std::vector<Candidate> cand(n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) cand[i] = Candidate{i, l[i], 0.0f};
    std::sort(cand.begin(), cand.end(), by_logit_desc);

    if (p.temperature <= 0.0f) {
        if (survivors) *survivors = {Candidate{cand[0].id, cand[0].logit, 1.0f}};
        return cand[0].id;
    }
    if (p.top_k > 0 && p.top_k < n_vocab) cand.resize(p.top_k);
    filter_sorted(p, cand);
    if (survivors) *survivors = cand;
    return draw(cand, rng);
}

}  // namespace pocketslm
