// Minimal self-contained test runner: no external test framework to fetch.
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "pocketslm/prefix_cache.h"
#include "pocketslm/sampler.h"

using namespace pocketslm;

static int g_failed = 0, g_checks = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) { ++g_failed; std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

static std::vector<std::pair<std::string, std::function<void()>>> & registry() {
    static std::vector<std::pair<std::string, std::function<void()>>> r;
    return r;
}
struct Reg { Reg(const char * n, std::function<void()> f) { registry().emplace_back(n, std::move(f)); } };
#define TEST(name) static void name(); static Reg reg_##name(#name, name); static void name()

static std::vector<float> random_logits(int n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> d(0.0f, 3.0f);
    std::vector<float> l(n);
    for (auto & x : l) x = d(rng);
    return l;
}

// ------------------------------------------------------------------ sampler

TEST(greedy_picks_argmax_and_respects_penalty) {
    std::vector<float> l = {1.0f, 5.0f, 4.9f, -2.0f};
    SamplerParams p; p.temperature = 0.0f; p.repeat_penalty = 1.0f;
    Sampler s(p);
    CHECK(s.sample(l.data(), 4, {}) == 1);

    p.repeat_penalty = 1.5f;  // 5.0 / 1.5 = 3.33 < 4.9
    Sampler s2(p);
    std::vector<int32_t> recent = {1};
    CHECK(s2.sample(l.data(), 4, recent) == 2);
}

TEST(negative_logits_are_pushed_down_by_repeat_penalty) {
    std::vector<float> l = {-1.0f, -1.2f};
    SamplerParams p; p.temperature = 0.0f; p.repeat_penalty = 1.3f;  // -1.0 * 1.3 = -1.3 < -1.2
    Sampler s(p);
    std::vector<int32_t> recent = {0};
    CHECK(s.sample(l.data(), 2, recent) == 1);
}

TEST(frequency_and_presence_penalties) {
    std::vector<float> l = {3.0f, 2.5f};
    SamplerParams p; p.temperature = 0.0f; p.repeat_penalty = 1.0f;
    p.frequency_penalty = 0.2f; p.presence_penalty = 0.0f;
    std::vector<int32_t> twice = {0, 0};
    CHECK(Sampler(p).sample(l.data(), 2, twice) == 0);   // 3.0 - 0.4 = 2.6 > 2.5
    std::vector<int32_t> thrice = {0, 0, 0};
    CHECK(Sampler(p).sample(l.data(), 2, thrice) == 1);  // 3.0 - 0.6 = 2.4 < 2.5
}

TEST(penalty_window_only_looks_at_last_n) {
    std::vector<float> l = {5.0f, 4.0f};
    SamplerParams p; p.temperature = 0.0f; p.repeat_penalty = 2.0f; p.penalty_last_n = 2;
    std::vector<int32_t> old_use = {0, 1, 1};  // token 0 is outside the window
    CHECK(Sampler(p).sample(l.data(), 2, old_use) == 0);
}

TEST(top_k_limits_candidates) {
    auto l = random_logits(1000, 1);
    SamplerParams p; p.top_k = 5; p.top_p = 1.0f; p.min_p = 0.0f; p.repeat_penalty = 1.0f;
    Sampler s(p);
    s.sample(l.data(), 1000, {});
    CHECK(s.last_candidates().size() == 5);
    float sum = 0;
    for (auto & c : s.last_candidates()) sum += c.p;
    CHECK(std::fabs(sum - 1.0f) < 1e-5f);
    for (size_t i = 1; i < s.last_candidates().size(); ++i)
        CHECK(s.last_candidates()[i - 1].p >= s.last_candidates()[i].p);
}

TEST(top_p_and_min_p_cut_the_tail) {
    // probabilities after softmax at T=1: roughly 0.64, 0.24, 0.09, 0.03
    std::vector<float> l = {3.0f, 2.0f, 1.0f, 0.0f};
    SamplerParams p; p.temperature = 1.0f; p.top_k = 0; p.min_p = 0.0f; p.repeat_penalty = 1.0f;
    p.top_p = 0.85f;
    Sampler a(p); a.sample(l.data(), 4, {});
    CHECK(a.last_candidates().size() == 2);
    p.top_p = 1.0f; p.min_p = 0.2f;  // floor = 0.64 * 0.2 = 0.128 -> keeps 2
    Sampler b(p); b.sample(l.data(), 4, {});
    CHECK(b.last_candidates().size() == 2);
}

TEST(seeded_runs_are_reproducible) {
    auto l = random_logits(5000, 7);
    SamplerParams p; p.seed = 123;
    Sampler a(p), b(p);
    for (int i = 0; i < 50; ++i) CHECK(a.sample(l.data(), 5000, {}) == b.sample(l.data(), 5000, {}));
}

TEST(fast_path_matches_reference_exactly) {
    // Same survivors, same probabilities, same draws as the full-sort reference
    // across many random configurations.
    std::mt19937_64 meta(99);
    for (int trial = 0; trial < 200; ++trial) {
        const int n = 50 + static_cast<int>(meta() % 4000);
        auto l = random_logits(n, meta());
        SamplerParams p;
        p.temperature = (trial % 10 == 0) ? 0.0f : 0.2f + (meta() % 150) / 100.0f;
        p.top_k = static_cast<int32_t>(meta() % 3 == 0 ? 0 : 1 + meta() % 100);
        p.top_p = (meta() % 2) ? 1.0f : 0.5f + (meta() % 50) / 100.0f;
        p.min_p = (meta() % 2) ? 0.0f : (meta() % 20) / 100.0f;
        p.repeat_penalty = 1.0f + (meta() % 5) / 10.0f;
        p.frequency_penalty = (meta() % 3) / 10.0f;
        p.seed = meta();
        std::vector<int32_t> recent;
        for (int i = 0; i < 80; ++i) recent.push_back(static_cast<int32_t>(meta() % n));

        Sampler fast(p);
        std::mt19937_64 ref_rng(p.seed);
        for (int step = 0; step < 3; ++step) {
            std::vector<Candidate> ref_surv;
            const int32_t a = fast.sample(l.data(), n, recent);
            const int32_t b = sample_reference(p, ref_rng, l.data(), n, recent, &ref_surv);
            CHECK(a == b);
            CHECK(fast.last_candidates().size() == ref_surv.size());
            if (fast.last_candidates().size() == ref_surv.size()) {
                for (size_t i = 0; i < ref_surv.size(); ++i) {
                    CHECK(fast.last_candidates()[i].id == ref_surv[i].id);
                    CHECK(std::fabs(fast.last_candidates()[i].p - ref_surv[i].p) < 1e-6f);
                }
            }
            recent.push_back(a);
        }
    }
}

TEST(sampling_distribution_matches_probabilities) {
    std::vector<float> l = {std::log(0.5f), std::log(0.3f), std::log(0.2f)};
    SamplerParams p; p.temperature = 1.0f; p.top_k = 0; p.top_p = 1.0f; p.min_p = 0.0f; p.repeat_penalty = 1.0f;
    Sampler s(p);
    std::map<int, int> counts;
    const int N = 20000;
    for (int i = 0; i < N; ++i) ++counts[s.sample(l.data(), 3, {})];
    CHECK(std::fabs(counts[0] / double(N) - 0.5) < 0.02);
    CHECK(std::fabs(counts[1] / double(N) - 0.3) < 0.02);
    CHECK(std::fabs(counts[2] / double(N) - 0.2) < 0.02);
}

// ------------------------------------------------------------------ prefix cache

static std::vector<int32_t> seq(int from, int to) {
    std::vector<int32_t> v;
    for (int i = from; i < to; ++i) v.push_back(i);
    return v;
}

TEST(lookup_finds_longest_common_prefix) {
    PrefixCache c(1 << 20, 4);
    c.insert(seq(0, 10), std::vector<uint8_t>(100, 1));
    auto other = seq(0, 5); other.push_back(999); other.push_back(1000);
    c.insert(other, std::vector<uint8_t>(100, 2));

    auto q = seq(0, 8); q.push_back(42);
    auto m = c.lookup(q);
    CHECK(m.has_value());
    CHECK(m->n_match == 8);
    CHECK(m->entry->state[0] == 1);
    CHECK(c.stats().tokens_reused == 8);
}

TEST(short_matches_are_misses) {
    PrefixCache c(1 << 20, 16);
    c.insert(seq(0, 100), std::vector<uint8_t>(10));
    auto q = seq(0, 10); q.push_back(-1);
    CHECK(!c.lookup(q).has_value());
    CHECK(c.stats().hits == 0 && c.stats().lookups == 1);
}

TEST(insert_supersedes_prefix_entries) {
    PrefixCache c(1 << 20, 1);
    c.insert(seq(0, 10), std::vector<uint8_t>(10));
    c.insert(seq(0, 20), std::vector<uint8_t>(20));  // extends the first conversation
    CHECK(c.size() == 1);
    CHECK(c.stats().bytes == 20);
}

TEST(lru_eviction_respects_budget) {
    PrefixCache c(250, 1);
    c.insert(seq(0, 5), std::vector<uint8_t>(100));
    c.insert(seq(100, 105), std::vector<uint8_t>(100));
    c.lookup(seq(0, 5));                                 // touch the first one
    c.insert(seq(200, 205), std::vector<uint8_t>(100));  // must evict the second
    CHECK(c.size() == 2);
    CHECK(c.stats().evictions == 1);
    CHECK(c.stats().bytes <= 250);
    CHECK(c.lookup(seq(0, 5)).has_value());
    CHECK(!c.lookup(seq(100, 105)).has_value());
    CHECK(!c.insert(seq(300, 305), std::vector<uint8_t>(251)));  // larger than the whole budget
}

int main() {
    for (auto & [name, fn] : registry()) {
        const int before = g_failed;
        fn();
        std::printf("%s %s\n", g_failed == before ? "ok  " : "FAIL", name.c_str());
    }
    std::printf("\n%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
