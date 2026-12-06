// Host-memory prompt cache keyed by token prefix.
//
// llama-server keeps one KV cache per slot, so a chat that comes back after
// another conversation used the slot has to re-run its whole prompt. This cache
// keeps serialized sequence states (from llama_state_seq_get_data) in host RAM
// under a byte budget. On a new request the entry with the longest common token
// prefix is restored, the tail past the shared prefix is trimmed from the KV
// cache, and only the remaining tokens are prefilled.
//
// The class is independent of llama.cpp: a state is just a byte blob, which keeps
// it unit-testable without a model.
#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>
#include <span>
#include <vector>

namespace pocketslm {

struct PrefixCacheStats {
    uint64_t lookups       = 0;
    uint64_t hits          = 0;
    uint64_t tokens_reused = 0;   // sum of matched prefix lengths over hits
    uint64_t inserts       = 0;
    uint64_t evictions     = 0;
    size_t   bytes         = 0;
    size_t   entries       = 0;
};

class PrefixCache {
public:
    struct Entry {
        std::vector<int32_t> tokens;
        std::vector<uint8_t> state;
    };

    struct Match {
        const Entry * entry;
        size_t        n_match;  // length of the common prefix with the query
    };

    // byte_budget: max total size of stored states.
    // min_match: matches shorter than this are reported as misses (restoring a state
    // costs a memcpy of the whole KV for that sequence, so tiny matches don't pay).
    explicit PrefixCache(size_t byte_budget, size_t min_match = 32);

    // Longest-common-prefix lookup. Marks the entry as recently used.
    std::optional<Match> lookup(std::span<const int32_t> tokens);

    // Store a state for `tokens`. Entries whose tokens are a prefix of `tokens` are
    // dropped (the new entry covers them). Evicts least-recently-used entries until
    // the budget holds. Returns false if the state alone exceeds the budget.
    bool insert(std::vector<int32_t> tokens, std::vector<uint8_t> state);

    void clear();
    const PrefixCacheStats & stats() const { return stats_; }
    size_t size() const { return entries_.size(); }

    static size_t common_prefix(std::span<const int32_t> a, std::span<const int32_t> b);

private:
    void evict_until(size_t budget);

    size_t           budget_;
    size_t           min_match_;
    std::list<Entry> entries_;  // front = most recently used
    PrefixCacheStats stats_;
};

}  // namespace pocketslm
