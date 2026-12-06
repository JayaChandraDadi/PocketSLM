#include "pocketslm/prefix_cache.h"

#include <algorithm>

namespace pocketslm {

PrefixCache::PrefixCache(size_t byte_budget, size_t min_match) : budget_(byte_budget), min_match_(min_match) {}

size_t PrefixCache::common_prefix(std::span<const int32_t> a, std::span<const int32_t> b) {
    const size_t n = std::min(a.size(), b.size());
    const auto mm = std::mismatch(a.begin(), a.begin() + n, b.begin());
    return static_cast<size_t>(mm.first - a.begin());
}

std::optional<PrefixCache::Match> PrefixCache::lookup(std::span<const int32_t> tokens) {
    ++stats_.lookups;
    auto best = entries_.end();
    size_t best_n = 0;
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        const size_t n = common_prefix(it->tokens, tokens);
        if (n > best_n) { best_n = n; best = it; }
    }
    if (best == entries_.end() || best_n < min_match_) return std::nullopt;
    entries_.splice(entries_.begin(), entries_, best);  // LRU touch, iterators stay valid
    ++stats_.hits;
    stats_.tokens_reused += best_n;
    return Match{&entries_.front(), best_n};
}

bool PrefixCache::insert(std::vector<int32_t> tokens, std::vector<uint8_t> state) {
    if (state.size() > budget_) return false;

    // Drop entries that the new one supersedes (their tokens are a prefix of ours),
    // and an exact duplicate.
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->tokens.size() <= tokens.size() && common_prefix(it->tokens, tokens) == it->tokens.size()) {
            stats_.bytes -= it->state.size();
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
    evict_until(budget_ - state.size());
    stats_.bytes += state.size();
    entries_.push_front(Entry{std::move(tokens), std::move(state)});
    ++stats_.inserts;
    stats_.entries = entries_.size();
    return true;
}

void PrefixCache::evict_until(size_t budget) {
    while (!entries_.empty() && stats_.bytes > budget) {
        stats_.bytes -= entries_.back().state.size();
        entries_.pop_back();
        ++stats_.evictions;
    }
    stats_.entries = entries_.size();
}

void PrefixCache::clear() {
    entries_.clear();
    stats_.bytes = 0;
    stats_.entries = 0;
}

}  // namespace pocketslm
