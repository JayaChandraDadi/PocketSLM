// pocket-server: a small llama.cpp completion server that uses the PocketSLM
// sampler and the host-memory prefix cache in its request path.
//
//   pocket-server -m model.gguf [-c 4096] [-ngl 99] [-t 8] [--port 8090]
//                 [--cache-mb 1024] [--cache-min 64] [--no-cache]
//
//   POST /completion  {"prompt": "...", "n_predict": 128, "temperature": 0.8, "top_k": 40,
//                      "top_p": 0.95, "min_p": 0.05, "repeat_penalty": 1.1, "seed": 42,
//                      "stop": ["</s>"], "cache_prompt": true}
//   GET  /health
//   GET  /metrics     prefix-cache counters and cumulative timings (JSON)
//
// Request path:
//   1. tokenize the prompt
//   2. reuse the live KV cache prefix if the previous request shares it (like llama-server)
//   3. otherwise look the prompt up in the prefix cache; on a longer match, restore that
//      sequence state and trim the KV tail past the shared prefix
//   4. prefill only the uncached tokens, in n_batch chunks
//   5. snapshot the prompt's state into the prefix cache
//   6. decode with pocketslm::Sampler until EOG / n_predict / a stop string
//
// One context, one sequence, requests serialized by a mutex: built for a single
// user on a laptop or desktop GPU, not for throughput serving.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "httplib.h"
#include "llama.h"
#include "nlohmann/json.hpp"
#include "pocketslm/prefix_cache.h"
#include "pocketslm/sampler.h"

using json = nlohmann::json;
using clk  = std::chrono::steady_clock;

namespace {

struct Args {
    std::string model;
    std::string host = "127.0.0.1";
    int    port      = 8090;
    int    n_ctx     = 4096;
    int    n_batch   = 512;
    int    ngl       = 99;
    int    threads   = 0;
    size_t cache_mb  = 1024;
    size_t cache_min = 64;
    bool   cache     = true;
};

[[noreturn]] void usage(const char * argv0) {
    std::fprintf(stderr,
        "usage: %s -m model.gguf [-c n_ctx] [-b n_batch] [-ngl layers] [-t threads]\n"
        "          [--host 127.0.0.1] [--port 8090] [--cache-mb 1024] [--cache-min 64] [--no-cache]\n", argv0);
    std::exit(1);
}

Args parse(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) usage(argv[0]); return argv[++i]; };
        if (k == "-m") a.model = next();
        else if (k == "-c") a.n_ctx = std::atoi(next());
        else if (k == "-b") a.n_batch = std::atoi(next());
        else if (k == "-ngl") a.ngl = std::atoi(next());
        else if (k == "-t") a.threads = std::atoi(next());
        else if (k == "--host") a.host = next();
        else if (k == "--port") a.port = std::atoi(next());
        else if (k == "--cache-mb") a.cache_mb = std::strtoull(next(), nullptr, 10);
        else if (k == "--cache-min") a.cache_min = std::strtoull(next(), nullptr, 10);
        else if (k == "--no-cache") a.cache = false;
        else usage(argv[0]);
    }
    if (a.model.empty()) usage(argv[0]);
    return a;
}

// Generated text can end mid-way through a multi-byte UTF-8 character (a stop string or
// n_predict can cut between byte-fallback tokens). Replace invalid bytes instead of failing.
std::string dump(const json & j, int indent = -1) {
    return j.dump(indent, ' ', false, json::error_handler_t::replace);
}

double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

class Engine {
public:
    explicit Engine(const Args & a) : args_(a), cache_(a.cache_mb << 20, a.cache_min) {
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = a.ngl;
        model_ = llama_model_load_from_file(a.model.c_str(), mp);
        if (!model_) throw std::runtime_error("failed to load model " + a.model);
        vocab_ = llama_model_get_vocab(model_);

        auto cp = llama_context_default_params();
        cp.n_ctx   = a.n_ctx;
        cp.n_batch = a.n_batch;
        cp.no_perf = true;
        if (a.threads > 0) { cp.n_threads = a.threads; cp.n_threads_batch = a.threads; }
        ctx_ = llama_init_from_model(model_, cp);
        if (!ctx_) throw std::runtime_error("failed to create context");
        batch_ = llama_batch_ext_init(ctx_);
        n_vocab_ = llama_vocab_n_tokens(vocab_);
    }

    ~Engine() {
        llama_batch_ext_free(batch_);
        llama_free(ctx_);
        llama_model_free(model_);
        llama_backend_free();
    }

    json complete(const json & req) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto t_start = clk::now();

        const std::string prompt = req.at("prompt").get<std::string>();
        const int n_predict = req.value("n_predict", 128);
        const bool use_cache = args_.cache && req.value("cache_prompt", true);
        std::vector<std::string> stops = req.value("stop", std::vector<std::string>{});

        pocketslm::SamplerParams sp;
        sp.temperature       = req.value("temperature", sp.temperature);
        sp.top_k             = req.value("top_k", sp.top_k);
        sp.top_p             = req.value("top_p", sp.top_p);
        sp.min_p             = req.value("min_p", sp.min_p);
        sp.repeat_penalty    = req.value("repeat_penalty", sp.repeat_penalty);
        sp.presence_penalty  = req.value("presence_penalty", sp.presence_penalty);
        sp.frequency_penalty = req.value("frequency_penalty", sp.frequency_penalty);
        sp.penalty_last_n    = req.value("repeat_last_n", sp.penalty_last_n);
        sp.seed              = req.value("seed", sp.seed);
        pocketslm::Sampler sampler(sp);

        std::vector<llama_token> tokens = tokenize(prompt);
        if (tokens.empty()) throw std::invalid_argument("empty prompt");
        if (static_cast<int>(tokens.size()) + n_predict > args_.n_ctx)
            throw std::invalid_argument("prompt + n_predict exceeds context size");

        // ---- 2/3. reuse live KV prefix, or restore from the prefix cache
        llama_memory_t mem = llama_get_memory(ctx_);
        size_t n_keep = use_cache ? pocketslm::PrefixCache::common_prefix(live_, tokens) : 0;
        const char * source = n_keep > 0 ? "live" : "none";
        double restore_ms = 0.0;
        if (use_cache) {
            if (auto m = cache_.lookup(tokens); m && m->n_match > n_keep) {
                const auto t0 = clk::now();
                llama_memory_seq_rm(mem, 0, -1, -1);
                if (llama_state_seq_set_data(ctx_, m->entry->state.data(), m->entry->state.size(), 0) > 0) {
                    live_ = m->entry->tokens;
                    n_keep = m->n_match;
                    source = "prefix-cache";
                } else {
                    live_.clear();
                    n_keep = 0;
                }
                restore_ms = ms_since(t0);
            }
        }
        // Always evaluate at least the last prompt token so we have fresh logits.
        n_keep = std::min(n_keep, tokens.size() - 1);
        llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(n_keep), -1);
        live_.resize(n_keep);

        // ---- 4. prefill the rest in n_batch chunks; logits only for the very last token
        const auto t_prefill = clk::now();
        for (size_t i = n_keep; i < tokens.size(); i += args_.n_batch) {
            const size_t n = std::min<size_t>(args_.n_batch, tokens.size() - i);
            llama_batch_ext_clear(batch_);
            for (size_t j = 0; j < n; ++j) {
                const int32_t idx = llama_batch_ext_add_token(batch_, 0, tokens[i + j]);
                const llama_pos pos = static_cast<llama_pos>(i + j);
                llama_batch_ext_set_pos(batch_, idx, &pos);
            }
            if (i + n == tokens.size()) llama_batch_ext_set_output_logits(batch_, static_cast<int32_t>(n - 1), true);
            if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
                live_.clear();
                throw std::runtime_error("prefill failed");
            }
        }
        live_ = tokens;
        const double prefill_ms = ms_since(t_prefill);
        const size_t n_prefilled = tokens.size() - n_keep;

        // ---- 5. snapshot the prompt state (skipped if it is short or unchanged)
        double save_ms = 0.0;
        if (use_cache && tokens.size() >= args_.cache_min && n_prefilled > 0) {
            const auto t0 = clk::now();
            std::vector<uint8_t> state(llama_state_seq_get_size(ctx_, 0));
            if (llama_state_seq_get_data(ctx_, state.data(), state.size(), 0) == state.size())
                cache_.insert(tokens, std::move(state));
            save_ms = ms_since(t0);
        }

        // ---- 6. decode
        const auto t_gen = clk::now();
        std::string out;
        std::vector<int32_t> generated;
        std::string stop_reason = "length";
        for (int i = 0; i < n_predict; ++i) {
            const float * logits = llama_get_logits_ith(ctx_, -1);
            const llama_token tok = sampler.sample(logits, n_vocab_, generated);
            if (llama_vocab_is_eog(vocab_, tok)) { stop_reason = "eos"; break; }
            generated.push_back(tok);
            out += piece(tok);
            if (auto hit = find_stop(out, stops); hit != std::string::npos) {
                out.resize(hit);
                stop_reason = "stop";
                break;
            }
            llama_batch_ext_clear(batch_);
            const int32_t idx = llama_batch_ext_add_token(batch_, 0, tok);
            const llama_pos pos = static_cast<llama_pos>(live_.size());
            llama_batch_ext_set_pos(batch_, idx, &pos);
            llama_batch_ext_set_output_logits(batch_, idx, true);
            if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) { stop_reason = "error"; break; }
            live_.push_back(tok);
        }
        const double gen_ms = ms_since(t_gen);

        totals_.requests++;
        totals_.prompt_tokens += tokens.size();
        totals_.prompt_tokens_reused += n_keep;
        totals_.prefill_ms += prefill_ms;
        totals_.gen_tokens += generated.size();
        totals_.gen_ms += gen_ms;

        return {
            {"content", out},
            {"stop_reason", stop_reason},
            {"tokens_prompt", tokens.size()},
            {"tokens_reused", n_keep},
            {"reuse_source", source},
            {"tokens_predicted", generated.size()},
            {"timings", {
                {"restore_ms", restore_ms},
                {"prefill_ms", prefill_ms},
                {"prefill_tok_per_s", n_prefilled ? n_prefilled / (prefill_ms / 1000.0) : 0.0},
                {"cache_save_ms", save_ms},
                {"gen_ms", gen_ms},
                {"gen_tok_per_s", generated.empty() ? 0.0 : generated.size() / (gen_ms / 1000.0)},
                {"total_ms", ms_since(t_start)},
            }},
        };
    }

    json metrics() {
        std::lock_guard<std::mutex> lock(mu_);
        const auto & s = cache_.stats();
        return {
            {"prefix_cache", {{"lookups", s.lookups}, {"hits", s.hits}, {"tokens_reused", s.tokens_reused},
                              {"inserts", s.inserts}, {"evictions", s.evictions}, {"entries", s.entries},
                              {"bytes", s.bytes}, {"budget_bytes", args_.cache_mb << 20}}},
            {"requests", totals_.requests},
            {"prompt_tokens", totals_.prompt_tokens},
            {"prompt_tokens_reused", totals_.prompt_tokens_reused},
            {"prefill_ms_total", totals_.prefill_ms},
            {"gen_tokens", totals_.gen_tokens},
            {"gen_ms_total", totals_.gen_ms},
        };
    }

private:
    std::vector<llama_token> tokenize(const std::string & text) {
        const bool add_special = true;  // adds BOS only if the model's vocab asks for it
        int n = -llama_tokenize(vocab_, text.c_str(), static_cast<int32_t>(text.size()), nullptr, 0, add_special, true);
        std::vector<llama_token> toks(n);
        if (llama_tokenize(vocab_, text.c_str(), static_cast<int32_t>(text.size()), toks.data(), n, add_special, true) < 0)
            throw std::runtime_error("tokenize failed");
        return toks;
    }

    std::string piece(llama_token t) {
        char buf[256];
        const int n = llama_token_to_piece(vocab_, t, buf, sizeof(buf), 0, true);
        return n > 0 ? std::string(buf, n) : std::string();
    }

    static size_t find_stop(const std::string & s, const std::vector<std::string> & stops) {
        size_t best = std::string::npos;
        for (const auto & st : stops) {
            if (st.empty()) continue;
            const size_t p = s.find(st);
            if (p != std::string::npos && p < best) best = p;
        }
        return best;
    }

    struct Totals {
        uint64_t requests = 0, prompt_tokens = 0, prompt_tokens_reused = 0, gen_tokens = 0;
        double prefill_ms = 0, gen_ms = 0;
    };

    Args                    args_;
    llama_model *           model_  = nullptr;
    const llama_vocab *     vocab_  = nullptr;
    llama_context *         ctx_    = nullptr;
    llama_batch_ext *       batch_  = nullptr;
    int32_t                 n_vocab_ = 0;
    std::vector<llama_token> live_;  // tokens currently in KV sequence 0
    pocketslm::PrefixCache  cache_;
    Totals                  totals_;
    std::mutex              mu_;
};

}  // namespace

int main(int argc, char ** argv) {
    const Args args = parse(argc, argv);
    Engine engine(args);

    httplib::Server srv;
    srv.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(R"({"status":"ok"})", "application/json");
    });
    srv.Get("/metrics", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(dump(engine.metrics(), 2), "application/json");
    });
    srv.Post("/completion", [&](const httplib::Request & req, httplib::Response & res) {
        try {
            res.set_content(dump(engine.complete(json::parse(req.body))), "application/json");
        } catch (const std::invalid_argument & e) {
            res.status = 400;
            res.set_content(dump(json{{"error", e.what()}}), "application/json");
        } catch (const json::exception & e) {
            res.status = 400;
            res.set_content(dump(json{{"error", std::string("bad request: ") + e.what()}}), "application/json");
        } catch (const std::exception & e) {
            res.status = 500;
            res.set_content(dump(json{{"error", e.what()}}), "application/json");
        }
    });

    std::printf("pocket-server listening on http://%s:%d  (prefix cache %s, %zu MB)\n", args.host.c_str(), args.port,
                args.cache ? "on" : "off", args.cache_mb);
    std::fflush(stdout);
    return srv.listen(args.host, args.port) ? 0 : 1;
}
