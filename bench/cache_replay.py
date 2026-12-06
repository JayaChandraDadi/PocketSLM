#!/usr/bin/env python3
"""Measures what the prefix cache buys in a realistic chat pattern.

Two or more conversations take turns on one pocket-server. Each request resends
the whole chat so far (that's how chat clients work). Without a host-side
cache, every switch between conversations throws away the live KV cache and the
full history is prefilled again; with it, the returning conversation's state is
restored and only the new turn is prefilled.

    pocket-server -m model.gguf --port 8090                 # cache on
    python bench/cache_replay.py --url http://127.0.0.1:8090 --label cache-on
    pocket-server -m model.gguf --port 8090 --no-cache      # restart, cache off
    python bench/cache_replay.py --url http://127.0.0.1:8090 --label cache-off

Compare the printed totals (prefill tokens, prefill ms, time to first token).
Only the standard library is used.
"""

import argparse
import json
import statistics
import urllib.request

SYSTEM = ("You are a concise assistant for a note-taking app. Answer in two sentences or fewer. "
          "Users ask about sync, templates, shortcuts and plans. ") * 6  # a realistic, longish system prompt

TURNS = [
    "How do I fix sync stuck on uploading?",
    "And if that does not work?",
    "Can I keep using the app offline meanwhile?",
    "What happens to edits made offline?",
    "Thanks. How do I insert a template?",
    "Which variables can templates use?",
]


def chat_prompt(history):
    # Generic ChatML formatting; works with Qwen2.5 and most instruct GGUFs that use it.
    parts = [f"<|im_start|>system\n{SYSTEM}<|im_end|>"]
    for role, text in history:
        parts.append(f"<|im_start|>{role}\n{text}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def post(url, body):
    req = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--conversations", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=48)
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    histories = [[] for _ in range(args.conversations)]
    rows = []
    for t, turn in enumerate(TURNS):
        for c, hist in enumerate(histories):
            hist.append(("user", f"[user {c}] {turn}"))
            r = post(args.url, {"prompt": chat_prompt(hist), "n_predict": args.n_predict, "temperature": 0.0,
                                "stop": ["<|im_end|>"]})
            hist.append(("assistant", r["content"].strip()))
            tm = r["timings"]
            rows.append((t, c, r["tokens_prompt"], r["tokens_reused"], r["reuse_source"],
                         tm["restore_ms"] + tm["prefill_ms"], tm["total_ms"]))
            print(f"turn {t} conv {c}: prompt {r['tokens_prompt']:5d}  reused {r['tokens_reused']:5d} "
                  f"({r['reuse_source']:12})  restore+prefill {tm['restore_ms'] + tm['prefill_ms']:8.1f} ms")

    prompt = sum(r[2] for r in rows)
    reused = sum(r[3] for r in rows)
    ttft = [r[5] for r in rows]
    print(f"\n[{args.label}] requests={len(rows)} prompt_tokens={prompt} reused={reused} "
          f"prefilled={prompt - reused} ({100 * reused / prompt:.1f}% reused)")
    print(f"[{args.label}] restore+prefill ms: total {sum(ttft):.0f}, median {statistics.median(ttft):.1f}, "
          f"p95 {sorted(ttft)[int(0.95 * (len(ttft) - 1))]:.1f}")


if __name__ == "__main__":
    main()
