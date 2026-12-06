#!/usr/bin/env python3
"""End-to-end check of pocket-server's cache paths against a real llama.cpp build.

    python scripts/make_tiny_model.py /tmp/tiny.gguf
    ./build-llama/pocket-server -m /tmp/tiny.gguf -ngl 0 --port 8090 --cache-min 16 &
    python tests/server_smoke.py --url http://127.0.0.1:8090

For each reuse path (live KV prefix, prefix-cache restore, restore + trim of a
branched conversation) the greedy output must be identical to a run with
cache_prompt=false, which prefills the whole prompt from scratch.
"""

import argparse
import json
import sys
import urllib.request

URL = "http://127.0.0.1:8090"


def complete(prompt, cache=True, n=24):
    body = {"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": cache, "repeat_penalty": 1.0}
    req = urllib.request.Request(URL + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def fresh(prompt, n=24):
    return complete(prompt, cache=False, n=n)["content"]


failures = 0


def check(name, cond, detail=""):
    global failures
    print(f"{'ok  ' if cond else 'FAIL'} {name}{'  ' + detail if detail and not cond else ''}")
    failures += not cond


def main():
    global URL
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    URL = ap.parse_args().url

    sys_prompt = "system you are a help assistant for the note and sync and vault and template plan " * 4
    conv_a = sys_prompt + "user what is the sync cache assistant the cache is a note "
    conv_b = "user a different question about the template plan for you " * 3

    a1 = complete(conv_a)
    # only a BOS-sized shared prefix can be live from whatever ran before
    check("first request prefills (almost) everything", a1["tokens_reused"] <= 2,
          f"reused {a1['tokens_reused']}")

    complete(conv_b)  # another conversation takes over the KV cache

    a2_prompt = conv_a + a1["content"] + " user and the vault "
    a2 = complete(a2_prompt)
    check("returning conversation restored from prefix cache", a2["reuse_source"] == "prefix-cache",
          f"got {a2['reuse_source']}")
    check("restored prefix covers the earlier prompt", a2["tokens_reused"] >= a1["tokens_prompt"] - 1,
          f"reused {a2['tokens_reused']} of {a1['tokens_prompt']}")
    check("restored output == fresh prefill output", a2["content"] == fresh(a2_prompt))

    a3_prompt = a2_prompt + a2["content"] + " user thanks "
    complete(a2_prompt)  # make a2 live again
    a3 = complete(a3_prompt)
    check("continuation reuses live KV", a3["reuse_source"] == "live", f"got {a3['reuse_source']}")
    check("live-reuse output == fresh prefill output", a3["content"] == fresh(a3_prompt))

    complete(conv_b)
    branch = sys_prompt + "user something else entirely about it "
    b = complete(branch)
    check("branched conversation restores shared system prefix", b["reuse_source"] == "prefix-cache"
          and b["tokens_reused"] < b["tokens_prompt"], json.dumps({k: b[k] for k in ("reuse_source", "tokens_reused")}))
    check("restore+trim output == fresh prefill output", b["content"] == fresh(branch))

    with urllib.request.urlopen(URL + "/metrics") as r:
        m = json.loads(r.read())
    check("metrics count cache hits", m["prefix_cache"]["hits"] >= 2, json.dumps(m["prefix_cache"]))
    print(json.dumps(m, indent=2))
    print(f"\n{failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
