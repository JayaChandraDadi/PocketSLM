#!/usr/bin/env python3
"""Write a tiny random-weight Llama-architecture GGUF for smoke-testing pocket-server.

    python scripts/make_tiny_model.py tiny.gguf

The model is ~3 MB, has a byte-fallback SentencePiece-style vocabulary, and
produces gibberish. That's fine: it exercises the real llama.cpp loading,
tokenizing, prefill, state save/restore and decode paths, and greedy decoding
is deterministic, so cached and uncached runs can be compared token for token
(see tests/server_smoke.py). Needs only `pip install gguf numpy`.
"""

import string
import sys

import numpy as np
from gguf import GGUFWriter, TokenType

N_EMBD, N_LAYER, N_HEAD, N_HEAD_KV, N_FF, N_CTX = 128, 4, 4, 2, 256, 2048


def vocab():
    toks, scores, types = ["<unk>", "<s>", "</s>"], [0.0, 0.0, 0.0], [TokenType.UNKNOWN, TokenType.CONTROL, TokenType.CONTROL]
    for b in range(256):
        toks.append(f"<0x{b:02X}>"); scores.append(0.0); types.append(TokenType.BYTE)
    words = ("the a of to and in is it you that for on with as are this be at or have from by not but what all "
             "user assistant system sync note template cache vault plan help question answer").split()
    pieces = ["▁" + w for w in words] + list(string.ascii_lowercase) + ["▁" + c for c in string.ascii_lowercase]
    for i, p in enumerate(dict.fromkeys(pieces)):
        toks.append(p); scores.append(-float(i)); types.append(TokenType.NORMAL)
    return toks, scores, types


def main(path: str) -> None:
    rng = np.random.default_rng(0)
    toks, scores, types = vocab()
    n_vocab = len(toks)

    w = GGUFWriter(path, "llama")
    w.add_name("pocketslm-tiny-random")
    w.add_context_length(N_CTX)
    w.add_embedding_length(N_EMBD)
    w.add_block_count(N_LAYER)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_rope_dimension_count(N_EMBD // N_HEAD)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_file_type(0)  # all F32
    w.add_tokenizer_model("llama")
    w.add_token_list(toks)
    w.add_token_scores(scores)
    w.add_token_types(types)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(True)

    def t(name, *shape, scale=0.08):
        w.add_tensor(name, (rng.standard_normal(shape) * scale).astype(np.float32))

    head_dim = N_EMBD // N_HEAD
    t("token_embd.weight", n_vocab, N_EMBD, scale=0.5)
    w.add_tensor("output_norm.weight", np.ones(N_EMBD, dtype=np.float32))
    t("output.weight", n_vocab, N_EMBD, scale=0.5)
    for i in range(N_LAYER):
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(N_EMBD, dtype=np.float32))
        t(f"blk.{i}.attn_q.weight", N_EMBD, N_EMBD)
        t(f"blk.{i}.attn_k.weight", N_HEAD_KV * head_dim, N_EMBD)
        t(f"blk.{i}.attn_v.weight", N_HEAD_KV * head_dim, N_EMBD)
        t(f"blk.{i}.attn_output.weight", N_EMBD, N_EMBD)
        w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(N_EMBD, dtype=np.float32))
        t(f"blk.{i}.ffn_gate.weight", N_FF, N_EMBD)
        t(f"blk.{i}.ffn_up.weight", N_FF, N_EMBD)
        t(f"blk.{i}.ffn_down.weight", N_EMBD, N_FF)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {path} (vocab {n_vocab}, {N_LAYER} layers, n_embd {N_EMBD})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tiny.gguf")
