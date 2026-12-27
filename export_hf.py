#!/usr/bin/env python3
"""
Export llama2.c .bin checkpoints to HuggingFace-compatible safetensors + tokenizer files.

Usage:
    python export_hf.py <model.bin> <tokenizer.bin> <output_dir>

Produces:
    <output_dir>/model.safetensors
    <output_dir>/config.json
    <output_dir>/tokenizer.json
    <output_dir>/tokenizer_config.json
    <output_dir>/special_tokens_map.json
"""

import argparse
import json
import os
import struct
import numpy as np
from safetensors.numpy import save_file


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def read_config(f):
    """Read TransformerConfig from the binary file header."""
    fmt = "iiiiii i"  # dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len
    size = struct.calcsize(fmt)
    fields = struct.unpack(fmt, f.read(size))
    keys = ["dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "seq_len"]
    cfg = dict(zip(keys, fields))
    cfg["shared_weights"] = cfg["vocab_size"] > 0
    cfg["vocab_size"] = abs(cfg["vocab_size"])
    cfg["head_size"] = cfg["dim"] // cfg["n_heads"]
    return cfg


def read_weights(f, cfg):
    def rd(shape):
        n = 1
        for d in shape:
            n *= d
        return np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(shape).copy()

    dim        = cfg["dim"]
    hidden_dim = cfg["hidden_dim"]
    n_layers   = cfg["n_layers"]
    n_heads    = cfg["n_heads"]
    n_kv_heads = cfg["n_kv_heads"]
    vocab_size = cfg["vocab_size"]
    head_size  = cfg["head_size"]

    w = {}
    w["embed"]       = rd((vocab_size, dim))
    w["rms_att"]     = rd((n_layers, dim))
    w["wq"]          = rd((n_layers, n_heads * head_size, dim))
    w["wk"]          = rd((n_layers, n_kv_heads * head_size, dim))
    w["wv"]          = rd((n_layers, n_kv_heads * head_size, dim))
    w["wo"]          = rd((n_layers, dim, n_heads * head_size))
    w["rms_ffn"]     = rd((n_layers, dim))
    w["w1"]          = rd((n_layers, hidden_dim, dim))
    w["w2"]          = rd((n_layers, dim, hidden_dim))
    w["w3"]          = rd((n_layers, hidden_dim, dim))
    w["rms_final"]   = rd((dim,))

    if cfg["shared_weights"]:
        w["wcls"] = w["embed"].copy()
    else:
        # skip freq_cis tables that older checkpoints stored
        f.read((dim + cfg["seq_len"] * head_size) * 4)
        w["wcls"] = rd((vocab_size, dim))

    return w


def permute_qk(tensor, n_heads, head_size):
    # C++ RoPE rotates adjacent pairs (q[2k], q[2k+1]) with angle θ_k.
    # HF rotate_half rotates split pairs (q[k], q[k+half]) with angle θ_k.
    # Mapping: even-indexed rows → first half of HF head, odd-indexed → second half.
    out_dim, in_dim = tensor.shape
    t    = tensor.reshape(n_heads, head_size, in_dim)
    even = t[:, 0::2, :]
    odd  = t[:, 1::2, :]
    return np.concatenate([even, odd], axis=1).reshape(out_dim, in_dim)


def build_tensors(cfg, w):
    """Return an {hf_key: np.ndarray} dict ready for safetensors."""
    n_layers   = cfg["n_layers"]
    n_heads    = cfg["n_heads"]
    n_kv_heads = cfg["n_kv_heads"]
    head_size  = cfg["head_size"]

    tensors = {"model.embed_tokens.weight": w["embed"]}

    for i in range(n_layers):
        pfx = f"model.layers.{i}."
        tensors[pfx + "input_layernorm.weight"]          = w["rms_att"][i]
        tensors[pfx + "self_attn.q_proj.weight"]         = permute_qk(w["wq"][i], n_heads, head_size)
        tensors[pfx + "self_attn.k_proj.weight"]         = permute_qk(w["wk"][i], n_kv_heads, head_size)
        tensors[pfx + "self_attn.v_proj.weight"]         = w["wv"][i]
        tensors[pfx + "self_attn.o_proj.weight"]         = w["wo"][i]
        tensors[pfx + "post_attention_layernorm.weight"] = w["rms_ffn"][i]
        tensors[pfx + "mlp.gate_proj.weight"]            = w["w1"][i]
        tensors[pfx + "mlp.down_proj.weight"]            = w["w2"][i]
        tensors[pfx + "mlp.up_proj.weight"]              = w["w3"][i]

    tensors["model.norm.weight"] = w["rms_final"]
    tensors["lm_head.weight"]    = w["wcls"]
    return tensors


def export_model(model_path, output_dir):
    with open(model_path, "rb") as f:
        cfg = read_config(f)
        weights = read_weights(f, cfg)

    tensors = build_tensors(cfg, weights)
    save_file(tensors, os.path.join(output_dir, "model.safetensors"))
    print(f"Saved {output_dir}/model.safetensors")

    config = {
        "architectures": ["LlamaForCausalLM"],
        "bos_token_id": 1,
        "eos_token_id": 2,
        "hidden_act": "silu",
        "hidden_size": cfg["dim"],
        "intermediate_size": cfg["hidden_dim"],
        "max_position_embeddings": cfg["seq_len"],
        "model_type": "llama",
        "num_attention_heads": cfg["n_heads"],
        "num_hidden_layers": cfg["n_layers"],
        "num_key_value_heads": cfg["n_kv_heads"],
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
        "vocab_size": cfg["vocab_size"],
    }
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved {output_dir}/config.json")

    return cfg


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def read_tokenizer_bin(tokenizer_path, vocab_size):
    vocab, scores = [], []
    with open(tokenizer_path, "rb") as f:
        (max_token_length,) = struct.unpack("i", f.read(4))
        for _ in range(vocab_size):
            (score,) = struct.unpack("f", f.read(4))
            (length,) = struct.unpack("i", f.read(4))
            token = f.read(length).decode("utf-8", errors="replace")
            vocab.append(token)
            scores.append(score)
    return vocab, scores


def export_tokenizer(tokenizer_path, vocab_size, output_dir):
    vocab, scores = read_tokenizer_bin(tokenizer_path, vocab_size)

    # tokenizer_config.json
    tok_config = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "model_max_length": 4096,
        "tokenizer_class": "LlamaTokenizer",
        "unk_token": "<unk>",
    }
    with open(os.path.join(output_dir, "tokenizer_config.json"), "w") as f:
        json.dump(tok_config, f, indent=2)
    print(f"Saved {output_dir}/tokenizer_config.json")

    # special_tokens_map.json
    special_tokens = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}
    with open(os.path.join(output_dir, "special_tokens_map.json"), "w") as f:
        json.dump(special_tokens, f, indent=2)
    print(f"Saved {output_dir}/special_tokens_map.json")

    # tokenizer.json — HF fast tokenizer (Unigram model)
    SPACE = "▁"  # ▁  SentencePiece space replacement
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<s>",   "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "</s>",  "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Prepend", "prepend": SPACE},
                {"type": "Replace", "pattern": {"String": " "}, "content": SPACE},
            ],
        },
        "pre_tokenizer": None,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>",  "type_id": 0}},
                {"Sequence":     {"id": "A",    "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<s>",  "type_id": 0}},
                {"Sequence":     {"id": "A",    "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
                {"Sequence":     {"id": "B",    "type_id": 1}},
                {"SpecialToken": {"id": "</s>", "type_id": 1}},
            ],
            "special_tokens": {
                "<s>":  {"id": "<s>",  "ids": [1], "tokens": ["<s>"]},
                "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
            },
        },
        "decoder": {
            "type": "Metaspace",
            "replacement": SPACE,
            "prepend_scheme": "first",
            "split": True,
        },
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [[tok, float(score)] for tok, score in zip(vocab, scores)],
        },
    }
    with open(os.path.join(output_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tokenizer_json, f, indent=2, ensure_ascii=False)
    print(f"Saved {output_dir}/tokenizer.json")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Export llama2.c checkpoint to HuggingFace format")
    parser.add_argument("model",     help="Path to model .bin checkpoint")
    parser.add_argument("tokenizer", help="Path to tokenizer.bin")
    parser.add_argument("output_dir", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    cfg = export_model(args.model, args.output_dir)
    export_tokenizer(args.tokenizer, cfg["vocab_size"], args.output_dir)


if __name__ == "__main__":
    main()
