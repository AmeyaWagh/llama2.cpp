#!/usr/bin/env python3
"""
Load TinyStories Llama model from ./weights using HuggingFace APIs and compare
its greedy output against ./build/run_llama (C++ binary, temperature=0).

Run with:
    .venv/bin/python tinystories_hf.py [--prompt "..."] [--steps N] [--model stories42M.bin]
"""

import argparse
import re
import struct
import subprocess

import torch
from transformers import AutoModelForCausalLM

WEIGHTS_DIR = "./weights"
CPP_BINARY  = "./build/run_llama"
TOK_BIN     = "tokenizer.bin"


# ── C++ tokenizer (mirrors tokenizer.hpp) ─────────────────────────────────────

class Tokenizer:
    def __init__(self, path, vocab_size):
        self.vocab, self.scores = [], []
        with open(path, "rb") as f:
            f.read(4)   # max_token_length
            for _ in range(vocab_size):
                (score,)  = struct.unpack("f", f.read(4))
                (length,) = struct.unpack("i", f.read(4))
                self.vocab.append(f.read(length).decode("utf-8", errors="replace"))
                self.scores.append(score)
        self.lookup = {t: i for i, t in enumerate(self.vocab)}

    def encode(self, text, bos=True):
        tokens = [1] if bos else []
        if text:
            dummy = self.lookup.get(" ", -1)
            if dummy != -1:
                tokens.append(dummy)
        for ch in text:
            tid = self.lookup.get(ch, -1)
            if tid != -1:
                tokens.append(tid)
            else:
                tokens.extend(b + 3 for b in ch.encode("utf-8"))
        while True:
            best_score, best_id, best_idx = -1e10, -1, -1
            for i in range(len(tokens) - 1):
                merged = self.vocab[tokens[i]] + self.vocab[tokens[i + 1]]
                tid = self.lookup.get(merged, -1)
                if tid != -1 and self.scores[tid] > best_score:
                    best_score, best_id, best_idx = self.scores[tid], tid, i
            if best_idx == -1:
                break
            tokens[best_idx] = best_id
            tokens.pop(best_idx + 1)
        return tokens

    def decode_token(self, prev, token):
        piece = self.vocab[token]
        if prev == 1 and piece and piece[0] == " ":
            piece = piece[1:]
        m = re.match(r"^<0x([0-9A-Fa-f]{2})>$", piece)
        if m:
            return bytes([int(m.group(1), 16)]).decode("latin-1")
        return piece

    def decode_ids(self, ids):
        return "".join(self.decode_token(ids[i - 1] if i > 0 else 0, t)
                       for i, t in enumerate(ids))


# ── inference helpers ──────────────────────────────────────────────────────────

def run_cpp(model_bin, prompt, steps):
    result = subprocess.run(
        [CPP_BINARY, model_bin, "-z", TOK_BIN, "-t", "0.0", "-n", str(steps), "-i", prompt],
        capture_output=True, text=True,
    )
    lines = [l for l in result.stdout.splitlines() if not l.startswith("achieved")]
    return "\n".join(lines).strip()


def run_hf(model, tokenizer, prompt_ids, steps):
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=steps,
            do_sample=False,
            pad_token_id=2,   # EOS as pad
        )
    generated = output_ids[0][len(prompt_ids):].tolist()
    # decode: prepend decoded prompt (minus BOS) then generated tokens
    full_ids = prompt_ids[1:] + generated   # skip BOS for decoding
    return tokenizer.decode_ids(full_ids).strip()


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--steps",  type=int, default=100)
    ap.add_argument("--model",  default="stories42M.bin")
    args = ap.parse_args()

    # load model
    print(f"Loading model from {WEIGHTS_DIR} ...")
    model = AutoModelForCausalLM.from_pretrained(WEIGHTS_DIR, dtype=torch.float32)
    model.eval()
    cfg = model.config
    print(f"  {cfg.num_hidden_layers} layers  dim={cfg.hidden_size}  "
          f"heads={cfg.num_attention_heads}  vocab={cfg.vocab_size}\n")

    tokenizer = Tokenizer(TOK_BIN, cfg.vocab_size)

    # encode prompt — same token IDs fed to both paths
    prompt_ids = tokenizer.encode(args.prompt, bos=True)
    print(f"Prompt : {args.prompt!r}")
    print(f"Tokens : {prompt_ids}  ({len(prompt_ids)} tokens)\n")

    # run both
    print("Running HF model ...")
    hf_out  = run_hf(model, tokenizer, prompt_ids, args.steps)

    print("Running C++ binary ...")
    cpp_out = run_cpp(args.model, args.prompt, args.steps)

    # report
    SEP = "─" * 60
    print(f"\n{SEP}")
    print("HF output:")
    print(f"  {hf_out}")
    print(f"\n{SEP}")
    print("C++ output:")
    print(f"  {cpp_out}")
    print(f"\n{SEP}")

    if hf_out == cpp_out:
        print("Result: MATCH ✓  — HF and C++ outputs are identical")
    else:
        print("Result: MISMATCH ✗")
        for i, (a, b) in enumerate(zip(hf_out, cpp_out)):
            if a != b:
                ctx = 30
                print(f"  First difference at char {i}:")
                print(f"    HF : ...{hf_out[max(0,i-ctx):i+ctx]!r}...")
                print(f"    C++ : ...{cpp_out[max(0,i-ctx):i+ctx]!r}...")
                break
        if len(hf_out) != len(cpp_out):
            print(f"  Length — HF: {len(hf_out)}  C++: {len(cpp_out)}")


if __name__ == "__main__":
    main()
