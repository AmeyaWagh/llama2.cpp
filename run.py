#!/usr/bin/env python3
"""
Python inference for llama2.c checkpoints.
Mirrors src/main.cpp: generate and chat modes.

Usage:
    python run.py <model.bin> [options]
    python run.py stories15M.bin -z tokenizer.bin -n 200 -i "Once upon a time"
"""

import argparse, math, re, struct, sys, time
import numpy as np


# ── model loading ─────────────────────────────────────────────────────────────

def read_config(f):
    keys = ["dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "seq_len"]
    cfg = dict(zip(keys, struct.unpack("7i", f.read(28))))
    cfg["shared_weights"] = cfg["vocab_size"] > 0
    cfg["vocab_size"]     = abs(cfg["vocab_size"])
    cfg["head_size"]      = cfg["dim"] // cfg["n_heads"]
    cfg["kv_dim"]         = cfg["n_kv_heads"] * cfg["head_size"]
    return cfg


def read_weights(f, cfg):
    def rd(shape):
        n = 1
        for d in shape: n *= d
        return np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(shape).copy()

    D, H, L = cfg["dim"], cfg["hidden_dim"], cfg["n_layers"]
    nh, nkv, hs = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_size"]
    V, S, KD = cfg["vocab_size"], cfg["seq_len"], cfg["kv_dim"]

    # wq/wk/wv are stored (in_dim, out_dim) in the binary; wo/w1/w2/w3 are (out_dim, in_dim)
    w = {
        "embed":     rd((V, D)),
        "rms_att":   rd((L, D)),
        "wq":        rd((L, D, nh * hs)),
        "wk":        rd((L, D, KD)),
        "wv":        rd((L, D, KD)),
        "wo":        rd((L, D, nh * hs)),
        "rms_ffn":   rd((L, D)),
        "w1":        rd((L, H, D)),
        "w2":        rd((L, D, H)),
        "w3":        rd((L, H, D)),
        "rms_final": rd((D,)),
    }
    if cfg["shared_weights"]:
        w["wcls"] = w["embed"]
    else:
        f.read((D + S * hs) * 4)   # skip legacy freq_cis tables
        w["wcls"] = rd((V, D))
    return w


# ── ops ───────────────────────────────────────────────────────────────────────

def rmsnorm(x, weight):
    return x / np.sqrt(np.mean(x * x) + 1e-5) * weight


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def silu(x):
    return x / (1.0 + np.exp(-x))


def apply_rope(q, k, pos, head_size, dim, kv_dim):
    q, k = q.copy(), k.copy()
    i          = np.arange(0, dim, 2, dtype=np.float32)
    head_dim   = i % head_size
    freq       = 1.0 / (10000.0 ** (head_dim / head_size))
    cos_t      = np.cos(pos * freq)
    sin_t      = np.sin(pos * freq)

    q0, q1             = q[0::2].copy(), q[1::2].copy()
    q[0::2]            = q0 * cos_t      - q1 * sin_t
    q[1::2]            = q0 * sin_t      + q1 * cos_t

    half_kv            = kv_dim // 2
    k0, k1             = k[0::2][:half_kv].copy(), k[1::2][:half_kv].copy()
    k[0::2][:half_kv]  = k0 * cos_t[:half_kv] - k1 * sin_t[:half_kv]
    k[1::2][:half_kv]  = k0 * sin_t[:half_kv] + k1 * cos_t[:half_kv]

    return q, k


# ── transformer forward pass ──────────────────────────────────────────────────

def forward(token, pos, cfg, w, kv):
    D, hs     = cfg["dim"], cfg["head_size"]
    nh, nkv   = cfg["n_heads"], cfg["n_kv_heads"]
    kv_dim    = cfg["kv_dim"]
    kv_mul    = nh // nkv
    scale     = 1.0 / math.sqrt(hs)

    x = w["embed"][token].copy()

    for l in range(cfg["n_layers"]):
        # attention
        xb  = rmsnorm(x, w["rms_att"][l])
        q   = xb @ w["wq"][l]           # (D,) @ (D, nh*hs) → (nh*hs,)
        k   = xb @ w["wk"][l]           # (D,) @ (D, kv_dim) → (kv_dim,)
        v   = xb @ w["wv"][l]
        q, k = apply_rope(q, k, pos, hs, D, kv_dim)

        kv["k"][l, pos] = k
        kv["v"][l, pos] = v

        K   = kv["k"][l, :pos + 1]      # (pos+1, kv_dim)
        V   = kv["v"][l, :pos + 1]
        xb2 = np.zeros(D, dtype=np.float32)
        for h in range(nh):
            q_h  = q[h * hs:(h + 1) * hs]
            kv_h = h // kv_mul
            K_h  = K[:, kv_h * hs:(kv_h + 1) * hs]   # (pos+1, hs)
            V_h  = V[:, kv_h * hs:(kv_h + 1) * hs]
            att  = softmax(K_h @ q_h * scale)          # (pos+1,)
            xb2[h * hs:(h + 1) * hs] = att @ V_h

        x = x + w["wo"][l] @ xb2        # (D, nh*hs) @ (nh*hs,) → (D,)

        # ffn (SwiGLU)
        xb  = rmsnorm(x, w["rms_ffn"][l])
        h_  = silu(w["w1"][l] @ xb) * (w["w3"][l] @ xb)
        x   = x + w["w2"][l] @ h_

    x = rmsnorm(x, w["rms_final"])
    return w["wcls"] @ x                # logits (vocab_size,)


# ── tokenizer ─────────────────────────────────────────────────────────────────

class Tokenizer:
    def __init__(self, path, vocab_size):
        self.vocab, self.scores = [], []
        with open(path, "rb") as f:
            (self.max_token_length,) = struct.unpack("i", f.read(4))
            for _ in range(vocab_size):
                (score,)  = struct.unpack("f", f.read(4))
                (length,) = struct.unpack("i", f.read(4))
                self.vocab.append(f.read(length).decode("utf-8", errors="replace"))
                self.scores.append(score)
        self.lookup = {tok: i for i, tok in enumerate(self.vocab)}

    def encode(self, text, bos=True, eos=False):
        tokens = [1] if bos else []
        if text:
            dummy = self.lookup.get(" ", -1)
            if dummy != -1:
                tokens.append(dummy)
        for char in text:
            tok_id = self.lookup.get(char, -1)
            if tok_id != -1:
                tokens.append(tok_id)
            else:
                tokens.extend(b + 3 for b in char.encode("utf-8"))

        # BPE merge loop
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

        if eos:
            tokens.append(2)
        return tokens

    def decode(self, prev_token, token):
        piece = self.vocab[token]
        if prev_token == 1 and piece and piece[0] == " ":
            piece = piece[1:]
        m = re.match(r"^<0x([0-9A-Fa-f]{2})>$", piece)
        if m:
            return bytes([int(m.group(1), 16)]).decode("latin-1")
        return piece


# ── sampler ───────────────────────────────────────────────────────────────────

class Sampler:
    def __init__(self, temperature=1.0, topp=0.9, seed=None):
        self.temperature = temperature
        self.topp        = topp
        self.rng         = np.random.default_rng(seed)

    def sample(self, logits):
        if self.temperature == 0.0:
            return int(np.argmax(logits))
        probs = softmax(logits / self.temperature)
        if self.topp <= 0.0 or self.topp >= 1.0:
            p64 = probs.astype(np.float64)
            return int(self.rng.choice(len(p64), p=p64 / p64.sum()))
        # top-p (nucleus)
        idx          = np.argsort(probs)[::-1]
        cutoff       = int(np.searchsorted(np.cumsum(probs[idx]), self.topp)) + 1
        top_idx      = idx[:cutoff]
        top_p        = probs[top_idx].astype(np.float64)
        top_p       /= top_p.sum()
        return int(self.rng.choice(top_idx, p=top_p))


# ── generation ────────────────────────────────────────────────────────────────

def safe_print(piece):
    if not piece or piece[0] == "\x00":
        return
    if len(piece) == 1:
        b = ord(piece[0])
        if not (b == 9 or b == 10 or 0x20 <= b < 0x7F):
            return
    print(piece, end="", flush=True)


def make_kv(cfg):
    return {
        "k": np.zeros((cfg["n_layers"], cfg["seq_len"], cfg["kv_dim"]), dtype=np.float32),
        "v": np.zeros((cfg["n_layers"], cfg["seq_len"], cfg["kv_dim"]), dtype=np.float32),
    }


def generate(cfg, weights, tok, sampler, prompt, steps):
    prompt_tokens = tok.encode(prompt, bos=True)
    n_prompt      = len(prompt_tokens)
    kv            = make_kv(cfg)
    token, pos    = prompt_tokens[0], 0
    start         = None

    while pos < steps:
        logits      = forward(token, pos, cfg, weights, kv)
        next_token  = prompt_tokens[pos + 1] if pos < n_prompt - 1 else sampler.sample(logits)
        pos        += 1
        if next_token == 1:
            break
        safe_print(tok.decode(token, next_token))
        token = next_token
        if start is None:
            start = time.time()

    print()
    if pos > 1 and start:
        print(f"achieved tok/s: {(pos - 1) / (time.time() - start):.3f}", file=sys.stderr)


def chat(cfg, weights, tok, sampler, cli_user_prompt, cli_system_prompt, steps):
    kv          = make_kv(cfg)
    pos         = 0
    next_token  = 0
    user_turn   = True
    prompt_tokens, user_idx = [], 0
    system      = ""

    while pos < steps:
        if user_turn:
            if pos == 0:
                system = cli_system_prompt or input("Enter system prompt (optional): ")
            user_msg = cli_user_prompt if (pos == 0 and cli_user_prompt) else input("User: ")
            if pos == 0 and system:
                rendered = f"[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user_msg} [/INST]"
            else:
                rendered = f"[INST] {user_msg} [/INST]"
            prompt_tokens = tok.encode(rendered, bos=True)
            user_idx  = 0
            user_turn = False
            print("Assistant: ", end="", flush=True)

        token      = prompt_tokens[user_idx] if user_idx < len(prompt_tokens) else next_token
        user_idx  += 1
        if token == 2:
            user_turn = True

        logits      = forward(token, pos, cfg, weights, kv)
        next_token  = sampler.sample(logits)
        pos        += 1

        if user_idx >= len(prompt_tokens) and next_token != 2:
            safe_print(tok.decode(token, next_token))
        if next_token == 2:
            print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="llama2 inference")
    p.add_argument("checkpoint")
    p.add_argument("-z", dest="tokenizer",     default="tokenizer.bin")
    p.add_argument("-t", dest="temperature",   type=float, default=1.0)
    p.add_argument("-p", dest="topp",          type=float, default=0.9)
    p.add_argument("-s", dest="seed",          type=int,   default=None)
    p.add_argument("-n", dest="steps",         type=int,   default=256)
    p.add_argument("-i", dest="prompt",        default="")
    p.add_argument("-m", dest="mode",          default="generate", choices=["generate", "chat"])
    p.add_argument("-y", dest="system_prompt", default="")
    args = p.parse_args()

    with open(args.checkpoint, "rb") as f:
        cfg     = read_config(f)
        weights = read_weights(f, cfg)

    if args.steps == 0 or args.steps > cfg["seq_len"]:
        args.steps = cfg["seq_len"]

    tokenizer = Tokenizer(args.tokenizer, cfg["vocab_size"])
    sampler   = Sampler(args.temperature, args.topp, args.seed)

    if args.mode == "generate":
        generate(cfg, weights, tokenizer, sampler, args.prompt, args.steps)
    else:
        chat(cfg, weights, tokenizer, sampler, args.prompt, args.system_prompt, args.steps)


if __name__ == "__main__":
    main()
