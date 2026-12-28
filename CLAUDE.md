# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## About

C++ rewrite of [@karpathy](https://github.com/karpathy/llama2.c)'s llama2.c. Implements the Llama 2 transformer architecture, targeting CPU inference (with hooks for future CUDA/AVX512). The low-level tensor/ops/transformer-layer code lives in the [transformers-lite-cpp](third_party/transformers-lite-cpp) git submodule (header-only, zero external deps); this repo is the llama2-specific application layer on top (tokenizer, sampler, generation/chat loop, CLI, HF export).

## Build

**CMake (primary):**
```bash
git submodule update --init --recursive   # first time only, to fetch third_party/transformers-lite-cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make
```

Unit tests are built by default (toggle with `-DLLAMA2CPP_BUILD_TESTS=OFF`). Note this is a distinct cache variable from the submodule's own `BUILD_TESTS` option (which stays OFF/unused here) — reusing that name would collide with the submodule's own `test_tensor`/`test_memory` targets, since CMake options are a single process-wide cache namespace.

**Makefile targets (legacy, for the original C `run.c`):**
```bash
make run       # basic
make runfast   # -Ofast
make runomp    # OpenMP
```

Build outputs:
- `build/run_llama` — inference binary (Debug builds use `-fsanitize=address`; Release builds don't, because it makes the kernels much slower)
- `build/libllama2cpp_core.so` — shared library (header-only sources; links the submodule's `transformers_lite` interface library)
- `build/test_tensor`, `build/test_tokenizer` — test binaries (gtest fetched via `FetchContent`)

**Run inference:**

The default tokenizer path (`../tokenizer.bin`) is resolved relative to the working directory, not the binary's location, so pass `-z` explicitly when running from the repo root:
```bash
./build/run_llama stories15M.bin -z tokenizer.bin
./build/run_llama stories15M.bin -z tokenizer.bin -t 0.8 -p 0.9 -n 256 -i "Once upon a time"
./build/run_llama stories15M.bin -z tokenizer.bin -m chat
./build/run_llama stories15M.bin -z tokenizer.bin -m export -o /path/to/hf_dir   # export to HuggingFace safetensors + config.json
```

## Tests

**C++ unit tests (gtest):**
```bash
cd build && ctest --output-on-failure
# Or run individually:
./build/test_tensor
./build/test_tokenizer
```

**Python forward-pass comparison (legacy):**
```bash
pytest test_all.py
```
Note: `test_all.py` predates the C++ rewrite and shells out to the legacy `./run` C binary (`make run`), not `build/run_llama` — it's not currently wired up to test this repo's C++ code path.

## Code Formatting

clang-format with Google style:
```bash
clang-format -i <file>
```

## Architecture

The llama2-specific application layer lives under `include/llama2cpp/`; the generic tensor/ops/transformer-layer building blocks live in the `transformers-lite-cpp` submodule and are consumed via `#include <transformers-lite/...>` and the `transformers_lite` namespace/CMake target.

### Tensor layer (`third_party/transformers-lite-cpp/include/transformers-lite/`)

- **`core/types.hpp`** — `float32_t`, `float64_t` aliases
- **`core/memory.hpp`** — raw allocation/deallocation abstraction layer for CPU/CUDA/AVX512 backends
- **`core/tensor.hpp`** — `Tensor<COMPUTE, T>` — N-dimensional tensor with automatic stride calculation, zero-copy views/slices, and reshape. All model weights and activations are this type.
- **`core/ops.hpp`** / **`core/ops/exprs.hpp`** — expression-template math ops: `linear`, `matmul`, `rmsNorm`, `silu`, etc. Ops return a lazy expression object; assign into a tensor to evaluate it, e.g. `out = linear(x, w)` for weights stored as `(out_features, in_features)` (`matmul(a, b)` is a true `a @ b`, as in PyTorch). Kernels are OpenMP-parallelized and chosen at compile time: configure with `-DENABLE_AVX2=ON` or `-DENABLE_AVX512=ON` for SIMD versions; see that repo's README for adding custom ops/backends.
- **`layers/`** — `attention.hpp`, `feedforward.hpp`, `linear.hpp`, `transformer.hpp` (the reusable transformer block types, parameterized by device; layers own their weights and expose views of them by name through `stateDict()`).

### Inference layer (`include/llama2cpp/`)

- **`tokenizer.hpp`** — BPE tokenizer. Loads `.bin` vocab files. Encodes strings → token IDs; decodes token IDs → string pieces. The merge loop builds each candidate pair by concatenating `Vocabulary::getPiece(...)` for the two token ids before querying the vocab — don't compare against the raw fixed-size `str_buffer` scratch string directly, since it's padded to the worst-case merge-candidate length and only `str_buffer.substr(0, str_len)` (or a fresh assignment, as the merge loop does) holds the real candidate.
- **`sampler.hpp`** — Token sampling: greedy (temperature=0), multinomial, top-p (nucleus). XORshift PRNG for reproducibility.
- **`llama2.hpp`** — `Llama2` top-level class; wraps an `AnyTransformer` (a `Transformer` in one of three weight types, from `transformers-lite/layers/transformer.hpp`, with its hyperparameters in `TransformerConfig`) plus `Tokenizer`/`Sampler`; `generate` mode (free text) and `chat` mode (dialogue); manages the full token generation loop.
- **`hf_loader.hpp`** — `loadHFModel` memory-maps a HuggingFace `model.safetensors` and copies it straight into a new model's weights, on several threads. Weights keep their stored type, so it returns an `AnyTransformer`: a `std::variant` of the `float32_t`, `Float16Weights` and `BFloat16Weights` transformers. Checkpoints that mix types become float32.
- **`utils.hpp`** — `loadModel` (reads a `.bin` checkpoint into a new `Transformer`, straight into the model's own weights so they are never in memory twice); `exportHF`/`saveSafetensors`/`saveHFConfig` (writes a HuggingFace-compatible `model.safetensors` + `config.json`, permuting Q/K rows for HF's interleaved RoPE convention).

### Entry point

`src/main.cpp` — CLI argument parsing; dispatches to `Llama2::generate`, `Llama2::chat`, or (`-m export`) `loadModel` + `exportHF`.

### Inference flow

1. Load checkpoint → `Transformer` with its weights filled in
2. Load tokenizer `.bin` → vocab + merge rules
3. Encode prompt → token IDs
4. Per-step loop: embed → N × (Attention + FFN + residuals) → RMSNorm → linear classifier → sample next token → decode → print
5. Stop at EOS token or `--steps` limit

### Model checkpoint format

Binary `.bin` files: `TransformerConfig` header followed by raw float32 weight matrices in a fixed order (embeddings, per-layer norms, QKV projections, output projections, FFN weights, final norm + classifier).

## Open TODOs (from README)

- Quantized model support
- CUDA tensor backend
- AVX512 CPU backend
- Modularize RoPE
- Package tokenizer/sampler as standalone library
