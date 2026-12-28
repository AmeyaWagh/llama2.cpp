#ifndef LLAMA2CPP_UTILS_HPP
#define LLAMA2CPP_UTILS_HPP
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <transformers-lite/core/state_dict.hpp>
#include <transformers-lite/core/types.hpp>
#include <transformers-lite/layers/transformer.hpp>
#include <utility>
#include <vector>

namespace llama2cpp {
using namespace transformers_lite;

// Reads a llama2.c .bin checkpoint into a new model. The file is read straight into
// the model's own weights, so the weights are never held in memory twice.
inline auto loadModel(const std::string &checkpoint_path) -> Transformer<CPU, float32_t> {
    std::ifstream file(checkpoint_path, std::ios::binary);
    if (!file) {
        std::cerr << "Couldn't open file " << checkpoint_path << '\n';
        std::exit(EXIT_FAILURE);
    }
    // The header is seven int32s, in the order of TransformerConfig's fields.
    static_assert(sizeof(TransformerConfig) == 7 * sizeof(int32_t));
    TransformerConfig config{};
    file.read(reinterpret_cast<char *>(&config), sizeof(TransformerConfig));
    // A negative vocab_size marks a checkpoint with a separate output matrix.
    const bool shared_weights = config.vocab_size > 0;
    config.vocab_size = std::abs(config.vocab_size);

    Transformer<CPU, float32_t> model(config);
    const StateDict<float32_t> weights = model.stateDict();  // views of the model's weights

    auto read = [&](const std::string &name) {
        TensorView<float32_t> weight = weights.at(name);
        file.read(reinterpret_cast<char *>(weight.data()), static_cast<std::streamsize>(weight.numBytes()));
    };
    // The file stores each kind of weight for all layers before the next kind.
    auto readLayers = [&](const std::string &name) {
        for (int i = 0; i < config.num_layers; ++i) read("layers." + std::to_string(i) + "." + name);
    };

    read("token_embedding_table.weight");
    readLayers("attention_norm.weight");
    readLayers("attention.wq.weight");
    readLayers("attention.wk.weight");
    readLayers("attention.wv.weight");
    readLayers("attention.wo.weight");
    readLayers("ffn_norm.weight");
    readLayers("feedforward.w1.weight");
    readLayers("feedforward.w2.weight");
    readLayers("feedforward.w3.weight");
    read("rms_final.weight");

    if (!shared_weights) {
        const size_t head_dim = static_cast<size_t>(config.embed_dim / config.num_heads);
        file.seekg((config.embed_dim + config.seq_len * head_dim) * sizeof(float32_t), std::ios::cur);
        read("output.weight");
    } else {
        const TensorView<float32_t> embedding = weights.at("token_embedding_table.weight");
        TensorView<float32_t> output = weights.at("output.weight");
        std::copy_n(embedding.data(), embedding.numElements(), output.data());
    }
    return model;
}

// ---------------------------------------------------------------------------
// Safetensors export
// ---------------------------------------------------------------------------

// Permutes Q or K weight rows from this codebase's native RoPE layout to
// HuggingFace's layout, so that HF's `rotate_half`-based RoPE produces the
// same attention scores as this codebase's adjacent-pair RoPE kernel
// (ops/cpu_ops.hpp::rope, which rotates (vec[i], vec[i+1]) pairs).
//   dst[h*hs + p]        = src[h*hs + 2*p]
//   dst[h*hs + hs/2 + p] = src[h*hs + 2*p+1]
//
// This is export.py::permute_original() — verified against it directly, and
// against the RoPE math itself (hf_rope(permuteQK(x)) == permuteQK(native_rope(x))
// for every position), not just assumed from the variable names.
static std::vector<float32_t> permuteQK(const float32_t *src, size_t n_heads, size_t head_size, size_t dim_in) {
    const size_t half = head_size / 2;
    std::vector<float32_t> dst(n_heads * head_size * dim_in);
    for (size_t h = 0; h < n_heads; ++h) {
        for (size_t p = 0; p < half; ++p) {
            std::copy_n(src + (h * head_size + 2 * p) * dim_in, dim_in, dst.data() + (h * head_size + p) * dim_in);
            std::copy_n(src + (h * head_size + 2 * p + 1) * dim_in, dim_in, dst.data() + (h * head_size + half + p) * dim_in);
        }
    }
    return dst;
}

// Inverse of permuteQK: un-permutes HuggingFace Q/K rows back into this
// codebase's native adjacent-pair RoPE layout. Used when loading a
// HuggingFace checkpoint for inference with this codebase's RoPE kernel.
// This is export.py::permute_reverse().
//   dst[h*hs + 2*p]   = src[h*hs + p]
//   dst[h*hs + 2*p+1] = src[h*hs + hs/2 + p]
static std::vector<float32_t> unpermuteQK(const float32_t *src, size_t n_heads, size_t head_size, size_t dim_in) {
    const size_t half = head_size / 2;
    std::vector<float32_t> dst(n_heads * head_size * dim_in);
    for (size_t h = 0; h < n_heads; ++h) {
        for (size_t p = 0; p < half; ++p) {
            std::copy_n(src + (h * head_size + p) * dim_in, dim_in, dst.data() + (h * head_size + 2 * p) * dim_in);
            std::copy_n(src + (h * head_size + half + p) * dim_in, dim_in, dst.data() + (h * head_size + 2 * p + 1) * dim_in);
        }
    }
    return dst;
}

// Writes model weights to a single .safetensors file with HuggingFace
// LlamaForCausalLM-compatible key names and shapes.
//
// Safetensors format:
//   [8 bytes: little-endian uint64 header size]
//   [N bytes: UTF-8 JSON {"name":{"dtype","shape","data_offsets"},...}]
//   [tensor data: concatenated raw float32 bytes]
//
// Key names match the official Meta Llama 2 HuggingFace release.
// q_proj and k_proj weights are permuted to match HF's interleaved RoPE
// convention (see export.py::permute_original for the Python equivalent).
inline void saveSafetensors(const std::string &output_path, const Transformer<CPU, float32_t> &model) {
    const TransformerConfig &config = model.getConfig();
    const StateDict<float32_t> weights = model.stateDict();
    const size_t dim = static_cast<size_t>(config.embed_dim);
    const size_t hidden_dim = static_cast<size_t>(config.hidden_dim);
    const size_t n_layers = static_cast<size_t>(config.num_layers);
    const size_t n_heads = static_cast<size_t>(config.num_heads);
    const size_t n_kv_heads = static_cast<size_t>(config.num_kv_heads);
    const size_t vocab_size = static_cast<size_t>(config.vocab_size);
    const size_t head_size = dim / n_heads;

    // owned_buf holds permuted copies of q/k weights; data ptr aliases into it.
    struct Entry {
        std::string name;
        const float32_t *data;
        size_t num_bytes;
        std::vector<size_t> shape;
        std::vector<float32_t> owned_buf;
    };

    std::vector<Entry> tensors;
    tensors.reserve(3 + n_layers * 9);

    auto add = [&](const std::string &hf_name, const std::string &name, std::vector<size_t> shape) {
        const TensorView<float32_t> &weight = weights.at(name);
        tensors.push_back({hf_name, weight.data(), weight.numBytes(), std::move(shape), {}});
    };
    // q_proj / k_proj: permute rows for HF's RoPE convention.
    auto addPermuted = [&](const std::string &hf_name, const std::string &name, size_t heads) {
        auto buf = permuteQK(weights.at(name).data(), heads, head_size, dim);
        size_t nb = buf.size() * sizeof(float32_t);
        tensors.push_back({hf_name, nullptr, nb, {heads * head_size, dim}, std::move(buf)});
        tensors.back().data = tensors.back().owned_buf.data();
    };

    add("model.embed_tokens.weight", "token_embedding_table.weight", {vocab_size, dim});

    for (size_t i = 0; i < n_layers; ++i) {
        const std::string hf = "model.layers." + std::to_string(i) + ".";
        const std::string own = "layers." + std::to_string(i) + ".";
        add(hf + "input_layernorm.weight", own + "attention_norm.weight", {dim});
        addPermuted(hf + "self_attn.q_proj.weight", own + "attention.wq.weight", n_heads);
        addPermuted(hf + "self_attn.k_proj.weight", own + "attention.wk.weight", n_kv_heads);
        add(hf + "self_attn.v_proj.weight", own + "attention.wv.weight", {n_kv_heads * head_size, dim});
        add(hf + "self_attn.o_proj.weight", own + "attention.wo.weight", {dim, n_heads * head_size});
        add(hf + "post_attention_layernorm.weight", own + "ffn_norm.weight", {dim});
        add(hf + "mlp.gate_proj.weight", own + "feedforward.w1.weight", {hidden_dim, dim});
        add(hf + "mlp.down_proj.weight", own + "feedforward.w2.weight", {dim, hidden_dim});
        add(hf + "mlp.up_proj.weight", own + "feedforward.w3.weight", {hidden_dim, dim});
    }

    add("model.norm.weight", "rms_final.weight", {dim});
    add("lm_head.weight", "output.weight", {vocab_size, dim});

    // Build JSON header
    auto shape_to_json = [](const std::vector<size_t> &shape) -> std::string {
        std::string s = "[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) s += ",";
            s += std::to_string(shape[i]);
        }
        return s + "]";
    };

    size_t data_offset = 0;
    std::string header = "{\"__metadata__\":{\"format\":\"pt\"}";
    for (const auto &t : tensors) {
        size_t end = data_offset + t.num_bytes;
        header += ",\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":" + shape_to_json(t.shape) + ",\"data_offsets\":[" + std::to_string(data_offset) + "," +
                  std::to_string(end) + "]}";
        data_offset = end;
    }
    header += "}";

    std::ofstream file(output_path, std::ios::binary);
    if (!file) {
        std::cerr << "Couldn't open " << output_path << " for writing\n";
        std::exit(EXIT_FAILURE);
    }
    uint64_t header_size = static_cast<uint64_t>(header.size());
    file.write(reinterpret_cast<const char *>(&header_size), sizeof(uint64_t));
    file.write(header.data(), static_cast<std::streamsize>(header_size));
    for (const auto &t : tensors) {
        file.write(reinterpret_cast<const char *>(t.data), static_cast<std::streamsize>(t.num_bytes));
    }
    file.close();
    std::cout << "Saved " << output_path << "\n";
}

// Writes a HuggingFace-compatible config.json for LlamaForCausalLM.
inline void saveHFConfig(const std::string &output_path, const TransformerConfig &config) {
    std::ofstream file(output_path);
    if (!file) {
        std::cerr << "Couldn't open " << output_path << " for writing\n";
        std::exit(EXIT_FAILURE);
    }
    file << "{\n"
         << "  \"architectures\": [\"LlamaForCausalLM\"],\n"
         << "  \"bos_token_id\": 1,\n"
         << "  \"eos_token_id\": 2,\n"
         << "  \"hidden_act\": \"silu\",\n"
         << "  \"hidden_size\": " << config.embed_dim << ",\n"
         << "  \"intermediate_size\": " << config.hidden_dim << ",\n"
         << "  \"max_position_embeddings\": " << config.seq_len << ",\n"
         << "  \"model_type\": \"llama\",\n"
         << "  \"num_attention_heads\": " << config.num_heads << ",\n"
         << "  \"num_hidden_layers\": " << config.num_layers << ",\n"
         << "  \"num_key_value_heads\": " << config.num_kv_heads << ",\n"
         << "  \"rms_norm_eps\": 1e-5,\n"
         << "  \"tie_word_embeddings\": false,\n"
         << "  \"torch_dtype\": \"float32\",\n"
         << "  \"vocab_size\": " << config.vocab_size << "\n"
         << "}\n";
    file.close();
    std::cout << "Saved " << output_path << "\n";
}

// Exports model weights and config to a HuggingFace-compatible directory.
// Creates: {output_dir}/model.safetensors and {output_dir}/config.json
inline void exportHF(const std::string &output_dir, const Transformer<CPU, float32_t> &model) {
    std::filesystem::create_directories(output_dir);
    saveSafetensors(output_dir + "/model.safetensors", model);
    saveHFConfig(output_dir + "/config.json", model.getConfig());
}

}  // namespace llama2cpp
#endif