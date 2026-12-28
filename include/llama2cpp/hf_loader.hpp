#ifndef LLAMA2CPP_HF_LOADER_HPP
#define LLAMA2CPP_HF_LOADER_HPP
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "json_lite.hpp"
#include "utils.hpp"

// ----------------------------------------------------------------------------
// Loads a HuggingFace LlamaForCausalLM checkpoint directory (config.json +
// a single-file model.safetensors) into a Transformer<CPU, float32_t>, so it can
// run through the exact same Llama2 inference path as a native llama2.c .bin
// checkpoint.
//
// Scope (see README for the reasoning):
//  - single-file model.safetensors only — no model.safetensors.index.json /
//    sharded-checkpoint support.
//  - F32, F16, and BF16 tensor dtypes are upcast to float32 on load; no
//    quantized (int8/int4/...) dtypes.
//  - tokenizer is NOT loaded from the HF directory — this codebase's BPE
//    tokenizer only understands the llama2.c tokenizer.bin format. Convert a
//    HF tokenizer.model to tokenizer.bin offline with tokenizer.py first,
//    and pass it via -z as usual.

namespace llama2cpp {
using namespace transformers_lite;

namespace hf_detail {

// IEEE-754 binary16 -> float32.
inline float32_t halfToFloat(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;  // +-0
        } else {
            // subnormal half -> normal float
            exp = 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FF;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000 | (mant << 13);  // inf/nan
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float32_t f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// bfloat16 -> float32: bf16 is just the top 16 bits of a float32.
inline float32_t bf16ToFloat(uint16_t h) {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float32_t f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

struct TensorInfo {
    std::string dtype;
    std::vector<size_t> shape;
    size_t begin = 0;  // byte offset, relative to the start of the data section
    size_t end = 0;
};

// Reads the JSON header of a .safetensors file and exposes dtype-aware,
// upcast-to-float32 reads of its tensors.
class SafetensorsReader {
   public:
    explicit SafetensorsReader(const std::string &path) : m_file(path, std::ios::binary) {
        if (!m_file) {
            std::cerr << "Couldn't open safetensors file " << path << '\n';
            std::exit(EXIT_FAILURE);
        }
        const uint64_t file_size = std::filesystem::file_size(path);
        uint64_t header_size = 0;
        m_file.read(reinterpret_cast<char *>(&header_size), sizeof(header_size));
        if (!m_file || header_size > file_size - sizeof(header_size)) {
            std::cerr << "safetensors: " << path << " is truncated or not a safetensors file\n";
            std::exit(EXIT_FAILURE);
        }
        std::string header_json(header_size, '\0');
        m_file.read(header_json.data(), static_cast<std::streamsize>(header_size));
        m_data_start = sizeof(header_size) + header_size;
        const uint64_t data_size = file_size - m_data_start;

        json::Value root = json::parse(header_json);
        for (const auto &[name, val] : root.asObject()) {
            if (name == "__metadata__") continue;
            TensorInfo info;
            info.dtype = val["dtype"].asString();
            for (const auto &d : val["shape"].asArray()) info.shape.push_back(static_cast<size_t>(d.asInt()));
            const auto &offsets = val["data_offsets"].asArray();
            info.begin = static_cast<size_t>(offsets[0].asInt());
            info.end = static_cast<size_t>(offsets[1].asInt());
            // Catch incomplete downloads here: reading past EOF would otherwise
            // silently leave the missing tensors zero-filled.
            if (info.begin > info.end || info.end > data_size) {
                std::cerr << "safetensors: " << path << " is truncated or corrupt: tensor " << name << " ends at data byte " << info.end
                          << " but the file only has " << data_size << " (incomplete download?)\n";
                std::exit(EXIT_FAILURE);
            }
            m_tensors.emplace(name, std::move(info));
        }
    }

    [[nodiscard]] bool contains(const std::string &name) const { return m_tensors.contains(name); }

    [[nodiscard]] const std::vector<size_t> &shape(const std::string &name) const { return m_tensors.at(name).shape; }

    // Reads `name` and returns it as a flat row-major float32 buffer,
    // upcasting from F32/F16/BF16 as needed.
    std::vector<float32_t> readF32(const std::string &name) {
        auto it = m_tensors.find(name);
        if (it == m_tensors.end()) {
            std::cerr << "safetensors: tensor not found: " << name << '\n';
            std::exit(EXIT_FAILURE);
        }
        const TensorInfo &info = it->second;
        size_t numel = 1;
        for (size_t d : info.shape) numel *= d;
        size_t nbytes = info.end - info.begin;

        const size_t elem_size = info.dtype == "F32" ? 4 : 2;
        const bool supported = info.dtype == "F32" || info.dtype == "F16" || info.dtype == "BF16";
        if (supported && nbytes != numel * elem_size) {
            std::cerr << "safetensors: tensor " << name << " has " << nbytes << " bytes, expected " << numel * elem_size << " from its shape\n";
            std::exit(EXIT_FAILURE);
        }

        std::vector<char> raw(nbytes);
        m_file.seekg(static_cast<std::streamoff>(m_data_start + info.begin));
        m_file.read(raw.data(), static_cast<std::streamsize>(nbytes));
        if (!m_file) {
            std::cerr << "safetensors: failed to read tensor " << name << '\n';
            std::exit(EXIT_FAILURE);
        }

        std::vector<float32_t> out(numel);
        if (info.dtype == "F32") {
            std::memcpy(out.data(), raw.data(), nbytes);
        } else if (info.dtype == "F16") {
            const auto *half = reinterpret_cast<const uint16_t *>(raw.data());
            for (size_t i = 0; i < numel; ++i) out[i] = halfToFloat(half[i]);
        } else if (info.dtype == "BF16") {
            const auto *half = reinterpret_cast<const uint16_t *>(raw.data());
            for (size_t i = 0; i < numel; ++i) out[i] = bf16ToFloat(half[i]);
        } else {
            std::cerr << "safetensors: unsupported dtype '" << info.dtype << "' for tensor " << name
                      << " (only F32/F16/BF16 are supported; quantized dtypes are not)\n";
            std::exit(EXIT_FAILURE);
        }
        return out;
    }

   private:
    std::ifstream m_file;
    size_t m_data_start;
    std::unordered_map<std::string, TensorInfo> m_tensors;
};

inline std::string readFile(const std::string &path) {
    std::ifstream f(path);
    if (!f) {
        std::cerr << "Couldn't open file " << path << '\n';
        std::exit(EXIT_FAILURE);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

inline int64_t intOr(const json::Value &obj, const std::string &key, int64_t fallback) { return obj.contains(key) ? obj[key].asInt() : fallback; }

}  // namespace hf_detail

// Reads config.json and maps HF's LlamaConfig field names onto TransformerConfig.
inline TransformerConfig loadHFConfig(const std::string &config_path) {
    json::Value root = json::parse(hf_detail::readFile(config_path));

    TransformerConfig config{};
    config.embed_dim = static_cast<int32_t>(root["hidden_size"].asInt());
    config.hidden_dim = static_cast<int32_t>(root["intermediate_size"].asInt());
    config.num_layers = static_cast<int32_t>(root["num_hidden_layers"].asInt());
    config.num_heads = static_cast<int32_t>(root["num_attention_heads"].asInt());
    // num_key_value_heads is absent for plain multi-head attention (MQA/GQA weren't used).
    config.num_kv_heads = static_cast<int32_t>(hf_detail::intOr(root, "num_key_value_heads", config.num_heads));
    config.vocab_size = static_cast<int32_t>(root["vocab_size"].asInt());
    config.seq_len = static_cast<int32_t>(hf_detail::intOr(root, "max_position_embeddings", 2048));
    return config;
}

// Loads a HuggingFace checkpoint directory (config.json + model.safetensors)
// into a new model. Tensors are read one at a time into the model's own
// weights, so the weights are never held in memory twice.
inline auto loadHFModel(const std::string &hf_dir) -> Transformer<CPU, float32_t> {
    namespace fs = std::filesystem;

    const TransformerConfig config = loadHFConfig((fs::path(hf_dir) / "config.json").string());
    hf_detail::SafetensorsReader st((fs::path(hf_dir) / "model.safetensors").string());

    const size_t dim = static_cast<size_t>(config.embed_dim);
    const size_t n_heads = static_cast<size_t>(config.num_heads);
    const size_t n_kv_heads = static_cast<size_t>(config.num_kv_heads);
    const size_t head_size = dim / n_heads;

    Transformer<CPU, float32_t> model(config);
    const StateDict<float32_t> weights = model.stateDict();  // views of the model's weights

    auto read = [&](const std::string &hf_name, const TensorView<float32_t> &weight) {
        auto values = st.readF32(hf_name);
        if (values.size() != weight.numElements()) {
            std::cerr << "safetensors: tensor " << hf_name << " has " << values.size() << " elements, but config.json implies " << weight.numElements() << '\n';
            std::exit(EXIT_FAILURE);
        }
        return values;
    };
    auto load = [&](const std::string &name, const std::string &hf_name) {
        TensorView<float32_t> weight = weights.at(name);
        const auto values = read(hf_name, weight);
        std::copy_n(values.data(), values.size(), weight.data());
    };
    // q_proj/k_proj: un-permute HF's [first_half | second_half] rows back to
    // this codebase's adjacent-pair RoPE layout (see utils.hpp::unpermuteQK).
    auto loadUnpermuted = [&](const std::string &name, const std::string &hf_name, size_t heads) {
        TensorView<float32_t> weight = weights.at(name);
        const auto values = unpermuteQK(read(hf_name, weight).data(), heads, head_size, dim);
        std::copy_n(values.data(), values.size(), weight.data());
    };

    load("token_embedding_table.weight", "model.embed_tokens.weight");
    for (int i = 0; i < config.num_layers; ++i) {
        const std::string own = "layers." + std::to_string(i) + ".";
        const std::string hf = "model.layers." + std::to_string(i) + ".";
        load(own + "attention_norm.weight", hf + "input_layernorm.weight");
        loadUnpermuted(own + "attention.wq.weight", hf + "self_attn.q_proj.weight", n_heads);
        loadUnpermuted(own + "attention.wk.weight", hf + "self_attn.k_proj.weight", n_kv_heads);
        load(own + "attention.wv.weight", hf + "self_attn.v_proj.weight");
        load(own + "attention.wo.weight", hf + "self_attn.o_proj.weight");
        load(own + "ffn_norm.weight", hf + "post_attention_layernorm.weight");
        load(own + "feedforward.w1.weight", hf + "mlp.gate_proj.weight");
        load(own + "feedforward.w2.weight", hf + "mlp.down_proj.weight");
        load(own + "feedforward.w3.weight", hf + "mlp.up_proj.weight");
    }
    load("rms_final.weight", "model.norm.weight");
    // tie_word_embeddings: true — lm_head is absent and shares the embedding table.
    load("output.weight", st.contains("lm_head.weight") ? "lm_head.weight" : "model.embed_tokens.weight");
    return model;
}

}  // namespace llama2cpp
#endif
