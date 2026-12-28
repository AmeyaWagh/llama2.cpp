#ifndef LLAMA2CPP_HF_LOADER_HPP
#define LLAMA2CPP_HF_LOADER_HPP
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <transformers-lite/core/dtype.hpp>
#include <transformers-lite/core/init.hpp>
#include <transformers-lite/layers/transformer.hpp>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

#include "json_lite.hpp"
#include "utils.hpp"

// ----------------------------------------------------------------------------
// Loads a HuggingFace LlamaForCausalLM checkpoint directory (config.json +
// a single-file model.safetensors) into a Transformer, so it can run through
// the exact same Llama2 inference path as a native llama2.c .bin checkpoint.
//
// Scope (see README for the reasoning):
//  - model.safetensors, or several files listed in model.safetensors.index.json.
//  - F32, F16, and BF16 weights stay in the type they are stored in, see
//    loadHFModel(); no quantized (int8/int4/...) dtypes.
//  - tokenizer is NOT loaded from the HF directory — this codebase's BPE
//    tokenizer only understands the llama2.c tokenizer.bin format. Convert a
//    HF tokenizer.model to tokenizer.bin offline with tokenizer.py first,
//    and pass it via -z as usual.

namespace llama2cpp {
using namespace transformers_lite;

namespace hf_detail {

struct TensorInfo {
    std::string dtype;
    std::vector<size_t> shape;
    size_t begin = 0;  // byte offset, relative to the start of the data section
    size_t end = 0;
};

// Maps a .safetensors file into memory and copies its tensors into weights.
class SafetensorsReader {
   public:
    explicit SafetensorsReader(const std::string &path) {
        const int file = open(path.c_str(), O_RDONLY);
        struct stat info;
        if (file < 0 || fstat(file, &info) != 0) {
            std::cerr << "Couldn't open safetensors file " << path << '\n';
            std::exit(EXIT_FAILURE);
        }
        m_file_size = static_cast<size_t>(info.st_size);
        uint64_t header_size = 0;
        if (m_file_size >= sizeof(header_size)) {
            void *mapping = mmap(nullptr, m_file_size, PROT_READ, MAP_PRIVATE, file, 0);
            if (mapping == MAP_FAILED) {
                std::cerr << "Couldn't map safetensors file " << path << '\n';
                std::exit(EXIT_FAILURE);
            }
            m_file = static_cast<const char *>(mapping);
            std::memcpy(&header_size, m_file, sizeof(header_size));
        }
        close(file);  // the mapping stays valid
        if (m_file == nullptr || header_size > m_file_size - sizeof(header_size)) {
            std::cerr << "safetensors: " << path << " is truncated or not a safetensors file\n";
            std::exit(EXIT_FAILURE);
        }
        const std::string header_json(m_file + sizeof(header_size), header_size);
        m_data = m_file + sizeof(header_size) + header_size;
        const uint64_t data_size = m_file_size - sizeof(header_size) - header_size;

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

    ~SafetensorsReader() { munmap(const_cast<char *>(m_file), m_file_size); }
    SafetensorsReader(const SafetensorsReader &) = delete;
    SafetensorsReader &operator=(const SafetensorsReader &) = delete;

    [[nodiscard]] bool contains(const std::string &name) const { return m_tensors.contains(name); }

    // "F32", "F16", "BF16", or a type that load() doesn't support.
    [[nodiscard]] const std::string &dtype(const std::string &name) const { return find(name).dtype; }

    // Copies tensor `name` into `weight`, converting it if the types differ.
    // Q and K weights need their `head_size`, to put their rows in this codebase's order.
    template <class T>
    void load(const std::string &name, TensorView<T> weight, size_t head_size = 0) const {
        const TensorInfo &info = find(name);
        if (info.dtype == "F32") {
            copyRows<float32_t>(name, info, weight, head_size);
        } else if (info.dtype == "F16") {
            copyRows<float16>(name, info, weight, head_size);
        } else if (info.dtype == "BF16") {
            copyRows<bfloat16>(name, info, weight, head_size);
        } else {
            std::cerr << "safetensors: unsupported dtype '" << info.dtype << "' for tensor " << name
                      << " (only F32/F16/BF16 are supported; quantized dtypes are not)\n";
            std::exit(EXIT_FAILURE);
        }
    }

   private:
    [[nodiscard]] const TensorInfo &find(const std::string &name) const {
        const auto it = m_tensors.find(name);
        if (it == m_tensors.end()) {
            std::cerr << "safetensors: tensor not found: " << name << '\n';
            std::exit(EXIT_FAILURE);
        }
        return it->second;
    }

    template <class Stored, class T>
    void copyRows(const std::string &name, const TensorInfo &info, TensorView<T> &weight, size_t head_size) const {
        const Shape shape(info.shape);
        if (shape != weight.shape()) {
            std::cerr << "safetensors: tensor " << name << " has shape " << shape << ", expected " << weight.shape() << '\n';
            std::exit(EXIT_FAILURE);
        }
        if (info.end - info.begin != shape.numElements() * sizeof(Stored)) {
            std::cerr << "safetensors: tensor " << name << " has " << info.end - info.begin << " bytes, expected " << shape.numElements() * sizeof(Stored)
                      << " from its shape\n";
            std::exit(EXIT_FAILURE);
        }

        const size_t cols = shape[shape.numDims() - 1];
        const size_t rows = shape.numElements() / cols;
        const char *data = m_data + info.begin;  // not necessarily aligned
        T *out = weight.data();
#pragma omp parallel for
        for (size_t row = 0; row < rows; ++row) {
            const char *src = data + (head_size == 0 ? row : hfRow(row, head_size)) * cols * sizeof(Stored);
            T *dst = out + row * cols;
            if constexpr (std::is_same_v<Stored, T>) {
                std::memcpy(dst, src, cols * sizeof(T));
            } else {
                for (size_t col = 0; col < cols; ++col) {
                    Stored value;
                    std::memcpy(&value, src + col * sizeof(Stored), sizeof(Stored));
                    dst[col] = static_cast<T>(static_cast<float32_t>(value));
                }
            }
        }
    }

    const char *m_file = nullptr;
    size_t m_file_size = 0;
    const char *m_data = nullptr;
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

inline double doubleOr(const json::Value &root, const std::string &key, double fallback) {
    return root.contains(key) && !root[key].isNull() ? root[key].asDouble() : fallback;
}

// The RoPE settings are in "rope_parameters" since transformers 5, and in "rope_theta" and "rope_scaling" before.
inline RopeConfig ropeConfig(const json::Value &root) {
    RopeConfig rope;
    const bool is_new = root.contains("rope_parameters") && root["rope_parameters"].isObject();
    rope.theta = static_cast<float32_t>(doubleOr(is_new ? root["rope_parameters"] : root, "rope_theta", rope.theta));
    const std::string key = is_new ? "rope_parameters" : "rope_scaling";
    if (!root.contains(key) || !root[key].isObject()) return rope;

    const json::Value &scaling = root[key];
    const std::string type = scaling.contains("rope_type") ? scaling["rope_type"].asString()
                             : scaling.contains("type")    ? scaling["type"].asString()
                                                           : "default";
    if (type == "llama3") {
        rope.scaling = RopeScaling{.factor = static_cast<float32_t>(scaling["factor"].asDouble()),
                                   .low_freq_factor = static_cast<float32_t>(scaling["low_freq_factor"].asDouble()),
                                   .high_freq_factor = static_cast<float32_t>(scaling["high_freq_factor"].asDouble()),
                                   .original_seq_len = static_cast<float32_t>(scaling["original_max_position_embeddings"].asDouble())};
    } else if (type != "default") {
        std::cerr << "config.json: unsupported rope_type '" << type << "' (only default and llama3 are supported)\n";
        std::exit(EXIT_FAILURE);
    }
    return rope;
}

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
    config.norm_eps = static_cast<float32_t>(hf_detail::doubleOr(root, "rms_norm_eps", 1e-5));
    config.rope = hf_detail::ropeConfig(root);
    if (hf_detail::intOr(root, "head_dim", config.embed_dim / config.num_heads) != config.embed_dim / config.num_heads) {
        std::cerr << config_path << ": head_dim other than hidden_size / num_attention_heads is not supported\n";
        std::exit(EXIT_FAILURE);
    }
    return config;
}

// A model in any of the types that weights are stored in. All calculate in float32.
using AnyTransformer = std::variant<Transformer<CPU, float32_t>, Transformer<CPU, Float16Weights>, Transformer<CPU, BFloat16Weights>>;

namespace hf_detail {

// Where to find a weight in a HuggingFace checkpoint.
struct WeightSource {
    std::string name;     // in Transformer::stateDict()
    std::string hf_name;  // in model.safetensors
    bool permuted;        // rows are in HF's order, see hfRow()
};

// The tensors of a checkpoint, in one or several files.
class CheckpointReader {
   public:
    explicit CheckpointReader(const std::filesystem::path &dir) {
        const auto index_path = dir / "model.safetensors.index.json";
        if (std::filesystem::exists(dir / "model.safetensors") || !std::filesystem::exists(index_path)) {
            m_files.emplace("model.safetensors", (dir / "model.safetensors").string());
            return;
        }
        const json::Value index = json::parse(readFile(index_path.string()));
        for (const auto &[tensor, file] : index["weight_map"].asObject()) {
            m_files.try_emplace(file.asString(), (dir / file.asString()).string());
            m_file_of.emplace(tensor, file.asString());
        }
    }

    [[nodiscard]] bool contains(const std::string &name) const { return m_file_of.empty() ? fileOf(name).contains(name) : m_file_of.contains(name); }
    [[nodiscard]] const std::string &dtype(const std::string &name) const { return fileOf(name).dtype(name); }

    // See SafetensorsReader::load().
    template <class T>
    void load(const std::string &name, TensorView<T> weight, size_t head_size = 0) const {
        fileOf(name).load(name, weight, head_size);
    }

   private:
    [[nodiscard]] const SafetensorsReader &fileOf(const std::string &name) const {
        const auto it = m_file_of.find(name);
        return it == m_file_of.end() ? m_files.begin()->second : m_files.at(it->second);
    }

    std::map<std::string, SafetensorsReader> m_files;
    std::unordered_map<std::string, std::string> m_file_of;  // empty if there is only one file
};

inline std::vector<WeightSource> weightSources(const TransformerConfig &config, const CheckpointReader &reader) {
    std::vector<WeightSource> sources{
        {"token_embedding_table.weight", "model.embed_tokens.weight", false},
        {"rms_final.weight", "model.norm.weight", false},
        // tie_word_embeddings: true — lm_head is absent and shares the embedding table.
        {"output.weight", reader.contains("lm_head.weight") ? "lm_head.weight" : "model.embed_tokens.weight", false},
    };
    for (int i = 0; i < config.num_layers; ++i) {
        const std::string own = "layers." + std::to_string(i) + ".";
        const std::string hf = "model.layers." + std::to_string(i) + ".";
        sources.push_back({own + "attention_norm.weight", hf + "input_layernorm.weight", false});
        sources.push_back({own + "attention.wq.weight", hf + "self_attn.q_proj.weight", true});
        sources.push_back({own + "attention.wk.weight", hf + "self_attn.k_proj.weight", true});
        sources.push_back({own + "attention.wv.weight", hf + "self_attn.v_proj.weight", false});
        sources.push_back({own + "attention.wo.weight", hf + "self_attn.o_proj.weight", false});
        sources.push_back({own + "ffn_norm.weight", hf + "post_attention_layernorm.weight", false});
        sources.push_back({own + "feedforward.w1.weight", hf + "mlp.gate_proj.weight", false});
        sources.push_back({own + "feedforward.w2.weight", hf + "mlp.down_proj.weight", false});
        sources.push_back({own + "feedforward.w3.weight", hf + "mlp.up_proj.weight", false});
    }
    return sources;
}

template <class DType>
auto loadAs(const TransformerConfig &config, const CheckpointReader &reader, const std::vector<WeightSource> &sources) -> Transformer<CPU, DType> {
    Transformer<CPU, DType> model = [&] {
        const SkipRandomInit skip;  // every weight is copied from the file
        return Transformer<CPU, DType>(config);
    }();
    const auto weights = model.stateDict();  // views of the model's weights
    const size_t head_size = static_cast<size_t>(config.embed_dim / config.num_heads);
    for (const auto &source : sources) {
        reader.load(source.hf_name, weights.at(source.name), source.permuted ? head_size : 0);
    }
    return model;
}

}  // namespace hf_detail

// Loads a HuggingFace checkpoint directory (config.json + model.safetensors)
// into a new model, straight from the file into the model's own weights.
//
// The weights keep the type they are stored in, so F16 and BF16 checkpoints take
// half the memory of F32 ones. Checkpoints that mix types are loaded as float32,
// so that nothing is ever rounded.
//
// The memory for the context is reserved in advance, so it is limited to max_context tokens.
inline auto loadHFModel(const std::string &hf_dir, int max_context = 4096) -> AnyTransformer {
    namespace fs = std::filesystem;

    TransformerConfig config = loadHFConfig((fs::path(hf_dir) / "config.json").string());
    config.seq_len = std::min(config.seq_len, max_context);
    const hf_detail::CheckpointReader reader{fs::path(hf_dir)};
    const auto sources = hf_detail::weightSources(config, reader);

    const auto allStoredAs = [&](const std::string &dtype) {
        return std::all_of(sources.begin(), sources.end(), [&](const auto &source) { return reader.dtype(source.hf_name) == dtype; });
    };
    if (allStoredAs("F16")) return hf_detail::loadAs<Float16Weights>(config, reader, sources);
    if (allStoredAs("BF16")) return hf_detail::loadAs<BFloat16Weights>(config, reader, sources);
    return hf_detail::loadAs<float32_t>(config, reader, sources);
}

}  // namespace llama2cpp
#endif
