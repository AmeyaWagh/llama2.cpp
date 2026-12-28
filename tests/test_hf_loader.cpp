#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <llama2cpp/hf_loader.hpp>
#include <llama2cpp/json_lite.hpp>
#include <llama2cpp/utils.hpp>
#include <random>

#include "gtest/gtest.h"

using namespace llama2cpp;

namespace {

TransformerWeights<CPU, float32_t> makeRandomWeights(const TransformerConfig &cfg, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto fill = [&](auto &tensor) {
        for (size_t i = 0; i < tensor.numElements(); ++i) tensor.data()[i] = dist(rng);
    };

    const size_t dim = static_cast<size_t>(cfg.dim);
    const size_t hidden_dim = static_cast<size_t>(cfg.hidden_dim);
    const size_t n_layers = static_cast<size_t>(cfg.n_layers);
    const size_t n_heads = static_cast<size_t>(cfg.n_heads);
    const size_t n_kv_heads = static_cast<size_t>(cfg.n_kv_heads);
    const size_t head_size = dim / n_heads;
    const size_t vocab_size = static_cast<size_t>(cfg.vocab_size);

    TransformerWeights<CPU, float32_t> w;
    w.token_embedding_table.reShape(Shape(vocab_size, dim));
    fill(w.token_embedding_table);
    w.rms_att_weight.reShape(Shape(n_layers, dim));
    fill(w.rms_att_weight);
    w.rms_ffn_weight.reShape(Shape(n_layers, dim));
    fill(w.rms_ffn_weight);
    w.wq.reShape(Shape(n_layers, dim, n_heads * head_size));
    fill(w.wq);
    w.wk.reShape(Shape(n_layers, dim, n_kv_heads * head_size));
    fill(w.wk);
    w.wv.reShape(Shape(n_layers, dim, n_kv_heads * head_size));
    fill(w.wv);
    w.wo.reShape(Shape(n_layers, n_heads * head_size, dim));
    fill(w.wo);
    w.w1.reShape(Shape(n_layers, hidden_dim, dim));
    fill(w.w1);
    w.w2.reShape(Shape(n_layers, dim, hidden_dim));
    fill(w.w2);
    w.w3.reShape(Shape(n_layers, hidden_dim, dim));
    fill(w.w3);
    w.rms_final_weight.reShape(Shape(dim));
    fill(w.rms_final_weight);
    w.wcls.reShape(Shape(vocab_size, dim));
    fill(w.wcls);
    return w;
}

void expectAllEqual(const Tensor<CPU, float32_t> &a, const Tensor<CPU, float32_t> &b) {
    ASSERT_EQ(a.numElements(), b.numElements());
    for (size_t i = 0; i < a.numElements(); ++i) {
        EXPECT_FLOAT_EQ(a.data()[i], b.data()[i]) << "mismatch at index " << i;
    }
}

}  // namespace

TEST(JsonLite, ParsesObjectsArraysAndScalars) {
    auto root = json::parse(R"({"a": 1, "b": [1, 2, 3], "c": {"d": "hello"}, "e": true, "f": null})");
    EXPECT_EQ(root["a"].asInt(), 1);
    EXPECT_EQ(root["b"].asArray().size(), 3u);
    EXPECT_EQ(root["b"][1].asInt(), 2);
    EXPECT_EQ(root["c"]["d"].asString(), "hello");
    EXPECT_TRUE(root["e"].asBool());
    EXPECT_TRUE(root["f"].isNull());
    EXPECT_FALSE(root.contains("missing"));
}

TEST(HFLoader, LoadsConfigJsonFields) {
    std::string path = (std::filesystem::temp_directory_path() / "llama2cpp_test_config.json").string();
    {
        std::ofstream f(path);
        f << R"({"hidden_size": 288, "intermediate_dim_unused": 1, "intermediate_size": 768,)"
          << R"( "num_hidden_layers": 6, "num_attention_heads": 6, "num_key_value_heads": 3,)" << R"( "vocab_size": 32000, "max_position_embeddings": 256})";
    }
    TransformerConfig cfg = loadHFConfig(path);
    EXPECT_EQ(cfg.dim, 288);
    EXPECT_EQ(cfg.hidden_dim, 768);
    EXPECT_EQ(cfg.n_layers, 6);
    EXPECT_EQ(cfg.n_heads, 6);
    EXPECT_EQ(cfg.n_kv_heads, 3);  // GQA: present and different from n_heads
    EXPECT_EQ(cfg.vocab_size, 32000);
    EXPECT_EQ(cfg.seq_len, 256);
    std::filesystem::remove(path);
}

TEST(HFLoader, DefaultsNumKeyValueHeadsToNumHeadsWhenAbsent) {
    std::string path = (std::filesystem::temp_directory_path() / "llama2cpp_test_config_mha.json").string();
    {
        std::ofstream f(path);
        f << R"({"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,)" << R"( "num_attention_heads": 4, "vocab_size": 100})";
    }
    TransformerConfig cfg = loadHFConfig(path);
    EXPECT_EQ(cfg.n_kv_heads, 4);  // falls back to n_heads => plain MHA
    EXPECT_EQ(cfg.seq_len, 2048);  // falls back to the documented default
    std::filesystem::remove(path);
}

// Hand-built safetensors tensors using well-known F16/BF16 bit patterns for
// 1.0, 2.0, 0.5, -1.0, so this test needs no Python/numpy at ctest time.
TEST(HFLoader, ReadsF32F16AndBF16Tensors) {
    const float32_t expected[4] = {1.0f, 2.0f, 0.5f, -1.0f};
    const uint16_t f16_bits[4] = {0x3C00, 0x4000, 0x3800, 0xBC00};
    const uint16_t bf16_bits[4] = {0x3F80, 0x4000, 0x3F00, 0xBF80};  // top 16 bits of the f32 patterns

    std::string path = (std::filesystem::temp_directory_path() / "llama2cpp_test_dtypes.safetensors").string();
    {
        std::string header = R"({"f32_tensor":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},)"
                             R"("f16_tensor":{"dtype":"F16","shape":[4],"data_offsets":[16,24]},)"
                             R"("bf16_tensor":{"dtype":"BF16","shape":[4],"data_offsets":[24,32]}})";
        uint64_t header_len = header.size();
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(&header_len), sizeof(header_len));
        f.write(header.data(), static_cast<std::streamsize>(header.size()));
        f.write(reinterpret_cast<const char *>(expected), sizeof(expected));
        f.write(reinterpret_cast<const char *>(f16_bits), sizeof(f16_bits));
        f.write(reinterpret_cast<const char *>(bf16_bits), sizeof(bf16_bits));
    }

    hf_detail::SafetensorsReader reader(path);
    for (const char *name : {"f32_tensor", "f16_tensor", "bf16_tensor"}) {
        auto values = reader.readF32(name);
        ASSERT_EQ(values.size(), 4u) << name;
        for (size_t i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(values[i], expected[i]) << name << "[" << i << "]";
    }
    std::filesystem::remove(path);
}

// Pins the exact row order of the Q/K permutation. The export->load round trip
// below can't catch a swapped permuteQK/unpermuteQK pair, since they'd still be
// inverses of each other, but real HF checkpoints would load scrambled.
TEST(HFLoader, PermutesQKRowsToHuggingFaceLayout) {
    // 2 heads, head_size 8, 2 columns; row r holds {10r, 10r+1}. head_size must
    // be > 4: at 4 the permutation is its own inverse and a swap goes unnoticed.
    auto makeRows = [](const std::vector<int> &rows) {
        std::vector<float32_t> out;
        for (int r : rows) {
            out.push_back(static_cast<float32_t>(10 * r));
            out.push_back(static_cast<float32_t>(10 * r + 1));
        }
        return out;
    };
    const auto native = makeRows({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
    // Per head: even rows first, then odd rows (export.py::permute_original).
    const auto hf = makeRows({0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15});

    EXPECT_EQ(permuteQK(native.data(), 2, 8, 2), hf);
    EXPECT_EQ(unpermuteQK(hf.data(), 2, 8, 2), native);
}

// An incomplete download must fail loudly instead of loading as zeros.
TEST(HFLoaderDeathTest, RejectsTruncatedOrInconsistentFiles) {
    std::string path = (std::filesystem::temp_directory_path() / "llama2cpp_test_truncated.safetensors").string();
    auto writeFile = [&](const std::string &header, size_t data_bytes) {
        uint64_t header_len = header.size();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char *>(&header_len), sizeof(header_len));
        f.write(header.data(), static_cast<std::streamsize>(header.size()));
        const std::string data(data_bytes, '\0');
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
    };
    const std::string header = R"({"t":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
    const auto fails = ::testing::ExitedWithCode(EXIT_FAILURE);

    writeFile(header, 16);
    EXPECT_EQ(hf_detail::SafetensorsReader(path).readF32("t").size(), 4u);

    writeFile(header, 15);  // cut off inside the tensor data
    EXPECT_EXIT(hf_detail::SafetensorsReader{path}, fails, "truncated");

    writeFile(header, 0);
    std::filesystem::resize_file(path, 20);  // cut off inside the header
    EXPECT_EXIT(hf_detail::SafetensorsReader{path}, fails, "truncated");

    std::filesystem::resize_file(path, 4);  // cut off inside the header length
    EXPECT_EXIT(hf_detail::SafetensorsReader{path}, fails, "truncated");

    writeFile(R"({"t":{"dtype":"F32","shape":[3],"data_offsets":[0,16]}})", 16);
    EXPECT_EXIT(hf_detail::SafetensorsReader(path).readF32("t"), fails, "expected 12");

    std::filesystem::remove(path);
}

// Regression test for the full pipeline this feature exists for: export our
// own weights to a HF-style checkpoint dir, then load them back via
// loadHFModel(), and verify every tensor (including the Q/K RoPE
// permutation round trip) comes back bit-identical.
TEST(HFLoader, RoundTripsExportedWeightsExactly) {
    TransformerConfig cfg{};
    cfg.dim = 8;
    cfg.hidden_dim = 16;
    cfg.n_layers = 2;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 10;
    cfg.seq_len = 32;
    auto weights = makeRandomWeights(cfg, /*seed=*/42);

    std::string dir = (std::filesystem::temp_directory_path() / "llama2cpp_hf_loader_roundtrip").string();
    std::filesystem::remove_all(dir);
    exportHF(dir, cfg, weights);

    TransformerConfig loaded_cfg{};
    TransformerWeights<CPU, float32_t> loaded;
    loadHFModel(dir, loaded_cfg, loaded);

    EXPECT_EQ(loaded_cfg.dim, cfg.dim);
    EXPECT_EQ(loaded_cfg.hidden_dim, cfg.hidden_dim);
    EXPECT_EQ(loaded_cfg.n_layers, cfg.n_layers);
    EXPECT_EQ(loaded_cfg.n_heads, cfg.n_heads);
    EXPECT_EQ(loaded_cfg.n_kv_heads, cfg.n_kv_heads);
    EXPECT_EQ(loaded_cfg.vocab_size, cfg.vocab_size);

    expectAllEqual(loaded.token_embedding_table, weights.token_embedding_table);
    expectAllEqual(loaded.rms_att_weight, weights.rms_att_weight);
    expectAllEqual(loaded.rms_ffn_weight, weights.rms_ffn_weight);
    expectAllEqual(loaded.wq, weights.wq);  // round-trips through permuteQK/unpermuteQK
    expectAllEqual(loaded.wk, weights.wk);
    expectAllEqual(loaded.wv, weights.wv);
    expectAllEqual(loaded.wo, weights.wo);
    expectAllEqual(loaded.w1, weights.w1);
    expectAllEqual(loaded.w2, weights.w2);
    expectAllEqual(loaded.w3, weights.w3);
    expectAllEqual(loaded.rms_final_weight, weights.rms_final_weight);
    expectAllEqual(loaded.wcls, weights.wcls);

    std::filesystem::remove_all(dir);
}

// lm_head.weight is absent from the checkpoint when tie_word_embeddings is
// true; loadHFModel() must fall back to the embedding table for wcls.
TEST(HFLoader, FallsBackToEmbeddingTableWhenLmHeadIsAbsent) {
    TransformerConfig cfg{};
    cfg.dim = 4;
    cfg.hidden_dim = 8;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 5;
    cfg.seq_len = 16;
    auto weights = makeRandomWeights(cfg, /*seed=*/7);

    std::string dir = (std::filesystem::temp_directory_path() / "llama2cpp_hf_loader_tied").string();
    std::filesystem::remove_all(dir);
    exportHF(dir, cfg, weights);

    // Strip the lm_head.weight tensor out of the exported safetensors file,
    // simulating tie_word_embeddings: true.
    std::string st_path = dir + "/model.safetensors";
    std::string raw_header_blob;
    uint64_t header_len = 0;
    {
        std::ifstream f(st_path, std::ios::binary);
        f.read(reinterpret_cast<char *>(&header_len), sizeof(header_len));
        raw_header_blob.resize(header_len);
        f.read(raw_header_blob.data(), static_cast<std::streamsize>(header_len));
    }
    json::Value header = json::parse(raw_header_blob);
    const auto &lm_head = header["lm_head.weight"];
    const auto &offs = lm_head["data_offsets"].asArray();
    size_t lm_begin = static_cast<size_t>(offs[0].asInt());
    size_t lm_end = static_cast<size_t>(offs[1].asInt());

    std::ifstream in(st_path, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(sizeof(header_len) + header_len));
    std::vector<char> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    std::string new_header = "{";
    bool first = true;
    for (const auto &[name, val] : header.asObject()) {
        if (name == "lm_head.weight" || name == "__metadata__") continue;
        if (!first) new_header += ",";
        first = false;
        const auto &shape = val["shape"].asArray();
        const auto &o = val["data_offsets"].asArray();
        size_t b = static_cast<size_t>(o[0].asInt());
        size_t e = static_cast<size_t>(o[1].asInt());
        if (b >= lm_end) {
            b -= (lm_end - lm_begin);
            e -= (lm_end - lm_begin);
        }
        new_header += "\"" + name + "\":{\"dtype\":\"" + val["dtype"].asString() + "\",\"shape\":[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) new_header += ",";
            new_header += std::to_string(shape[i].asInt());
        }
        new_header += "],\"data_offsets\":[" + std::to_string(b) + "," + std::to_string(e) + "]}";
    }
    new_header += "}";

    data.erase(data.begin() + static_cast<long>(lm_begin), data.begin() + static_cast<long>(lm_end));

    {
        std::ofstream out(st_path, std::ios::binary | std::ios::trunc);
        uint64_t new_len = new_header.size();
        out.write(reinterpret_cast<const char *>(&new_len), sizeof(new_len));
        out.write(new_header.data(), static_cast<std::streamsize>(new_header.size()));
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
    }

    TransformerConfig loaded_cfg{};
    TransformerWeights<CPU, float32_t> loaded;
    loadHFModel(dir, loaded_cfg, loaded);

    expectAllEqual(loaded.wcls, weights.token_embedding_table);

    std::filesystem::remove_all(dir);
}
