#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <llama2cpp/hf_loader.hpp>
#include <llama2cpp/json_lite.hpp>
#include <llama2cpp/utils.hpp>
#include <string>
#include <transformers-lite/core/init.hpp>

#include "gtest/gtest.h"

using namespace llama2cpp;

namespace {

// Weights are random, from the library's own initialization.
Transformer<CPU, float32_t> makeRandomModel(const TransformerConfig &cfg, unsigned seed) {
    manualSeed(seed);
    return Transformer<CPU, float32_t>(cfg);
}

void expectAllEqual(const TensorView<float32_t> &a, const TensorView<float32_t> &b, const std::string &name) {
    ASSERT_EQ(a.shape(), b.shape()) << name;
    for (size_t i = 0; i < a.numElements(); ++i) {
        ASSERT_EQ(a.data()[i], b.data()[i]) << name << " differs at index " << i;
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
    EXPECT_EQ(cfg.embed_dim, 288);
    EXPECT_EQ(cfg.hidden_dim, 768);
    EXPECT_EQ(cfg.num_layers, 6);
    EXPECT_EQ(cfg.num_heads, 6);
    EXPECT_EQ(cfg.num_kv_heads, 3);  // GQA: present and different from n_heads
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
    EXPECT_EQ(cfg.num_kv_heads, 4);  // falls back to n_heads => plain MHA
    EXPECT_EQ(cfg.seq_len, 2048);    // falls back to the documented default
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
    for (int num_kv_heads : {2, 1}) {  // plain multi-head and grouped-query attention
        const TransformerConfig cfg{
            .embed_dim = 16, .hidden_dim = 24, .num_layers = 2, .num_heads = 2, .num_kv_heads = num_kv_heads, .vocab_size = 10, .seq_len = 32};
        const auto model = makeRandomModel(cfg, /*seed=*/42);

        std::string dir = (std::filesystem::temp_directory_path() / "llama2cpp_hf_loader_roundtrip").string();
        std::filesystem::remove_all(dir);
        exportHF(dir, model);
        const auto loaded = loadHFModel(dir);

        EXPECT_EQ(loaded.getConfig().embed_dim, cfg.embed_dim);
        EXPECT_EQ(loaded.getConfig().hidden_dim, cfg.hidden_dim);
        EXPECT_EQ(loaded.getConfig().num_layers, cfg.num_layers);
        EXPECT_EQ(loaded.getConfig().num_heads, cfg.num_heads);
        EXPECT_EQ(loaded.getConfig().num_kv_heads, cfg.num_kv_heads);
        EXPECT_EQ(loaded.getConfig().vocab_size, cfg.vocab_size);

        const auto expected = model.stateDict();
        const auto actual = loaded.stateDict();
        for (const auto &[name, weight] : expected) expectAllEqual(actual.at(name), weight, name);

        std::filesystem::remove_all(dir);
    }
}

// lm_head.weight is absent from the checkpoint when tie_word_embeddings is
// true; loadHFModel() must fall back to the embedding table for wcls.
TEST(HFLoader, FallsBackToEmbeddingTableWhenLmHeadIsAbsent) {
    const TransformerConfig cfg{.embed_dim = 4, .hidden_dim = 8, .num_layers = 1, .num_heads = 2, .num_kv_heads = 2, .vocab_size = 5, .seq_len = 16};
    const auto model = makeRandomModel(cfg, /*seed=*/7);

    std::string dir = (std::filesystem::temp_directory_path() / "llama2cpp_hf_loader_tied").string();
    std::filesystem::remove_all(dir);
    exportHF(dir, model);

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

    const auto loaded = loadHFModel(dir);

    expectAllEqual(loaded.stateDict().at("output.weight"), model.stateDict().at("token_embedding_table.weight"), "output.weight");

    std::filesystem::remove_all(dir);
}
