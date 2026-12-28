#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <llama2cpp/llama2.hpp>
#include <string>
#include <transformers-lite/core/init.hpp>
#include <vector>

#include "gtest/gtest.h"

using namespace llama2cpp;

namespace {

std::string makeTempDir(const std::string &name) {
    const std::string dir = (std::filesystem::temp_directory_path() / ("llama2cpp_test_" + name + "_" + std::to_string(getpid()))).string();
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

void writeFile(const std::string &path, const std::string &text) { std::ofstream(path, std::ios::binary) << text; }

const RopeConfig kRope{.theta = 500000, .scaling = RopeScaling{.factor = 32, .low_freq_factor = 1, .high_freq_factor = 4, .original_seq_len = 8192}};

void expectLlama3Rope(const RopeConfig &rope) {
    EXPECT_EQ(rope.theta, 500000);
    ASSERT_TRUE(rope.scaling.has_value());
    EXPECT_EQ(rope.scaling->factor, 32);
    EXPECT_EQ(rope.scaling->low_freq_factor, 1);
    EXPECT_EQ(rope.scaling->high_freq_factor, 4);
    EXPECT_EQ(rope.scaling->original_seq_len, 8192);
}

}  // namespace

TEST(JsonLite, DecodesUnicodeEscapes) { EXPECT_EQ(json::parse(R"("\u0041\u00e9\u4f60\ud83d\udc4d")").asString(), "A\303\251\344\275\240\360\237\221\215"); }

// The expected pieces are those of HuggingFace's `tokenizers` with the tokenizer.json of Llama 3.2.
TEST(Llama3Tokenizer, SplitsTextLikeHuggingFace) {
    const std::vector<std::pair<std::string, std::vector<std::string>>> cases = {
        {"I'll say: they'RE 12345 apples!!\012\012  ok  ",
         {"I", "'ll", " say", ":", " they", "'RE", " ", "123", "45", " apples", "!!\012\012", " ", " ok", "  "}},
        {"x\011\011y \012 z\302\240\343\200\200\303\251 e\314\201 \340\244\250\340\244\256\340\244\270\340\245\215\340\244\244\340\245\207",
         {"x", "\011", "\011y", " \012", " z", "\302\240", "\343\200\200\303\251", " e", "\314\201", " \340\244\250\340\244\256\340\244\270",
          "\340\245\215\340\244\244", "\340\245\207"}},
        {"\344\275\240\345\245\275\357\274\214\344\270\226\347\225\214 \360\237\221\215 \302\262\302\275 '\305\277  ",
         {"\344\275\240\345\245\275", "\357\274\214\344\270\226\347\225\214", " \360\237\221\215", " ", "\302\262\302\275", " '", "\305\277", "  "}},
    };
    for (const auto &[text, expected] : cases) {
        const auto pieces = llama3_detail::splitText(text);
        EXPECT_EQ(std::vector<std::string>(pieces.begin(), pieces.end()), expected);
    }
}

// Text that isn't valid UTF-8 must be kept, not crash or loop forever.
TEST(Llama3Tokenizer, KeepsInvalidUtf8) {
    const std::string text = "a\xFF\xC3 b\xF0\x9F";
    std::string joined;
    for (const auto piece : llama3_detail::splitText(text)) joined += piece;
    EXPECT_EQ(joined, text);
}

TEST(HFLoader, ReadsRopeSettingsInBothLayouts) {
    const std::string dir = makeTempDir("rope");
    const std::string sizes =
        R"({"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4, "vocab_size": 100, "rms_norm_eps": 1e-06, )";
    const std::string scaling =
        R"("rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192})";
    writeFile(dir + "/old.json", sizes + R"("rope_theta": 500000.0, "rope_scaling": {)" + scaling + "}");
    writeFile(dir + "/new.json", sizes + R"("rope_parameters": {"rope_theta": 500000.0, )" + scaling + "}");
    writeFile(dir + "/none.json", sizes + R"("rope_scaling": null})");
    writeFile(dir + "/yarn.json", sizes + R"("rope_scaling": {"rope_type": "yarn"}})");
    expectLlama3Rope(loadHFConfig(dir + "/old.json").rope);
    expectLlama3Rope(loadHFConfig(dir + "/new.json").rope);
    EXPECT_FLOAT_EQ(loadHFConfig(dir + "/old.json").norm_eps, 1e-6F);
    EXPECT_EQ(loadHFConfig(dir + "/none.json").rope.theta, 10000);
    EXPECT_FALSE(loadHFConfig(dir + "/none.json").rope.scaling.has_value());
    EXPECT_EXIT(loadHFConfig(dir + "/yarn.json"), ::testing::ExitedWithCode(EXIT_FAILURE), "unsupported rope_type 'yarn'");
    std::filesystem::remove_all(dir);
}

// A checkpoint split over two files gives the same model as a single file, and the exported settings are kept.
TEST(HFLoader, LoadsSplitCheckpointsAndLimitsContext) {
    const std::string dir = makeTempDir("split");
    manualSeed(7);
    const TransformerConfig config{
        .embed_dim = 16, .hidden_dim = 24, .num_layers = 2, .num_heads = 2, .num_kv_heads = 1, .vocab_size = 10, .seq_len = 64, .rope = kRope};
    const Transformer<CPU, float32_t> model(config);
    exportHF(dir, model);

    // Both parts are full copies, but the index uses each for half of the tensors only.
    std::filesystem::copy_file(dir + "/model.safetensors", dir + "/part1.safetensors");
    std::filesystem::rename(dir + "/model.safetensors", dir + "/part2.safetensors");
    std::ifstream file(dir + "/part1.safetensors", std::ios::binary);
    uint64_t size = 0;
    file.read(reinterpret_cast<char *>(&size), sizeof(size));
    std::string header(size, '\0');
    file.read(header.data(), static_cast<std::streamsize>(size));
    const json::Value root = json::parse(header);
    std::string map;
    int i = 0;
    for (const auto &[name, info] : root.asObject()) {
        if (name != "__metadata__") map += (map.empty() ? "\"" : ", \"") + name + "\": \"part" + (i++ % 2 == 0 ? "1" : "2") + ".safetensors\"";
    }
    writeFile(dir + "/model.safetensors.index.json", "{\"metadata\": {}, \"weight_map\": {" + map + "}}");

    const auto loaded = std::get<Transformer<CPU, float32_t>>(loadHFModel(dir, /*max_context=*/32));
    EXPECT_EQ(loaded.getConfig().seq_len, 32);
    expectLlama3Rope(loaded.getConfig().rope);
    const auto weights = loaded.stateDict();
    for (const auto &[name, weight] : model.stateDict()) {
        EXPECT_EQ(std::memcmp(weights.at(name).data(), weight.data(), weight.numBytes()), 0) << name;
    }

    std::filesystem::remove(dir + "/part2.safetensors");
    EXPECT_EXIT(loadHFModel(dir), ::testing::ExitedWithCode(EXIT_FAILURE), "part2.safetensors");
    std::filesystem::remove_all(dir);
}
