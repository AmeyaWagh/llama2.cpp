#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <llama2cpp/llama2.hpp>

#include "gtest/gtest.h"

#ifndef LLAMA2CPP_TOKENIZER_BIN
#define LLAMA2CPP_TOKENIZER_BIN "../tokenizer.bin"
#endif

namespace {

static constexpr int kVocabSize = 32000;  // matches tokenizer.bin / stories*.bin checkpoints

llama2cpp::Tokenizer &sharedTokenizer() {
    static llama2cpp::Tokenizer tokenizer(LLAMA2CPP_TOKENIZER_BIN, kVocabSize);
    return tokenizer;
}

std::vector<int> encode(llama2cpp::Tokenizer &tokenizer, const std::string &text, int8_t bos, int8_t eos) {
    using namespace llama2cpp;
    Shape shape = {text.length() + 3};
    Tensor<CPU, int32_t> tokens(shape);
    int n_tokens = 0;
    tokenizer.encode(text, bos, eos, tokens, n_tokens);
    std::vector<int> out(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        out[i] = tokens[i];
    }
    return out;
}

std::string decodeAll(llama2cpp::Tokenizer &tokenizer, const std::vector<int> &tokens) {
    std::string out;
    int prev = tokens.empty() ? 0 : tokens[0];
    for (size_t i = 1; i < tokens.size(); ++i) {
        out += tokenizer.decode(prev, tokens[i]);
        prev = tokens[i];
    }
    return out;
}

}  // namespace

TEST(Tokenizer, EncodesBosAndDummyPrefix) {
    auto &tokenizer = sharedTokenizer();
    auto tokens = encode(tokenizer, "hello", /*bos=*/1, /*eos=*/0);
    ASSERT_FALSE(tokens.empty());
    EXPECT_EQ(tokens.front(), 1);  // BOS
}

TEST(Tokenizer, EncodesEos) {
    auto &tokenizer = sharedTokenizer();
    auto tokens = encode(tokenizer, "hello", /*bos=*/0, /*eos=*/1);
    ASSERT_FALSE(tokens.empty());
    EXPECT_EQ(tokens.back(), 2);  // EOS
}

// Regression test: the BPE merge loop used to never fire (the pair-concatenation
// was accidentally left out), which meant every string encoded to one token per
// UTF-8 codepoint/byte instead of real multi-character BPE tokens. A short common
// word like "the" has a dedicated vocab entry, so it must merge down to a single
// token once BOS/dummy-prefix are accounted for.
TEST(Tokenizer, MergesCommonWordToFewerTokensThanBytes) {
    auto &tokenizer = sharedTokenizer();
    auto tokens = encode(tokenizer, " the", /*bos=*/0, /*eos=*/0);
    // " the" is 4 raw bytes; after BPE merging it collapses to a single token.
    EXPECT_LT(tokens.size(), 4u);
}

TEST(Tokenizer, EncodeDecodeRoundTripsPlainAsciiText) {
    auto &tokenizer = sharedTokenizer();
    const std::string text = "Once upon a time, there was a little girl named Lily.";
    auto tokens = encode(tokenizer, text, /*bos=*/1, /*eos=*/0);
    EXPECT_EQ(decodeAll(tokenizer, tokens), text);
}

namespace {

// Writes a small tokenizer.json of Llama 2's kind, and returns its directory.
std::string writeTokenizerJson(const std::string &merges, const std::string &steps) {
    std::string vocab = R"("<unk>": 0, "<s>": 1, "</s>": 2)";
    for (int b = 0; b < 256; ++b) {
        char entry[32];
        std::snprintf(entry, sizeof(entry), ", \"<0x%02X>\": %d", b, b + 3);
        vocab += entry;
    }
    int id = 259;
    for (const char *token : {"▁", "a", "b", "c", "ab", "bc", "▁ab", "abc"}) vocab += ", \"" + std::string(token) + "\": " + std::to_string(id++);

    const auto dir = std::filesystem::temp_directory_path() / ("llama2cpp_test_tokenizer_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "tokenizer.json") << R"({"added_tokens": [{"id": 1, "content": "<s>"}, {"id": 267, "content": "<pad>"}], )" << steps
                                          << R"(, "model": {"type": "BPE", "byte_fallback": true, "vocab": {)" << vocab << R"(}, "merges": [)" << merges
                                          << "]}}";
    return dir.string();
}

const std::string kOldSteps = R"("pre_tokenizer": null, "normalizer": {"type": "Sequence", "normalizers": [{"type": "Prepend", "prepend": "▁"}, )"
                              R"({"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]})";
const std::string kNewSteps = R"("normalizer": null, "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": false})";

}  // namespace

TEST(Tokenizer, ReadsBothLayoutsOfTokenizerJson) {
    for (const auto &[merges, steps] : {std::pair{std::string(R"("b c", "a b", "▁ ab", "a bc")"), kOldSteps},
                                        std::pair{std::string(R"(["b", "c"], ["a", "b"], ["▁", "ab"], ["a", "bc"])"), kNewSteps}}) {
        const std::string dir = writeTokenizerJson(merges, steps);
        const auto tokenizer = llama2cpp::Tokenizer::tryLoad(dir, 268);
        std::filesystem::remove_all(dir);
        ASSERT_NE(tokenizer, nullptr);
        // "b c" is merged before "a b", so "abc" is a + bc and not ab + c
        EXPECT_EQ(encode(*tokenizer, "ab abc", 1, 1), (std::vector<int>{1, 265, 259, 266, 2}));
        // characters that are not in the vocabulary become bytes, and typed special tokens are plain text
        EXPECT_EQ(encode(*tokenizer, "\n<s>", 0, 0), (std::vector<int>{259, '\n' + 3, '<' + 3, 's' + 3, '>' + 3}));
        const std::string text = "ab  abc\n\u00e9";
        EXPECT_EQ(decodeAll(*tokenizer, encode(*tokenizer, text, 1, 0)), text);
    }
}

TEST(Tokenizer, RejectsOtherTokenizerJson) {
    EXPECT_EQ(llama2cpp::Tokenizer::tryLoad("/nonexistent", 268), nullptr);
    EXPECT_EQ(llama2cpp::loadHFTokenizer("/nonexistent", 268), nullptr);
    std::string dir = writeTokenizerJson(R"("a b")", R"("normalizer": null, "pre_tokenizer": null)");
    EXPECT_EQ(llama2cpp::Tokenizer::tryLoad(dir, 268), nullptr);
    EXPECT_EXIT(llama2cpp::loadHFTokenizer(dir, 268), ::testing::ExitedWithCode(EXIT_FAILURE), "Pass the model's tokenizer.bin with -z");
    dir = writeTokenizerJson(R"("a b")", kOldSteps);
    EXPECT_EXIT(llama2cpp::Tokenizer::tryLoad(dir, 267), ::testing::ExitedWithCode(EXIT_FAILURE), "more tokens than the model");
    std::filesystem::remove_all(dir);
}
