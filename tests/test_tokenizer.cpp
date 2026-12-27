#include <llama2cpp/tokenizer.hpp>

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
