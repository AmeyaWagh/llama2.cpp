#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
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
    return dir;
}

}  // namespace

// generate() processes the whole prompt in one forward pass. Its greedy output
// must be the same as feeding the prompt one token at a time.
TEST(Llama2, GenerateMatchesOneTokenAtATime) {
    const std::string dir = makeTempDir("generate");
    const TransformerConfig cfg{.embed_dim = 16, .hidden_dim = 32, .num_layers = 2, .num_heads = 4, .num_kv_heads = 2, .vocab_size = 32000, .seq_len = 64};
    manualSeed(3);
    Transformer<CPU, float32_t> model(cfg);
    exportHF(dir, model);

    const std::string prompt = "Once upon a time";
    Tokenizer tokenizer(LLAMA2CPP_TOKENIZER_BIN, cfg.vocab_size);
    Tensor<CPU, int> prompt_tokens(Shape(prompt.size() + 3));
    int num_prompt_tokens = 0;
    tokenizer.encode(prompt, 1, 0, prompt_tokens, num_prompt_tokens);
    ASSERT_GT(num_prompt_tokens, 3);

    // longer than the prompt, exactly the prompt, shorter than the prompt, only BOS
    for (int steps : {40, num_prompt_tokens, 3, 1}) {
        ::testing::internal::CaptureStdout();
        int token = 1;
        for (int pos = 0; pos < steps; ++pos) {
            const auto &logits = model.forward(token, pos);
            const int sampled = static_cast<int>(std::max_element(logits.data(), logits.data() + logits.size()) - logits.data());
            const int next = pos + 1 < num_prompt_tokens ? prompt_tokens[pos + 1] : sampled;
            if (next == 1) break;
            safe_printf(tokenizer.decode(token, next));
            token = next;
        }
        const std::string expected = ::testing::internal::GetCapturedStdout();

        Llama2Config config;
        config.checkpoint_path = dir;
        config.checkpoint_format = "hf";
        config.tokenizer_path = LLAMA2CPP_TOKENIZER_BIN;
        config.temperature = 0.0f;
        config.steps = steps;
        Llama2 llama2(config);
        ::testing::internal::CaptureStdout();
        llama2.generate(prompt);
        const std::string output = ::testing::internal::GetCapturedStdout();
        EXPECT_EQ(output.substr(0, output.find("\nacheived tok/s")), steps == 40 ? expected : expected + "\n") << "steps = " << steps;
    }
    std::filesystem::remove_all(dir);
}

// Chat must not print what the model predicts after it ended its turn (usually
// BOS, "<s>"), and must stop at the end of the input.
TEST(Llama2, ChatEndsTurnsCleanlyAndStopsAtEndOfInput) {
    const std::string dir = makeTempDir("chat");
    const TransformerConfig cfg{.embed_dim = 16, .hidden_dim = 32, .num_layers = 1, .num_heads = 4, .num_kv_heads = 4, .vocab_size = 32000, .seq_len = 128};
    Transformer<CPU, float32_t> model(cfg);
    // Make a model that predicts EOS (=2) after every token, except BOS (=1) after EOS: the
    // layers add nothing, and all embeddings are ones, except EOS, which is minus ones.
    const auto weights = model.stateDict();
    auto fill = [](TensorView<float32_t> view, float32_t value) { std::fill_n(view.data(), view.numElements(), value); };
    fill(weights.at("layers.0.attention.wo.weight"), 0.0f);
    fill(weights.at("layers.0.feedforward.w2.weight"), 0.0f);
    fill(weights.at("token_embedding_table.weight"), 1.0f);
    fill(weights.at("token_embedding_table.weight").slice(2), -1.0f);
    fill(weights.at("output.weight"), 0.0f);
    fill(weights.at("output.weight").slice(2), 1.0f);
    fill(weights.at("output.weight").slice(1), -1.0f);
    exportHF(dir, model);

    Llama2Config config;
    config.checkpoint_path = dir;
    config.checkpoint_format = "hf";
    config.tokenizer_path = LLAMA2CPP_TOKENIZER_BIN;
    config.temperature = 0.0f;
    config.steps = 128;
    Llama2 llama2(config);

    ASSERT_NE(std::freopen("/dev/null", "r", stdin), nullptr);
    ::testing::internal::CaptureStdout();
    llama2.chat("hi", "be nice");
    EXPECT_EQ(::testing::internal::GetCapturedStdout(), "Assistant: \nUser: \n");

    std::filesystem::remove_all(dir);
}
