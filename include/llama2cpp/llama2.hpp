#ifndef LLAMA2CPP_LLAMA2_HPP
#define LLAMA2CPP_LLAMA2_HPP
#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <transformers-lite/core/tensor.hpp>
#include <transformers-lite/core/types.hpp>
#include <transformers-lite/layers/transformer.hpp>
#include <variant>
#include <vector>

#include "hf_loader.hpp"
#include "llama3_tokenizer.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"
#include "utils.hpp"

namespace llama2cpp {
using namespace transformers_lite;

long time_in_ms() {
    // return time in milliseconds, for benchmarking the model speed
    struct timespec time;
    clock_gettime(CLOCK_REALTIME, &time);
    return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

void safe_printf(const std::string &piece) {
    // piece might be a raw byte token, and we only want to print printable chars or whitespace
    // because some of the other bytes can be various control codes, backspace, etc.
    if (piece.empty()) {
        return;
    }
    if (piece[0] == '\0') {
        return;
    }
    if (piece.size() == 1) {
        const auto byte_val = static_cast<unsigned char>(piece[0]);
        // bytes from 0x80 on are parts of a character that is split over several tokens, such as an emoji
        if (byte_val < 0x80 && !(isprint(byte_val) || isspace(byte_val))) {
            return;  // bad byte, don't print it
        }
    }
    std::cout << piece;
    std::cout << std::flush;
}

// Reads a line from stdin. Returns false, with an empty line, if there is no more input.
bool read_stdin(const char *guide, std::string &line) {
    std::cout << guide << std::flush;
    line.clear();
    return static_cast<bool>(std::getline(std::cin, line));
}

/**
 * @brief LLama2 app config.
 *
 */
// The tokenizer in a HuggingFace model directory, or nullptr if there is no tokenizer.json.
inline auto loadHFTokenizer(const std::string &hf_dir, int vocab_size) -> std::unique_ptr<TokenizerBase> {
    const auto path = std::filesystem::path(hf_dir) / "tokenizer.json";
    if (!std::filesystem::exists(path)) return nullptr;
    if (auto tokenizer = Tokenizer::tryLoad(hf_dir, vocab_size)) return tokenizer;
    if (auto tokenizer = Llama3Tokenizer::tryLoad(hf_dir)) return tokenizer;
    std::cerr << path.string() << " is not a Llama 2 or Llama 3 tokenizer. Pass the model's tokenizer.bin with -z instead\n";
    std::exit(EXIT_FAILURE);
}

struct Llama2Config {
    // default parameters
    std::string checkpoint_path = "";       // e.g. out/model.bin, or a HF checkpoint dir if checkpoint_format == "hf"
    std::string checkpoint_format = "bin";  // "bin" (llama2.c .bin file) or "hf" (config.json + model.safetensors dir)
    std::string tokenizer_path = "";        // default: the tokenizer.json in checkpoint_path, if there is one, or ../tokenizer.bin
    float32_t temperature = 1.0f;           // 0.0 = greedy deterministic. 1.0 = original. don't set higher
    float32_t topp = 0.9f;                  // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
    int32_t steps = 256;                    // number of steps to run for
    unsigned long long rng_seed = 0;        // seed rng with time by default
    int32_t max_context = 4096;             // limit of the context length for HF checkpoints
};

/**
 * @brief Llama2 App.
 *
 */
class Llama2 {
   public:
    Llama2(const Llama2Config &config)
        : m_config(config),
          m_model(config.checkpoint_format == "hf" ? loadHFModel(config.checkpoint_path, config.max_context)
                                                   : AnyTransformer(loadModel(config.checkpoint_path))) {
        const TransformerConfig &t_config = std::visit([](const auto &model) -> const TransformerConfig & { return model.getConfig(); }, m_model);
        if (m_config.steps == 0 || m_config.steps > t_config.seq_len) m_config.steps = t_config.seq_len;  // override to ~max length
        if (config.checkpoint_format == "hf" && config.tokenizer_path.empty()) {
            m_tokenizer = loadHFTokenizer(config.checkpoint_path, t_config.vocab_size);
        }
        if (!m_tokenizer) {
            m_tokenizer = std::make_unique<Tokenizer>(config.tokenizer_path.empty() ? "../tokenizer.bin" : config.tokenizer_path, t_config.vocab_size);
        }
        m_sampler = std::make_unique<Sampler>(t_config.vocab_size, m_config.temperature, m_config.topp, m_config.rng_seed);
    }

    ~Llama2() {}

    void generate(const std::string &prompt) {
        // encode the (string) prompt into tokens sequence
        int num_prompt_tokens = 0;

        Shape shape = {prompt.length() + 3};
        Tensor<CPU, int32_t> prompt_tokens(shape);
        m_tokenizer->encode(prompt, 1, 0, prompt_tokens, num_prompt_tokens);

        if (num_prompt_tokens < 1) {
            std::cerr << "something is wrong, expected at least 1 prompt token" << std::endl;
            exit(EXIT_FAILURE);
        }

        // echo the prompt
        int pos = std::min(num_prompt_tokens, m_config.steps);  // position in the sequence
        for (int i = 1; i < pos; ++i) {
            safe_printf(m_tokenizer->decode(prompt_tokens[i - 1], prompt_tokens[i]));
        }

        // process the whole prompt at once, then generate one token at a time
        // (if the prompt has more tokens than steps, only echo it that far)
        int token = prompt_tokens[pos - 1];
        int next = pos < num_prompt_tokens ? prompt_tokens[pos] : forwardAndSample(prompt_tokens.data(), pos, 0);
        const int prompt_end = pos;
        const long start = time_in_ms();  // the timer covers generation only, not the prompt
        while (!m_tokenizer->endsText(next)) {
            // print the token as string, decode it with the Tokenizer object
            auto piece = m_tokenizer->decode(token, next);
            safe_printf(piece);  // same as printf("%s", piece), but skips "unsafe" bytes
            token = next;
            if (pos >= m_config.steps) {
                break;
            }
            next = forwardAndSample(&token, 1, pos);
            pos++;
        }
        std::cout << std::endl;

        // report achieved tok/s
        if (pos > prompt_end) {
            long end = time_in_ms();
            float64_t token_rate = (pos - prompt_end) / static_cast<float64_t>(end - start) * 1000;
            std::cout << "acheived tok/s:" << token_rate << std::endl;
        }
    }

    void chat(const std::string &cli_user_prompt, const std::string &cli_system_prompt) {
        // I manually inspected the tokens for a few chat conversations compared to
        // python reference and that seemed ok, but this was not thoroughly tested and
        // is not safely implemented, it's more a proof of concept atm.

        // start the main loop
        int8_t user_turn = 1;  // user starts
        int next;              // will store the next token in the sequence
        int token;             // stores the current token to feed into the transformer
        int prev_token;
        int pos = 0;  // position in the sequence
        while (pos < m_config.steps) {
            // when it is the user's turn to contribute tokens to the dialog...
            if (user_turn) {
                std::string system_prompt = cli_system_prompt;
                std::string user_prompt = cli_user_prompt;
                const bool first = pos == 0;
                // the first turn can also have a system prompt
                if (first && system_prompt.empty()) {
                    read_stdin("Enter system prompt (optional): ", system_prompt);
                }
                if (!first || user_prompt.empty()) {
                    if (!read_stdin("User: ", user_prompt)) {
                        break;  // end of input, e.g. Ctrl+D
                    }
                }
                // encode the prompts in the model's chat format
                std::vector<int> prompt_tokens = m_tokenizer->encodeChatTurn(system_prompt, user_prompt, first);
                const int num_prompt_tokens = static_cast<int>(prompt_tokens.size());
                user_turn = 0;
                std::cout << "Assistant: ";

                // process the whole prompt at once, as far as it fits
                const int num_tokens = std::min(num_prompt_tokens, m_config.steps - pos);
                next = forwardAndSample(prompt_tokens.data(), num_tokens, pos);
                pos += num_tokens;
                if (num_tokens < num_prompt_tokens) {
                    break;  // no room left for a reply
                }
                token = prompt_tokens[num_tokens - 1];
            } else {
                // otherwise use the next token sampled from previous turn
                token = next;
                next = forwardAndSample(&token, 1, pos);
                pos++;
                // what the model predicts after the end of its turn is not part of the reply
                if (m_tokenizer->endsTurn(token)) {
                    user_turn = 1;
                    continue;
                }
            }

            if (!m_tokenizer->endsTurn(next)) {
                // the Assistant is responding, so print its output
                auto piece = m_tokenizer->decode(token, next);
                safe_printf(piece);  // same as printf("%s", piece), but skips "unsafe" bytes
            }
            if (m_tokenizer->endsTurn(next)) {
                std::cout << std::endl;
            }
        }
        std::cout << std::endl;
    }

   private:
    // Runs the model on the next `count` tokens of the sequence, starting at position `pos`,
    // and samples the token that follows them.
    int forwardAndSample(int *tokens, int count, int pos) {
        const TensorView<int> input(tokens, Shape(count));
        auto &logits = std::visit([&](auto &model) -> Tensor<CPU, float32_t> & { return model.forward(input, pos); }, m_model);  // (count, vocab_size)
        Tensor<CPU, float32_t> last(logits.slice(static_cast<size_t>(count - 1)));                                               // borrows the last row
        return m_sampler->sample(last);
    }

    Llama2Config m_config;
    AnyTransformer m_model;
    std::unique_ptr<TokenizerBase> m_tokenizer;
    Sampler::ptr m_sampler;
};

}  // namespace llama2cpp
#endif