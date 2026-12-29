#ifndef LLAMA2CPP_TOKENIZER_HPP
#define LLAMA2CPP_TOKENIZER_HPP
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <transformers-lite/core/tensor.hpp>
#include <transformers-lite/core/types.hpp>
#include <utility>
#include <vector>

#include "json_lite.hpp"

// ----------------------------------------------------------------------------
// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

namespace llama2cpp {
using namespace transformers_lite;
static constexpr const size_t BYTE_STR_SIZE = 512;
static constexpr const int TOKEN_NOT_FOUND = -1;

namespace tokenizer_detail {

inline std::string readFile(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "Couldn't open " << path << '\n';
        std::exit(EXIT_FAILURE);
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// The two tokens of an entry of "merges" in a tokenizer.json, which is either ["a", "b"] or "a b".
inline std::pair<std::string, std::string> mergePair(const json::Value &merge) {
    if (merge.isArray()) return {merge[0].asString(), merge[1].asString()};
    const std::string &both = merge.asString();
    const size_t space = both.find(' ');
    return {both.substr(0, space), both.substr(space + 1)};
}

}  // namespace tokenizer_detail

struct TokenIndex {
    std::string str;
    int32_t id;
};

bool operator<(const TokenIndex &a, const TokenIndex &b) { return a.str < b.str; }

int str_lookup(const std::string &str, TokenIndex *sorted_vocab, int vocab_size) {
    // efficiently find the perfect match for str in vocab, return its index or -1 if not found
    TokenIndex tok = {.str = str};  // acts as the key to search for
    auto it = std::lower_bound(sorted_vocab, sorted_vocab + vocab_size, tok);

    // If we didn't reach the end and the string matches
    if (it != (sorted_vocab + vocab_size) && it->str == str) {
        return it->id;
    }

    return TOKEN_NOT_FOUND;
}

class Vocabulary {
   public:
    using word_t = std::vector<char>;

    Vocabulary() : m_vocab(), m_sorted_vocab(), vocab_size(0) {}

    auto getPiece(const int token) -> char * { return m_vocab[token].data(); }

    auto query(const std::string &query_str) -> int { return str_lookup(query_str, m_sorted_vocab.data(), vocab_size); }

    bool isInitialized() { return !m_sorted_vocab.empty(); }

    void initialize() {
        m_sorted_vocab.resize(vocab_size);

        for (int i = 0; i < vocab_size; i++) {
            m_sorted_vocab.at(i).str = std::string(m_vocab[i].data());
            m_sorted_vocab.at(i).id = i;
        }
        std::sort(m_sorted_vocab.begin(), m_sorted_vocab.end());
    }

    void addVocab(const int index, const word_t &word) { m_vocab.at(index) = word; }

    void resize(const size_t size) {
        m_vocab.resize(size);
        vocab_size = size;
    }

    auto size() const -> const size_t { return m_vocab.size(); }

   private:
    std::vector<std::vector<char>> m_vocab;
    std::vector<TokenIndex> m_sorted_vocab;
    int vocab_size;
};

class TokenizerBase {
   public:
    TokenizerBase() = default;
    virtual ~TokenizerBase() = default;
    virtual void encode(std::string text, const int8_t bos, const int8_t eos, Tensor<CPU, int> &tokens, int &n_tokens) = 0;
    virtual auto decode(int prev_token, int token) -> std::string = 0;

    // Whether generating text, or the assistant's turn in a chat, ends at this token.
    [[nodiscard]] virtual bool endsText(int token) const = 0;
    [[nodiscard]] virtual bool endsTurn(int token) const = 0;

    // The tokens of a user's message in the format of the model's chat mode, up to where the assistant's
    // reply starts. `system` is only used in the first turn, and may be empty.
    virtual auto encodeChatTurn(const std::string &system, const std::string &user, bool first) -> std::vector<int> = 0;
};

/**
 * @brief Tokenize prompt
 *
 * @TODO: rewrite a generic tokenizer using tensors.
 * TokenizerBase -> SentencePieceTokenier.
 * https://github.com/google/sentencepiece
 *
 */
class Tokenizer : public TokenizerBase {
   public:
    using ptr = std::unique_ptr<Tokenizer>;

    Tokenizer(const std::string &tokenizer_path, int vocab_size_) : TokenizerBase() { loadTokenizer(tokenizer_path, vocab_size_); }

    // Reads the vocabulary from the tokenizer.json in a HuggingFace model directory, instead of from a tokenizer.bin.
    // Returns nullptr if there is no tokenizer.json, or one of another kind than Llama 2's.
    static auto tryLoad(const std::string &hf_dir, int vocab_size) -> std::unique_ptr<Tokenizer> {
        const std::filesystem::path path = std::filesystem::path(hf_dir) / "tokenizer.json";
        if (!std::filesystem::exists(path)) return nullptr;
        const json::Value root = json::parse(tokenizer_detail::readFile(path.string()));
        if (!isLlama2(root)) return nullptr;
        return std::unique_ptr<Tokenizer>(new Tokenizer(root, path.string(), vocab_size));
    }

    void loadTokenizer(const std::string &tokenizer_path, int vocab_size_) {
        // i should have written the vocab_size into the tokenizer file... sigh

        resize(vocab_size_);
        // read in the file
        std::ifstream file(tokenizer_path, std::ios::binary);
        if (!file) {
            std::cerr << "Error loading file:" << tokenizer_path << std::endl;
            exit(EXIT_FAILURE);
        }
        file.read(reinterpret_cast<char *>(&max_token_length), sizeof(int));
        int len = 0;
        for (int i = 0; i < vocab_size_; i++) {
            file.read(reinterpret_cast<char *>(&vocab_scores[i]), sizeof(float));
            file.read(reinterpret_cast<char *>(&len), sizeof(int));
            Vocabulary::word_t word(len + 1);
            file.read(word.data(), len);
            word[len] = '\0';
            m_vocabulary.addVocab(i, word);
        }
        if (!file) {
            std::cerr << "tokenizer " << tokenizer_path << " has fewer tokens than the model (" << vocab_size_ << "), so it belongs to another model"
                      << std::endl;
            exit(EXIT_FAILURE);
        }
        file.close();
    }

    ~Tokenizer() {}

    // the BOS (=1) token delimits sequences, EOS (=2) ends the Assistant turn
    [[nodiscard]] bool endsText(int token) const override { return token == 1; }
    [[nodiscard]] bool endsTurn(int token) const override { return token == 2; }

    auto encodeChatTurn(const std::string &system, const std::string &user, bool first) -> std::vector<int> override {
        // render user/system prompts into the Llama 2 Chat schema
        const std::string system_part = first && !system.empty() ? "<<SYS>>\n" + system + "\n<</SYS>>\n\n" : "";
        const std::string rendered = "[INST] " + system_part + user + " [/INST]";
        Tensor<CPU, int> tokens(Shape(rendered.length() + 3));
        int n_tokens = 0;
        encode(rendered, 1, 0, tokens, n_tokens);
        return {tokens.data(), tokens.data() + n_tokens};
    }

    void encode(std::string text, const int8_t bos, const int8_t eos, Tensor<CPU, int> &tokens, int &n_tokens) override {
        // encode the string text (input) into an upper-bound preallocated tokens[] array
        // bos != 0 means prepend the BOS token (=1), eos != 0 means append the EOS token (=2)

        if (!m_vocabulary.isInitialized()) {
            m_vocabulary.initialize();
        }

        // create a temporary buffer that will store merge candidates of always two consecutive tokens
        // *2 for concat, +1 for null terminator +2 for UTF8 (in case max_token_length is 1)
        std::string str_buffer;
        str_buffer.resize(max_token_length * 2 + 1 + 2);
        size_t str_len = 0;

        // start at 0 tokens
        n_tokens = 0;

        // add optional BOS (=1) token, if desired
        if (bos) {
            tokens[(n_tokens)++] = 1;
        }

        // add_dummy_prefix is true by default
        // so prepend a dummy prefix token to the input string, but only if text != ""
        // TODO: pretty sure this isn't correct in the general case but I don't have the
        // energy to read more of the sentencepiece code to figure out what it's doing
        if (text[0] != '\0') {
            int dummy_prefix = m_vocabulary.query(" ");
            tokens[(n_tokens)++] = dummy_prefix;
        }

        // Okay UTF-8 time. This will get messy. Here is the reference from Wikipedia:
        // Code point ↔ UTF-8 conversion
        // First code point	Last code point	Byte 1	Byte 2	Byte 3	Byte 4
        // U+0000	U+007F	    0xxxxxxx
        // U+0080	U+07FF	    110xxxxx	10xxxxxx
        // U+0800	U+FFFF	    1110xxxx	10xxxxxx	10xxxxxx
        // U+10000	U+10FFFF    11110xxx	10xxxxxx	10xxxxxx	10xxxxxx

        // process the raw (UTF-8) byte sequence of the input string
        for (auto c = text.begin(); c != text.end(); ++c) {
            // reset buffer if the current byte is ASCII or a leading byte
            // 0xC0 is 11000000, so (*c & 0xC0) keeps the first 2 bits and zeros the rest
            // 0x80 is 10000000
            // in UTF-8, all continuation bytes start with "10" in first two bits
            // so in English this is: "if this byte is not a continuation byte"
            if ((*c & 0xC0) != 0x80) {
                // this byte must be either a leading byte (11...) or an ASCII char (0x...)
                // => reset our location, as we're starting a new UTF-8 codepoint
                str_len = 0;
            }

            // append the current byte to the buffer
            str_buffer[str_len++] = *c;  // ++ is post-increment, incremented after this line
            str_buffer[str_len] = '\0';

            // while the next character is a continuation byte, continue appending
            // but if there are too many of them, just stop to avoid overruning str_buffer size.
            if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) {
                continue;
            }

            // ok c+1 is not a continuation byte, so we've read in a full codepoint
            // str_buffer is a fixed-size scratch buffer (sized for the worst-case merge
            // candidate), so only the first str_len bytes are the actual codepoint here.
            int id = m_vocabulary.query(str_buffer.substr(0, str_len));

            if (id != TOKEN_NOT_FOUND) {
                // we found this codepoint in vocab, add it as a token
                tokens[(n_tokens)++] = id;
            } else {
                // byte_fallback encoding: just encode each byte as a token
                // +3 is here because the first 3 vocab elements are <unk>, <s>, </s>
                // so the individual bytes only start at index 3
                for (int i = 0; i < str_len; i++) {
                    tokens[(n_tokens)++] = static_cast<unsigned char>(str_buffer[i]) + 3;
                }
            }
            str_len = 0;  // protect against a sequence of stray UTF8 continuation bytes
        }

        // merge the best consecutive pair each iteration, according the scores in vocab_scores
        while (true) {
            float best_score = -1e10;
            int best_id = -1;
            int best_idx = -1;

            for (int i = 0; i < (n_tokens - 1); i++) {
                // check if we can merge the pair (tokens[i], tokens[i+1])
                str_buffer = m_vocabulary.getPiece(tokens[i]);
                str_buffer += m_vocabulary.getPiece(tokens[i + 1]);
                int id = m_vocabulary.query(str_buffer);
                if (id != -1 && vocab_scores[id] > best_score) {
                    // this merge pair exists in vocab! record its score and position
                    best_score = vocab_scores[id];
                    best_id = id;
                    best_idx = i;
                }
            }

            if (best_idx == -1) {
                break;  // we couldn't find any more pairs to merge, so we're done
            }

            // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
            tokens[best_idx] = best_id;
            // delete token at position best_idx+1, shift the entire sequence back 1
            for (int i = best_idx + 1; i < (n_tokens - 1); i++) {
                tokens[i] = tokens[i + 1];
            }
            (n_tokens)--;  // token length decreased
        }

        // add optional EOS (=2) token, if desired
        if (eos) {
            tokens[(n_tokens)++] = 2;
        }
    }

    auto decode(int prev_token, int token) -> std::string override {
        char *piece = m_vocabulary.getPiece(token);
        // following BOS (1) token, sentencepiece decoder strips any leading whitespace (see PR #89)
        if (prev_token == 1 && piece[0] == ' ') {
            piece++;
        }
        // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
        // parse this and convert and return the actual byte
        unsigned char byte_val;
        if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
            piece = (char *)byte_pieces + byte_val * 2;
        }
        return std::string(piece);
    }

   private:
    Tokenizer(const json::Value &root, const std::string &path, int vocab_size) : TokenizerBase() {
        resize(vocab_size);
        for (int i = 0; i < vocab_size; i++) {
            vocab_scores[i] = -std::numeric_limits<float32_t>::infinity();  // never the result of a merge
            m_vocabulary.addVocab(i, {'\0'});
        }

        const json::Value &model = root["model"];
        const json::Value &vocab = model["vocab"];
        max_token_length = 0;
        const auto addPiece = [&](const std::string &token, int64_t id) {
            if (id < 0 || id >= vocab_size) {
                std::cerr << path << " has more tokens than the model (" << vocab_size << "), so it belongs to another model" << std::endl;
                exit(EXIT_FAILURE);
            }
            // tokenizer.bin has line breaks around <s> and </s>, so do the same here
            const std::string piece = id == 1 || id == 2 ? "\n" + token + "\n" : withSpaces(token);
            Vocabulary::word_t word(piece.begin(), piece.end());
            word.push_back('\0');
            m_vocabulary.addVocab(static_cast<int>(id), word);
            max_token_length = std::max(max_token_length, static_cast<unsigned int>(piece.size()));
        };
        for (const auto &[token, id] : vocab.asObject()) addPiece(token, id.asInt());
        for (const auto &token : root["added_tokens"].asArray()) addPiece(token["content"].asString(), token["id"].asInt());

        // Merges are listed from first to last. encode() merges the pair whose result has the highest score.
        const auto &merges = model["merges"].asArray();
        for (size_t rank = 0; rank < merges.size(); ++rank) {
            const auto [left, right] = tokenizer_detail::mergePair(merges[rank]);
            float32_t &score = vocab_scores[static_cast<int>(vocab[left + right].asInt())];
            score = std::max(score, -static_cast<float32_t>(rank));
        }
    }

    // encode() and decode() rely on all of this.
    static bool isLlama2(const json::Value &root) {
        const json::Value &model = root["model"];
        if (!model.contains("type") || model["type"].asString() != "BPE") return false;
        if (!model.contains("byte_fallback") || !model["byte_fallback"].isBool() || !model["byte_fallback"].asBool()) return false;

        const json::Value &vocab = model["vocab"];
        const auto hasId = [&](const char *token, int64_t id) { return vocab.contains(token) && vocab[token].asInt() == id; };
        if (!hasId("<s>", 1) || !hasId("</s>", 2) || !hasId("<0x00>", 3) || !hasId("<0xFF>", 258) || !vocab.contains(kSpace)) return false;

        // One space is added before the text, and spaces are written as kSpace. transformers 5 does this in the pre-tokenizer.
        const json::Value &normalizer = root["normalizer"];
        const json::Value &pre = root["pre_tokenizer"];
        if (normalizer.isNull()) {
            return pre.contains("type") && pre["type"].asString() == "Metaspace" && pre["replacement"].asString() == kSpace && pre.contains("split") &&
                   !pre["split"].asBool() && pre.contains("prepend_scheme") && pre["prepend_scheme"].asString() != "never";
        }
        if (!pre.isNull() || !normalizer.contains("normalizers")) return false;
        const auto &steps = normalizer["normalizers"].asArray();
        return steps.size() == 2 && steps[0]["type"].asString() == "Prepend" && steps[0]["prepend"].asString() == kSpace &&
               steps[1]["type"].asString() == "Replace" && steps[1]["pattern"].contains("String") && steps[1]["pattern"]["String"].asString() == " " &&
               steps[1]["content"].asString() == kSpace;
    }

    static std::string withSpaces(std::string token) {
        for (size_t at = 0; (at = token.find(kSpace, at)) != std::string::npos; ++at) token.replace(at, std::strlen(kSpace), " ");
        return token;
    }

    void resize(int vocab_size) {
        m_vocabulary.resize(vocab_size);
        vocab_scores.reShape(Shape{static_cast<size_t>(vocab_size)});
        for (int i = 0; i < 256; i++) {
            byte_pieces[i * 2] = static_cast<unsigned char>(i);
            byte_pieces[i * 2 + 1] = '\0';
        }
    }

    static constexpr const char *kSpace = "\xE2\x96\x81";  // U+2581, which stands for a space in tokenizer.json

    Tensor<CPU, float32_t> vocab_scores;
    Vocabulary m_vocabulary;
    unsigned int max_token_length;
    unsigned char byte_pieces[BYTE_STR_SIZE];  // stores all single-byte strings
};

}  // namespace llama2cpp
#endif