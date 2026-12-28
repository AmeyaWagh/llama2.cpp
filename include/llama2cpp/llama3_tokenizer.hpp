#ifndef LLAMA2CPP_LLAMA3_TOKENIZER_HPP
#define LLAMA2CPP_LLAMA3_TOKENIZER_HPP
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json_lite.hpp"
#include "tokenizer.hpp"
#include "unicode_tables.hpp"

// ----------------------------------------------------------------------------
// The byte-level BPE tokenizer of Llama 3, read from a HuggingFace tokenizer.json

namespace llama2cpp {

namespace llama3_detail {

// The pattern that text is split by before BPE. splitText() implements exactly this one.
inline constexpr const char *kSplitPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

enum class CharType : uint8_t { kLetter, kNumber, kNewline, kSpace, kOther };  // kSpace: except \r and \n

template <size_t N>
bool inRanges(const CodePointRange (&ranges)[N], uint32_t c) {
    const auto *it = std::upper_bound(std::begin(ranges), std::end(ranges), c, [](uint32_t value, const CodePointRange &range) { return value < range.first; });
    return it != std::begin(ranges) && c <= std::prev(it)->last;
}

inline CharType charType(uint32_t c) {
    if (c == '\r' || c == '\n') return CharType::kNewline;
    if (inRanges(kLetters, c)) return CharType::kLetter;
    if (inRanges(kNumbers, c)) return CharType::kNumber;
    if (inRanges(kSpaces, c)) return CharType::kSpace;
    return CharType::kOther;
}

struct Char {
    uint32_t code;
    size_t begin;  // in bytes
    CharType type;
};

// Decodes UTF-8. A byte that isn't valid UTF-8 becomes a character of its own.
inline std::vector<Char> decodeUtf8(std::string_view text) {
    std::vector<Char> chars;
    chars.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        const auto lead = static_cast<unsigned char>(text[i]);
        const size_t length = lead < 0x80 ? 1 : lead >= 0xF0 && lead < 0xF8 ? 4 : lead >= 0xE0 && lead < 0xF0 ? 3 : lead >= 0xC0 && lead < 0xE0 ? 2 : 0;
        uint32_t code = length <= 1 ? lead : lead & (0x7Fu >> length);
        bool valid = length > 0 && i + length <= text.size();
        for (size_t k = 1; valid && k < length; ++k) {
            const auto next = static_cast<unsigned char>(text[i + k]);
            valid = (next & 0xC0) == 0x80;
            code = (code << 6) | (next & 0x3F);
        }
        if (valid) {
            chars.push_back({code, i, charType(code)});
            i += length;
        } else {
            chars.push_back({0xFFFD, i, CharType::kOther});
            i += 1;
        }
    }
    return chars;
}

// Number of characters of the contraction ('s, 't, 're, 've, 'm, 'll or 'd) at `i`, or 0.
inline size_t contractionLength(const std::vector<Char> &chars, size_t i) {
    const auto lower = [&](size_t k) -> uint32_t {
        if (k >= chars.size()) return 0;
        const uint32_t c = chars[k].code;
        if (c == 0x17F) return 's';  // the long s is the same letter if case is ignored
        return c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c;
    };
    if (chars[i].code != '\'') return 0;
    const uint32_t a = lower(i + 1);
    const uint32_t b = lower(i + 2);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    return 0;
}

// Splits text like kSplitPattern. std::regex can't do that, because it has no Unicode classes.
inline std::vector<std::string_view> splitText(std::string_view text) {
    const std::vector<Char> chars = decodeUtf8(text);
    const size_t n = chars.size();
    const auto is = [&](size_t i, CharType type) { return i < n && chars[i].type == type; };
    const auto isSpace = [&](size_t i) { return is(i, CharType::kSpace) || is(i, CharType::kNewline); };

    std::vector<std::string_view> pieces;
    for (size_t i = 0; i < n;) {
        size_t end = i + contractionLength(chars, i);
        if (end == i) {
            // [^\r\n\p{L}\p{N}]?\p{L}+
            const bool prefix = is(i, CharType::kSpace) || is(i, CharType::kOther);
            if (is(i + (prefix ? 1 : 0), CharType::kLetter)) {
                end = i + 1;
                while (is(end, CharType::kLetter)) ++end;
            }
        }
        if (end == i) {
            // \p{N}{1,3}
            while (end < i + 3 && is(end, CharType::kNumber)) ++end;
        }
        if (end == i) {
            //  ?[^\s\p{L}\p{N}]+[\r\n]*
            const size_t start = i + (chars[i].code == ' ' ? 1 : 0);
            if (is(start, CharType::kOther)) {
                end = start;
                while (is(end, CharType::kOther)) ++end;
                while (is(end, CharType::kNewline)) ++end;
            }
        }
        if (end == i) {
            size_t run = i;           // end of the whitespace
            size_t last_newline = i;  // after the last newline in it
            for (; isSpace(run); ++run) {
                if (chars[run].type == CharType::kNewline) last_newline = run + 1;
            }
            if (last_newline > i) {
                end = last_newline;  // \s*[\r\n]+
            } else if (run < n && run - i > 1) {
                end = run - 1;  // \s+(?!\S): leaves one for the next word
            } else {
                end = run;  // \s+
            }
        }
        const size_t begin_byte = chars[i].begin;
        const size_t end_byte = end < n ? chars[end].begin : text.size();
        pieces.push_back(text.substr(begin_byte, end_byte - begin_byte));
        i = end;
    }
    return pieces;
}

inline std::string readFile(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "Couldn't open " << path << '\n';
        std::exit(EXIT_FAILURE);
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// tokenizer.json writes each byte as a printable character (GPT-2's mapping). Turns that back into bytes.
inline std::string toBytes(const std::string &token) {
    static const std::array<int, 0x144> byte_of = [] {
        std::array<int, 0x144> table{};
        table.fill(-1);
        int next = 0x100;
        for (int b = 0; b < 256; ++b) {
            const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            table[static_cast<size_t>(printable ? b : next++)] = b;
        }
        return table;
    }();
    std::string bytes;
    for (const Char &c : decodeUtf8(token)) {
        if (c.code >= byte_of.size() || byte_of[c.code] < 0) {
            std::cerr << "tokenizer.json: unexpected character in token " << token << '\n';
            std::exit(EXIT_FAILURE);
        }
        bytes += static_cast<char>(byte_of[c.code]);
    }
    return bytes;
}

}  // namespace llama3_detail

class Llama3Tokenizer : public TokenizerBase {
   public:
    // Reads tokenizer.json, and the settings next to it, from a HuggingFace model directory.
    // Returns nullptr if there is no tokenizer.json, or one of another kind than Llama 3's.
    static auto tryLoad(const std::string &hf_dir) -> std::unique_ptr<Llama3Tokenizer> {
        const std::filesystem::path dir(hf_dir);
        if (!std::filesystem::exists(dir / "tokenizer.json")) return nullptr;
        const json::Value root = json::parse(llama3_detail::readFile((dir / "tokenizer.json").string()));
        if (!isLlama3(root)) return nullptr;
        return std::unique_ptr<Llama3Tokenizer>(new Llama3Tokenizer(root, dir));
    }

    void encode(std::string text, const int8_t bos, const int8_t eos, Tensor<CPU, int> &tokens, int &n_tokens) override {
        std::vector<int> ids;
        if (bos) ids.push_back(m_bos);
        appendText(text, ids);
        if (eos) ids.push_back(m_stop_tokens.front());
        std::copy(ids.begin(), ids.end(), tokens.data());
        n_tokens = static_cast<int>(ids.size());
    }

    // The token's bytes, which may be only a part of a character. Empty for special tokens.
    auto decode(int /*prev_token*/, int token) -> std::string override {
        return token >= 0 && static_cast<size_t>(token) < m_pieces.size() ? m_pieces[static_cast<size_t>(token)] : std::string();
    }

    [[nodiscard]] bool endsText(int token) const override { return std::find(m_stop_tokens.begin(), m_stop_tokens.end(), token) != m_stop_tokens.end(); }
    [[nodiscard]] bool endsTurn(int token) const override { return endsText(token); }

    // Same as the model's chat template, except that special tokens in what the user types are plain text.
    auto encodeChatTurn(const std::string &system, const std::string &user, bool first) -> std::vector<int> override {
        std::vector<int> ids;
        if (first) {
            ids.push_back(m_bos);
            std::string text = m_dated_system_prompt ? "Cutting Knowledge Date: December 2023\nToday Date: " + today() + "\n\n" : "";
            text += trim(system);
            if (!text.empty()) appendMessage("system", text, ids);
        }
        appendMessage("user", trim(user), ids);
        appendHeader("assistant", ids);
        appendText("\n\n", ids);
        return ids;
    }

    // The tokens of `text`, without special tokens.
    void appendText(const std::string &text, std::vector<int> &ids) const {
        for (const std::string_view piece : llama3_detail::splitText(text)) appendPiece(piece, ids);
    }

   private:
    Llama3Tokenizer(const json::Value &root, const std::filesystem::path &dir) {
        const json::Value &model = root["model"];
        for (const auto &[token, id] : model["vocab"].asObject()) {
            const std::string bytes = llama3_detail::toBytes(token);
            setPiece(id.asInt(), bytes);
            m_ids.emplace(bytes, static_cast<int>(id.asInt()));
        }
        for (int b = 0; b < 256; ++b) m_byte_ids[static_cast<size_t>(b)] = m_ids.at(std::string(1, static_cast<char>(b)));

        const auto &merges = model["merges"].asArray();
        m_merges.reserve(merges.size());
        for (size_t rank = 0; rank < merges.size(); ++rank) {
            // either ["a", "b"] or "a b"
            std::string left;
            std::string right;
            if (merges[rank].isArray()) {
                left = merges[rank][0].asString();
                right = merges[rank][1].asString();
            } else {
                const std::string &both = merges[rank].asString();
                const size_t space = both.find(' ');
                left = both.substr(0, space);
                right = both.substr(space + 1);
            }
            left = llama3_detail::toBytes(left);
            right = llama3_detail::toBytes(right);
            m_merges.emplace(pairKey(m_ids.at(left), m_ids.at(right)), Merge{static_cast<int>(rank), m_ids.at(left + right)});
        }

        for (const auto &token : root["added_tokens"].asArray()) {
            m_special_ids.emplace(token["content"].asString(), static_cast<int>(token["id"].asInt()));
        }
        loadSettings(dir);
    }

    void loadSettings(const std::filesystem::path &dir) {
        const json::Value config = json::parse(llama3_detail::readFile((dir / "config.json").string()));
        m_bos = config.contains("bos_token_id") ? static_cast<int>(config["bos_token_id"].asInt()) : specialId("<|begin_of_text|>");

        // generation_config.json has all stop tokens, config.json often only one of them.
        const auto addStopTokens = [&](const json::Value &source) {
            if (!source.contains("eos_token_id")) return;
            const json::Value &eos = source["eos_token_id"];
            if (eos.isArray()) {
                for (const auto &id : eos.asArray()) m_stop_tokens.push_back(static_cast<int>(id.asInt()));
            } else if (!eos.isNull()) {
                m_stop_tokens.push_back(static_cast<int>(eos.asInt()));
            }
        };
        if (std::filesystem::exists(dir / "generation_config.json")) {
            addStopTokens(json::parse(llama3_detail::readFile((dir / "generation_config.json").string())));
        }
        addStopTokens(config);
        // Some Llama 3 checkpoints only list <|end_of_text|>, but chat models end their turns with <|eot_id|>.
        m_stop_tokens.push_back(specialId("<|eot_id|>"));

        // The templates of Llama 3.1 and later always add a system message with dates, that of Llama 3 doesn't.
        for (const char *name : {"chat_template.jinja", "tokenizer_config.json"}) {
            if (std::filesystem::exists(dir / name) &&
                llama3_detail::readFile((dir / name).string()).find("Cutting Knowledge Date: December 2023") != std::string::npos) {
                m_dated_system_prompt = true;
            }
        }
    }

    static bool isLlama3(const json::Value &root) {
        const json::Value &model = root["model"];
        if (!model.contains("type") || model["type"].asString() != "BPE" || !root["normalizer"].isNull()) return false;
        const json::Value &pre = root["pre_tokenizer"];
        if (!pre.contains("pretokenizers")) return false;
        const auto &steps = pre["pretokenizers"].asArray();
        return steps.size() == 2 && steps[0]["type"].asString() == "Split" && steps[0]["pattern"].contains("Regex") &&
               steps[0]["pattern"]["Regex"].asString() == llama3_detail::kSplitPattern && steps[1]["type"].asString() == "ByteLevel";
    }

    struct Merge {
        int rank;  // lower ranks are merged first
        int id;    // of the merged token
    };

    static uint64_t pairKey(int left, int right) { return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) | static_cast<uint32_t>(right); }

    void appendPiece(std::string_view piece, std::vector<int> &ids) const {
        if (const auto it = m_ids.find(std::string(piece)); it != m_ids.end()) {
            ids.push_back(it->second);
            return;
        }
        std::vector<int> parts;
        parts.reserve(piece.size());
        for (const char c : piece) parts.push_back(m_byte_ids[static_cast<unsigned char>(c)]);
        while (parts.size() > 1) {
            const Merge *best = nullptr;
            size_t best_index = 0;
            for (size_t i = 0; i + 1 < parts.size(); ++i) {
                const auto it = m_merges.find(pairKey(parts[i], parts[i + 1]));
                if (it != m_merges.end() && (best == nullptr || it->second.rank < best->rank)) {
                    best = &it->second;
                    best_index = i;
                }
            }
            if (best == nullptr) break;
            parts[best_index] = best->id;
            parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_index) + 1);
        }
        ids.insert(ids.end(), parts.begin(), parts.end());
    }

    void appendHeader(const std::string &role, std::vector<int> &ids) const {
        ids.push_back(specialId("<|start_header_id|>"));
        appendText(role, ids);
        ids.push_back(specialId("<|end_header_id|>"));
    }

    void appendMessage(const std::string &role, const std::string &text, std::vector<int> &ids) const {
        appendHeader(role, ids);
        appendText("\n\n" + text, ids);
        ids.push_back(specialId("<|eot_id|>"));
    }

    [[nodiscard]] int specialId(const std::string &name) const {
        const auto it = m_special_ids.find(name);
        if (it == m_special_ids.end()) {
            std::cerr << "tokenizer.json: special token not found: " << name << '\n';
            std::exit(EXIT_FAILURE);
        }
        return it->second;
    }

    void setPiece(int64_t id, const std::string &bytes) {
        if (static_cast<size_t>(id) >= m_pieces.size()) m_pieces.resize(static_cast<size_t>(id) + 1);
        m_pieces[static_cast<size_t>(id)] = bytes;
    }

    static std::string trim(const std::string &text) {
        const std::vector<llama3_detail::Char> chars = llama3_detail::decodeUtf8(text);
        const auto isText = [](const llama3_detail::Char &c) {
            return c.type != llama3_detail::CharType::kSpace && c.type != llama3_detail::CharType::kNewline;
        };
        const auto first = std::find_if(chars.begin(), chars.end(), isText);
        if (first == chars.end()) return "";
        const auto after_last = std::find_if(chars.rbegin(), chars.rend(), isText).base();
        const size_t end = after_last == chars.end() ? text.size() : after_last->begin;
        return text.substr(first->begin, end - first->begin);
    }

    static std::string today() {
        const std::time_t now = std::time(nullptr);
        char buffer[32];
        std::strftime(buffer, sizeof(buffer), "%d %b %Y", std::localtime(&now));
        return buffer;
    }

    std::vector<std::string> m_pieces;           // bytes of each token, empty for special ones
    std::unordered_map<std::string, int> m_ids;  // the reverse
    std::array<int, 256> m_byte_ids{};           // tokens of the single bytes
    std::unordered_map<uint64_t, Merge> m_merges;
    std::unordered_map<std::string, int> m_special_ids;
    int m_bos = 0;
    std::vector<int> m_stop_tokens;
    bool m_dated_system_prompt = false;
};

}  // namespace llama2cpp
#endif
