#ifndef LLAMA2CPP_JSON_LITE_HPP
#define LLAMA2CPP_JSON_LITE_HPP
#include <cctype>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

// ----------------------------------------------------------------------------
// A tiny, non-validating JSON reader. Enough to parse HuggingFace's
// config.json and the flat JSON header of a .safetensors file — both are
// simple, machine-generated JSON (no deep nesting, no exotic escapes) — so
// this intentionally isn't a general-purpose/spec-complete parser.

namespace llama2cpp::json {

class Value;
using Array = std::vector<Value>;
using Object = std::map<std::string, Value>;

class Value {
   public:
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;

    Value() : m_data(nullptr) {}
    Value(Storage data) : m_data(std::move(data)) {}  // NOLINT(google-explicit-constructor)

    [[nodiscard]] bool isNull() const { return std::holds_alternative<std::nullptr_t>(m_data); }
    [[nodiscard]] bool isObject() const { return std::holds_alternative<Object>(m_data); }
    [[nodiscard]] bool isArray() const { return std::holds_alternative<Array>(m_data); }

    [[nodiscard]] const std::string &asString() const { return std::get<std::string>(m_data); }
    [[nodiscard]] double asDouble() const { return std::get<double>(m_data); }
    [[nodiscard]] int64_t asInt() const { return static_cast<int64_t>(std::get<double>(m_data)); }
    [[nodiscard]] bool asBool() const { return std::get<bool>(m_data); }
    [[nodiscard]] const Array &asArray() const { return std::get<Array>(m_data); }
    [[nodiscard]] const Object &asObject() const { return std::get<Object>(m_data); }

    // Object field access. Throws std::out_of_range if the key is missing.
    [[nodiscard]] const Value &operator[](const std::string &key) const { return asObject().at(key); }
    [[nodiscard]] const Value &operator[](size_t index) const { return asArray().at(index); }

    [[nodiscard]] bool contains(const std::string &key) const { return isObject() && asObject().contains(key); }

   private:
    Storage m_data;
};

namespace detail {

class Parser {
   public:
    explicit Parser(const std::string &text) : m_text(text), m_pos(0) {}

    Value parse() {
        skipWhitespace();
        Value v = parseValue();
        skipWhitespace();
        return v;
    }

   private:
    const std::string &m_text;
    size_t m_pos;

    [[nodiscard]] char peek() const {
        if (m_pos >= m_text.size()) throw std::runtime_error("json_lite: unexpected end of input");
        return m_text[m_pos];
    }

    char next() { return m_text[m_pos++]; }

    void skipWhitespace() {
        while (m_pos < m_text.size() && std::isspace(static_cast<unsigned char>(m_text[m_pos]))) ++m_pos;
    }

    void expect(char c) {
        if (next() != c) throw std::runtime_error(std::string("json_lite: expected '") + c + "'");
    }

    Value parseValue() {
        switch (peek()) {
            case '{':
                return parseObject();
            case '[':
                return parseArray();
            case '"':
                return Value(parseStringRaw());
            case 't':
                m_pos += 4;  // "true"
                return Value(true);
            case 'f':
                m_pos += 5;  // "false"
                return Value(false);
            case 'n':
                m_pos += 4;  // "null"
                return Value(nullptr);
            default:
                return parseNumber();
        }
    }

    Value parseObject() {
        Object obj;
        expect('{');
        skipWhitespace();
        if (peek() == '}') {
            next();
            return Value(std::move(obj));
        }
        while (true) {
            skipWhitespace();
            std::string key = parseStringRaw();
            skipWhitespace();
            expect(':');
            skipWhitespace();
            obj.emplace(std::move(key), parseValue());
            skipWhitespace();
            char c = next();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("json_lite: expected ',' or '}' in object");
        }
        return Value(std::move(obj));
    }

    Value parseArray() {
        Array arr;
        expect('[');
        skipWhitespace();
        if (peek() == ']') {
            next();
            return Value(std::move(arr));
        }
        while (true) {
            skipWhitespace();
            arr.push_back(parseValue());
            skipWhitespace();
            char c = next();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("json_lite: expected ',' or ']' in array");
        }
        return Value(std::move(arr));
    }

    std::string parseStringRaw() {
        expect('"');
        std::string out;
        while (true) {
            char c = next();
            if (c == '"') break;
            if (c == '\\') {
                char esc = next();
                switch (esc) {
                    case '"':
                        out += '"';
                        break;
                    case '\\':
                        out += '\\';
                        break;
                    case '/':
                        out += '/';
                        break;
                    case 'n':
                        out += '\n';
                        break;
                    case 't':
                        out += '\t';
                        break;
                    case 'r':
                        out += '\r';
                        break;
                    case 'b':
                        out += '\b';
                        break;
                    case 'f':
                        out += '\f';
                        break;
                    case 'u':
                        // \uXXXX: not fully decoded (no surrogate-pair/UTF-8
                        // handling) — config.json/safetensors headers we read
                        // don't rely on it, but don't crash on it either.
                        m_pos += 4;
                        out += '?';
                        break;
                    default:
                        out += esc;
                        break;
                }
            } else {
                out += c;
            }
        }
        return out;
    }

    Value parseNumber() {
        size_t start = m_pos;
        if (peek() == '-') next();
        while (m_pos < m_text.size() && (std::isdigit(static_cast<unsigned char>(m_text[m_pos])) || m_text[m_pos] == '.' || m_text[m_pos] == 'e' ||
                                         m_text[m_pos] == 'E' || m_text[m_pos] == '+' || m_text[m_pos] == '-')) {
            ++m_pos;
        }
        return Value(std::strtod(m_text.substr(start, m_pos - start).c_str(), nullptr));
    }
};

}  // namespace detail

inline Value parse(const std::string &text) { return detail::Parser(text).parse(); }

}  // namespace llama2cpp::json
#endif
