#include "core/GameConfig.h"

#include <cmath>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <utility>

// A minimal, strict JSON reader (RFC 8259) used only to read game.json until
// Phase 4 brings a proper JSON library. It is deliberately internal to this file:
// do not grow it into a general-purpose parser.
namespace engine {
namespace {

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<JsonValue> array;
    std::vector<std::pair<std::string, JsonValue>> object;

    const JsonValue* find(std::string_view key) const {
        if (type != Type::Object) return nullptr;
        // Last duplicate wins, as in most JSON libraries.
        const JsonValue* found = nullptr;
        for (const auto& [k, v] : object) {
            if (k == key) found = &v;
        }
        return found;
    }
};

class JsonReader {
public:
    explicit JsonReader(std::string_view text) : text_(text) {}

    bool parse(JsonValue& out) {
        skip_ws();
        if (!value(out, 0)) return false;
        skip_ws();
        if (pos_ != text_.size()) return fail("unexpected characters after the document");
        return true;
    }

    const std::string& error() const { return error_; }

private:
    static constexpr int kMaxDepth = 64;

    bool fail(std::string_view what) {
        if (error_.empty()) {
            std::size_t line = 1, column = 1;
            for (std::size_t i = 0; i < pos_ && i < text_.size(); ++i) {
                if (text_[i] == '\n') {
                    ++line;
                    column = 1;
                } else {
                    ++column;
                }
            }
            error_ = std::format("line {}, column {}: {}", line, column, what);
        }
        return false;
    }

    bool at_end() const { return pos_ >= text_.size(); }
    char peek() const { return at_end() ? '\0' : text_[pos_]; }

    void skip_ws() {
        while (!at_end()) {
            const char c = text_[pos_];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
            ++pos_;
        }
    }

    bool literal(std::string_view word) {
        if (text_.substr(pos_, word.size()) != word) return fail("invalid literal");
        pos_ += word.size();
        return true;
    }

    bool value(JsonValue& out, int depth) {
        if (depth > kMaxDepth) return fail("nesting too deep");
        switch (peek()) {
            case '{': return object(out, depth);
            case '[': return array(out, depth);
            case '"': out.type = JsonValue::Type::String; return string(out.string);
            case 't': out.type = JsonValue::Type::Bool; out.boolean = true; return literal("true");
            case 'f': out.type = JsonValue::Type::Bool; out.boolean = false; return literal("false");
            case 'n': out.type = JsonValue::Type::Null; return literal("null");
            default: return number(out);
        }
    }

    bool object(JsonValue& out, int depth) {
        out.type = JsonValue::Type::Object;
        ++pos_;  // '{'
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            if (peek() != '"') return fail("expected a string key");
            std::string key;
            if (!string(key)) return false;
            skip_ws();
            if (peek() != ':') return fail("expected ':'");
            ++pos_;
            skip_ws();
            JsonValue v;
            if (!value(v, depth + 1)) return false;
            out.object.emplace_back(std::move(key), std::move(v));
            skip_ws();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == '}') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or '}'");
        }
    }

    bool array(JsonValue& out, int depth) {
        out.type = JsonValue::Type::Array;
        ++pos_;  // '['
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            JsonValue v;
            if (!value(v, depth + 1)) return false;
            out.array.push_back(std::move(v));
            skip_ws();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == ']') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or ']'");
        }
    }

    static int hex_digit(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool hex4(std::uint32_t& out) {
        if (pos_ + 4 > text_.size()) return fail("truncated \\u escape");
        out = 0;
        for (int i = 0; i < 4; ++i) {
            const int d = hex_digit(text_[pos_++]);
            if (d < 0) return fail("invalid \\u escape");
            out = (out << 4) | static_cast<std::uint32_t>(d);
        }
        return true;
    }

    static void append_utf8(std::string& s, std::uint32_t cp) {
        if (cp < 0x80) {
            s += static_cast<char>(cp);
        } else if (cp < 0x800) {
            s += static_cast<char>(0xC0 | (cp >> 6));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            s += static_cast<char>(0xE0 | (cp >> 12));
            s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            s += static_cast<char>(0xF0 | (cp >> 18));
            s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    bool string(std::string& out) {
        ++pos_;  // opening quote
        while (true) {
            if (at_end()) return fail("unterminated string");
            const char c = text_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return fail("control character in string");
            if (c != '\\') {
                out += c;
                continue;
            }
            if (at_end()) return fail("unterminated escape");
            switch (text_[pos_++]) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    std::uint32_t cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        std::uint32_t low = 0;
                        if (text_.substr(pos_, 2) != "\\u") return fail("unpaired surrogate");
                        pos_ += 2;
                        if (!hex4(low)) return false;
                        if (low < 0xDC00 || low > 0xDFFF) return fail("invalid surrogate pair");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return fail("unpaired surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: return fail("invalid escape");
            }
        }
    }

    bool number(JsonValue& out) {
        const std::size_t start = pos_;
        auto digits = [&] {
            const std::size_t d = pos_;
            while (!at_end() && peek() >= '0' && peek() <= '9') ++pos_;
            return pos_ > d;
        };
        if (peek() == '-') ++pos_;
        if (peek() == '0') {
            ++pos_;
        } else if (!digits()) {
            return fail("unexpected character");
        }
        if (peek() == '.') {
            ++pos_;
            if (!digits()) return fail("expected digits after '.'");
        }
        if (peek() == 'e' || peek() == 'E') {
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            if (!digits()) return fail("expected exponent digits");
        }
        // The grammar is validated above; strtod only converts (locale-independent
        // for this character set in the "C" locale the engine runs in).
        const std::string token(text_.substr(start, pos_ - start));
        out.type = JsonValue::Type::Number;
        out.number = std::strtod(token.c_str(), nullptr);
        return true;
    }

    std::string_view text_;
    std::size_t pos_ = 0;
    std::string error_;
};

std::optional<std::int32_t> window_size(const JsonValue* v, std::string_view key, std::vector<std::string>& warnings) {
    if (v == nullptr) return std::nullopt;
    if (v->type != JsonValue::Type::Number || v->number != std::floor(v->number) ||
        v->number < GameConfig::kMinWindowSize || v->number > GameConfig::kMaxWindowSize) {
        warnings.push_back(std::format("window.{} must be an integer in [{}, {}]; using the default", key,
                                       GameConfig::kMinWindowSize, GameConfig::kMaxWindowSize));
        return std::nullopt;
    }
    return static_cast<std::int32_t>(v->number);
}

std::optional<std::array<float, 3>> vec3(const JsonValue* v) {
    if (v == nullptr || v->type != JsonValue::Type::Array || v->array.size() != 3) return std::nullopt;
    std::array<float, 3> out{};
    for (std::size_t i = 0; i < 3; ++i) {
        const JsonValue& e = v->array[i];
        if (e.type != JsonValue::Type::Number || !std::isfinite(e.number)) return std::nullopt;
        out[i] = static_cast<float>(e.number);
    }
    return out;
}

}  // namespace

GameConfigResult parse_game_config(std::string_view json) {
    GameConfigResult result;
    JsonValue root;
    JsonReader reader(json);
    if (!reader.parse(root)) {
        result.error = reader.error();
        return result;
    }
    if (root.type != JsonValue::Type::Object) {
        result.error = "the top level of game.json must be an object";
        return result;
    }

    GameConfig& cfg = result.config;
    if (const JsonValue* name = root.find("name")) {
        if (name->type == JsonValue::Type::String && !name->string.empty()) {
            cfg.name = name->string;
            result.name_from_file = true;
        } else {
            result.warnings.emplace_back("name must be a non-empty string; using the default");
        }
    }

    const JsonValue* window = root.find("window");
    if (window != nullptr && window->type != JsonValue::Type::Object) {
        result.warnings.emplace_back("window must be an object; using the defaults");
        window = nullptr;
    }

    bool title_set = false;
    if (window != nullptr) {
        if (const JsonValue* title = window->find("title")) {
            if (title->type == JsonValue::Type::String && !title->string.empty()) {
                cfg.window_title = title->string;
                title_set = true;
            } else {
                result.warnings.emplace_back("window.title must be a non-empty string; using the default");
            }
        }
        const auto w = window_size(window->find("width"), "width", result.warnings);
        const auto h = window_size(window->find("height"), "height", result.warnings);
        if (w && h) {
            cfg.window_width = *w;
            cfg.window_height = *h;
            result.size_from_file = true;
        } else if (w || h) {
            result.warnings.emplace_back("window.width and window.height must be given together; using the default size");
        }
    }
    if (const JsonValue* model = root.find("preview_model")) {
        if (model->type == JsonValue::Type::String && !model->string.empty()) {
            cfg.preview_model = model->string;
        } else {
            result.warnings.emplace_back("preview_model must be a non-empty string; ignoring it");
        }
    }
    if (const JsonValue* env = root.find("environment")) {
        if (env->type == JsonValue::Type::String && !env->string.empty()) {
            cfg.environment = env->string;
        } else {
            result.warnings.emplace_back("environment must be a non-empty string; ignoring it");
        }
    }
    if (const JsonValue* rot = root.find("environment_rotation")) {
        if (rot->type == JsonValue::Type::Number && std::isfinite(rot->number) && std::fabs(rot->number) <= 360.0) {
            cfg.environment_rotation_degrees = static_cast<float>(rot->number);
        } else {
            result.warnings.emplace_back("environment_rotation must be a number of degrees in [-360, 360]; ignoring it");
        }
    }
    if (const JsonValue* camera = root.find("camera")) {
        if (camera->type != JsonValue::Type::Object) {
            result.warnings.emplace_back("camera must be an object; ignoring it");
        } else {
            const JsonValue* pos = camera->find("position");
            const JsonValue* target = camera->find("target");
            if (pos != nullptr || target != nullptr) {
                const auto p = vec3(pos);
                const auto t = vec3(target);
                if (p && t && *p != *t) {
                    cfg.camera = GameConfig::Camera{*p, *t};
                } else {
                    result.warnings.emplace_back(
                        "camera.position and camera.target must both be different [x, y, z] number arrays; "
                        "ignoring them");
                }
            }
            if (const JsonValue* exposure = camera->find("exposure")) {
                if (exposure->type == JsonValue::Type::Number && std::isfinite(exposure->number) &&
                    std::fabs(exposure->number) <= 20.0) {
                    cfg.exposure_ev = static_cast<float>(exposure->number);
                } else {
                    result.warnings.emplace_back("camera.exposure must be a number of EV stops in [-20, 20]; ignoring it");
                }
            }
        }
    }
    if (!title_set && result.name_from_file) {
        cfg.window_title = cfg.name;
    }
    result.title_from_file = title_set || result.name_from_file;
    return result;
}

}  // namespace engine
