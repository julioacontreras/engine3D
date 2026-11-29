#include "core/JsonUtil.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <format>

namespace engine::json {

ParseResult parse(std::string_view text) {
    ParseResult r;
    try {
        r.value = Value::parse(text.begin(), text.end(), nullptr, /*allow_exceptions=*/true,
                               /*ignore_comments=*/false);
    } catch (const nlohmann::json::parse_error& e) {
        // what() = "[json.exception.parse_error.101] parse error at line 2, column 11: syntax error ..."
        std::string_view msg = e.what();
        if (const auto at = msg.find(" at line "); at != std::string_view::npos) {
            msg.remove_prefix(at + 4);  // "line 2, column 11: ..."
        } else if (const auto bracket = msg.find("] "); bracket != std::string_view::npos) {
            msg.remove_prefix(bracket + 2);
        }
        r.error = std::string(msg);
        r.value = Value();
    }
    return r;
}

std::string_view describe(const Value& v) {
    switch (v.type()) {
        case Value::value_t::null: return "null";
        case Value::value_t::boolean: return "a boolean";
        case Value::value_t::number_integer:
        case Value::value_t::number_unsigned:
        case Value::value_t::number_float: return "a number";
        case Value::value_t::string: return "a string";
        case Value::value_t::array: return "an array";
        case Value::value_t::object: return "an object";
        case Value::value_t::binary: return "binary data";
        case Value::value_t::discarded: return "an invalid value";
    }
    return "an unknown value";
}

std::string join(std::string_view path, std::string_view key) {
    if (path.empty()) return std::string(key);
    return std::format("{}.{}", path, key);
}

std::string join(std::string_view path, std::size_t index) { return std::format("{}[{}]", path, index); }

void Diagnostics::error(std::string_view path, std::string_view message) {
    errors.push_back(path.empty() ? std::string(message) : std::format("{}: {}", path, message));
}

void Diagnostics::warn(std::string_view path, std::string_view message) {
    warnings.push_back(path.empty() ? std::string(message) : std::format("{}: {}", path, message));
}

void warn_unknown_keys(const Value& object, std::string_view path, std::initializer_list<std::string_view> known,
                       Diagnostics& diag) {
    if (!object.is_object()) return;
    for (auto it = object.begin(); it != object.end(); ++it) {
        if (std::find(known.begin(), known.end(), it.key()) != known.end()) continue;
        std::string list;
        for (std::string_view k : known) {
            if (!list.empty()) list += ", ";
            list += k;
        }
        diag.warn(join(path, it.key()), std::format("unknown key, ignored (known keys: {})", list));
    }
}

double tidy(float f) {
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf) - 1, f);
    *res.ptr = '\0';
    return std::strtod(buf, nullptr);
}

}  // namespace engine::json
