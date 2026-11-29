// log.info(...), log.warn(...), log.error(...) and print(...): every argument is turned into
// text (numbers: integral values without ".0", see to_display_string) and the parts are
// joined with spaces, like print. Lines are prefixed with the running script and entity:
// "[scripts/rotate.lua (bottle)] message".

#include <cmath>
#include <cstdio>
#include <string>

#include "core/Log.h"
#include "scripting/bindings/Bindings.h"

namespace engine::bindings {

std::string to_display_string(sol::state_view lua, const sol::object& value) {
    if (value.get_type() == sol::type::number) {
        lua_State* L = value.lua_state();
        value.push(L);
        const bool is_integer = lua_isinteger(L, -1) != 0;
        lua_pop(L, 1);
        if (is_integer) return std::to_string(value.as<lua_Integer>());
        const double d = value.as<double>();
        if (std::isnan(d)) return "nan";
        if (std::isinf(d)) return d < 0 ? "-inf" : "inf";
        char buffer[64];
        if (d == std::floor(d) && std::fabs(d) < 1e15) {
            std::snprintf(buffer, sizeof buffer, "%.0f", d == 0.0 ? 0.0 : d);  // no "-0"
        } else {
            std::snprintf(buffer, sizeof buffer, "%.14g", d);
        }
        return buffer;
    }
    sol::protected_function tostring = lua["tostring"];
    sol::protected_function_result r = tostring(value);
    if (r.valid()) {
        sol::optional<std::string> s = r;
        if (s) return *s;
    }
    return "?";
}

namespace {

std::string join_args(sol::this_state ts, sol::variadic_args args) {
    sol::state_view lua(ts);
    std::string out;
    bool first = true;
    for (auto arg : args) {
        if (!first) out += ' ';
        first = false;
        out += to_display_string(lua, sol::object(arg));
    }
    return out;
}

}  // namespace

void bind_log(ScriptHost::Impl& host) {
    sol::table log = host.lua.create_named_table("log");
    log["info"] = [&host](sol::this_state ts, sol::variadic_args args) {
        ENGINE_LOG_INFO("[{}] {}", host.current_label(), join_args(ts, args));
    };
    log["warn"] = [&host](sol::this_state ts, sol::variadic_args args) {
        ENGINE_LOG_WARN("[{}] {}", host.current_label(), join_args(ts, args));
    };
    log["error"] = [&host](sol::this_state ts, sol::variadic_args args) {
        ENGINE_LOG_ERROR("[{}] {}", host.current_label(), join_args(ts, args));
    };
    host.lua["print"] = log["info"];
}

}  // namespace engine::bindings
