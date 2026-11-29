// log.info(...), log.warn(...), log.error(...) and print(...): every argument goes through
// tostring and the parts are joined with spaces, like print. Lines are prefixed with the
// running script and entity: "[scripts/rotate.lua (bottle)] message".

#include <string>

#include "core/Log.h"
#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

std::string join_args(sol::this_state ts, sol::variadic_args args) {
    sol::state_view lua(ts);
    sol::protected_function tostring = lua["tostring"];
    std::string out;
    for (auto arg : args) {
        if (!out.empty()) out += ' ';
        sol::protected_function_result r = tostring(arg);
        if (r.valid()) {
            sol::optional<std::string> s = r;
            out += s ? *s : std::string("?");
        } else {
            out += "?";
        }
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
