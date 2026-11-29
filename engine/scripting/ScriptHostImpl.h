#pragma once

// Internal to engine/scripting/: the ScriptHost state shared with the binding files.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <sol/sol.hpp>

#include "scene/Scene.h"
#include "scripting/ScriptHost.h"

namespace engine {

struct ScriptInstance {
    entt::entity entity = entt::null;
    std::string path;  // game-relative script path
    sol::environment env;
    sol::table self;
    sol::protected_function on_start, on_update, on_fixed_update, on_destroy;
    bool live = false;     // slot in use
    bool enabled = false;  // false after an error (until reload)
    bool started = false;  // on_start ran
};

struct ScriptHost::Impl {
    sol::state lua;
    Scene* scene = nullptr;
    ScriptContext context;
    sol::protected_function traceback;  // message handler for every call

    std::vector<ScriptInstance> instances;
    std::vector<std::uint32_t> free_slots;
    std::vector<entt::entity> pending_start;  // Script components waiting for an instance

    std::unordered_map<std::string, std::string> sources;  // game path -> file text (cache)
    std::unordered_map<std::string, sol::object> modules;   // require() name -> module value
    std::unordered_map<std::string, std::string> module_paths;  // game path -> require() name

    // Instruction budget (count hook): remaining instructions for the running callback.
    std::int64_t budget_left = 0;
    std::size_t errors = 0;
    bool mouse_captured = false;

    // Who is running, for log prefixes ("scripts/rotate.lua (bottle)").
    const ScriptInstance* current = nullptr;

    // Logs a script error with context and counts it.
    void report_error(std::string_view where, std::string_view message);
    // Calls a callback with the budget and the message handler. Disables `inst` on error.
    template <typename... Args>
    bool call(ScriptInstance& inst, sol::protected_function& fn, std::string_view name, Args&&... args);

    bool build_instance(ScriptInstance& inst);
    void destroy_instance(std::uint32_t slot, bool run_on_destroy);
    std::string current_label() const;
    void reset_budget();
};

}  // namespace engine
