#pragma once

// Internal to engine/scripting/: the ScriptHost state shared with the binding files.

#include <cstdint>
#include <format>
#include <random>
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
    sol::protected_function on_start, on_update, on_fixed_update, on_destroy, on_message;
    sol::protected_function on_collision, on_collision_end, on_trigger_enter, on_trigger_exit;
    sol::protected_function on_animation_event;
    bool live = false;     // slot in use
    bool enabled = false;  // false after an error (until reload)
    bool started = false;  // on_start ran
};

// timer.after / timer.every: owned by the script instance in slot `owner`.
struct ScriptTimer {
    std::uint64_t id = 0;
    std::uint32_t owner = 0;
    double due = 0.0;       // in Impl::clock seconds
    double interval = 0.0;  // > 0: repeats
    sol::protected_function fn;
    bool cancelled = false;
};

// scene.send / scene.broadcast: queued and delivered at the end of the frame's update.
struct ScriptMessage {
    entt::entity target = entt::null;  // entt::null = broadcast to every instance
    entt::entity sender = entt::null;
    std::string name;
    sol::object payload;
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

    std::vector<ScriptTimer> timers;
    std::uint64_t next_timer_id = 1;
    double clock = 0.0;  // seconds of update() time since init; the timers' time base
    std::vector<ScriptMessage> messages;
    sol::object scene_data_table;  // scene.data(), built on first use
    std::mt19937_64 rng{std::random_device{}()};  // random.*; random.seed(n) makes it deterministic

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
    bool call(ScriptInstance& inst, sol::protected_function& fn, std::string_view name, Args&&... args) {
        if (!fn.valid()) return true;
        const ScriptInstance* previous = current;
        current = &inst;
        reset_budget();
        sol::protected_function_result r = fn(std::forward<Args>(args)...);
        current = previous;
        if (r.valid()) return true;
        sol::error err = r;
        report_error(std::format("{} (entity \"{}\") in {}", inst.path, scene->id_of(inst.entity), name),
                     std::format("{}; this script instance is disabled until the script is reloaded",
                                 summarize_error(err.what())));
        inst.enabled = false;
        return false;
    }
    // "msg\nstack traceback:..." -> "msg" plus the first Lua frame, for the log.
    static std::string summarize_error(std::string_view text);

    bool build_instance(ScriptInstance& inst);
    // The started, enabled instance of `e`'s script, or null.
    ScriptInstance* running_instance(entt::entity e);
    void destroy_instance(std::uint32_t slot, bool run_on_destroy);
    std::string current_label() const;
    void reset_budget();
};

}  // namespace engine
