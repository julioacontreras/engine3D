// timer.*: delayed and repeating calls, owned by the script instance that made them. They are
// cancelled when the entity is destroyed, when the script reloads and when the instance is
// disabled by an error.
//   timer.after(seconds, fn) -> handle   calls fn() once, `seconds` of game time from now
//   timer.every(seconds, fn) -> handle   calls fn() every `seconds` (at most once per frame)
//   handle:cancel()                      stops it (harmless if it already ended)
//   handle:active() -> bool              true until it ran (after) or was cancelled
// Timers run at the start of the frame's update, before on_update. fn gets no arguments (keep
// `self` as an upvalue). A timer created in a timer callback with 0 seconds runs next frame.
// An error in fn is handled like an error in on_update: logged, and the instance is disabled.
// Only scripts can create timers (they belong to a script instance).

#include <algorithm>
#include <format>

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

struct LuaTimer {
    ScriptHost::Impl* host = nullptr;
    std::uint64_t id = 0;
};

ScriptTimer* find_timer(ScriptHost::Impl& h, std::uint64_t id) {
    for (ScriptTimer& t : h.timers) {
        if (t.id == id) return &t;
    }
    return nullptr;
}

LuaTimer make_timer(ScriptHost::Impl& h, const char* function, double seconds, const sol::protected_function& fn,
                    bool repeat) {
    if (h.current == nullptr) {
        throw sol::error(std::format("{} can only be called from a script (on_start, on_update, ...)", function));
    }
    if (!std::isfinite(seconds) || seconds < 0.0 || (repeat && seconds <= 0.0)) {
        throw sol::error(std::format("{}: seconds must be {} (got {})", function, repeat ? "greater than 0" : "0 or more",
                                     seconds));
    }
    if (!fn.valid()) throw sol::error(std::format("{}: the second argument must be a function", function));
    ScriptTimer t;
    t.id = h.next_timer_id++;
    t.owner = static_cast<std::uint32_t>(h.current - h.instances.data());
    t.due = h.clock + seconds;
    t.interval = repeat ? seconds : 0.0;
    t.fn = fn;
    t.fn.set_error_handler(h.traceback);
    h.timers.push_back(std::move(t));
    return LuaTimer{&h, h.timers.back().id};
}

}  // namespace

void cancel_timers(ScriptHost::Impl& h, std::uint32_t owner_slot) {
    for (ScriptTimer& t : h.timers) {
        if (t.owner == owner_slot) t.cancelled = true;
    }
}

void run_timers(ScriptHost::Impl& h) {
    const std::size_t count = h.timers.size();  // timers made by callbacks wait for the next frame
    for (std::size_t i = 0; i < count; ++i) {
        ScriptTimer& t = h.timers[i];
        if (t.cancelled || t.due > h.clock) continue;
        const std::uint32_t owner = t.owner;
        if (owner >= h.instances.size() || !h.instances[owner].live || !h.instances[owner].enabled ||
            !h.scene->alive(h.instances[owner].entity)) {
            t.cancelled = true;
            continue;
        }
        sol::protected_function fn = t.fn;
        if (t.interval > 0.0) {
            t.due = std::max(t.due + t.interval, h.clock);
        } else {
            t.cancelled = true;
        }
        h.call(h.instances[owner], fn, "timer");  // may add timers: `t` is not used afterwards
    }
    std::erase_if(h.timers, [](const ScriptTimer& t) { return t.cancelled; });
}

void bind_timer(ScriptHost::Impl& host) {
    host.lua.new_usertype<LuaTimer>(
        "timer_handle", sol::no_constructor,
        "cancel",
        [](const LuaTimer& t) {
            if (ScriptTimer* timer = t.host ? find_timer(*t.host, t.id) : nullptr) timer->cancelled = true;
        },
        "active",
        [](const LuaTimer& t) {
            const ScriptTimer* timer = t.host ? find_timer(*t.host, t.id) : nullptr;
            return timer != nullptr && !timer->cancelled;
        });
    sol::table timer = host.lua.create_named_table("timer");
    timer["after"] = [&host](double seconds, sol::protected_function fn) {
        return make_timer(host, "timer.after(seconds, fn)", seconds, fn, false);
    };
    timer["every"] = [&host](double seconds, sol::protected_function fn) {
        return make_timer(host, "timer.every(seconds, fn)", seconds, fn, true);
    };
}

}  // namespace engine::bindings
