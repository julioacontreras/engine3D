// time.delta()        this frame's delta in seconds (clamped against hitches)
// time.fixed_delta()  the fixed simulation step in seconds
// time.elapsed()      seconds since the scene started (sum of clamped deltas)
// time.frame()        frames since the scene started

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {

void bind_time(ScriptHost::Impl& host) {
    sol::table time = host.lua.create_named_table("time");
    const ScriptTime* t = host.context.time;
    time["delta"] = [t] { return t ? t->delta : 0.0; };
    time["fixed_delta"] = [t] { return t ? t->fixed_delta : 0.0; };
    time["elapsed"] = [t] { return t ? t->elapsed : 0.0; };
    time["frame"] = [t] { return t ? t->frame : std::uint64_t{0}; };
}

}  // namespace engine::bindings
