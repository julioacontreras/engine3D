// hud.text(...): shows a line of text on screen for this frame (top centre of the window).
// Arguments are joined like print. Call it every frame the text should stay visible,
// for example from on_update: hud.text("Bottles: " .. self.collected .. " / " .. self.total).
// Phase 4 stopgap drawn by the debug overlay (no fonts, layout or styling yet).

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {

void bind_hud(ScriptHost::Impl& host) {
    sol::table hud = host.lua.create_named_table("hud");
    hud["text"] = [&host](sol::this_state ts, sol::variadic_args args) {
        std::string* out = host.context.overlay_text;
        if (out == nullptr) return;
        constexpr std::size_t kMaxBytes = 4096;  // bounded: the buffer never grows past this
        sol::state_view lua(ts);
        sol::protected_function tostring = lua["tostring"];
        if (!out->empty() && out->size() < kMaxBytes) out->push_back('\n');
        bool first = true;
        for (auto arg : args) {
            sol::protected_function_result r = tostring(arg);
            if (!r.valid()) continue;
            sol::optional<std::string_view> s = r;
            if (!s) continue;
            if (!first && out->size() < kMaxBytes) out->push_back(' ');
            first = false;
            out->append(s->substr(0, kMaxBytes > out->size() ? kMaxBytes - out->size() : 0));
        }
    };
}

}  // namespace engine::bindings
