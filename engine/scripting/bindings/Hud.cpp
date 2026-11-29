// hud.text(...): shows a line of text on screen for this frame (top centre of the window).
// Arguments are joined with spaces like print; numbers print without ".0" when they are
// whole (50, not 50.0). Call it every frame the text should stay visible, for example from
// on_update: hud.text("Bottles: ", self.collected, "/", self.total). Several calls in one
// frame make several lines. Text is limited to 4 KB per frame.
// Drawn by the debug overlay's font (no layout or styling yet).

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {

void bind_hud(ScriptHost::Impl& host) {
    sol::table hud = host.lua.create_named_table("hud");
    hud["text"] = [&host](sol::this_state ts, sol::variadic_args args) {
        std::string* out = host.context.overlay_text;
        if (out == nullptr) return;
        constexpr std::size_t kMaxBytes = 4096;  // bounded: the buffer never grows past this
        sol::state_view lua(ts);
        if (!out->empty() && out->size() < kMaxBytes) out->push_back('\n');
        bool first = true;
        for (auto arg : args) {
            const std::string s = to_display_string(lua, sol::object(arg));
            if (!first && out->size() < kMaxBytes) out->push_back(' ');
            first = false;
            out->append(s.substr(0, kMaxBytes > out->size() ? kMaxBytes - out->size() : 0));
        }
    };
}

}  // namespace engine::bindings
